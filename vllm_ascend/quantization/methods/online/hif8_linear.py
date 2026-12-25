# SPDX-License-Identifier: Apache-2.0
"""Online floating-point Linear using the same HiFloat8 scheme as ModelSlim."""

import torch
from vllm.config.quantization import QUANT_KEY_NAMES
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.online.block_hif8 import BlockLinearSource, encode_block_linear
from vllm_ascend.quantization.methods.online.hif8 import _cast_hif8
from vllm_ascend.quantization.methods.online.int8 import _k_group, reduced_row_maxima
from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import AscendW8A8HIF8LinearMethod
from vllm_ascend.quantization.online_report import report_conversion


@torch.no_grad()
def encode_linear(weight, prefix, group=None, *, expected_shape: tuple[int, int] | None = None):
    # Maxima are reduced once per matrix. Avoid synchronizing for every band.
    maxima = reduced_row_maxima(weight, f"HiF8/{prefix}", group, allow_fp16=True, expected_shape=expected_shape)
    return encode_with_maxima(weight, maxima)


def encode_with_maxima(weight, maxima):
    """Encode a matrix with prevalidated full-K row maxima."""
    scale = maxima.clamp_min_(1e-12).div_(16.0)
    codes = torch.empty(weight.shape, device=weight.device, dtype=torch.uint8)
    step = max(1, (4 * 1024 * 1024) // weight.shape[-1])
    for start in range(0, len(weight), step):
        rows = slice(start, start + step)
        codes[rows].copy_(_cast_hif8((weight[rows].float() / scale[rows]).bfloat16()))
    return codes, scale


@register_weight_loader_v2_supported_method
class AscendOnlineHiF8LinearMethod(OnlineLinearBase):
    quant_type = AscendW8A8HIF8LinearMethod.quant_type
    accepts_activation_override = True
    activation_quant_key = QUANT_KEY_NAMES.get("hif8_per_tensor_dynamic")

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key, explicit):
        if not explicit or cls.activation_quant_key is None or activation_quant_key != cls.activation_quant_key:
            raise ValueError("OQ_CAPABILITY: HiF8 Linear requires explicit hif8_per_tensor_dynamic")
        return activation_quant_key

    def __init__(self, activation_quant_key=None):
        super().__init__()
        self.quant_method = AscendW8A8HIF8LinearMethod()
        self.adapter = AscendLinearMethod(self.quant_method)

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if params_dtype not in (torch.bfloat16, torch.float16) or (
            self.requantization_source is not None and not isinstance(self.requantization_source, BlockLinearSource)
        ):
            raise ValueError(f"OQ_CAPABILITY: {layer.prefix} requires BF16/FP16 or block FP8 for online HiF8 Linear")
        self.global_k = input_size
        self.local_shape = (sum(output_partition_sizes), input_size_per_partition)
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    @report_conversion
    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online HiF8 cannot process pre-processed weights")
        group = _k_group(layer, self.local_shape[1], self.global_k)
        if self.requantization_source is None:
            codes, scale = encode_linear(layer.weight, layer.prefix, group, expected_shape=self.local_shape)
            layer.weight.data = codes
        else:
            codes, scale = encode_block_linear(layer, self.requantization_source, group)
            replace_parameter(layer, "weight", codes)
            self.release_requantization_source_weights(layer)
            layer.weight_block_size = None
        offset = torch.zeros_like(scale, dtype=layer.orig_dtype)
        replace_parameter(layer, "weight_scale", scale)
        replace_parameter(layer, "weight_offset", offset)
        self.adapter.process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer, x, bias=None):
        return self.adapter.apply(layer, x, bias)
