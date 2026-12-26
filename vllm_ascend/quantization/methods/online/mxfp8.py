# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-load MXFP8 through vLLM's meta loader and Ascend's existing W8A8 schemes."""

import torch
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.quantization.method_adapters import (
    AscendOnlineFusedMoEMethod,
    AscendOnlineLinearMethod,
    _expert_load_error,
)
from vllm_ascend.quantization.methods.w8a8.fp8_block import _mx_quantize
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)


def _convert_weight(layer: torch.nn.Module, name: str, scale_alg: int) -> None:
    weight = getattr(layer, name)
    if weight.is_meta or weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"{name}: expected materialized BF16 or FP16 weights.")
    k = weight.shape[-1]
    codes, scales = _mx_quantize(weight.reshape(-1, k).contiguous(), scale_alg)
    # CANN returns pairs of E8M0 scales. Discard an unused partner so the
    # offline layout transform can apply its own padding and transposition.
    groups = (k + 31) // 32
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(f"{name}: expected byte or E8M0 scales, got {scales.dtype}.")
    if scales.shape != (weight.numel() // k, groups + groups % 2):
        raise ValueError(f"{name}: unexpected MXFP8 scale shape {tuple(scales.shape)} for K={k}.")
    shape = weight.shape
    replace_parameter(layer, name, codes.view(shape))
    replace_parameter(layer, name + "_scale", scales.view(torch.uint8)[:, :groups].reshape(*shape[:-1], groups))


@register_weight_loader_v2_supported_method
class AscendMXFP8OnlineLinearMethod(AscendOnlineLinearMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicLinearMethod
    quant_method: AscendW8A8MXFP8DynamicLinearMethod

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
        k = input_size_per_partition
        # Shards of the same MX block must never compute independent scales.
        if self.quant_method.group_size != 32 or not 0 < k <= input_size or (k != input_size and k % 32):
            raise ValueError(f"{layer.prefix}: online MXFP8 requires aligned 32-element groups across TP ranks.")
        super().create_weights(
            layer, k, output_partition_sizes, input_size, output_size, params_dtype, **extra_weight_attrs
        )

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        _convert_weight(layer, "weight", self.quant_method.dynamic_mx_quant_scale_alg)


class AscendMXFP8OnlineMoEMethod(AscendOnlineFusedMoEMethod):
    activation_quant_key = kMxfp8Dynamic
    scheme_cls = AscendW8A8MXFP8DynamicFusedMoEMethod
    quant_method: AscendW8A8MXFP8DynamicFusedMoEMethod

    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
    ):
        if self.quant_method.group_size != 32 or any(
            k <= 0 or k % 64 for k in (hidden_size, intermediate_size_per_partition)
        ):
            raise ValueError("Online MXFP8 MoE requires complete pairs of 32-element groups on each rank.")
        super().create_weights(
            layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        )

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        # Validate both projections before replacing either source parameter.
        for name, rows, k in (
            ("w13_weight", 2 * self.moe.intermediate_size_per_partition, self.moe.hidden_dim),
            ("w2_weight", self.moe.hidden_dim, self.moe.intermediate_size_per_partition),
        ):
            weight = getattr(layer, name)
            if weight.is_meta or weight.dtype != layer.orig_dtype or weight.shape != (layer.num_experts, rows, k):
                raise ValueError(f"Invalid MXFP8 expert shard for {name}.")
        error = _expert_load_error(layer)
        if error:
            raise ValueError(f"{getattr(layer, 'layer_name', 'MoE')}: {error}")
        self._zero_expert_padding(layer)
        # Release each BF16 projection before allocating the next one.
        for name in ("w13_weight", "w2_weight"):
            _convert_weight(layer, name, self.quant_method._dynamic_mx_quant_scale_alg)
