# SPDX-License-Identifier: Apache-2.0
"""Layerwise conversion of local BF16/FP16 experts to Ascend MXFP8."""

import torch
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kMxfp8Dynamic
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import _mx_quantize
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.quantization.online_report import report_conversion


class AscendOnlineFusedMoEMethod(AscendFusedMoEMethod, OnlineMoEMethodBase):
    """Use upstream meta weights and the native Ascend MoE forward contract."""

    accepts_activation_override = True
    activation_quant_key = kMxfp8Dynamic

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey:
        if explicit and activation_quant_key != kMxfp8Dynamic:
            raise ValueError("Ascend online MXFP8 MoE requires dynamic MXFP8 activations.")
        return kMxfp8Dynamic

    def __init__(self, *, moe: FusedMoEConfig, activation_quant_key: QuantKey | None = None):
        super().__init__(AscendW8A8MXFP8DynamicFusedMoEMethod(), moe)
        self.activation_quant_key = self.resolve_activation_quant_key(
            activation_quant_key, activation_quant_key is not None
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype not in (torch.bfloat16, torch.float16) or self.requantization_source is not None:
            raise ValueError("Ascend online MXFP8 MoE requires a BF16 or FP16 checkpoint.")
        if self.moe.has_bias or self.moe.w13_num_shards != 2:
            raise ValueError("Ascend online MXFP8 MoE requires gated experts without bias.")
        if self.quant_method.group_size != 32 or any(
            k <= 0 or k % 64 for k in (hidden_size, intermediate_size_per_partition)
        ):
            raise ValueError("Ascend MXFP8 MoE requires local hidden and intermediate sizes divisible by 64.")
        self.quant_method.validate_weight_shapes(layer, intermediate_size_per_partition)
        # AscendFusedMoEMethod normally allocates quantized checkpoint weights.
        # Use the meta loader instead, retaining the original expert weight loader.
        OnlineMoEMethodBase.create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        )

    @report_conversion
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online MXFP8 MoE does not accept pre-processed weights.")
        hidden = self.moe.hidden_dim
        intermediate = self.moe.intermediate_size_per_partition
        shapes = {
            "w13_weight": (layer.num_experts, 2 * intermediate, hidden),
            "w2_weight": (layer.num_experts, hidden, intermediate),
        }
        for name, shape in shapes.items():
            param = getattr(layer, name)
            if param.is_meta or param.dtype not in (torch.bfloat16, torch.float16) or param.shape != shape:
                raise ValueError(f"{name}: expected materialized floating-point experts of shape {shape}.")
        self._zero_padding(layer)
        # Quantize the two projections sequentially, releasing their BF16
        # storage before the scheme transposes and packs the pair of scales.
        for name, (experts, rows, k) in shapes.items():
            weight = getattr(layer, name)
            q, scale = _mx_quantize(weight.reshape(-1, k), self.quant_method._dynamic_mx_quant_scale_alg)
            weight.data = q.view(experts, rows, k)
            replace_parameter(layer, name + "_scale", scale.view(experts, rows, k // 32))
        super().process_weights_after_loading(layer)
