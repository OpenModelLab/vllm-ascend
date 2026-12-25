# SPDX-License-Identifier: Apache-2.0
"""Load-time HiFloat8 conversion for stacked, gated routed experts."""

import torch
from vllm.distributed.parallel_state import get_ep_group
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.online.block_hif8 import BlockExpertSource, encode_block_experts
from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod, encode_with_maxima
from vllm_ascend.quantization.methods.online.int8_moe import _prepare, validate_expert_layout
from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import AscendW8A8HIF8FusedMoEMethod
from vllm_ascend.quantization.online_report import report_conversion


@torch.no_grad()
def encode_experts(layer, group, zero_padding, source_dtype):
    maxima = _prepare(layer, group, zero_padding, target="HiF8", source_dtype=source_dtype)
    for name, amax in maxima.items():
        w = getattr(layer, name)
        codes, scale = encode_with_maxima(w.flatten(0, 1), amax)
        scale = scale.view(*w.shape[:2], 1)
        w.data = codes.view(w.shape)
        replace_parameter(layer, name + "_scale", scale)
        replace_parameter(layer, name + "_offset", torch.zeros_like(scale, dtype=source_dtype))


class AscendOnlineHiF8MoEMethod(AscendFusedMoEMethod, OnlineMoEMethodBase):
    accepts_activation_override = True
    activation_quant_key = AscendOnlineHiF8LinearMethod.activation_quant_key

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key, explicit):
        if not explicit or cls.activation_quant_key is None or activation_quant_key != cls.activation_quant_key:
            raise ValueError("OQ_CAPABILITY: HiF8 MoE requires explicit hif8_per_tensor_dynamic")
        return activation_quant_key

    def __init__(self, *, moe: FusedMoEConfig, activation_quant_key: QuantKey | None = None):
        super().__init__(AscendW8A8HIF8FusedMoEMethod(), moe)

    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
    ):
        if params_dtype not in (torch.bfloat16, torch.float16) or (
            self.requantization_source is not None and not isinstance(self.requantization_source, BlockExpertSource)
        ):
            raise ValueError("OQ_CAPABILITY: online HiF8 MoE requires a BF16/FP16 or block FP8 checkpoint")
        if self.requantization_source is not None and (
            hidden_size != self.moe.hidden_dim_unpadded
            or intermediate_size_per_partition != self.moe.intermediate_size_per_partition_unpadded
            or layer.expert_map_manager.num_fused_shared_experts
        ):
            raise ValueError("OQ_CAPABILITY: block FP8 experts require unpadded dimensions and separate shared experts")
        validate_expert_layout(self, layer, num_experts, hidden_size, intermediate_size_per_partition)
        self.source_dtype = params_dtype
        # Only the standard gated layout has checkpoint order identical to
        # the local w13/w2 parameters. Leave custom loaders and FP8 sources alone.
        if (
            self.requantization_source is None
            and self.moe.tp_size == self.moe.ep_size == 1
            and hasattr(layer, "_load_expert_or_stack")
            and extra_weight_attrs.get("weight_loader") == layer.weight_loader
            and self.moe.is_act_and_mul
            and not layer.expert_map_manager.num_fused_shared_experts
            and (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
            == ("gate_proj", "up_proj", "down_proj")
            and hidden_size == self.moe.hidden_dim_unpadded
            and intermediate_size_per_partition == self.moe.intermediate_size_per_partition_unpadded
        ):
            extra_weight_attrs["weight_loader"] = layer._load_expert_or_stack
        OnlineMoEMethodBase.create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        )

    @report_conversion
    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online HiF8 MoE cannot process pre-processed weights")
        group = get_ep_group() if max(self.moe.tp_size, self.moe.ep_size) > 1 else None
        if self.requantization_source is None:
            encode_experts(layer, group, self._zero_padding, self.source_dtype)
        else:
            encode_block_experts(layer, self.requantization_source, group, self.source_dtype)
            self.release_requantization_source_weights(layer)
        super().process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True
