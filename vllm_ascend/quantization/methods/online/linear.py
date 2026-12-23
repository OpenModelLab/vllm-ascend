# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Layerwise conversion of floating-point Linear weights to Ascend MXFP8."""

import torch
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kMxfp8Dynamic
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import _mx_quantize
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


@register_weight_loader_v2_supported_method
class AscendOnlineLinearMethod(OnlineLinearBase):
    """Use the upstream meta loader and the existing Ascend W8A8 compute path."""

    accepts_activation_override = True
    activation_quant_key = kMxfp8Dynamic

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey:
        if explicit and activation_quant_key != kMxfp8Dynamic:
            raise ValueError("Ascend online MXFP8 requires dynamic MXFP8 activations.")
        return kMxfp8Dynamic

    def __init__(self, activation_quant_key: QuantKey | None = None):
        super().__init__()
        self.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
        self.adapter = AscendLinearMethod(self.quant_method)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype not in (torch.bfloat16, torch.float16) or self.requantization_source is not None:
            raise ValueError(f"{layer.prefix}: online MXFP8 requires a BF16 or FP16 checkpoint.")
        # Each E8M0 pair represents two complete groups on the local K axis.
        if input_size_per_partition % (2 * self.quant_method.group_size):
            raise ValueError(f"{layer.prefix}: online MXFP8 requires local K divisible by 64.")
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online MXFP8 does not accept pre-processed weights.")
        weight = self.get_weight_for_quantization(layer)
        if weight.is_meta or weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"{layer.prefix}: expected a materialized floating-point weight.")
        qweight, scale = _mx_quantize(weight.contiguous(), self.quant_method.dynamic_mx_quant_scale_alg)
        # Rebind instead of reusing the larger BF16 storage. Preserve loader attributes.
        layer.weight.data = qweight
        replace_parameter(layer, "weight_scale", scale)
        self.adapter.process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return self.adapter.apply(layer, x, bias)
