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

"""Ascend methods for standalone and checkpoint-composed online quantization."""

from collections.abc import Callable

import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.mxfp8 import Mxfp8OnlineLinearMethod, Mxfp8OnlineMoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8StaticChannelSym,
)

from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Keep upstream target matching, packed-layer checks and coverage reporting."""

    def _get_method_cls(
        self, spec: QuantSpec | None, table: dict[QuantKey, type], layer_cls: type[torch.nn.Module]
    ) -> type | None:
        if (
            spec is not None
            and spec.weight == kInt8StaticChannelSym
            and issubclass(layer_cls, (LinearBase, RoutedExperts))
        ):
            if spec.hadamard_size is not None:
                raise NotImplementedError("Ascend online INT8 does not support Hadamard transforms")
            if issubclass(layer_cls, RoutedExperts):
                return AscendOnlineInt8MoEMethod
            return AscendOnlineInt8LinearMethod
        method = super()._get_method_cls(spec, table, layer_cls)
        if method is None:
            return None
        if method is Mxfp8OnlineLinearMethod:
            return AscendOnlineLinearMethod
        if method is Mxfp8OnlineMoEMethod:
            return AscendOnlineFusedMoEMethod
        raise NotImplementedError(
            f"Ascend supports only MXFP8 Linear and MoE or dynamic INT8 Linear and MoE online, got {method.__name__}."
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        method = super().get_quant_method(layer, prefix)
        if type(method) is UnquantizedLinearMethod:
            from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

            return AscendUnquantizedLinearMethod()
        if type(method) is UnquantizedFusedMoEMethod:
            from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

            return AscendUnquantizedFusedMoEMethod(layer.moe_config)
        return method


class BlockFp8OnlineConfig(AscendOnlineQuantizationConfig):
    """Let the checkpoint scheme own matching FP8 -> MXFP8 conversions."""

    def __init__(self, args: QuantizationConfigArgs, skipped: Callable[[str], bool]):
        super().__init__(args)
        self._checkpoint_skipped = skipped

    def resolve_quant_method_cls(self, layer_cls: type[torch.nn.Module], prefix: str):
        resolved = super().resolve_quant_method_cls(layer_cls, prefix)
        if resolved is None or self._checkpoint_skipped(prefix):
            # Source-BF16 targets still need the online meta loader.
            return resolved
        _, key, pattern, _, method = resolved
        if method not in (AscendOnlineLinearMethod, AscendOnlineFusedMoEMethod):
            raise NotImplementedError(f"{prefix}: block FP8 supports only MXFP8 repacking")
        # Upstream otherwise sets a requantization source and constructs
        # a second set of target parameters. Preserve its coverage report.
        self.quantized_layers[prefix] = ("existing_repack", key, pattern)
        return None
