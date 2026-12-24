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
from vllm.config.quantization import QUANT_KEY_NAMES, QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.mxfp8 import Mxfp8OnlineLinearMethod, Mxfp8OnlineMoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8StaticChannelSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod
from vllm_ascend.quantization.methods.online.hif8_moe import AscendOnlineHiF8MoEMethod
from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.online.lm_head import (
    AscendOnlineInt8LMHeadMethod,
    AscendOnlineMXFP8LMHeadMethod,
    validate_head,
)
from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Keep upstream target matching, packed-layer checks and coverage reporting."""

    def __init__(self, args: QuantizationConfigArgs):
        # Older vLLM versions do not define the keys. In particular, avoid
        # treating a missing key as an omitted activation.
        hif8_keys = {
            QUANT_KEY_NAMES[name]
            for name in ("hif8_per_channel_static", "hif8_per_tensor_dynamic")
            if name in QUANT_KEY_NAMES
        }
        for kind, spec in (
            ("linear", args.linear),
            ("moe", args.moe),
            ("lm_head", args.lm_head),
            ("draft_lm_head", args.draft_lm_head),
            *(("target", t) for t in (args.targets or {}).values()),
        ):
            if not isinstance(spec, QuantSpec) or not (spec.weight in hif8_keys or spec.activation in hif8_keys):
                continue
            if (
                kind not in ("linear", "moe", "target")
                or spec.hadamard_size is not None
                or spec.weight is None
                or spec.weight != QUANT_KEY_NAMES.get("hif8_per_channel_static")
                or spec.activation is None
                or spec.activation != AscendOnlineHiF8LinearMethod.activation_quant_key
            ):
                raise ValueError(
                    "OQ_CAPABILITY: HiF8 Linear/MoE requires static channel weights and dynamic tensor activations"
                )
        super().__init__(args)
        self.ignored_prefixes: set[str] = set()

    def _get_method_cls(
        self, spec: QuantSpec | None, table: dict[QuantKey, type], layer_cls: type[torch.nn.Module]
    ) -> type | None:
        if (
            spec is not None
            and spec.weight is not None
            and spec.weight == QUANT_KEY_NAMES.get("hif8_per_channel_static")
        ):
            if issubclass(layer_cls, RoutedExperts):
                return AscendOnlineHiF8MoEMethod
            if not issubclass(layer_cls, LinearBase) or issubclass(layer_cls, ParallelLMHead):
                raise ValueError("OQ_CAPABILITY: HiF8 targets must be Linear or routed experts")
            return AscendOnlineHiF8LinearMethod
        if (
            spec is not None
            and spec.weight == kInt8StaticChannelSym
            and issubclass(layer_cls, (LinearBase, RoutedExperts, ParallelLMHead))
        ):
            if spec.hadamard_size is not None:
                raise NotImplementedError("Ascend online INT8 does not support Hadamard transforms")
            if issubclass(layer_cls, RoutedExperts):
                return AscendOnlineInt8MoEMethod
            if issubclass(layer_cls, ParallelLMHead):
                return AscendOnlineInt8LMHeadMethod
            return AscendOnlineInt8LinearMethod
        method = super()._get_method_cls(spec, table, layer_cls)
        if method is None:
            return None
        if method is Mxfp8OnlineLinearMethod:
            if issubclass(layer_cls, ParallelLMHead):
                return AscendOnlineMXFP8LMHeadMethod
            return AscendOnlineLinearMethod
        if method is Mxfp8OnlineMoEMethod:
            return AscendOnlineFusedMoEMethod
        raise NotImplementedError(
            f"OQ_CAPABILITY: unsupported Ascend online method {method.__name__}. "
            "Linear and MoE recipes include MXFP8, dynamic INT8 and HiF8. "
            "An untied main lm_head accepts MXFP8 or dynamic INT8."
        )

    def resolve_quant_method_cls(self, layer_cls: type[torch.nn.Module], prefix: str):
        # Auxiliary projections (e.g. Markov heads) can share the vocabulary
        # layer class. The top-level recipe must only select the main head.
        if (
            issubclass(layer_cls, ParallelLMHead)
            and self.args.targets is None
            and prefix.rsplit(".", 1)[-1] != "lm_head"
        ):
            return None
        resolved = super().resolve_quant_method_cls(layer_cls, prefix)
        if (
            resolved is None
            and self.ignored_layers
            and issubclass(layer_cls, (LinearBase, RoutedExperts, ParallelLMHead))
            and should_ignore_layer(
                prefix, ignore=self.ignored_layers, fused_mapping=self.packed_modules_mapping, use_fnmatch=True
            )
        ):
            self.ignored_prefixes.add(prefix)
        return resolved

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, (AscendOnlineInt8LMHeadMethod, AscendOnlineMXFP8LMHeadMethod)):
            validate_head(prefix)
        if type(method) is UnquantizedLinearMethod:
            from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

            return AscendUnquantizedLinearMethod()
        if type(method) is UnquantizedFusedMoEMethod:
            from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

            return AscendUnquantizedFusedMoEMethod(layer.moe_config)
        return method


class BlockFp8OnlineConfig(AscendOnlineQuantizationConfig):
    """Keep MXFP8 repacking in the checkpoint scheme and stream HiF8 sources."""

    def __init__(self, args: QuantizationConfigArgs, skipped: Callable[[str], bool]):
        super().__init__(args)
        self._checkpoint_skipped = skipped

    def resolve_quant_method_cls(self, layer_cls: type[torch.nn.Module], prefix: str):
        resolved = super().resolve_quant_method_cls(layer_cls, prefix)
        if resolved is None or self._checkpoint_skipped(prefix):
            # Source-BF16 targets still need the online meta loader.
            return resolved
        _, key, pattern, _, method = resolved
        if issubclass(layer_cls, ParallelLMHead):
            raise NotImplementedError(f"{prefix}: block FP8 requires an explicitly excluded floating-point lm_head")
        if method in (AscendOnlineHiF8LinearMethod, AscendOnlineHiF8MoEMethod):
            # resolve_quant_method constructs the source inside
            # skip_checkpoint_backend_selection and gives it to the target.
            return resolved
        if method not in (AscendOnlineLinearMethod, AscendOnlineFusedMoEMethod):
            raise NotImplementedError(
                f"OQ_CAPABILITY: {prefix}: block FP8 supports MXFP8 repacking or direct HiF8 conversion "
                f"for Linear and routed experts, got {method.__name__}"
            )
        # Upstream otherwise sets a requantization source and constructs
        # a second set of target parameters. Preserve its coverage report.
        self.quantized_layers[prefix] = ("existing_repack", key, pattern)
        return None
