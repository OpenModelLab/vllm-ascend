#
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
#
"""Platform-local online quantization for floating-point checkpoints."""

import torch
from vllm import envs
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec, quant_key_name
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kMxfp8Static
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from vllm_ascend.device.hardware_profile import QuantizationBackendFamily, WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods.online import DEFAULT_ACTIVATIONS, ONLINE_LINEAR_METHODS, ONLINE_MOE_METHODS


def _check_spec(
    spec: QuantSpec | None, where: str, methods: dict[tuple[QuantKey, QuantKey | None], type]
) -> type | None:
    if spec is None or spec.weight is None:
        return None
    if spec.hadamard_size is not None:
        raise NotImplementedError(f"Ascend online {where} does not support hadamard_size.")
    if spec.weight not in DEFAULT_ACTIVATIONS:
        supported = ", ".join(sorted(str(quant_key_name(key)) for key in DEFAULT_ACTIVATIONS))
        raise ValueError(
            f"Ascend online quantization does not support {where} weight={quant_key_name(spec.weight)}. "
            f"Supported weights: {supported}."
        )
    if spec.weight == kMxfp8Static and not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8):
        raise NotImplementedError("Online MXFP8 requires Ascend 950.")
    activation = spec.activation if "activation" in spec.fields_set else DEFAULT_ACTIVATIONS[spec.weight]
    method = methods.get((spec.weight, activation))
    if method is None:
        raise NotImplementedError(
            f"Unsupported Ascend online {where} recipe: weight={quant_key_name(spec.weight)}, "
            f"activation={quant_key_name(activation)}. Omit activation for the default recipe."
        )
    return method


@register_quantization_config("online")
class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """vLLM's online quantization config with Ascend's validation and methods."""

    def __init__(self, args: QuantizationConfigArgs | None = None) -> None:
        if args is None:
            # `--quantization online` without a recipe: vLLM reaches this with a
            # bare `quant_cls()` call, so give the actionable message here.
            raise ValueError(
                "--quantization online needs an explicit --quantization-config, for example "
                "--quantization-config.moe int8_per_channel_static (experts only) or "
                "--quantization-config.linear int8_per_channel_static (dense layers only)."
            )
        if not isinstance(args, QuantizationConfigArgs):
            raise TypeError(
                f"online quantization on Ascend expects a QuantizationConfigArgs, got {type(args).__name__}."
            )
        if get_current_hardware_profile().quantization_backend_family is not QuantizationBackendFamily.STANDARD:
            raise NotImplementedError(
                "online quantization is not supported on this hardware profile: only the standard Ascend "
                "quantization backend (A2/A3/A5) supports online quantization."
            )
        if envs.VLLM_RELOAD_MODE == "direct":
            raise NotImplementedError("Ascend online quantization requires layerwise loading, not direct reload.")
        if args.lm_head is not None:
            raise NotImplementedError("Ascend online quantization does not support lm_head.")
        _check_spec(args.linear, "linear", ONLINE_LINEAR_METHODS)
        _check_spec(args.moe, "moe", ONLINE_MOE_METHODS)
        for pattern, spec in (args.targets or {}).items():
            # Only the MXFP8 shorthand describes a supported W8A8 pair.
            if spec == "mxfp8":
                spec = QuantSpec(weight=kMxfp8Static)
            elif isinstance(spec, str):
                raise ValueError(f"Unsupported online shorthand {spec!r} for targets[{pattern}]. Use a weight spec.")
            _check_spec(spec, f"targets[{pattern}]", ONLINE_LINEAR_METHODS | ONLINE_MOE_METHODS)
        super().__init__(args)

    @classmethod
    def get_min_capability(cls) -> int:
        # Ascend reports no CUDA-style capability tuple, so vLLM's check is
        # skipped; keep this callable for code that probes it unconditionally.
        return 0

    def _get_method_cls(
        self, spec: QuantSpec | None, table: dict[QuantKey, type], layer_cls: type[torch.nn.Module]
    ) -> type | None:
        # TODO: use a public backend method hook when vLLM exposes one.
        # Keep upstream target matching, packed-layer checks and coverage.
        if spec is None or spec.weight is None:
            return None
        if issubclass(layer_cls, ParallelLMHead):
            raise NotImplementedError("Ascend online quantization does not support lm_head.")
        methods = ONLINE_MOE_METHODS if issubclass(layer_cls, RoutedExperts) else ONLINE_LINEAR_METHODS
        return _check_spec(spec, layer_cls.__name__, methods)

    def get_quant_method(self, layer, prefix):
        # Choose the NPU fallback before upstream instantiates a default
        # method, which can trigger non-Ascend MoE backend selection.
        if self.resolve_quant_method_cls(type(layer), prefix) is None:
            if isinstance(layer, LinearBase):
                return AscendUnquantizedLinearMethod()
            if isinstance(layer, RoutedExperts):
                return AscendUnquantizedFusedMoEMethod(moe=layer.moe_config)
            return None
        return super().get_quant_method(layer, prefix)
