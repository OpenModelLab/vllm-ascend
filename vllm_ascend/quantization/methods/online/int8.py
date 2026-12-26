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
"""Ascend online (load-time) INT8 quantization.

Unlike a ModelSlim / LLM-Compressor checkpoint, an online-quantized layer has no
``weight_scale`` in the checkpoint at all: only the full-precision weight
exists, and the scale has to be derived from it while the weights are being
loaded. vLLM owns that staging -- ``OnlineLinearBase`` / ``OnlineMoEMethodBase``
allocate the checkpoint-dtype weight on the meta device and wrap the loaders --
so the methods here only override ``process_weights_after_loading``: quantize
the loaded weight, install the scale/offset parameters, and hand the layer over
to the offline ``W8A8_DYNAMIC`` scheme for the runtime layout pass.

The recipe is per-output-channel symmetric INT8 weights with dynamically
per-token INT8 activations -- the same one a ModelSlim ``W8A8_DYNAMIC``
checkpoint uses, so kernel dispatch, gmm hooks, EPLB views and MC2 weights come
from that scheme unchanged.
"""

from __future__ import annotations

import torch
from vllm.distributed import get_tp_group
from vllm.logger import logger
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, weight_amax
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.quantization.method_adapters import (
    AscendOnlineFusedMoEMethod,
    AscendOnlineLinearMethod,
    _zero_expert_padding,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
)

__all__ = [
    "AscendInt8PerChannelOnlineLinearMethod",
    "AscendInt8PerChannelOnlineMoEMethod",
    "quantize_last_dim_to_int8",
]

# Symmetric INT8: the representable magnitudes are -127..127 and the dequant
# scale is ``amax / 127``, matching ModelSlim and llm-compressor's
# INT8 W8A8_DYNAMIC recipe.
_INT8_MAX = torch.iinfo(torch.int8).max
# Limit each FP32 encoding tile to 16 MiB for large expert stacks.
_QUANT_CHUNK_ELEMS = 4 * 1024 * 1024


def _scale_dtype(dtype: torch.dtype) -> torch.dtype:
    # Per-token INT8 matmul and GMM consume FP32 scales for FP16 compute.
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Ascend online INT8 requires BF16 or FP16 weight storage, got {dtype}")
    return torch.float32 if dtype == torch.float16 else dtype


def _reduce_amax(amax: torch.Tensor, reduce_group) -> torch.Tensor:
    """Take the max amax across the ranks that shard the weight."""
    if reduce_group is None or reduce_group.world_size <= 1:
        return amax
    torch.distributed.all_reduce(
        amax,
        op=torch.distributed.ReduceOp.MAX,
        group=reduce_group.device_group,
    )
    return amax


def quantize_last_dim_to_int8(
    weight: torch.Tensor,
    *,
    reduce_group=None,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization of ``weight``.

    The reduction happens along the **last** dimension, which is the K
    (input/contraction) dimension for every Ascend weight layout:
    ``[out, in]`` for a linear, ``[experts, out, in]`` for a fused expert stack.

    Args:
        weight: Full-precision weight whose last dim is the contraction dim.
        reduce_group: Group coordinator spanning the ranks that shard the last
            dim. ``None`` means each rank already owns the whole reduction dim
            and therefore derives the same scale the unsharded weight would.
        scale_dtype: Storage for the dequantization scales. Online W8A8 uses
            BF16 for BF16 compute and FP32 for FP16 compute.

    Returns:
        ``(qweight, scale)`` where ``qweight`` is ``int8`` with the same shape
        as ``weight`` and ``scale`` is ``weight.shape[:-1] + (1,)``.

    Notes:
        A channel whose ``amax`` is positive but whose scale rounds to zero in
        ``scale_dtype`` (possible in FP16) is *flushed*: the stored scale is
        zero and every quantized value is zero, so the channel reconstructs as
        zero. This matches the all-zeros case and avoids dividing by a zero
        scale.
    """
    if weight.dtype == torch.int8:
        raise NotImplementedError(
            f"Refusing to re-quantize an already-int8 online-quantized weight of shape {tuple(weight.shape)}. "
            "Reloading weights into an online-quantized model is not supported."
        )

    original_shape = weight.shape
    reduction_shape = (*original_shape[:-1], 1)
    contraction_dim = original_shape[-1] if original_shape else 0
    if weight.numel() == 0 or contraction_dim == 0:
        return (
            torch.empty(original_shape, dtype=torch.int8, device=weight.device),
            torch.zeros(reduction_shape, dtype=scale_dtype, device=weight.device),
        )

    flat = weight.reshape(-1, contraction_dim)
    rows = flat.shape[0]

    # ``weight_amax`` reduces with ``aminmax``, so no full-size ``|weight|`` is
    # ever materialized and the amax pass needs no chunking.
    amax = weight_amax(flat, dim=-1, keepdim=True).float()
    amax = _reduce_amax(amax, reduce_group)

    # Avoid tensor division by a device scalar here: on A5 that can flush
    # representable BF16 subnormal scales. Encode against the stored scale.
    scale = (amax * (1.0 / _INT8_MAX) if weight.dtype == torch.float16 else amax / _INT8_MAX).to(scale_dtype)
    stored = scale.float()
    valid = stored > 0
    # A subnormal divisor can overflow the device reciprocal. Rescale both
    # operands by the same power of two, and use a neutral divisor for zero.
    shift = torch.where(stored < torch.finfo(torch.float32).tiny, 2.0**64, 1.0)
    divisor = torch.where(valid, stored * shift, 1.0)
    row_step = max(1, _QUANT_CHUNK_ELEMS // contraction_dim)
    qweight = torch.empty_like(flat, dtype=torch.int8)
    for start in range(0, rows, row_step):
        tile = slice(start, start + row_step)
        codes = flat[tile].float() * shift[tile]
        codes.div_(divisor[tile]).round_().clamp_(-_INT8_MAX, _INT8_MAX)
        qweight[tile] = torch.where(valid[tile], codes, 0.0).to(torch.int8)
    return qweight.view(original_shape), scale.view(reduction_shape)


def _linear_reduce_group(layer: torch.nn.Module):
    """Group to all-reduce the weight amax over, or ``None``.

    A per-output-channel scale reduces over the input dim, so it only needs a
    cross-rank reduction when the input dim is the one being sharded -- i.e. a
    row-parallel projection. Ascend shards ``o_proj`` and ``down_proj`` with
    their own fine-grained tensor-parallel groups when those are enabled, so
    the reduction has to follow the group that actually owns the shard.
    """
    if getattr(layer, "tp_size", 1) <= 1:
        return None
    input_size = getattr(layer, "input_size", None)
    input_size_per_partition = getattr(layer, "input_size_per_partition", None)
    if input_size is None or input_size_per_partition is None:
        return None
    if input_size == input_size_per_partition:
        # Column-parallel (or replicated): every row this rank owns is complete.
        return None

    # Custom ops own the actual partition (including shared-expert TP).
    # Layer names alone cannot identify the correct communicator.
    op = getattr(layer, "custom_op", None)
    return op.comm_group if op is not None else get_tp_group()


def _check_shards(layer, group, weights: tuple[torch.Tensor, ...]) -> None:
    """Check load order and local shapes before entering a device MAX collective."""
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", "")
    shapes = tuple((tuple(w.shape), w.dtype) for w in weights)
    error = None
    if any(w.is_meta or w.dtype not in (torch.float16, torch.bfloat16) or not w.numel() for w in weights):
        error = "expected nonempty materialized BF16 or FP16 weights"
    elif len(weights) == 1:
        w = weights[0]
        if w.ndim != 2 or w.shape != (
            getattr(layer, "output_size_per_partition", w.shape[0]),
            getattr(layer, "input_size_per_partition", w.shape[1]),
        ):
            error = "invalid linear shard"
        elif group is not None and (
            group.world_size != layer.tp_size
            or group.rank_in_group != layer.tp_rank
            or group.world_size * w.shape[1] != layer.input_size
        ):
            error = "linear communication group disagrees with K partition"
    else:
        w13, w2 = weights
        cfg = layer.moe_config
        if (
            w13.ndim != 3
            or w2.ndim != 3
            or w13.dtype != w2.dtype
            or w13.shape != (w2.shape[0], 2 * w2.shape[2], w2.shape[1])
            or w2.shape
            != (
                getattr(layer, "num_experts", w2.shape[0]),
                getattr(cfg, "hidden_dim", w2.shape[1]),
                getattr(cfg, "intermediate_size_per_partition", w2.shape[2]),
            )
        ):
            error = "invalid gated expert shards"
        elif group is not None and (group.world_size != cfg.tp_size or group.rank_in_group != cfg.tp_rank):
            error = "expert communication group disagrees with TP configuration"

    if group is not None:
        # A malformed shard must not leave its peers waiting in HCCL.
        state = (name, shapes, error)
        peers = [None] * group.world_size
        torch.distributed.all_gather_object(peers, state, group=group.cpu_group)
        if any(peer != state for peer in peers):
            raise ValueError(f"{name}: inconsistent INT8 shards or load order: {peers}")
    if error:
        raise ValueError(f"{name}: {error}: {shapes}")


def _moe_reduce_group(moe_config):
    """Group to all-reduce the expert weight amax over, or ``None``.

    ``moe_config.tp_size`` is 1 whenever expert parallelism is on (each rank
    then owns whole experts), so no reduction is needed. It is greater than 1
    only when the expert weights themselves are tensor-sharded, in which case
    ``w2``'s contraction dim is split across the TP ranks.
    """
    tp_size = getattr(moe_config, "tp_size", 1)
    if tp_size <= 1:
        return None
    dp_size = getattr(moe_config, "dp_size", 1)
    pcp_size = getattr(moe_config, "pcp_size", 1)
    if dp_size > 1 or pcp_size > 1:
        raise NotImplementedError(
            "Online int8 quantization of tensor-sharded MoE experts is only supported "
            "when the flattened expert TP group is the plain TP group, but got "
            f"tp_size={tp_size}, dp_size={dp_size}, pcp_size={pcp_size}. "
            "Enable expert parallelism (--enable-expert-parallel) or use "
            "--tensor-parallel-size 1 for the expert weights."
        )

    return get_tp_group()


def _params_on(device: torch.device, params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Materialize the offline scheme's parameter buffers on ``device``.

    The offline schemes build them with a bare ``torch.empty`` and rely on the
    ambient default device, which vLLM only sets to the accelerator inside its
    model-construction scope. Online quantization creates these parameters
    later, from ``process_weights_after_loading``, where the default device is
    still the CPU.
    """
    return {name: tensor.to(device) for name, tensor in params.items()}


@register_weight_loader_v2_supported_method
class AscendInt8PerChannelOnlineLinearMethod(AscendOnlineLinearMethod):
    """Online INT8 per-output-channel quantization for dense linear layers.

    The weight is quantized from the loaded checkpoint dtype with one symmetric
    INT8 scale per output channel, while activations are quantized dynamically
    per token at runtime. That is the ModelSlim ``W8A8_DYNAMIC`` recipe, so
    :class:`AscendW8A8DynamicLinearMethod` supplies the runtime layout, the
    kernel call and the scale parameters unchanged.
    """

    activation_quant_key = kInt8DynamicTokenSym
    scheme_cls = AscendW8A8DynamicLinearMethod

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._already_processed(layer):
            return

        weight = layer.weight.data
        reduce_group = _linear_reduce_group(layer)
        _check_shards(layer, reduce_group, (weight,))
        params_dtype = _scale_dtype(weight.dtype)
        qweight, scale = quantize_last_dim_to_int8(
            weight,
            reduce_group=reduce_group,
            scale_dtype=params_dtype,
        )

        # Allocate the scale/offset tensors through the offline scheme so their
        # shape, dtype and device are exactly what the runtime kernel expects.
        buffers = _params_on(weight.device, self.quant_method.get_perchannel_param(weight.shape[0], params_dtype))
        scale_buffer = buffers["weight_scale"]
        offset_buffer = buffers["weight_offset"]
        scale_buffer.copy_(scale.reshape(scale_buffer.shape))
        offset_buffer.zero_()

        replace_parameter(layer, "weight", qweight)
        replace_parameter(layer, "weight_scale", scale_buffer)
        replace_parameter(layer, "weight_offset", offset_buffer)

        del weight, qweight
        # Transpose to K-major, cast to FRACTAL_NZ and flatten the scales.
        super().process_weights_after_loading(layer)

        layer._already_called_process_weights_after_loading = True
        logger.debug(
            "Online int8 quantized linear %s to %s.",
            getattr(layer, "prefix", "<unknown>"),
            tuple(layer.weight.data.shape),
        )


class AscendInt8PerChannelOnlineMoEMethod(AscendOnlineFusedMoEMethod):
    """Online INT8 per-output-channel quantization for routed experts.

    Per-expert, per-output-channel weights plus dynamically per-token quantized
    INT8 activations; the layout pass, kernel dispatch, EPLB views and MC2
    weights come from :class:`AscendW8A8DynamicFusedMoEMethod` unchanged.
    """

    activation_quant_key = kInt8DynamicTokenSym
    scheme_cls = AscendW8A8DynamicFusedMoEMethod

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._already_processed(layer):
            return

        w13_weight = layer.w13_weight.data
        w2_weight = layer.w2_weight.data
        reduce_group = _moe_reduce_group(layer.moe_config)
        _check_shards(layer, reduce_group, (w13_weight, w2_weight))
        params_dtype = _scale_dtype(w13_weight.dtype)
        num_experts, hidden_size, intermediate_size = w2_weight.shape
        _zero_expert_padding(layer.moe_config, layer)

        # w13 contracts over hidden_size, which expert parallelism never shards.
        # w2 contracts over intermediate_size, which is sharded when the experts
        # themselves are tensor-parallel.
        w13_qweight, w13_scale = quantize_last_dim_to_int8(w13_weight, reduce_group=None, scale_dtype=params_dtype)
        w2_qweight, w2_scale = quantize_last_dim_to_int8(w2_weight, reduce_group=reduce_group, scale_dtype=params_dtype)

        buffers = _params_on(
            w13_weight.device,
            self.quant_method.get_dynamic_quant_param(num_experts, intermediate_size, hidden_size, params_dtype),
        )

        buffers["w13_weight_scale"].copy_(w13_scale.reshape(buffers["w13_weight_scale"].shape))
        buffers["w2_weight_scale"].copy_(w2_scale.reshape(buffers["w2_weight_scale"].shape))
        buffers["w13_weight_offset"].zero_()
        buffers["w2_weight_offset"].zero_()

        replace_parameter(layer, "w13_weight", w13_qweight)
        replace_parameter(layer, "w2_weight", w2_qweight)
        for name in ("w13_weight_scale", "w13_weight_offset", "w2_weight_scale", "w2_weight_offset"):
            replace_parameter(layer, name, buffers[name])

        del w13_weight, w2_weight
        # Expert transpose, FRACTAL_NZ cast, scale flattening, fused-MC2 scale
        # packing and the EPLB per-expert views.
        super().process_weights_after_loading(layer)

        layer._already_called_process_weights_after_loading = True
        logger.debug(
            "Online int8 quantized MoE %s: %d experts, w13=%s, w2=%s.",
            getattr(layer, "prefix", "<unknown>"),
            num_experts,
            tuple(w13_qweight.shape),
            tuple(w2_qweight.shape),
        )
