# SPDX-License-Identifier: Apache-2.0
"""Online W8A8 for gated BF16/FP16 routed experts."""

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_ep_group
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kInt8DynamicTokenSym
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.online.int8 import quantize_with_maxima, row_maxima
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
from vllm_ascend.quantization.online_report import report_conversion


def _local_ids(layer: torch.nn.Module) -> tuple[int, ...]:
    """Read the actual global-id to local-slot table, including noncontiguous EP."""
    cfg = layer.moe_config
    if cfg.num_experts != cfg.num_logical_experts or layer.num_experts != cfg.num_local_experts:
        raise ValueError("replicated or fused expert slots are not supported")
    if not layer.use_ep:
        if layer.num_experts != cfg.num_experts or layer.expert_map is not None:
            raise ValueError("expected all experts in checkpoint order for TP")
        return tuple(range(cfg.num_experts))
    mapping = layer.expert_map
    if mapping is None or mapping.shape != (cfg.num_experts,) or mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("missing or invalid EP expert map")
    slots = mapping.cpu().tolist()
    local = sorted((slot, idx) for idx, slot in enumerate(slots) if slot >= 0)
    if min(slots) < -1 or [slot for slot, _ in local] != list(range(layer.num_experts)):
        raise ValueError("duplicate or missing local expert slots")
    return tuple(idx for _, idx in local)


def _prepare(layer, group, zero_padding, *, target="INT8", source_dtype=torch.bfloat16, block_stats=None):
    cfg = layer.moe_config
    name = layer.layer_name
    hidden = cfg.hidden_dim
    width = cfg.intermediate_size_per_partition
    shapes = {"w13_weight": (layer.num_experts, 2 * width, hidden), "w2_weight": (layer.num_experts, hidden, width)}
    maxima = {}
    ids = ()
    error = None
    rank = cfg.ep_rank if layer.use_ep else cfg.tp_rank
    size = cfg.ep_size if layer.use_ep else cfg.tp_size
    try:
        if group is not None and (group.rank_in_group != rank or group.world_size != size):
            raise ValueError("expert group disagrees with model parallel layout")
        ids = _local_ids(layer)
        for key, shape in shapes.items():
            w = getattr(layer, key)
            if w.is_meta or w.dtype != source_dtype or w.shape != shape or not w.is_contiguous():
                raise ValueError(f"expected materialized, contiguous {source_dtype} {key} with shape {shape}")
        if block_stats is None:
            zero_padding(layer)
        for key in shapes:
            w = getattr(layer, key)
            maxima[key] = (
                row_maxima(w.flatten(0, 1), name, allow_fp16=source_dtype == torch.float16)
                if block_stats is None
                else block_stats(key, w)
            )
            if not torch.isfinite(maxima[key]).all():
                raise ValueError(f"non-finite {key}")
    except ValueError as exc:
        # All participants must reach the same preflight before any MAX.
        error = str(exc)
    spec = (
        name,
        layer.use_ep,
        cfg.num_experts,
        hidden,
        width,
        cfg.hidden_dim_unpadded,
        cfg.intermediate_size_per_partition_unpadded,
        target,
        source_dtype,
    )
    state = (spec, ids, error)
    peers = [state]
    if group is not None:
        peers = [None] * group.world_size
        dist.all_gather_object(peers, state, group=group.cpu_group)
    for peer_spec, _, failure in peers:
        if failure:
            raise ValueError(f"{name}: invalid {target} expert shard: {failure}")
        if peer_spec != spec:
            raise ValueError(f"{name}: inconsistent {target} expert shapes, format or load order")
    if layer.use_ep:
        if sorted(idx for _, slots, _ in peers for idx in slots) != list(range(cfg.num_experts)):
            raise ValueError(f"{name}: incomplete or overlapping EP ownership")
    elif group is not None:
        if any(slots != ids for _, slots, _ in peers):
            raise ValueError(f"{name}: inconsistent expert order across K partitions")
        # w13 is column parallel. Only w2 splits each expert's K dimension.
        dist.all_reduce(maxima["w2_weight"], op=dist.ReduceOp.MAX, group=group.device_group)
    return maxima


def quantize_experts(layer, group, zero_padding, source_dtype=torch.bfloat16):
    """Rebind each expert parameter after both projections pass preflight."""
    maxima = _prepare(layer, group, zero_padding, source_dtype=source_dtype)
    counts = {}
    for name, amax in maxima.items():
        w = getattr(layer, name)
        q, scale, zeros, underflows = quantize_with_maxima(w.flatten(0, 1), amax)
        counts[name] = (zeros, underflows)
        w.data = q.view(w.shape)
        scale = scale.view(*w.shape[:2], 1)
        replace_parameter(layer, name + "_scale", scale)
        replace_parameter(layer, name + "_offset", torch.zeros_like(scale))
    return counts


def validate_expert_layout(method, layer, num_experts, hidden_size, intermediate_size_per_partition):
    cfg = method.moe
    if cfg.has_bias or cfg.w13_num_shards != 2 or min(num_experts, hidden_size, intermediate_size_per_partition) <= 0:
        raise ValueError("Ascend online MoE requires nonempty gated experts without bias")
    if (cfg.tp_size > 1 and cfg.ep_size > 1) or layer.use_ep != (cfg.ep_size > 1):
        raise ValueError("Unsupported nested or inconsistent TP/EP expert layout")
    if method.quant_method.use_expert_weight_list or cfg.num_experts != cfg.num_logical_experts:
        raise ValueError("Ascend online MoE does not support EPLB or redundant experts")
    method.quant_method.validate_weight_shapes(layer, intermediate_size_per_partition)


class AscendOnlineInt8MoEMethod(AscendFusedMoEMethod, OnlineMoEMethodBase):
    accepts_activation_override = True
    activation_quant_key = kInt8DynamicTokenSym

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey:
        if not explicit or activation_quant_key != kInt8DynamicTokenSym:
            raise ValueError("Ascend online INT8 MoE requires explicit int8_per_token_dynamic activations")
        return kInt8DynamicTokenSym

    def __init__(self, *, moe: FusedMoEConfig, activation_quant_key: QuantKey | None = None):
        super().__init__(AscendW8A8DynamicFusedMoEMethod(), moe)
        self.row_counts = {}

    def local_expert_stack(self, layer, name, weight):
        """Take the rank-local slice of a canonical CPU stack before layerwise buffering."""
        cfg = self.moe
        e, h = cfg.num_experts, cfg.hidden_dim
        local = cfg.intermediate_size_per_partition
        width = local * cfg.tp_size
        shape = (e, 2 * width, h) if name == "w13_weight" else (e, h, width)
        if weight.shape != shape:
            return None
        if layer.use_ep:
            # Follow the manager used by weight_loader, including an uneven last rank.
            # Interleaved or permuted placements still use upstream's per-expert path.
            slots = [layer.expert_map_manager.map_global_to_local(i) for i in range(e)]
            if 0 not in slots:
                return None
            start = slots.index(0)
            count = cfg.num_local_experts
            if slots != [-1] * start + list(range(count)) + [-1] * (e - start - count):
                return None
            return weight.narrow(0, start, count)
        if layer.expert_map_manager.expert_map is not None:
            return None
        # TP splits both halves of W13 independently and splits W2 along K.
        # Keep views until replay, including the distinct gate/up dimension.
        start = cfg.tp_rank * local
        if name == "w13_weight":
            return weight.view(e, 2, width, h).narrow(2, start, local)
        return weight.narrow(2, start, local)

    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
    ):
        if params_dtype not in (torch.bfloat16, torch.float16) or self.requantization_source is not None:
            raise ValueError("Ascend online INT8 MoE requires a BF16 or FP16 checkpoint")
        validate_expert_layout(self, layer, num_experts, hidden_size, intermediate_size_per_partition)
        self.source_dtype = params_dtype
        if (
            hasattr(layer, "_load_expert_or_stack")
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
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online INT8 MoE does not accept pre-processed weights")
        # Upstream's EP coordinator spans DP x PCP x TP, the same flattened
        # group used for expert TP when expert parallelism is disabled.
        group = get_ep_group() if max(self.moe.tp_size, self.moe.ep_size) > 1 else None
        self.row_counts = quantize_experts(layer, group, self._zero_padding, self.source_dtype)
        super().process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True
