# SPDX-License-Identifier: Apache-2.0
"""Serialized E4M3 parameter builders for direct online HiFloat8 conversion."""

import torch
import torch.distributed as dist
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.parameter import BlockQuantScaleParameter, ModelWeightParameter
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.utils.math_utils import cdiv

from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, _forwardable_weight_attrs
from vllm_ascend.quantization.methods.online.block_source import iter_source_bands
from vllm_ascend.quantization.methods.online.hif8 import _cast_hif8, encode_hif8_weight
from vllm_ascend.quantization.methods.w8a8.fp8_block import _BlockWiseFp8MoEScheme, _is_absorbed_by_attention


def _blocks(size):
    if not size or tuple(size) not in ((32, 32), (128, 128)):
        raise ValueError(f"Expected 32x32 or 128x128 FP8 source blocks, got {size}")
    return tuple(size)


class BlockLinearSource(QuantizeMethodBase):
    """Only register checkpoint tensors. The HiF8 target owns execution."""

    def __init__(self, size, scale_name="weight_scale_inv"):
        self.blocks = _blocks(size)
        self.scale_name = scale_name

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
        n, k = sum(output_partition_sizes), input_size_per_partition
        bn, bk = self.blocks
        if _is_absorbed_by_attention(layer):
            raise ValueError(f"{layer.prefix}: attention absorbs this projection and requires dense weights")
        if (k != input_size and k % bk) or any(
            width % bn for width in (output_partition_sizes if n != output_size else output_partition_sizes[:-1])
        ):
            raise ValueError(f"{layer.prefix}: packed or sharded FP8 projection splits a source block")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = k
        layer.output_size_per_partition = n
        layer.orig_dtype = params_dtype
        layer.weight_block_size = self.blocks
        for name, cls, shape, dtype in (
            ("weight", ModelWeightParameter, (n, k), torch.float8_e4m3fn),
            (self.scale_name, BlockQuantScaleParameter, (cdiv(n, bn), cdiv(k, bk)), torch.float32),
        ):
            param = cls(
                data=torch.empty(shape, dtype=dtype, device="meta"),
                input_dim=1,
                output_dim=0,
                weight_loader=extra_weight_attrs.get("weight_loader"),
            )
            param.tp_rank = layer.tp_rank
            param.tp_size = layer.tp_size
            set_weight_attrs(param, _forwardable_weight_attrs(extra_weight_attrs))
            layer.register_parameter(name, param)

    def apply(self, *args, **kwargs):
        raise RuntimeError("Block FP8 source is load-only")


class _ExpertParameters(_BlockWiseFp8MoEScheme):
    def apply(self, *args, **kwargs):
        raise RuntimeError("Block FP8 source is load-only")


class BlockExpertSource(AscendFusedMoEMethod):
    """Reuse the checkpoint group-scale attributes and original expert loader."""

    def __init__(self, size, moe):
        self.blocks = _blocks(size)
        super().__init__(_ExpertParameters(self.blocks, moe), moe)

    def create_weights(self, layer, *args, **kwargs):
        with torch.device("meta"):
            super().create_weights(layer, *args, **kwargs)


def _bands(weight, scale, blocks):
    for expert, row, _, values in iter_source_bands(weight, scale, blocks):
        rows = slice(row, row + len(values))
        yield rows if expert is None else (expert, rows), values


def block_maxima(weight, scale, blocks):
    maxima = torch.empty((*weight.shape[:-1], 1), device=weight.device, dtype=torch.float32)
    for index, values in _bands(weight, scale, blocks):
        maxima[index] = values.abs().amax(-1, keepdim=True)
    return maxima


def _encode(weight, scale, blocks, maxima):
    if maxima is None:
        return encode_hif8_weight(weight, full_k=weight.shape[-1], block_scale=scale, block_size=blocks)
    # K shards need a second pass after reducing maxima. Never reconstruct
    # the whole matrix, or round to BF16 before computing the statistics.
    factors = maxima.view(*weight.shape[:-1], 1).clamp_min(1e-12).div_(16)
    codes = torch.empty_like(weight, dtype=torch.uint8)
    for index, values in _bands(weight, scale, blocks):
        codes[index] = _cast_hif8((values / factors[index]).bfloat16())
    return codes, factors


def encode_block_linear(layer, source, group):
    weight = layer.weight
    scale = getattr(layer, source.scale_name)
    maxima = None
    if group is not None:
        error = None
        try:
            maxima = block_maxima(weight, scale, source.blocks)
        except ValueError as exc:
            error = str(exc)
        # Every rank must participate even when a peer has corrupt scales.
        state = (layer.prefix, tuple(weight.shape), source.blocks, error)
        peers = [None] * group.world_size
        dist.all_gather_object(peers, state, group=group.cpu_group)
        if any(p[:-1] != state[:-1] or p[-1] for p in peers):
            raise ValueError(f"Invalid FP8 projection shards or load order: {peers}")
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group.device_group)
    return _encode(weight, scale, source.blocks, maxima)


def encode_block_experts(layer, source, group, dtype):
    from .int8_moe import _prepare

    def stats(name, weight):
        return block_maxima(weight, getattr(layer, name + "_scale_inv"), source.blocks).flatten(0, 1)

    maxima = {}
    if group is not None:
        maxima = _prepare(
            layer, group, None, target=f"HiF8/{source.blocks}", source_dtype=torch.float8_e4m3fn, block_stats=stats
        )
    # Keep all source parameters intact until both projections validate.
    result = {}
    for name in ("w13_weight", "w2_weight"):
        result[name] = _encode(
            getattr(layer, name), getattr(layer, name + "_scale_inv"), source.blocks, maxima.get(name)
        )
    for name, (codes, factors) in result.items():
        replace_parameter(layer, name, codes)
        replace_parameter(layer, name + "_scale", factors)
        replace_parameter(layer, name + "_offset", torch.zeros_like(factors, dtype=dtype))
