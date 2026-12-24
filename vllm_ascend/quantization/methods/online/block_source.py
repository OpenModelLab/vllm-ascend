# SPDX-License-Identifier: Apache-2.0
"""Decode checkpoint-order E4M3 matrices for a streaming online target."""

from collections.abc import Iterator
from typing import NamedTuple

import torch

from vllm_ascend.quantization.methods.w8a8.fp8_block import _iter_resolved_bands


class SourceBand(NamedTuple):
    local_expert: int | None
    global_row: int
    global_k_start: int
    values: torch.Tensor


def iter_source_bands(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: tuple[int, int],
    *,
    global_shape: tuple[int, int] | None = None,
    offset: tuple[int, int] = (0, 0),
    scale_offset: tuple[int, int] = (0, 0),
) -> Iterator[SourceBand]:
    """Yield FP32 rows of a local [N,K] or [E,N,K] block FP8 weight.

    Both inputs must already be paired and sliced in checkpoint order.
    Offsets count elements for weights and blocks for scales. Only a global
    tail may be partial. The caller owns the source throughout iteration and
    must combine row statistics across K shards before encoding target rows.
    """
    if weight.dtype != torch.float8_e4m3fn or weight.ndim not in (2, 3):
        raise ValueError("Expected a matrix or expert stack of E4M3 weights, not packed FP4")
    if weight.is_meta or scale.is_meta or min(weight.shape) <= 0:
        raise ValueError("Expected nonempty materialized source tensors")
    if scale.dtype not in (torch.float32, torch.bfloat16, torch.float8_e8m0fnu):
        raise ValueError("Expected decoded FP32/BF16 or typed E8M0 source scales")
    if block_size not in ((32, 32), (128, 128)):
        raise ValueError(f"Unsupported source block size {block_size}")
    if global_shape is None:
        if offset != (0, 0):
            raise ValueError("A source shard offset requires the global shape")
        global_shape = tuple(weight.shape[-2:])
    scale_shape = list(weight.shape[:-2])
    for length, full, start, block, index in zip(
        weight.shape[-2:], global_shape, offset, block_size, scale_offset, strict=True
    ):
        end = start + length
        if start < 0 or end > full or start % block or (end != full and end % block):
            raise ValueError(f"Source shard [{start},{end}) splits a block or exceeds extent {full}")
        if index != start // block:
            raise ValueError("Scale origin does not match source block coordinates")
        scale_shape.append((length + block - 1) // block)
    if tuple(scale.shape) != tuple(scale_shape):
        raise ValueError(f"Expected local scale shape {tuple(scale_shape)}, got {tuple(scale.shape)}")
    # Never broadcast an expert's scales over another expert.
    stacked = weight.ndim == 3
    for expert in range(weight.shape[0] if stacked else 1):
        w = weight[expert] if stacked else weight
        s = scale[expert] if stacked else scale
        decoded = s.float()
        if not (torch.isfinite(decoded) & (decoded > 0)).all():
            raise ValueError("Block scales must be positive and finite")
        for first, _, values in _iter_resolved_bands(w, decoded, *block_size):
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite FP8 source or FP32 dequantization overflow")
            yield SourceBand(expert if stacked else None, offset[0] + first, offset[1], values)
