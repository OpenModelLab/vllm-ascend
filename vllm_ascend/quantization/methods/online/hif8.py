# SPDX-License-Identifier: Apache-2.0
"""Load-time HiFloat8 preparation for full-K matrices, without scheme registration."""

from collections.abc import Iterator
from typing import NamedTuple

import torch

from vllm_ascend.quantization.methods.online.block_source import SourceBand, iter_source_bands


class HiF8Band(NamedTuple):
    local_expert: int | None
    row: int
    normalized: torch.Tensor
    scale: torch.Tensor


def _float_bands(weight: torch.Tensor) -> Iterator[SourceBand]:
    if weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected BF16/FP16 or paired block FP8, not a raw byte payload")
    for i, matrix in enumerate(weight if weight.ndim == 3 else (weight,)):
        for row in range(0, matrix.shape[0], 128):
            values = matrix[row : row + 128].float()
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite floating-point source")
            yield SourceBand(i if weight.ndim == 3 else None, row, 0, values)


def iter_hif8_bands(
    weight: torch.Tensor,
    *,
    full_k: int,
    block_scale: torch.Tensor | None = None,
    block_size: tuple[int, int] | None = None,
) -> Iterator[HiF8Band]:
    """Prepare one expert and row band at a time, in checkpoint order.

    full_k must be the original projection width before tensor parallelism.
    K partitions require a cross-rank maximum and are deliberately rejected.
    """
    if weight.ndim not in (2, 3) or weight.is_meta or min(weight.shape) <= 0:
        raise ValueError("Expected nonempty [N,K] or [E,N,K] weights")
    if weight.shape[-1] != full_k:
        raise ValueError("HiF8 requires the full K dimension")
    if block_scale is None and block_size is None:
        bands = _float_bands(weight)
    elif block_scale is not None and block_size is not None:
        bands = iter_source_bands(weight, block_scale, block_size)
    else:
        raise ValueError("Block scale and size must be provided together")
    for expert, row, _, values in bands:
        # RFC 27688 prototype recipe. 16 is a scaling target, not a format limit.
        scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 16.0
        yield HiF8Band(expert, row, (values / scale).bfloat16(), scale)


def _cast_hif8(values: torch.Tensor) -> torch.Tensor:
    import torch_npu

    if values.device.type != "npu" or not hasattr(torch_npu, "hifloat8") or not hasattr(torch_npu, "npu_dtype_cast"):
        raise RuntimeError("OQ_CAPABILITY: native Ascend HiFloat8 cast required")
    codes = torch_npu.npu_dtype_cast(values, torch_npu.hifloat8)
    if codes.dtype != torch.uint8 or codes.shape != values.shape:
        raise RuntimeError("Unexpected native HiFloat8 storage")
    return codes


@torch.no_grad()
def encode_hif8_weight(
    weight: torch.Tensor,
    *,
    full_k: int,
    block_scale: torch.Tensor | None = None,
    block_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return checkpoint-order uint8 HiFloat8 payload and FP32 dequantization factors."""
    codes = scales = None
    for expert, row, normalized, scale in iter_hif8_bands(
        weight, full_k=full_k, block_scale=block_scale, block_size=block_size
    ):
        chunk = _cast_hif8(normalized)
        if codes is None:
            codes = torch.empty(weight.shape, dtype=torch.uint8, device=weight.device)
            scales = torch.empty((*weight.shape[:-1], 1), dtype=torch.float32, device=weight.device)
        rows = slice(row, row + len(chunk))
        index = rows if expert is None else (expert, rows)
        codes[index].copy_(chunk)
        scales[index].copy_(scale)
    assert codes is not None and scales is not None
    return codes, scales
