# SPDX-License-Identifier: Apache-2.0
"""Two-rank checks for block FP8 row maxima and expert ownership."""

import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm_ascend.quantization.methods.online import block_hif8 as block


def check(group, kind, corrupt=False):
    rank = group.rank_in_group
    ep = kind == "ep"
    linear = kind == "linear"
    ids = [2 + rank, rank] if ep else list(range(4))
    cols = slice(None) if ep else slice(rank * 32, (rank + 1) * 32)
    blocks = slice(None) if ep else slice(rank, rank + 1)
    dim = 64 if ep else 32
    count = len(ids)
    layer = torch.nn.Module()
    layer.prefix = layer.layer_name = "model.proj"
    layer.use_ep = ep
    layer.num_experts = count
    layer.expert_map = torch.tensor([-1, 1, -1, 0] if rank else [1, -1, 0, -1]) if ep else None
    layer.moe_config = SimpleNamespace(
        num_experts=4,
        num_logical_experts=4,
        num_local_experts=count,
        hidden_dim=64,
        hidden_dim_unpadded=64,
        intermediate_size_per_partition=dim,
        intermediate_size_per_partition_unpadded=dim,
        tp_rank=rank,
        ep_rank=rank,
        tp_size=2,
        ep_size=2,
    )
    # Select maxima from opposite ranks on alternating rows.
    w = torch.arange(4 * 64 * 64).reshape(4, 64, 64).remainder(23).float() - 11
    w[:, ::2, 0] = 256
    w[:, 1::2, -1] = -256
    s = torch.arange(1, 17).float().view(4, 2, 2)
    if linear:
        layer.weight = w[0, :, cols].contiguous().to(torch.float8_e4m3fn)
        layer.weight_scale_inv = s[0, :, blocks].clone()
        source = block.BlockLinearSource((32, 32))
    else:
        source = SimpleNamespace(blocks=(32, 32))
        for name, raw, scale in (
            ("w13_weight", w[ids, cols, :].repeat(1, 2, 1), s[ids, blocks, :].repeat(1, 2, 1)),
            ("w2_weight", w[ids, :, cols], s[ids, :, blocks]),
        ):
            setattr(layer, name, torch.nn.Parameter(raw.contiguous().to(torch.float8_e4m3fn), requires_grad=False))
            setattr(layer, name + "_scale_inv", scale.clone())
    if corrupt and rank:
        getattr(layer, "weight_scale_inv" if linear else "w2_weight_scale_inv").zero_()
    with patch.object(block, "_cast_hif8", side_effect=lambda x: x.byte()) as cast:
        try:
            if linear:
                codes, scale = block.encode_block_linear(layer, source, group)
            else:
                block.encode_block_experts(layer, source, group, torch.bfloat16)
                codes, scale = layer.w2_weight, layer.w2_weight_scale
        except ValueError as exc:
            assert corrupt and "positive" in str(exc), str(exc)
            cast.assert_not_called()
            return dict(kind=kind, rejected=True)
    assert not corrupt
    v = w * s.repeat_interleave(32, 1).repeat_interleave(32, 2)
    ref = v.abs().amax(-1, keepdim=True) / 16
    norm = (v / ref).bfloat16().byte()
    torch.testing.assert_close(codes, norm[0, :, cols] if linear else norm[ids, :, cols], atol=0, rtol=0)
    torch.testing.assert_close(scale, ref[0] if linear else ref[ids], atol=0, rtol=0)
    if not linear:
        torch.testing.assert_close(layer.w13_weight, norm[ids, cols, :].repeat(1, 2, 1), atol=0, rtol=0)
        torch.testing.assert_close(layer.w13_weight_scale, ref[ids, cols, :].repeat(1, 2, 1), atol=0, rtol=0)
    return dict(kind=kind, exact=True)


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        assert dist.get_world_size() == 2
        group = SimpleNamespace(
            world_size=2, rank_in_group=dist.get_rank(), cpu_group=dist.group.WORLD, device_group=dist.group.WORLD
        )
        tests = [check(group, k, f) for k in ("linear", "tp", "ep") for f in (False, True)]
        results = [None, None]
        dist.all_gather_object(results, tests)
        if not dist.get_rank():
            Path(sys.argv[1]).write_text(json.dumps(results))
            print("PASS block FP8 to HiF8, 3 valid and 3 corrupt cases per rank")
    finally:
        dist.destroy_process_group()
