# SPDX-License-Identifier: Apache-2.0
"""TP2 / EP2 HiFloat8 preparation, including collective error handling on CPU."""

import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm_ascend.quantization.methods.online import hif8_linear
from vllm_ascend.quantization.methods.online.hif8_moe import encode_experts


def check(group, ep, dtype, fault=None):
    rank = group.rank_in_group
    g = torch.Generator().manual_seed(11)
    w13 = torch.randn(4, 2, 64, 128, generator=g).to(dtype)
    w2 = torch.randn(4, 128, 64, generator=g).to(dtype)
    w2[:, 0] = 0
    w2[:, 1, -1] = 128
    w2[:, 2, 0] = -64
    width = 64 if ep else 32
    count = 2 if ep else 4
    layer = torch.nn.Module()
    layer.layer_name = "model.experts"
    layer.num_experts = count
    layer.use_ep = ep
    layer.expert_map = torch.tensor([-1, 1, -1, 0] if rank else [1, -1, 0, -1]) if ep else None
    layer.moe_config = SimpleNamespace(
        num_experts=4,
        num_logical_experts=4,
        num_local_experts=count,
        hidden_dim=128,
        hidden_dim_unpadded=128,
        intermediate_size_per_partition=width,
        intermediate_size_per_partition_unpadded=width,
        ep_rank=rank if ep else 0,
        tp_rank=0 if ep else rank,
        ep_size=2 if ep else 1,
        tp_size=1 if ep else 2,
    )
    idx = [2 + rank, rank] if ep else list(range(4))
    cols = slice(None) if ep else slice(rank * width, (rank + 1) * width)
    layer.w13_weight = torch.nn.Parameter(
        w13[idx, :, cols, :].contiguous().view(count, 2 * width, 128), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(w2[idx, :, cols].contiguous(), requires_grad=False)
    refs = [w13[idx, :, cols, :].reshape(count, 2 * width, 128), w2[idx]]
    if rank:
        if fault == "overlap":
            layer.expert_map = torch.tensor([0, -1, 1, -1])
        elif fault == "order":
            layer.layer_name = "wrong"
        elif fault == "nan":
            layer.w2_weight[0, 0, 0] = float("nan")
        elif fault == "dtype":
            dtype = torch.float16
            layer.half()
    observed = []

    def capture(x):
        observed.append(x)
        return torch.zeros_like(x, dtype=torch.uint8)

    try:
        with patch.object(hif8_linear, "_cast_hif8", side_effect=capture):
            encode_experts(layer, group, lambda _: None, dtype)
    except ValueError as exc:
        message = {"nan": "non-finite", "order": "inconsistent", "dtype": "inconsistent", "overlap": "overlapping"}
        assert fault and message[fault] in str(exc), exc
        assert not observed and not hasattr(layer, "w13_weight_scale")
        return dict(fault=fault, ep=ep, rejected=True)
    assert not fault and len(observed) == 2
    for key, raw, seen in zip(("w13_weight", "w2_weight"), refs, observed, strict=True):
        values = raw.float()
        scales = values.abs().amax(-1, keepdim=True).clamp_min(1.0e-12) / 16
        normalized = (values / scales).bfloat16()
        if key == "w2_weight":
            normalized = normalized[..., cols]
        torch.testing.assert_close(seen, normalized.flatten(0, 1), atol=0, rtol=0)
        torch.testing.assert_close(getattr(layer, key + "_scale"), scales, atol=0, rtol=0)
        assert getattr(layer, key + "_offset").dtype == dtype
    return dict(ep=ep, dtype=str(dtype), ids=idx, exact=True)


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == 2
        group = SimpleNamespace(
            rank_in_group=dist.get_rank(), world_size=2, cpu_group=dist.group.WORLD, device_group=dist.group.WORLD
        )
        tests = [check(group, ep, dtype) for ep in (False, True) for dtype in (torch.bfloat16, torch.float16)]
        tests.extend(
            check(group, fault == "overlap", torch.bfloat16, fault) for fault in ("overlap", "order", "nan", "dtype")
        )
        results = [None, None]
        dist.all_gather_object(results, tests)
        if not dist.get_rank():
            Path(sys.argv[1]).write_text(json.dumps(results))
            print("PASS TP2/EP2, four valid and four rejected layouts per rank")
    finally:
        dist.destroy_process_group()
