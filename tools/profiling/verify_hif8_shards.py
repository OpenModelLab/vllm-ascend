# SPDX-License-Identifier: Apache-2.0
"""Exercise split-K HiFloat8 preparation with two CPU ranks, before native casting."""

import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm_ascend.quantization.methods.online import hif8_linear


def verify(group, rank):
    results = []
    for dtype in (torch.bfloat16, torch.float16):
        for n, k in [(5, 34), (129, 514), (512, 16384)]:
            full = torch.randn(n, k, generator=torch.Generator().manual_seed(191 + n)).to(dtype)
            full[0].zero_()
            full[1, :] = 0
            full[1, -1] = 64
            full[2, 0] = -128
            local = full.chunk(2, dim=1)[rank].contiguous()
            seen = []

            def capture(x, seen=seen):
                seen.append(x.clone())
                return torch.zeros_like(x, dtype=torch.uint8)

            with patch.object(hif8_linear, "_cast_hif8", side_effect=capture):
                _, s = hif8_linear.encode_linear(local, "model.down_proj", group)
            ref = full.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 16
            torch.testing.assert_close(s, ref, atol=0, rtol=0)
            torch.testing.assert_close(torch.cat(seen), (local.float() / ref).bfloat16(), atol=0, rtol=0)
            results.append(dict(dtype=str(dtype), shape=[n, k], exact=True))
    for fault in ("order", "rows", "nonfinite", "dtype"):
        name = "model.down_proj"
        local = torch.ones(2, 64, dtype=torch.bfloat16)
        if rank:
            if fault == "order":
                name = "other"
            if fault == "rows":
                local = local[:-1]
            if fault == "nonfinite":
                local[0, 1] = float("nan")
            if fault == "dtype":
                local = local.half()
        try:
            hif8_linear.encode_linear(local, name, group)
        except ValueError as exc:
            assert ("non-finite" if fault == "nonfinite" else "inconsistent") in str(exc)
            results.append(dict(fault=fault, rejected=True))
        else:
            raise AssertionError(fault)
        dist.barrier()
    return results


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == 2
        group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
        result = verify(group, dist.get_rank())
        peers = [None, None]
        dist.all_gather_object(peers, result)
        assert peers[0] == peers[1]
        if dist.get_rank() == 0:
            Path(sys.argv[1]).write_text(json.dumps(peers))
            print("PASS 2 ranks, 6 exact preparations and 4 collective rejections per rank")
    finally:
        dist.destroy_process_group()
