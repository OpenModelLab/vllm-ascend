# SPDX-License-Identifier: Apache-2.0
"""Two Gloo ranks audit real BF16 vocabulary rows and simulated dynamic INT8 logits."""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead
from vllm_ascend.quantization.methods.online.int8 import quantize_rows


def verify(root: Path):
    manifest = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    path = (root / manifest["lm_head.weight"]).resolve()
    assert path.parent == root.resolve()
    with safe_open(path, framework="pt", device="cpu") as f:
        full = f.get_tensor("lm_head.weight")
    n, k = full.shape
    assert full.dtype == torch.bfloat16
    rank = dist.get_rank()
    padded = (n + 127) // 128 * 128
    head = AscendParallelLMHead.__new__(AscendParallelLMHead)
    torch.nn.Module.__init__(head)
    head.org_vocab_size = n
    head.shard_indices = head._get_indices(padded, padded, n, n, rank, 2)
    head.weight = torch.nn.Parameter(torch.empty(padded // 2, k, dtype=full.dtype), requires_grad=False)
    head.weight.output_dim = 0
    head.weight_loader(head.weight, full)
    q, s, _, _ = quantize_rows(head.weight, "lm_head")
    x = torch.randn(16, k, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(123)).float()
    xs = x.abs().amax(1, keepdim=True) / 127
    xq = (x / xs).round().clamp(-127, 127)

    # Exact dot products in FP64, then restore the two scales. Keep
    # device kernel parity separate from the CPU arithmetic check.
    def scores(weight, scale):
        return ((xq.double() @ weight.double().T) * scale.double().T * xs.double()).float()

    local = []
    for first in range(0, len(q), 2048):
        sl = slice(first, first + 2048)
        local.append(scores(q[sl], s[sl]))
    assert q[len(full[rank * (padded // 2) : (rank + 1) * (padded // 2)]) :].count_nonzero().item() == 0
    local = torch.cat(local, dim=1)
    gathered = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(gathered, local)
    actual = torch.cat(gathered, dim=1)[:, :n]
    start = rank * (padded // 2)
    for first in range(start, min(n, start + padded // 2), 2048):
        stop = min(first + 2048, n, start + padded // 2)
        w = full[first:stop].float()
        lo, hi = torch.aminmax(w, dim=1, keepdim=True)
        scale = (torch.maximum(-lo, hi) / 127).bfloat16()
        expected = (w / scale.float().masked_fill(scale == 0, 1)).round().clamp(-127, 127).to(torch.int8)
        sl = slice(first - start, stop - start)
        torch.testing.assert_close(q[sl], expected)
        torch.testing.assert_close(s[sl], scale, atol=0, rtol=0)
        torch.testing.assert_close(actual[:, first:stop], scores(expected, scale), atol=0, rtol=0)
    dist.barrier()
    if rank:
        return None
    baseline = torch.cat([x @ full[i : i + 2048].float().T for i in range(0, n, 2048)], dim=1)
    assert torch.isfinite(actual).all()
    top = actual.topk(5).indices
    base = baseline.topk(5).indices
    return dict(
        model=root.name,
        rows=n,
        k=k,
        weight_elements=n * k,
        padding=padded - n,
        logits=actual.numel(),
        bf16_top1=int((top[:, 0] == base[:, 0]).sum()),
        bf16_top5=int((top[:, :, None] == base[:, None, :]).any(2).sum()),
        bf16_cosine=torch.nn.functional.cosine_similarity(actual, baseline).mean().item(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    args = p.parse_args()
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        assert dist.get_world_size() == 2
        results = [verify(root) for root in args.models]
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps(results), encoding="utf8")
            print("PASS", results, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
