# SPDX-License-Identifier: Apache-2.0
"""Inspect GLM MXFP8 differences on a single A5 before TP/EP partitioning."""

import argparse
import csv
import json
import sys
from pathlib import Path

from tools.profiling.reference_block_fp8_parallel import encode
from tools.profiling.reference_glm5_block_fp8 import offline_pair

SAMPLES = (
    "0.mlp.gate_proj",
    "3.mlp.experts.0.gate_proj",
    "3.mlp.experts.0.down_proj",
    "3.mlp.shared_experts.up_proj",
    "3.self_attn.q_a_proj",
    "3.self_attn.kv_a_proj_with_mqa",
    "11.self_attn.q_a_proj",
    "11.self_attn.kv_a_proj_with_mqa",
)


def distance(first, second):
    import torch

    def decode(q, s):
        if (s == 255).any():
            raise ValueError("Invalid E8M0 scale")
        x = q.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
        res = x * torch.exp2(s.float() - 127).unsqueeze(-1)
        if not res.isfinite().all():
            raise ValueError("Nonfinite decoded weights")
        return res

    a, b = (decode(*item) for item in (first, second))
    q, s = first
    r, t = second
    if q.shape != r.shape or s.shape != t.shape:
        raise ValueError("Different projection layouts")
    delta = (a - b).double()
    norm = torch.linalg.vector_norm(a.double()).item()
    if not norm:
        raise ValueError("Zero reference norm")
    same_scale = (s == t).repeat_interleave(32, dim=-1)
    changed = same_scale & (q != r)
    x = (q[changed] & 127).int()
    y = (r[changed] & 127).int()
    return dict(
        same_scale_changes=x.numel(),
        online_zero=(x == 0).sum().item(),
        offline_zero=(y == 0).sum().item(),
        subnormal_or_zero=((x < 8) | (y < 8)).sum().item(),
        adjacent_code=((x - y).abs() == 1).sum().item(),
        elements=q.numel(),
        raw_changes=(q != r).sum().item(),
        negative_zero_changes=((q != r) & (q & 127 == 0) & (r & 127 == 0)).sum().item(),
        scale_elements=s.numel(),
        scale_changes=(s != t).sum().item(),
        numeric_changes=(delta != 0).sum().item(),
        max_abs=delta.abs().max().item(),
        relative_l2=torch.linalg.vector_norm(delta).item() / norm,
    )


def rounding(weight, inverse, online, offline):
    """Hold each observed E8M0 scale fixed while varying the source rounding point."""
    import torch

    n, k = weight.shape
    dense = (weight.float().reshape(n // 128, 128, k // 128, 128) * inverse.float()[:, None, :, None]).reshape(
        n, k // 32, 32
    )
    rounded = dense.bfloat16().float()
    result = {}
    for label, (q, s) in (("online", online), ("offline", offline)):
        factors = torch.exp2(s.float() - 127).unsqueeze(-1)
        for name, src in (("fp32", dense), ("bf16", rounded)):
            candidate = (src / factors).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(n, k)
            result[f"{label}_{name}_mismatches"] = int((candidate != q).sum())
    return result


def compare(model, offline):
    import torch
    from safetensors import safe_open

    if torch.npu.device_count() != 1:
        raise ValueError("Expose one A5")
    torch.npu.set_device(0)
    source = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    target = json.loads((offline / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]

    def load(root, files, key):
        with safe_open(root / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    for name in SAMPLES:
        key = f"model.language_model.layers.{name}.weight"
        weight, inverse = load(model, source, key), load(model, source, key + "_scale_inv")
        q, s, _ = encode(weight, inverse, scale_dtype=torch.float32)
        online = q.cpu(), s.cpu()
        pair = offline_pair(load(offline, target, key), load(offline, target, key + "_scale"))
        yield dict(projection=name, **distance(online, pair), **rounding(weight, inverse, online, pair))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(compare(args.model, args.offline))
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("SAMPLED", len(rows), file=sys.stderr)
