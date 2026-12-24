# SPDX-License-Identifier: Apache-2.0
"""Quantize whole Qwen3.5 FP8 projections before TP/EP partitioning on one NPU."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path


def encode(weight, scale, *, scale_dtype=None):
    import torch
    import torch_npu

    *axes, n, k = weight.shape
    if n % 128 or k % 128 or list(scale.shape) != [*axes, n // 128, k // 128]:
        raise ValueError("Expected complete 128x128 tiles")
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != (scale_dtype or torch.bfloat16):
        raise ValueError("Unexpected FP8 weight or block scale dtype")
    blocks = weight.npu().float().reshape(-1, n // 128, 128, k // 128, 128)
    factors = scale.npu().float().reshape(-1, n // 128, 1, k // 128, 1)
    dense = (blocks * factors).reshape(-1, k).bfloat16()
    q, s = torch_npu.npu_dynamic_mx_quant(dense, dst_type=torch.float8_e4m3fn, scale_alg=0)
    return q.view(torch.uint8).reshape(*axes, n, k), s.view(torch.uint8).reshape(*axes, n, k // 32), scale.float()


def shard(x, axis, rank, world=2):
    if axis is None:
        return x
    if x.shape[axis] % world:
        raise ValueError("Expected equal shards")
    return x.chunk(world, dim=axis)[rank]


def digest(x):
    import torch

    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def capture(target, key, items, axis, rank, *, world=2):
    import torch

    parts = [tuple(shard(t, axis, rank, world) for t in part) for part in items]
    w, s, *scales = (torch.cat(rows, dim=-2) if len(rows) > 1 else rows[0] for rows in zip(*parts, strict=True))
    target[key] = digest(w.transpose(-2, -1))
    target[key + "_scale"] = digest(s.unflatten(-1, (-1, 2)).transpose(-3, -2))
    if w.ndim == 3 and scales:
        (inv,) = scales
        target[key + "_scale_inv"] = digest(inv)


def reference(model):
    import torch
    from safetensors import safe_open

    if torch.npu.device_count() != 1:
        raise ValueError("Expose one NPU")
    torch.npu.set_device(0)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    out = {key: [{}, {}] for key in ("tp", "ep")}
    with ExitStack() as stack:
        files = {
            f: stack.enter_context(safe_open(model / f, framework="pt", device="cpu")) for f in set(index.values())
        }
        seen = set()

        def tensor(name):
            return files[index[name]].get_tensor(name)

        def read(prefix, experts=False):
            if experts:
                keys = [f"{base}.mlp.experts.{i}.{prefix}.weight" for i in range(256)]
            else:
                keys = [base + "." + prefix + ".weight"]
            if not seen.isdisjoint(keys):
                raise ValueError("Duplicate projection")
            seen.update(keys)

            def load(suffix):
                xs = [tensor(k + suffix) for k in keys]
                return torch.stack(xs) if experts else xs[0]

            return encode(load(""), load("_scale_inv"))

        def emit(name, items, axis, experts=False):
            for rank in range(2):
                key = layer + "." + name
                capture(out["tp"][rank], key, items, axis, rank)
                if experts:
                    capture(out["ep"][rank], key, items, 0, rank)
                else:
                    for suffix in ("", "_scale"):
                        out["ep"][rank][key + suffix] = out["tp"][rank][key + suffix]

        for i in range(40):
            base = f"model.language_model.layers.{i}"
            layer = f"language_model.model.layers.{i}"
            if (i + 1) % 4 == 0:
                emit("self_attn.qkv_proj.weight", [read("self_attn." + v + "_proj") for v in "qkv"], -2)
                emit("self_attn.o_proj.weight", [read("self_attn.o_proj")], -1)
            else:
                w, s, inv = read("linear_attn.in_proj_qkv")
                parts = list(
                    zip(w.split([2048, 2048, 4096]), s.split([2048, 2048, 4096]), inv.split([16, 16, 32]), strict=True)
                )
                emit("linear_attn.in_proj_qkvz.weight", parts + [read("linear_attn.in_proj_z")], -2)
                emit("linear_attn.out_proj.weight", [read("linear_attn.out_proj")], -1)
            emit(
                "mlp.shared_expert.gate_up_proj.weight",
                [read("mlp.shared_expert." + x + "_proj") for x in ("gate", "up")],
                -2,
            )
            emit("mlp.shared_expert.down_proj.weight", [read("mlp.shared_expert.down_proj")], -1)
            stem = "mlp.experts.routed_experts."
            emit(stem + "w13_weight", [read("gate_proj", True), read("up_proj", True)], -2, True)
            emit(stem + "w2_weight", [read("down_proj", True)], -1, True)
            print("LAYER", i, len(seen), flush=True)
    if len(seen) != 30970:
        raise ValueError("Incomplete language projection coverage")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(reference(args.model), f)
