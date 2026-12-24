# SPDX-License-Identifier: Apache-2.0
"""Derive GLM-5.3-Flash TP4/EP4 MXFP8 digests without constructing vLLM."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.reference_block_fp8_parallel import capture, encode


def offline_pair(weight, scale):
    import torch

    n, k = weight.shape[-2:]
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        raise ValueError("Unexpected offline MXFP8 dtype")
    if k % 64 or scale.shape != (*weight.shape[:-2], n, k // 32):
        raise ValueError("Unexpected offline MXFP8 scale shape")
    return weight.view(torch.uint8), scale


def reference(root, *, offline=False):
    import torch
    from safetensors import safe_open

    if not offline:
        if torch.npu.device_count() != 1:
            raise ValueError("Expose one reference device")
        torch.npu.set_device(0)
    manifest = "quant_model_weights.safetensors.index.json" if offline else "model.safetensors.index.json"
    index = json.loads((root / manifest).read_text())["weight_map"]
    result = [{} for _ in range(4)]
    seen = set()
    with ExitStack() as stack:
        files = {f: stack.enter_context(safe_open(root / f, framework="pt", device="cpu")) for f in set(index.values())}

        def read(keys):
            names = [base + k + ".weight" for k in keys]
            if not seen.isdisjoint(names):
                raise ValueError("Duplicate projection")
            seen.update(names)

            def load(suffix):
                tensors = [files[index[key + suffix]].get_tensor(key + suffix) for key in names]
                return torch.stack(tensors) if len(tensors) > 1 else tensors[0]

            if offline:
                return offline_pair(load(""), load("_scale"))
            return encode(load(""), load("_scale_inv"), scale_dtype=torch.float32)

        def linear(target, projections, axis):
            items = [read([name]) for name in projections]
            for rank in range(4):
                capture(result[rank], dest + target + ".weight", items, axis, rank, world=4)

        for i in range(45):
            base = f"model.language_model.layers.{i}."
            dest = f"language_model.model.layers.{i}."
            if i % 4 == 3:
                linear("self_attn.fused_qkv_a_proj", ["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"], None)
                linear("self_attn.q_b_proj", ["self_attn.q_b_proj"], -2)
                linear("self_attn.o_proj", ["self_attn.o_proj"], -1)
            mlp = "mlp." if i < 3 else "mlp.shared_experts."
            linear(mlp + "gate_up_proj", [mlp + "gate_proj", mlp + "up_proj"], -2)
            linear(mlp + "down_proj", [mlp + "down_proj"], -1)
            if i >= 3:
                for rank in range(4):

                    def experts(name, rank=rank):
                        return read([f"mlp.experts.{j}.{name}_proj" for j in range(72 * rank, 72 * rank + 72)])

                    stem = dest + "mlp.experts.routed_experts."
                    capture(result[rank], stem + "w13_weight", [experts("gate"), experts("up")], None, rank)
                    capture(result[rank], stem + "w2_weight", [experts("down")], None, rank)
            print("LAYER", i, len(seen), flush=True)
    if len(seen) != 36467:
        raise ValueError("Incomplete GLM reference")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in ("config.json", manifest)}
    return dict(ranks=result, pairs=len(seen), hashes=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--offline", action="store_true", help="Audit ModelSlim MXFP8 weights on CPU")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(reference(args.model, offline=args.offline), f)
