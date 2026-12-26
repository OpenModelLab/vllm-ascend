# SPDX-License-Identifier: Apache-2.0
"""Build disposable offline INT8 or MXFP8 Qwen3 weights, including the untied vocabulary head."""

import argparse
import json
import os
import shutil
from pathlib import Path

from tools.profiling.verify_qwen3_int8 import PACKED


def targets(config, index):
    if (
        config["model_type"] != "qwen3"
        or config["num_hidden_layers"] != 36
        or config["hidden_size"] != 4096
        or config["vocab_size"] != 151936
        or config.get("tie_word_embeddings", True)
        or config.get("quantization_config")
    ):
        raise ValueError("expected a floating-point, untied Qwen3-8B checkpoint")
    keys = {f"model.layers.{i}.{p}.weight" for i in range(36) for parts in PACKED.values() for p in parts}
    keys.add("lm_head.weight")
    if not keys.issubset(index) or "model.embed_tokens.weight" not in index:
        raise ValueError("missing input embedding, projection or head")
    for name in index.values():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid source shard")
    return keys


def encode(tensor, scheme):
    import torch

    if tensor.ndim != 2 or tensor.dtype != torch.bfloat16 or tensor.shape[1] % 64:
        raise ValueError("expected a BF16 projection with aligned input columns")
    if scheme == "mxfp8":
        import torch_npu

        q, s = torch_npu.npu_dynamic_mx_quant(tensor.to("npu:0"), dst_type=torch.float8_e4m3fn, scale_alg=0)
        return {"": q.cpu().contiguous(), "_scale": s.view(torch.uint8).reshape(len(tensor), -1).cpu().contiguous()}
    if scheme != "int8":
        raise ValueError("unsupported reference scheme")
    # Independent CPU reference: use the stored BF16 scale, not an FP32 approximation.
    data = tensor.float()
    lo, hi = torch.aminmax(data, dim=1, keepdim=True)
    scale = (torch.maximum(-lo, hi) / 127).bfloat16()
    if not torch.isfinite(scale).all():
        raise ValueError("non-finite source")
    codes = data.div_(scale.float().masked_fill(scale == 0, 1)).round_().clamp_(-127, 127).to(torch.int8)
    return {"": codes, "_scale": scale, "_offset": torch.zeros_like(scale)}


def export(src, dst, scheme):
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_name = "model.safetensors.index.json"
    cfg = json.loads((src / "config.json").read_bytes())
    original = json.loads((src / index_name).read_bytes())["weight_map"]
    selected = targets(cfg, original)
    if scheme == "mxfp8":
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 1:
            raise RuntimeError("expose exactly one NPU")
        torch.npu.set_device(0)
    dst.mkdir(mode=0o700, exist_ok=False)
    if shutil.disk_usage(dst).free < 10 * 1024**3:
        raise OSError("insufficient room for the offline reference")
    desc = {}
    saved = {}
    total = 0
    for shard in sorted(set(original.values())):
        data = {}
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in original.items() if v == shard}:
                raise ValueError("index and shard disagree")
            for key in sorted(f.keys()):
                weight = f.get_tensor(key)
                if key not in selected:
                    data[key] = weight
                    desc[key] = "FLOAT"
                    continue
                for suffix, value in encode(weight, scheme).items():
                    if suffix and key + suffix in original:
                        raise ValueError("unexpected quantized input")
                    data[key + suffix] = value
                    if scheme == "int8":
                        desc[key + suffix] = "W8A8_DYNAMIC"
            save_file(data, dst / shard, metadata={"format": "pt"})
        total += sum(t.nbytes for t in data.values())
        saved.update(dict.fromkeys(data, shard))
        print("EXPORTED", shard, len(saved), total, flush=True)
        del data
    if len(saved) != len(original) + (2 if scheme == "int8" else 1) * len(selected):
        raise ValueError("incomplete output")
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "generation_config.json"):
        shutil.copyfile(src / name, dst / name)
    if scheme == "int8":
        (dst / "quant_model_description.json").write_text(json.dumps(desc))
    else:
        cfg["quantization_config"] = dict(
            quant_method="mxfp8", ignored_layers=["model.embed_tokens"], weight_block_size=[1, 32]
        )
    (dst / index_name).write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=saved)))
    (dst / "config.json").write_text(json.dumps(cfg))
    return dict(scheme=scheme, quantized=len(selected), tensors=len(saved), size=total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    args = p.parse_args()
    os.umask(0o077)
    print("COMPLETE", json.dumps(export(args.source, args.output, args.scheme)))
