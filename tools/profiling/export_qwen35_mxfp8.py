"""Export an independent MXFP8 reference checkpoint for Qwen3.5-35B-A3B text inference."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

# Names refer to serialized, unpacked projections. Routing gates, conv1d,
# vision, MTP, embedding and LM head stay in their original precision.
LINEARS = {
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
}
EXPERTS = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}


def target(key):
    if not key.startswith("model.language_model.layers."):
        return None
    _, _, _, idx, name = key.split(".", 4)
    if not idx.isdecimal() or int(idx) >= 40:
        raise ValueError(f"Unexpected layer: {key}")
    if name in EXPERTS:
        return "expert"
    if name.endswith(".weight") and name.removesuffix(".weight") in LINEARS:
        return "linear"
    return None


def quantize(x, kind):
    import torch
    import torch_npu

    if x.dtype != torch.bfloat16 or x.shape[-1] % 64 or x.ndim != (3 if kind == "expert" else 2):
        raise ValueError(f"Unexpected projection {x.shape} {x.dtype}")
    if kind == "expert" and x.shape not in ((256, 1024, 2048), (256, 2048, 512)):
        raise ValueError(f"Unexpected expert shape {x.shape}")
    # Keep the checkpoint's E,N,K order. vLLM handles packing, shard
    # selection and layout conversion when loading these serialized tensors.
    q, s = torch_npu.npu_dynamic_mx_quant(x.npu(), dst_type=torch.float8_e4m3fn, scale_alg=0)
    return q.cpu().contiguous(), s.view(torch.uint8).reshape(*x.shape[:-1], -1).cpu().contiguous()


def export(src, dst):
    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = json.loads((src / "config.json").read_text())
    text = cfg["text_config"]
    if (
        cfg.get("quantization_config")
        or text.get("quantization_config")
        or cfg["model_type"] != "qwen3_5_moe"
        or text["num_hidden_layers"] != 40
        or text["num_experts"] != 256
    ):
        raise ValueError("Expected BF16 Qwen3.5-35B-A3B")
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one NPU")
    torch.npu.set_device(0)
    dst.mkdir(parents=True, exist_ok=False)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    total = 0
    counts = Counter()
    out = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path: {shard}")
        data = {}
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                if index[key] != shard or key in out:
                    raise ValueError(key)
                kind = target(key)
                x = f.get_tensor(key)
                if kind:
                    weight = key + ".weight" if kind == "expert" else key
                    data[weight], data[weight + "_scale"] = quantize(x, kind)
                    counts[kind] += 1
                else:
                    data[key] = x
            save_file(data, dst / shard, metadata={"format": "pt"})
        total += sum(t.nbytes for t in data.values())
        out.update(dict.fromkeys(data, shard))
        print("Saved", shard, counts, total, flush=True)
    if counts != {"expert": 80, "linear": 310} or len(out) != len(index) + 390:
        raise RuntimeError(f"Unexpected export coverage {counts}")
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        shutil.copyfile(src / name, dst / name)
    cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "ignored_layers": [
            "*lm_head",
            "*embed_tokens",
            "visual.*",
            "model.visual.*",
            "*.mlp.gate",
            "*.mlp.shared_expert_gate",
            "*.linear_attn.conv1d",
            "mtp.*",
        ],
    }
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": out}, indent=2)
    )
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print("EXPORTED", counts, total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.model, args.output)
