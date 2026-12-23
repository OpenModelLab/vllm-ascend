"""Export the seven Qwen3 dense projections independently before vLLM loads them."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open
from safetensors.torch import save_file

PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src, dst = args.model, args.output
    cfg = json.loads((src / "config.json").read_text())
    if cfg.get("quantization_config") or cfg["model_type"] != "qwen3" or cfg["num_hidden_layers"] != 36:
        raise ValueError("Expected floating point Qwen3-8B")
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose one NPU")
    torch.npu.set_device(0)
    dst.mkdir(parents=True, exist_ok=False)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    count = total = 0
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path: {shard}")
        data = {}
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                if index[key] != shard or key in out:
                    raise ValueError(key)
                x = f.get_tensor(key)
                if key.endswith(".weight") and key.split(".")[-2] in PROJECTIONS:
                    if x.dtype != torch.bfloat16 or x.shape[1] % 64:
                        raise ValueError(key)
                    q, s = torch_npu.npu_dynamic_mx_quant(x.to("npu:0"), dst_type=torch.float8_e4m3fn, scale_alg=0)
                    data[key] = q.cpu().contiguous()
                    data[key + "_scale"] = s.view(torch.uint8).reshape(x.shape[0], -1).cpu().contiguous()
                    count += 1
                else:
                    data[key] = x
            save_file(data, dst / shard, metadata={"format": "pt"})
        total += sum(w.nbytes for w in data.values())
        out.update(dict.fromkeys(data, shard))
        print("Saved", shard, "projections", count, "bytes", total)
    if count != 252 or not index.keys() <= out.keys():
        raise RuntimeError("Incomplete export")
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "generation_config.json"):
        shutil.copyfile(src / name, dst / name)
    cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "ignored_layers": ["lm_head", "model.embed_tokens"],
        "weight_block_size": [1, 32],
    }
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": out}, indent=2)
    )
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print("EXPORTED", count, total)


if __name__ == "__main__":
    main()
