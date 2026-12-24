# SPDX-License-Identifier: Apache-2.0
"""Build a disposable, independent HiFloat8 reference checkpoint for Qwen3-8B."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open
from safetensors.torch import save_file

from tools.profiling.verify_qwen3_int8 import PACKED


def export(src: Path, dst: Path):
    index = "model.safetensors.index.json"
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["model_type"] == "qwen3" and cfg["num_hidden_layers"] == 36 and not cfg.get("quantization_config")
    files = json.loads((src / index).read_text())["weight_map"]
    expected = {f"model.layers.{i}.{p}.weight" for i in range(36) for parts in PACKED.values() for p in parts}
    assert len(expected) == 252 and expected.issubset(files)
    dst.mkdir(exist_ok=False)
    assert shutil.disk_usage(dst).free > 11 * 1024**3
    for path in src.iterdir():
        if path.name != index and path.suffix in (".json", ".txt", ".jinja") and path.is_file():
            shutil.copyfile(path, dst / path.name)
    desc = {"hif8_act_quant_mode": "dynamic_pertensor", "hif8_dst_type_max": 16.0}
    mapping = {}
    size = 0
    for filename in sorted(set(files.values())):
        assert Path(filename).name == filename and filename.endswith(".safetensors")
        outputs = {}
        with safe_open(src / filename, framework="pt", device="cpu") as f:
            for name in sorted(f.keys()):
                assert files[name] == filename
                w = f.get_tensor(name)
                if name not in expected:
                    outputs[name] = w
                    desc[name] = "FLOAT"
                    continue
                assert w.dtype == torch.bfloat16 and w.ndim == 2
                # Independent CPU extrema over complete, unpacked source matrices.
                low, high = torch.aminmax(w.float(), dim=1, keepdim=True)
                scale = torch.maximum(-low, high).clamp_min(1.0e-12) / 16.0
                assert torch.isfinite(scale).all()
                normalized = (w.float() / scale).bfloat16()
                codes = torch_npu.npu_dtype_cast(normalized.npu(), torch_npu.hifloat8).cpu()
                assert codes.dtype == torch.uint8 and codes.shape == w.shape
                outputs[name] = codes
                outputs[name + "_scale"] = scale
                outputs[name + "_offset"] = torch.zeros_like(scale, dtype=w.dtype)
                for suffix in ("", "_scale", "_offset"):
                    desc[name + suffix] = "W8A8_HIF8"
            save_file(outputs, dst / filename, metadata={"format": "pt"})
        mapping.update(dict.fromkeys(outputs, filename))
        size += sum(t.nbytes for t in outputs.values())
        print("AUDIT", filename, len(outputs), size, flush=True)
        del outputs
    assert len(mapping) == len(files) + 2 * len(expected)
    (dst / "quant_model_description.json").write_text(json.dumps(desc))
    (dst / index).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": mapping}))
    return dict(tensors=len(mapping), quantized=len(expected), bytes=size, shards=len(set(files.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = export(args.src, args.dst)
    args.output.write_text(json.dumps(result))
    print("PASS", result)
