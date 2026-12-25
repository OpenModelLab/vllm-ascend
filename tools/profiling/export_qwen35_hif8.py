# SPDX-License-Identifier: Apache-2.0
"""Independent, temporary ModelSlim-style INT8 or HiFloat8 checkpoint for Qwen3.5 BF16 or FP8."""

import json
import os
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

from safetensors import safe_open


def convert(weight, scale):
    import torch
    import torch_npu

    if scale is not None:
        assert weight.dtype == torch.float8_e4m3fn and scale.dtype in (torch.bfloat16, torch.float32)
        n, k = weight.shape[-2:]
        assert scale.shape == (*weight.shape[:-2], (n + 127) // 128, (k + 127) // 128)
        r, c = torch.arange(n) // 128, torch.arange(k) // 128
        values = weight.float() * scale.float()[..., r[:, None], c]
    else:
        assert weight.dtype == torch.bfloat16
        values = weight.float()
    low, high = torch.aminmax(values, dim=-1, keepdim=True)
    target = torch.maximum(-low, high).clamp_min(1e-12) / 16
    assert torch.isfinite(target).all()
    codes = torch_npu.npu_dtype_cast((values / target).bfloat16().npu(), torch_npu.hifloat8).cpu()
    assert codes.dtype == torch.uint8
    return codes, target, torch.zeros_like(target, dtype=torch.bfloat16)


def convert_int8(weight, scale):
    """BF16-only reference using the complete K axis before parallel loading."""
    import torch

    from tools.profiling.verify_qwen35_int8_parallel import encode

    if scale is not None:
        raise ValueError("INT8 export requires BF16 sources")
    codes, target = encode(weight)
    return codes, target.unsqueeze(-1), torch.zeros_like(target).unsqueeze(-1)


def transform_bf16(keys, read, *, int8=False):
    """Expand fused BF16 experts into the same serialized projection names as FP8."""
    from tools.profiling.export_qwen35_mxfp8 import target

    encode = convert_int8 if int8 else convert
    outputs = {}
    for key in keys:
        kind = target(key)
        weight = read(key)
        if kind is None:
            outputs[key] = weight
        elif kind == "linear":
            for suffix, value in zip(("", "_scale", "_offset"), encode(weight, None), strict=True):
                outputs[key + suffix] = value
        else:
            gate_up = key.endswith(".gate_up_proj")
            if weight.shape != ((256, 1024, 2048) if gate_up else (256, 2048, 512)):
                raise ValueError(f"Unexpected fused expert shape at {key}")
            prefix = key.rsplit(".", 1)[0]
            names = ("gate_proj", "up_proj") if gate_up else ("down_proj",)
            for start in range(0, 256, 8):
                block = weight[start : start + 8]
                for name, part in zip(names, block.chunk(len(names), dim=1), strict=True):
                    for suffix, values in zip(("", "_scale", "_offset"), encode(part, None), strict=True):
                        for expert, value in enumerate(values, start):
                            outputs[f"{prefix}.{expert}.{name}.weight{suffix}"] = value.clone()
    return outputs


def transform(keys, read):
    import torch

    outputs = {}
    expert_groups = defaultdict(list)
    for key in keys:
        if key.endswith("_scale_inv"):
            continue
        if ".mlp.experts." in key:
            expert_groups[key.split(".")[-2]].append(key)
            continue
        if key + "_scale_inv" in keys or key.endswith(("in_proj_a.weight", "in_proj_b.weight")):
            factors = read(key + "_scale_inv") if key + "_scale_inv" in keys else None
            for suffix, value in zip(("", "_scale", "_offset"), convert(read(key), factors), strict=True):
                outputs[key + suffix] = value
        else:
            outputs[key] = read(key)
    for group in expert_groups.values():
        assert len(group) == 256
        for start in range(0, len(group), 8):
            names = group[start : start + 8]
            w = torch.stack([read(k) for k in names])
            s = torch.stack([read(k + "_scale_inv") for k in names])
            for suffix, values in zip(("", "_scale", "_offset"), convert(w, s), strict=True):
                for k, v in zip(names, values, strict=True):
                    outputs[k + suffix] = v.clone()
    return outputs


def write_manifest(path, data):
    # The source groups are sets. Re-exporting the same tensors in another
    # process must not change the index or description due to hash seeding.
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


@contextmanager
def reference(src, *, int8=False):
    """Hold private, anonymous Linux files only for the duration of the run."""
    import torch
    from safetensors.torch import save_file

    if not int8:
        import torch_npu  # noqa: F401

        assert torch.npu.device_count() == 1
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["model_type"] == "qwen3_5_moe" and cfg["text_config"]["num_hidden_layers"] == 40
    quantization = cfg.pop("quantization_config", None)
    if quantization is not None and quantization.get("weight_block_size") != [128, 128]:
        raise ValueError("Expected 128x128 block FP8 or BF16")
    if int8 and quantization is not None:
        raise ValueError("INT8 requires the unquantized Qwen3.5 BF16 checkpoint")
    scheme = "W8A8_DYNAMIC" if int8 else "W8A8_HIF8"
    assert not cfg["text_config"].get("quantization_config")
    idx = "model.safetensors.index.json"
    mapping = json.loads((src / idx).read_text())["weight_map"]
    groups = defaultdict(set)
    for key in mapping:
        if key.startswith("mtp."):
            continue
        group = int(key.split(".")[3]) if key.startswith("model.language_model.layers.") else -1
        groups[group].add(key)
    assert sorted(groups) == list(range(-1, 40))
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="oq-int8-" if int8 else "oq-hif8-")))
        stage = Path(
            stack.enter_context(tempfile.TemporaryDirectory(dir="/dev/shm", prefix="oq-int8-" if int8 else "oq-hif8-"))
        )
        assert shutil.disk_usage(stage).free > 5 * 1024**3
        handles = {}

        def read(name):
            file = (src / mapping[name]).resolve()
            assert file.parent == src.resolve()
            if file not in handles:
                handles[file] = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            return handles[file].get_tensor(name)

        desc = {} if int8 else {"hif8_act_quant_mode": "dynamic_pertensor", "hif8_dst_type_max": 16.0}
        out = {}
        total = 0
        for i, keys in sorted(groups.items()):
            shard = f"model-{i + 2:05}-of-00041.safetensors"
            tensors = transform(keys, read) if quantization is not None else transform_bf16(keys, read, int8=int8)
            assert not set(tensors).intersection(out)
            out.update(dict.fromkeys(tensors, shard))
            for key, t in tensors.items():
                target = key.endswith((".weight_offset", ".weight_scale")) or key + "_scale" in tensors
                desc[key] = scheme if target else "FLOAT"
                total += t.nbytes
            fd = os.memfd_create("oq-int8" if int8 else "oq-hif8")
            stack.callback(os.close, fd)
            save_file(tensors, stage / shard, metadata={"format": "pt"})
            with (stage / shard).open("rb") as src_file, os.fdopen(os.dup(fd), "wb") as dst_file:
                shutil.copyfileobj(src_file, dst_file, length=8 * 1024**2)
            (stage / shard).unlink()
            (root / shard).symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
            print("AUDIT offline layer", i, len(tensors), total, flush=True)
            del tensors
        count = sum(key.endswith(".weight_scale") for key in out)
        assert count == 31030 and not any(k.endswith("_scale_inv") for k in out)
        for file in src.iterdir():
            if file.name not in (
                idx,
                "config.json",
                "quant_model_description.json",
                "configuration.json",
            ) and file.suffix in (".json", ".jinja", ".txt"):
                shutil.copyfile(file, root / file.name)
        (root / "config.json").write_text(json.dumps(cfg))
        write_manifest(root / "quant_model_description.json", desc)
        write_manifest(root / idx, dict(metadata=dict(total_size=total), weight_map=out))
        if not int8:
            torch.npu.empty_cache()
        print("EXPORTED", count, total, flush=True)
        yield root
