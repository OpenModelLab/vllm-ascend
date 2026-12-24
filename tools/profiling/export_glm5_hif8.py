# SPDX-License-Identifier: Apache-2.0
"""Export temporary ModelSlim HiF8 shards for the GLM-5.3-Flash language model."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

INDEX = "model.safetensors.index.json"
PATTERN = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.(?:shared_experts\.|experts\.(\d+)\.)?(gate|up|down)_proj\.weight"
)
TARGETS = 36423
TOTAL = 337328020344


def selected(name):
    match = PATTERN.fullmatch(name)
    if not match or int(match[1]) >= 45:
        return False
    if int(match[1]) < 3:
        return match[2] is None and ".shared_experts." not in name
    return int(match[2]) < 288 if match[2] is not None else ".shared_experts." in name


def sources(src):
    cfg = json.loads((src / "config.json").read_bytes())
    text = cfg["text_config"]
    if (
        cfg["model_type"] != "glm5_next"
        or text["num_hidden_layers"] != 45
        or text["n_routed_experts"] != 288
        or text["first_k_dense_replace"] != 3
        or cfg.get("quantization_config")
        or text.get("quantization_config")
    ):
        raise ValueError("Expected GLM-5.3-Flash BF16")
    mapping = json.loads((src / INDEX).read_bytes())["weight_map"]
    files = sorted(set(mapping.values()))
    if (
        len(mapping) != 38770
        or sum(map(selected, mapping)) != TARGETS
        or files != [f"model-{i:05d}-of-00120.safetensors" for i in range(1, 121)]
        or any((src / f).resolve().parent != src.resolve() for f in files)
    ):
        raise ValueError("Unexpected GLM source manifest")
    return mapping, files


def check_memory(required):
    free = int(
        next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
    )
    if free * 1024 < required + 128 * 1024**3:
        raise RuntimeError("Insufficient host memory for transient checkpoint")


def tensors(handle, names):
    import torch

    from tools.profiling.export_qwen35_hif8 import convert

    out = {}
    groups = {}
    for name in names:
        x = handle.get_tensor(name)
        if not selected(name):
            out[name] = x
        else:
            if x.dtype != torch.bfloat16 or x.ndim != 2:
                raise ValueError(f"Unexpected source projection {name}")
            groups.setdefault(tuple(x.shape), []).append(name)
    for shape, keys in groups.items():
        step = max(1, 64 * 1024**2 // (shape[0] * shape[1]))
        for start in range(0, len(keys), step):
            batch = keys[start : start + step]
            w = torch.stack([handle.get_tensor(k) for k in batch])
            for suffix, values in zip(("", "_scale", "_offset"), convert(w, None), strict=True):
                for k, value in zip(batch, values, strict=True):
                    out[k + suffix] = value.clone()
    return out


def write_shards(src, root, fds):
    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open
    from safetensors.torch import save_file

    mapping, files = sources(src)
    if torch.npu.device_count() != 1 or len(fds) != len(files) or len(set(fds)) != len(files):
        raise ValueError("Export requires one NPU and a new descriptor for every shard")
    start = time.monotonic()
    desc = {"hif8_act_quant_mode": "dynamic_pertensor", "hif8_dst_type_max": 16.0}
    out = {}
    sizes = Counter()
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="glm-hif8-") as temp:
        for i, (file, fd) in enumerate(zip(files, fds, strict=True), 1):
            if os.readlink(f"/proc/self/fd/{fd}") != "/memfd:glm-hif8 (deleted)" or os.fstat(fd).st_size:
                raise ValueError("Expected a fresh anonymous output")
            check_memory(TOTAL - sizes["total"])
            stage = Path(temp) / file
            if shutil.disk_usage(temp).free < (src / file).stat().st_size + 512 * 1024**2:
                raise RuntimeError("Insufficient shared memory for a single shard")
            with safe_open(src / file, framework="pt", device="cpu") as handle:
                keys = sorted(handle.keys())
                if keys != sorted(k for k, v in mapping.items() if v == file):
                    raise ValueError("Unexpected source shard contents")
                batch = tensors(handle, keys)
                if set(out).intersection(batch):
                    raise ValueError("Duplicate tensor")
                for name, value in batch.items():
                    quantized = name.endswith((".weight_scale", ".weight_offset")) or selected(name)
                    desc[name] = "W8A8_HIF8" if quantized else "FLOAT"
                    out[name] = file
                    sizes["total"] += value.nbytes
                    sizes[desc[name]] += 1
                save_file(batch, stage, metadata={"format": "pt"})
                del batch, value
            with stage.open("rb") as reader, os.fdopen(os.dup(fd), "wb") as writer:
                shutil.copyfileobj(reader, writer, 8 * 1024**2)
            if stage.stat().st_size != os.fstat(fd).st_size:
                raise ValueError("Truncated anonymous shard")
            stage.unlink()
            print("SHARD", i, sizes["total"], round(time.monotonic() - start, 3), flush=True)
    if sizes != dict(total=TOTAL, W8A8_HIF8=TARGETS * 3, FLOAT=len(mapping) - TARGETS):
        raise ValueError("Incomplete GLM export")
    (root / INDEX).write_text(json.dumps(dict(metadata=dict(total_size=TOTAL), weight_map=out), sort_keys=True))
    (root / "quant_model_description.json").write_text(json.dumps(desc, sort_keys=True))


def manifest(src, root):
    """Verify that the sealed shards have the intended projections and source metadata."""
    import fcntl

    ready = json.loads((root / "ready").read_bytes())
    mapping, files = sources(src)
    for name in ("config.json", INDEX, "quant_model_description.json"):
        if ready[name] != hashlib.sha256((root / name).read_bytes()).hexdigest():
            raise ValueError("Changed temporary metadata")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (src / name).read_bytes() != (root / name).read_bytes():
            raise ValueError("Mismatched GLM source metadata")
    expected = dict(mapping)
    for key, shard in mapping.items():
        if selected(key):
            expected[key + "_scale"] = expected[key + "_offset"] = shard
    index = json.loads((root / INDEX).read_bytes())
    desc = json.loads((root / "quant_model_description.json").read_bytes())
    if index != dict(metadata=dict(total_size=TOTAL), weight_map=expected):
        raise ValueError("Incomplete ModelSlim manifest")
    if desc.pop("hif8_act_quant_mode") != "dynamic_pertensor" or desc.pop("hif8_dst_type_max") != 16.0:
        raise ValueError("Unexpected HiF8 activation recipe")
    if set(desc) != set(expected) or any(
        desc[k] != ("W8A8_HIF8" if k not in mapping or selected(k) else "FLOAT") for k in expected
    ):
        raise ValueError("Mismatched ModelSlim projections")
    size = 0
    for name in files:
        with (root / name).open("rb") as f:
            flags = fcntl.fcntl(f.fileno(), fcntl.F_GET_SEALS)
            if not flags & fcntl.F_SEAL_WRITE:
                raise ValueError("Unsealed checkpoint")
            size += os.fstat(f.fileno()).st_size
    if (size, len(files), TOTAL, TARGETS) != (
        ready["file_bytes"],
        ready["shards"],
        ready["total"],
        ready["projections"],
    ):
        raise ValueError("Wrong sealed shard inventory")
    return ready


def hold(src, root, seconds):
    import fcntl

    _, files = sources(src)
    check_memory(TOTAL)
    root.mkdir(mode=0o700)
    with ExitStack() as stack:
        stack.callback(shutil.rmtree, root)
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            shutil.copyfile(src / name, root / name)
        fds = []
        for _ in files:
            fd = os.memfd_create("glm-hif8", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
            stack.callback(os.close, fd)
            fds.append(fd)
        subprocess.run(
            [sys.executable, "-B", "-u", "-m", "tools.profiling.export_glm5_hif8", str(src), str(root), "--writer"],
            input=json.dumps(fds).encode(),
            pass_fds=fds,
            check=True,
        )
        for fd, name in zip(fds, files, strict=True):
            seals = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
            (root / name).symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        result = {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest()
            for f in ("config.json", INDEX, "quant_model_description.json")
        }
        result.update(
            shards=len(files), file_bytes=sum(os.fstat(fd).st_size for fd in fds), total=TOTAL, projections=TARGETS
        )
        (root / "ready.tmp").write_text(json.dumps(result, sort_keys=True))
        (root / "ready.tmp").rename(root / "ready")
        print("EXPORTED", json.dumps(result, sort_keys=True), flush=True)
        stop = time.monotonic() + seconds
        while time.monotonic() < stop and not (root / "release").exists():
            time.sleep(2)
    print("RELEASED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seconds", type=int, default=5400)
    parser.add_argument("--writer", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.writer:
        write_shards(args.model, args.directory, json.load(sys.stdin))
    else:
        hold(args.model, args.directory, args.seconds)
