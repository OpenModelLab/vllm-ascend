# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen3-8B or Qwen3.5-35B-A3B BF16, online and offline MXFP8 in independent Linux processes."""

import argparse
import ctypes
import json
import math
import mmap
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import groupby
from pathlib import Path

MODES = ("bf16", "online", "offline")
CACHES = ("cold", "warm")
GIB = 1 << 30


def shards(model):
    files = sorted(model.glob("*.safetensors"))
    if not files or any(f.is_symlink() or not f.is_file() or f.stat().st_size == 0 for f in files):
        raise ValueError("expected regular checkpoint files")
    return files


def residency(model, *, refill=False, files=None):
    """Query mincore. Optionally read missing ranges after recording their state."""
    libc = ctypes.CDLL(None, use_errno=True)
    pages = resident = size = 0
    for path in shards(model) if files is None else files:
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            length = len(mapping)
            count = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * count)()
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(length), vec):
                raise OSError(ctypes.get_errno(), "mincore")
            size += length
            pages += count
            states = bytes(vec).translate(bytes(i & 1 for i in range(256)))
            resident += states.count(1)
            if refill and 0 in states:
                # Avoid touching hot ranges while restoring evictions that
                # occurred during worker startup. Always re-measure afterwards.
                chunk = 2 * 1024**2 // mmap.PAGESIZE
                for page in range(0, count, chunk):
                    if 0 in states[page : page + chunk]:
                        offset = page * mmap.PAGESIZE
                        n = min(length - offset, chunk * mmap.PAGESIZE)
                        if len(os.pread(f.fileno(), n, offset)) != n:
                            raise OSError("short weight read")
    return dict(pages=pages, resident=resident, checkpoint_bytes=size)


def cache_at_load(model, warm):
    start = time.perf_counter()
    first = residency(model)
    final = first
    attempts = 0
    while warm and final["resident"] < final["pages"] and attempts < 3:
        residency(model, refill=True)
        final = residency(model)
        attempts += 1
    fraction = final["resident"] / final["pages"]
    if (warm and fraction < 0.99) or (not warm and fraction > 0.01):
        raise ValueError(f"unexpected cache fraction before loading: {fraction}")
    return dict(
        final, initial_resident=first["resident"], refill_passes=attempts, cache_check_s=time.perf_counter() - start
    )


def moe_projections():
    names = set()
    for i in range(40):
        prefix = f"language_model.model.layers.{i}."
        names.update(prefix + "mlp.shared_expert." + k for k in ("gate_up_proj", "down_proj"))
        if (i + 1) % 4:
            names.update(prefix + "linear_attn." + k for k in ("in_proj_qkvz", "in_proj_ba", "out_proj"))
        else:
            names.update(prefix + "self_attn." + k for k in ("qkv_proj", "o_proj"))
    return names


def check_experts(row):
    shapes = {"w13_weight": [256, 2048, 1024], "w2_weight": [256, 512, 2048]}
    if row["mode"] != "bf16":
        shapes.update(w13_weight_scale=[256, 32, 1024, 2], w2_weight_scale=[256, 8, 2048, 2])
    expected = {f"language_model.model.layers.{i}.mlp.experts.routed_experts" for i in range(40)}
    if set(row["experts"]) != expected:
        raise ValueError("missing or unexpected expert group")
    for name, group in row["experts"].items():
        if group["online"] != (row["mode"] == "online") or set(group["tensors"]) != set(shapes):
            raise ValueError(f"unexpected expert dispatch at {name}")
        for k, shape in shapes.items():
            dtype = (
                "torch.bfloat16"
                if row["mode"] == "bf16"
                else ("torch.uint8" if k.endswith("_scale") else "torch.float8_e4m3fn")
            )
            if group["tensors"][k] != [shape, dtype]:
                raise ValueError(f"unexpected expert storage {name}.{k}")


def check_trial(row):
    if row["mode"] not in MODES or row["cache"] not in CACHES:
        raise ValueError("invalid condition")
    fraction = row["resident"] / row["pages"]
    if not 0 <= fraction <= 1 or (fraction > 0.01 if row["cache"] == "cold" else fraction < 0.99):
        raise ValueError(f"unexpected cache fraction {fraction}")
    if not (0 < row["load_return_s"] <= row["seconds"] <= row["init_s"] < math.inf):
        raise ValueError("invalid timing interval")
    # Dense BF16 modules allocate parameters in create_model, before the timed interval.
    # Postprocessing may also release temporary storage, so growth is not required.
    if not (0 <= row["before"] <= row["peak"] and 0 < row["allocated"] <= row["peak"]):
        raise ValueError(f"invalid allocation counters {row['before']}, {row['allocated']}, {row['peak']}")
    if row["loader"] != "DefaultModelLoader":
        raise ValueError("expected default loader")
    names = {
        f"model.layers.{i}.{name}"
        for i in range(36)
        for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
    }
    if row.get("moe"):
        check_experts(row)
        names = moe_projections()
    for x in row["layers"]:
        expected = (
            ("torch.bfloat16", None, False)
            if row["mode"] == "bf16"
            else ("torch.float8_e4m3fn", "torch.uint8", row["mode"] == "online")
        )
        if x["name"] not in names or (x["weight"], x["scale"], x["online"]) != expected:
            raise ValueError(f"wrong projection or format {x}")
        names.remove(x["name"])
    if names or len(row["tokens"]) != 8:
        raise ValueError("incomplete projection set or generation")


def run_once(args):
    from vllm import LLM, SamplingParams

    recipe = {"linear": "mxfp8"}
    if args.moe:
        recipe.update(moe="mxfp8", ignore=["visual.*"])
    start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        language_model_only=args.moe,
        quantization_config=recipe if args.mode == "online" else None,
        safetensors_load_strategy="lazy",
        worker_cls="tools.profiling.load_interval_worker."
        + ("WarmLoadIntervalWorker" if args.cache == "warm" else "LoadIntervalWorker"),
        kv_cache_memory_bytes=2 * GIB if args.moe else 512 * 1024**2,
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.92 if args.moe else 0.35,
        seed=42,
    )
    try:
        init_s = time.perf_counter() - start
        [data] = llm.collective_rpc("load_interval_report")
        out = llm.generate(
            ["The capital of France is"], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True), use_tqdm=False
        )[0].outputs[0]
        row = dict(
            json.loads(data),
            mode=args.mode,
            moe=args.moe,
            cache=args.cache,
            round=args.round,
            init_s=init_s,
            tokens=list(out.token_ids),
            pid=os.getpid(),
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        )
        check_trial(row)
        print(
            "TRIAL",
            row["round"],
            row["cache"],
            row["mode"],
            round(row["seconds"], 6),
            row["resident"],
            row["pages"],
            flush=True,
        )
        return row
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def schedule(repeats):
    for i in range(repeats):
        for j, cache in enumerate(CACHES if i % 2 == 0 else reversed(CACHES)):
            k = (i + j) % 3
            for mode in MODES[k:] + MODES[:k]:
                yield i + 1, cache, mode


def summarize(rows, repeats):
    if [(r["round"], r["cache"], r["mode"]) for r in rows] != list(schedule(repeats)) or not rows:
        raise ValueError("trial schedule mismatch")
    if len({r.get("moe", False) for r in rows}) != 1:
        raise ValueError("mixed model families")
    if len({r["card"] for r in rows}) != 1 or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("expected fresh processes on the same device")
    for row in rows:
        check_trial(row)
    if len({tuple(r["tokens"]) for r in rows if r["mode"] != "bf16"}) != 1:
        raise ValueError("online and offline tokens differ")
    if len({r["checkpoint_bytes"] for r in rows if r["mode"] != "offline"}) != 1:
        raise ValueError("floating checkpoint size changed")
    summary = {}
    for cache in CACHES:
        medians = {
            mode: statistics.median(r["seconds"] for r in rows if r["mode"] == mode and r["cache"] == cache)
            for mode in MODES
        }
        summary[cache] = dict(
            medians,
            vs_bf16=medians["online"] / medians["bf16"] - 1,
            vs_offline=medians["online"] / medians["offline"] - 1,
        )
    return summary


def guard(root, required=0, *, idle_timeout=20):
    if shutil.disk_usage(root).free < 18 * GIB + required:
        raise RuntimeError("insufficient private scratch space")
    guard_device(idle_timeout=idle_timeout)


def guard_device(*, idle_timeout):
    """Wait for one visible, idle NPU even when no disk checkpoint is staged."""
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal():
        raise ValueError("expected one visible card")
    deadline = time.monotonic() + idle_timeout
    while True:
        state = subprocess.check_output(["npu-smi", "info", "-t", "proc-mem", "-i", card], text=True, timeout=15)
        if "No process in device" in state:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("device in use")
        time.sleep(min(remaining, 5))


def resume_trials(path, plan, card, size):
    if path is None:
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or [(r["round"], r["cache"], r["mode"]) for r in rows] != plan[: len(rows)]:
        raise ValueError("journal must be a nonempty schedule prefix")
    for row in rows:
        check_trial(row)
        if row["card"] != card or (row["mode"] != "offline" and row["checkpoint_bytes"] != size):
            raise ValueError("journal used a different card or source size")
    if len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("duplicate process in journal")
    return rows


def measure(args, root, model, i, cache, mode, rows, journal):
    for f in shards(model):
        if not f.resolve().is_relative_to(root) or f.stat().st_nlink != 1:
            raise ValueError("expected a private copy")
        with f.open("rb") as file:
            os.fsync(file.fileno())
            if cache == "cold":
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            else:
                while file.read(16 * 1024**2):
                    pass
    guard(root, idle_timeout=600 if args.moe else 20)
    output = root / f"{i}-{cache}-{mode}.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "tools.profiling.bench_load_mxfp8",
            str(model),
            str(output),
            "--mode",
            mode,
            "--cache",
            cache,
            "--round",
            str(i),
            *(["--moe"] if args.moe else []),
        ],
        check=True,
        timeout=600,
    )
    rows.append(json.loads(output.read_text()))

    print(json.dumps(rows[-1], allow_nan=False), file=journal, flush=True)


def run_moe_suite(args, size):
    """Stage both checkpoints once. Cache advice is limited to our own files."""
    if not 66 * GIB < size < 68 * GIB or args.offline is None:
        raise ValueError("expected Qwen3.5-35B-A3B and --offline from export_qwen35_mxfp8")
    other = sum(f.stat().st_size for f in shards(args.offline))
    if not 34 * GIB < other < 37 * GIB:
        raise ValueError("unexpected offline MoE size")
    plan = list(schedule(args.repeats))
    rows = resume_trials(args.resume, plan, os.environ["ASCEND_RT_VISIBLE_DEVICES"], size)
    if any(not row.get("moe") or (row["mode"] == "offline" and row["checkpoint_bytes"] != other) for row in rows):
        raise ValueError("incompatible MoE prefix")
    resumed = len(rows)
    guard(args.scratch, size + other + GIB, idle_timeout=600)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="oq-moe-") as tmp:
        root = Path(tmp).resolve()
        configs = (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "generation_config.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        )
        for src, kind in ((args.model, "source"), (args.offline, "offline")):
            dst = root / kind
            dst.mkdir()
            for f in [*shards(src), *(src / name for name in configs)]:
                shutil.copyfile(f, dst / f.name)
        with args.output.with_suffix(".jsonl").open("x") as journal:
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=journal, flush=True)
            for i, cache, mode in plan[resumed:]:
                measure(
                    args, root, root / ("offline" if mode == "offline" else "source"), i, cache, mode, rows, journal
                )
    return dict(rows=rows, resumed=resumed, summary=summarize(rows, args.repeats))


def run_suite(args):
    size = sum(f.stat().st_size for f in shards(args.model))
    if args.moe:
        return run_moe_suite(args, size)
    if not 15 * GIB < size < 16 * GIB:
        raise ValueError("expected original Qwen3-8B")
    plan = list(schedule(args.repeats))
    rows = resume_trials(args.resume, plan, os.environ["ASCEND_RT_VISIBLE_DEVICES"], size)
    resumed = len(rows)
    # Process consecutive runs using one format at a time. This keeps the
    # original execution order without requiring both private copies on disk.
    with args.output.with_suffix(".jsonl").open("x") as journal:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=journal, flush=True)
        for offline, group in groupby(plan[resumed:], key=lambda trial: trial[2] == "offline"):
            guard(args.scratch, 10 * GIB if offline else size + GIB // 4)
            with tempfile.TemporaryDirectory(dir=args.scratch, prefix="oq-startup-") as tmp:
                root = Path(tmp).resolve()
                model = root / "model"
                if offline:
                    subprocess.run(
                        [sys.executable, "-B", "-m", "tools.profiling.export_qwen3_mxfp8", str(args.model), str(model)],
                        check=True,
                        timeout=600,
                    )
                else:
                    model.mkdir()
                    configs = (
                        "config.json",
                        "model.safetensors.index.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "merges.txt",
                        "vocab.json",
                        "generation_config.json",
                    )
                    for f in [*shards(args.model), *(args.model / name for name in configs)]:
                        shutil.copyfile(f, model / f.name)
                for i, cache, mode in group:
                    measure(args, root, model, i, cache, mode, rows, journal)
    return dict(rows=rows, resumed=resumed, summary=summarize(rows, args.repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path.cwd())
    parser.add_argument("--resume", type=Path, help="Verified JSONL prefix from the same checkpoint and physical card")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--moe", action="store_true", help="Run the Qwen3.5-35B-A3B text MoE case")
    parser.add_argument("--offline", type=Path, help="Matching exported Qwen3.5 MXFP8 reference")
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--cache", choices=CACHES, help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists() or args.repeats < 1:
        parser.error("supply a new .json output and a positive repeat count")
    if not args.mode and args.output.with_suffix(".jsonl").exists():
        parser.error("use a new output basename for each suite")
    report = run_once(args) if args.mode else run_suite(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    if not args.mode:
        print("PASS", args.output, report["summary"])
