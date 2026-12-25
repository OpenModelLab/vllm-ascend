# SPDX-License-Identifier: Apache-2.0
"""Measure warm Qwen BF16, ordered online HiF8 and exported HiF8 loads on one A5."""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.bench_load_mxfp8 import GIB, MODES, guard, residency, shards
from tools.profiling.eval_qwen35_mxfp8 import expected_shapes
from tools.profiling.export_glm5_hif8 import INDEX, check_memory
from tools.profiling.online_quant_memory import PROJECTIONS
from tools.profiling.verify_qwen3_hif8 import SPEC

ORDER = tuple(itertools.permutations(MODES))
METHODS = {
    "online": ("AscendOnlineHiF8LinearMethod", "AscendOnlineHiF8MoEMethod"),
    "offline": ("AscendLinearMethod", "AscendFusedMoEMethod"),
    "bf16": ("AscendUnquantizedLinearMethod", "AscendUnquantizedFusedMoEMethod"),
}


def seals():
    import fcntl

    return fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


def stage(src, dst, stack):
    """Use private immutable copies. Never evict or modify shared weight files."""
    import fcntl

    dst.mkdir(mode=0o700)
    inventory = {}
    for f in sorted(src.iterdir()):
        if f.suffix in (".json", ".txt", ".jinja") and f.is_file():
            shutil.copyfile(f, dst / f.name)
        if f.suffix != ".safetensors":
            continue
        fd = os.memfd_create("oq-startup", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        stack.callback(os.close, fd)
        digest = hashlib.sha256()
        with f.open("rb") as reader, os.fdopen(os.dup(fd), "wb") as writer:
            while data := reader.read(8 * 1024**2):
                digest.update(data)
                writer.write(data)
        if not os.fstat(fd).st_size == f.stat().st_size > 0:
            raise ValueError("Incomplete staged file")
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals())
        (dst / f.name).symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        inventory[f.name] = [f.stat().st_size, digest.hexdigest()]
    if set(inventory) != set(json.loads((dst / INDEX).read_bytes())["weight_map"].values()):
        raise ValueError("Mismatched checkpoint index")
    return dict(
        files=inventory,
        index=hashlib.sha256((dst / INDEX).read_bytes()).hexdigest(),
        config=hashlib.sha256((dst / "config.json").read_bytes()).hexdigest(),
    )


def sealed_status(model):
    import fcntl

    start = time.perf_counter()
    files = sorted(model.glob("*.safetensors"))
    if not files:
        raise ValueError("Missing staged checkpoint")
    identity = []
    for f in files:
        with f.open("rb") as reader:
            stat = os.fstat(reader.fileno())
            if stat.st_nlink or fcntl.fcntl(reader, fcntl.F_GET_SEALS) & seals() != seals():
                raise ValueError("Expected sealed anonymous shard")
            identity.append((f.name, stat.st_dev, stat.st_ino, stat.st_size))
    status = residency(model, files=files)
    if status["resident"] != status["pages"]:
        raise ValueError("Expected 100% resident file pages")
    return dict(
        status,
        identity=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
        cache_check_s=time.perf_counter() - start,
    )


def export_child(model, moe, pipe):
    """Release the exporter's NPU context before the first timing run."""
    with pipe, ExitStack() as stack:
        if moe:
            from tools.profiling.export_qwen35_hif8 import reference

            root = stack.enter_context(reference(model))
        else:
            from tools.profiling.export_qwen3_hif8 import export

            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/dev/shm"))) / "reference"
            export(model, root)
        pipe.send(root)
        if not pipe.poll(900) or pipe.recv() != "copied":
            raise RuntimeError("Reference staging failed")


def offline_copy(model, moe, dst, stack):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=export_child, args=(model, moe, child))
    process.start()
    child.close()
    try:
        with parent:
            if not parent.poll(1800):
                raise TimeoutError("Offline export timed out")
            meta = stage(parent.recv(), dst, stack)
            parent.send("copied")
    finally:
        process.join(90)
        if process.is_alive():
            process.terminate()
            process.join()
    if process.exitcode:
        raise RuntimeError("Offline export failed")
    return meta


def shapes(moe):
    if moe:
        return expected_shapes()
    return {
        f"model.layers.{i}.{part}.weight": [width, sum(rows.values())]
        for i in range(36)
        for part, (width, rows) in PROJECTIONS.items()
    }


def inspect_layout(model):
    """Read actual method and tensor metadata after stopping the timer."""
    modules = dict(model.named_modules())
    result = {}
    for name in shapes("language_model" in modules):
        prefix, attr = name.rsplit(".", 1)
        layer = modules[prefix]
        tensors = {}
        for suffix in ("", "_scale", "_offset"):
            t = getattr(layer, attr + suffix, None)
            if t is None:
                continue
            if t.device.type != "npu":
                raise ValueError(f"Wrong device at {name}{suffix}")
            tensors[attr + suffix] = [list(t.shape), str(t.dtype)]
        result[name] = [type(layer.quant_method).__name__, tensors]
    return result


def config(mode, moe):
    cfg = dict(
        dtype="bfloat16",
        seed=42,
        tensor_parallel_size=1,
        enforce_eager=True,
        language_model_only=moe,
        safetensors_load_strategy="lazy",
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * GIB if moe else GIB // 2,
        gpu_memory_utilization=0.92 if moe else 0.35,
        worker_cls="tools.profiling.load_interval_worker.WarmHiF8Worker",
    )
    if mode == "online":
        cfg.update(
            load_format="ascend_online",
            quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["visual.*"]) if moe else dict(linear=SPEC),
        )
    elif mode == "offline":
        cfg.update(quantization="ascend")
    return cfg


def trial(args):
    from vllm import LLM, SamplingParams

    cfg = config(args.mode, args.moe)
    start = time.perf_counter()
    llm = LLM(model=str(args.model), **cfg)
    try:
        init = time.perf_counter() - start
        [report] = llm.collective_rpc("load_interval_report")
        out = llm.generate(
            ["The capital of France is"], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True), use_tqdm=False
        )[0]
        return dict(
            json.loads(report),
            mode=args.mode,
            moe=args.moe,
            round=args.round,
            init_s=init,
            config=config(args.mode, args.moe),
            tokens=list(out.outputs[0].token_ids),
            pid=os.getpid(),
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def run(args):
    size = sum(f.stat().st_size for f in shards(args.model))
    if not ((66 if args.moe else 15) * GIB < size < (68 if args.moe else 16) * GIB):
        raise ValueError("Unexpected Qwen BF16 checkpoint size")
    check_memory(3 * size)
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="oq-warm-")))
        guard(root)
        meta = {"source": stage(args.model, root / "source", stack)}
        print("STAGED", size, flush=True)
        guard(root, idle_timeout=600)
        meta["offline"] = offline_copy(args.model, args.moe, root / "offline", stack)
        print("PREPARED", args.moe, flush=True)
        rows = []
        with args.output.with_suffix(".jsonl").open("x") as journal:
            print(json.dumps(meta), file=journal, flush=True)
            for i, modes in enumerate(ORDER, 1):
                for mode in modes:
                    guard(root, idle_timeout=600)
                    path = root / ("offline" if mode == "offline" else "source")
                    output = root / f"{i}-{mode}.json"
                    print("START", i, mode, flush=True)
                    subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-u",
                            "-m",
                            "tools.profiling.bench_load_hif8",
                            str(path),
                            str(output),
                            "--mode",
                            mode,
                            "--round",
                            str(i),
                            *(["--moe"] if args.moe else []),
                        ],
                        check=True,
                        timeout=900,
                    )
                    row = json.loads(output.read_bytes())
                    print("TRIAL", i, mode, row["seconds"], row["peak"], flush=True)
                    print(json.dumps(row, allow_nan=False), file=journal, flush=True)
                    rows.append(row)
        return dict(meta=meta, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists() or args.output.with_suffix(".jsonl").exists():
        parser.error("expected a new JSON output")
    result = trial(args) if args.mode else run(args)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
