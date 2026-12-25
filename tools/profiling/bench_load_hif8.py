# SPDX-License-Identifier: Apache-2.0
"""Measure warm or cold Qwen BF16, ordered online HiF8 and exported HiF8 loads on one A5."""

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

from tools.profiling.bench_load_mxfp8 import GIB, MODES, guard, guard_device, residency, shards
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


def stage(src, dst, stack, *, disk=False):
    """Use private immutable copies. Never evict or modify shared weight files."""
    import fcntl

    dst.mkdir(mode=0o700)
    inventory = {}
    for f in sorted(src.iterdir()):
        if f.suffix in (".json", ".txt", ".jinja") and f.is_file():
            shutil.copyfile(f, dst / f.name)
        if f.suffix != ".safetensors":
            continue
        path = dst / f.name
        if disk:
            stream = path.open("xb")
        else:
            fd = os.memfd_create("oq-startup", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
            stack.callback(os.close, fd)
            stream = os.fdopen(os.dup(fd), "wb")
        digest = hashlib.sha256()
        with stream as writer, f.open("rb") as reader:
            while data := reader.read(8 * 1024**2):
                digest.update(data)
                writer.write(data)
            writer.flush()
            if disk:
                os.fsync(writer.fileno())
            if not os.fstat(writer.fileno()).st_size == f.stat().st_size > 0:
                raise ValueError("Incomplete staged file")
        if disk:
            path.chmod(0o400)
        else:
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals())
            path.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        inventory[f.name] = [f.stat().st_size, digest.hexdigest()]
    if set(inventory) != set(json.loads((dst / INDEX).read_bytes())["weight_map"].values()):
        raise ValueError("Mismatched checkpoint index")
    return dict(
        files=inventory,
        index=hashlib.sha256((dst / INDEX).read_bytes()).hexdigest(),
        config=hashlib.sha256((dst / "config.json").read_bytes()).hexdigest(),
    )


def disk_identity(root, model, *, evict=False):
    """Operate only on private, unlinked-from-source copies made by stage."""
    if model.is_symlink() or model.parent.resolve() != root.resolve() or model.name not in ("source", "offline"):
        raise ValueError("Expected a private checkpoint directory")
    identity = []
    for file in shards(model):
        with file.open("rb") as reader:
            stat = os.fstat(reader.fileno())
            if stat.st_nlink != 1 or stat.st_mode & 0o222 or stat.st_uid != os.geteuid():
                raise ValueError("Expected a private read-only copy")
            identity.append((file.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
            if evict:
                os.posix_fadvise(reader.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def cold_status(model):
    start = time.perf_counter()
    identity = disk_identity(model.parent, model)
    status = residency(model)
    if status["resident"] * 100 > status["pages"]:
        raise ValueError(f"Expected at most 1% resident file pages: {status}")
    return dict(status, identity=identity, cache_check_s=time.perf_counter() - start)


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


def prepare_export_device(scratch, idle_timeout):
    # Imports and CPU preprocessing can take long enough for another job
    # to take the card after the parent's initial check.
    import torch
    import torch_npu  # noqa: F401

    if scratch is None:
        guard_device(idle_timeout=idle_timeout)
    else:
        guard(scratch, idle_timeout=idle_timeout)
    torch.empty(1, device="npu:0")


def export_child(model, moe, pipe, scratch, idle_timeout):
    """Release the exporter's NPU context before the first timing run."""
    with pipe, ExitStack() as stack:
        prepare_export_device(scratch, idle_timeout)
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


def offline_copy(model, moe, dst, stack, *, disk=False, idle_timeout=600):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    # MoE reference() checks /dev/shm for a single shard and keeps the
    # exported checkpoint in anonymous files. No disk copy in sealed mode.
    scratch = None if moe and not disk else dst.parent
    process = ctx.Process(target=export_child, args=(model, moe, child, scratch, idle_timeout))
    process.start()
    child.close()
    try:
        with parent:
            if not parent.poll(1800 + idle_timeout):
                raise TimeoutError("Offline export timed out")
            try:
                source = parent.recv()
            except EOFError as exc:
                raise RuntimeError("Exporter exited before sending a checkpoint. Check the child traceback.") from exc
            meta = stage(source, dst, stack, disk=disk)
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


def config(mode, moe, *, cold=False, prefetch=False):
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
        worker_cls="tools.profiling.load_interval_worker." + ("ColdHiF8Worker" if cold else "WarmHiF8Worker"),
    )
    if prefetch:
        if not cold:
            raise ValueError("Measure prefetch only on cold disk copies")
        cfg.update(
            safetensors_load_strategy="prefetch",
            safetensors_prefetch_num_threads=2,
            safetensors_prefetch_block_size=16 * 1024**2,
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

    cfg = config(args.mode, args.moe, cold=args.cold_trial, prefetch=args.prefetch)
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
            config=config(args.mode, args.moe, cold=args.cold_trial, prefetch=args.prefetch),
            tokens=list(out.outputs[0].token_ids),
            pid=os.getpid(),
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def read_cold_prefix(path):
    """Normalize the legacy manifest-only journal and the version with stage identities."""
    records = path.read_bytes().splitlines()
    if len(records) < 2:
        raise ValueError("Empty checkpoint journal")
    header = json.loads(records[0])
    if "paired_io" in header:
        raise ValueError("Do not resume paired I/O journals as single-policy runs")
    rows = [json.loads(r) for r in records[1:]]
    # Early cold journals carried only the manifest in their header.
    return dict(
        meta=header.get("meta", header),
        rows=rows,
        cache="cold",
        stages=header.get("stages", []),
        prefetch=header.get("prefetch", False),
    )


def resume_cold(path, meta, moe, card, *, prefetch=False):
    """Accept only a verified prefix from the same device and byte-identical files."""
    from tools.profiling.compare_load_hif8 import validate

    trial = read_cold_prefix(path)
    if trial["prefetch"] != prefetch:
        raise ValueError("Changed prefetch policy")
    if trial["meta"] != meta:
        raise ValueError("Checkpoint files changed since the previous run")
    rows, stages = trial["rows"], trial["stages"]
    if rows[0]["card"] != card or rows[0]["moe"] != moe:
        raise ValueError("Changed device or model")
    validate(trial, prefix=True)
    if not stages:
        ids = {("offline" if r["mode"] == "offline" else "source"): r["identity"] for r in rows}
        if "offline" not in ids:
            raise ValueError("Legacy journal lacks an offline file identity")
        stages = [dict(start=0, identities=ids)]
    return rows, stages


def launch_plan(*, paired_io=False, prefetch=False):
    """Reverse each adjacent I/O pair on the opposite permutation of the other two modes."""
    for number, modes in enumerate(ORDER, 1):
        # In each set of three cyclic permutations, every mode occupies
        # each position once. Counterbalance which policy reads first.
        policies = (False, True) if number in (1, 4, 5) else (True, False)
        for mode in modes:
            for read_ahead in policies if paired_io else (prefetch,):
                yield number, mode, read_ahead


def run(args):
    size = sum(f.stat().st_size for f in shards(args.model))
    if not ((66 if args.moe else 15) * GIB < size < (68 if args.moe else 16) * GIB):
        raise ValueError("Unexpected Qwen BF16 checkpoint size")
    cold = args.cold_scratch is not None
    if cold and (args.cold_scratch.resolve().is_relative_to(args.model.resolve()) or not args.cold_scratch.is_dir()):
        raise ValueError("Use a dedicated scratch directory outside the source checkpoint")
    check_memory(3 * size)
    with ExitStack() as stack:
        root = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(dir=args.cold_scratch, prefix="oq-cold-" if cold else "oq-warm-")
            )
        )
        guard(root, 2 * size if cold else 0, idle_timeout=args.idle_timeout)
        meta = {"source": stage(args.model, root / "source", stack, disk=cold)}
        print("STAGED", size, flush=True)
        guard(root, idle_timeout=args.idle_timeout)
        meta["offline"] = offline_copy(
            root / "source" if cold else args.model,
            args.moe,
            root / "offline",
            stack,
            disk=cold,
            idle_timeout=args.idle_timeout,
        )
        print("PREPARED", args.moe, flush=True)
        private = {name: disk_identity(root, root / name) for name in meta} if cold else {}
        rows, stages = (
            resume_cold(args.resume, meta, args.moe, os.environ["ASCEND_RT_VISIBLE_DEVICES"], prefetch=args.prefetch)
            if args.resume
            else ([], [])
        )
        resumed = len(rows)
        if cold:
            stages.append(dict(start=resumed, identities=private))
        header = dict(meta=meta, stages=stages, prefetch=args.prefetch) if cold else meta
        if args.paired_io:
            header = dict(meta=meta, stages=stages, paired_io=True)
        with args.output.with_suffix(".jsonl").open("x") as journal:
            print(
                json.dumps(header),
                file=journal,
                flush=True,
            )
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=journal, flush=True)
            plan = launch_plan(paired_io=args.paired_io, prefetch=args.prefetch)
            for i, mode, prefetch in itertools.islice(plan, resumed, None):
                guard(root, idle_timeout=args.idle_timeout)
                path = root / ("offline" if mode == "offline" else "source")
                if cold and disk_identity(root, path, evict=True) != private[path.name]:
                    raise ValueError("Staged checkpoint changed before launch")
                output = root / f"{i}-{mode}.json"
                if args.paired_io:
                    policy = "prefetch" if prefetch else "lazy"
                    output = root / f"{i}-{mode}-{policy}.json"
                    print("POLICY", policy, flush=True)
                    start_ns = time.monotonic_ns()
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
                        *(["--cold-trial"] if cold else []),
                        *(["--prefetch"] if prefetch else []),
                    ],
                    check=True,
                    timeout=3600 if cold else 900,
                )
                row = json.loads(output.read_bytes())
                if args.paired_io:
                    row.update(start_ns=start_ns, end_ns=time.monotonic_ns())
                if cold and row["identity"] != private[path.name]:
                    raise ValueError("Staged checkpoint changed during launch")
                print("TRIAL", i, mode, row["seconds"], row["peak"], flush=True)
                print(json.dumps(row, allow_nan=False), file=journal, flush=True)
                rows.append(row)
        if cold and any(private[k] != disk_identity(root, root / k) for k in private):
            raise ValueError("Staged checkpoint changed during loading")
        if args.paired_io:
            return dict(**header, rows=rows, cache="cold")
        return dict(meta=meta, rows=rows, cache="cold" if cold else "warm", stages=stages, prefetch=args.prefetch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--cold-scratch", type=Path, help="Use private on-disk copies and require cold page cache")
    parser.add_argument(
        "--idle-timeout", type=int, default=600, help="Maximum seconds to wait for the selected NPU before each launch"
    )
    parser.add_argument(
        "--resume", type=Path, help="Cold run JSONL prefix from the same device and identical checkpoint"
    )
    parser.add_argument("--paired-io", action="store_true", help="Alternate adjacent cold lazy and prefetch launches")
    parser.add_argument("--prefetch", action="store_true", help="Use two host prefetch threads for every cold trial")
    parser.add_argument("--cold-trial", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.paired_io and (not args.cold_scratch or args.mode or args.prefetch or args.resume):
        parser.error("Use --paired-io on a fresh --cold-scratch run without --prefetch")
    if args.prefetch and not (args.cold_scratch or args.cold_trial):
        parser.error("Use --cold-scratch for prefetch trials")
    if args.idle_timeout < 0 or (args.resume and (not args.cold_scratch or args.mode)):
        parser.error("Use a nonnegative timeout and resume only a cold suite")
    if args.output.suffix != ".json" or args.output.exists() or args.output.with_suffix(".jsonl").exists():
        parser.error("expected a new JSON output")
    result = trial(args) if args.mode else run(args)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
