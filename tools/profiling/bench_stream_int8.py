# SPDX-License-Identifier: Apache-2.0
"""Run Qwen3.5 TP2 or EP2 online/offline INT8 streaming pairs on two idle A5s."""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.bench_int8_startup import config
from tools.profiling.bench_stream_hif8 import CASES, SIZES
from tools.profiling.run_int8_startup import check_cards, source_stamp, stage_reference

ORDER = ("online", "offline", "offline", "online")
REPEATS = 3


def command(model, socket, topology, mode):
    if topology not in ("tp2", "ep2") or mode not in ("online", "offline"):
        raise ValueError("unsupported INT8 workload")
    cfg = config(topology, "int8" if mode == "online" else "offline")
    argv = [
        "vllm",
        "serve",
        str(model),
        "--uds",
        str(socket),
        "--served-model-name",
        "qwen3",
        "--worker-cls",
        "tools.profiling.load_interval_worker.StreamInt8Worker",
        "--tensor-parallel-size",
        "2",
        "--language-model-only",
        "--no-enable-prefix-caching",
        "--seed",
        "42",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "4096",
        "--kv-cache-memory-bytes",
        str(8 * 1024**3),
        "--gpu-memory-utilization",
        "0.65",
        "--safetensors-load-strategy",
        "lazy",
        "--shutdown-timeout",
        "30",
        "--compilation-config",
        json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES)),
        "--load-format",
        cfg["load_format"],
    ]
    if mode == "online":
        argv.extend(["--quantization-config", json.dumps(cfg["quantization_config"])])
    else:
        argv.extend(["--quantization", cfg["quantization"]])
    if topology == "ep2":
        argv.append("--enable-expert-parallel")
    return argv


async def workload(proc, socket):
    closed = await stream.run(proc, socket, REPEATS, cases=CASES, fresh_connections=True)
    fixed = await stream.run(proc, socket, REPEATS, arrivals=True)
    return closed + fixed


def launch(model, topology, mode, env):
    with tempfile.TemporaryDirectory(prefix="int8-http-") as tmp:
        folder = Path(tmp)
        socket = folder / "api.sock"
        log = folder / "server.log"
        cmd = command(model, socket, topology, mode)
        try:
            with log.open("xb") as output:
                start = perf_counter()
                with subprocess.Popen(
                    cmd, stdout=output, stderr=subprocess.STDOUT, env=dict(env, OQ_STREAM_EVIDENCE=str(folder))
                ) as server:
                    try:
                        trials = asyncio.run(workload(server, socket))
                        end = perf_counter()
                        if server.poll() is not None:
                            raise RuntimeError("server exited early")
                    finally:
                        if server.poll() is None:
                            server.terminate()
                        try:
                            server.wait(120)
                        except subprocess.TimeoutExpired:
                            server.kill()
                            server.wait()
                            raise
            if server.returncode not in (0, -15):
                raise RuntimeError(f"server shutdown {server.returncode}")

            def reports(prefix):
                return [json.loads((folder / f"{prefix}-{rank}.json").read_bytes()) for rank in range(2)]

            lines = log.read_text(errors="replace").splitlines()
            summaries = [json.loads(line.split(" OQ_SUMMARY ")[1]) for line in lines if " OQ_SUMMARY " in line]
            return dict(
                mode=mode,
                argv=["MODEL" if x == str(model) else "SOCKET" if x == str(socket) else x for x in cmd],
                pid=server.pid,
                start=start,
                end=end,
                stop=perf_counter(),
                shutdown=server.returncode,
                workers=reports("rank"),
                replays=reports("decode"),
                summaries=summaries,
                trials=trials,
                preemption_warnings=sum("preempted" in line.lower() and "WARNING" in line for line in lines),
            )
        except Exception:
            lines = log.read_text(errors="replace").splitlines()
            print("\n".join([line for line in lines if "Error:" in line][:6] + lines[-25:]), flush=True)
            raise


def run(model, topology, out):
    from tools.profiling.bench_load_hif8 import check_memory, sealed_status, stage
    from tools.profiling.bench_load_mxfp8 import shards

    cards = check_cards(topology, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    check_memory(3 * sum(f.stat().st_size for f in shards(model)))
    out.mkdir(mode=0o700)
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HCCL_OP_EXPANSION_MODE="AIV",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
    )
    env.pop("VLLM_RELOAD_MODE", None)
    with tempfile.TemporaryDirectory(prefix="oq-int8-") as tmp, ExitStack() as stack:
        stamp = source_stamp(model)
        paths = {"online": Path(tmp) / "source", "offline": Path(tmp) / "offline"}
        source = stage(model, paths["online"], stack)
        reference = stage_reference(model, paths["offline"], stack, source, False)
        if source_stamp(model) != stamp:
            raise ValueError("source changed")
        for mode, meta in (("online", source), ("offline", reference)):
            meta["status"] = sealed_status(paths[mode])
        manifest = dict(
            topology=topology, cards=cards, online=source, offline=reference, cpus=sorted(os.sched_getaffinity(0))
        )
        with (out / "manifest.json").open("x") as f:
            json.dump(manifest, f, allow_nan=False)
        for i, mode in enumerate(ORDER, 1):
            if i > 1:
                time.sleep(10)
            for card in cards:
                status = subprocess.check_output(
                    ["npu-smi", "info", "-t", "proc-mem", "-i", card], text=True, timeout=15
                )
                if "No process in device" not in status:
                    raise RuntimeError(f"card {card} is in use")
            print("START", topology, i, mode, flush=True)
            row = launch(paths[mode], topology, mode, env)
            with (out / f"run-{i}.json").open("x") as f:
                json.dump(row, f, allow_nan=False)
            print("DONE", topology, i, mode, len(row["trials"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("topology", choices=("tp2", "ep2"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    run(args.model, args.topology, args.out)
