# SPDX-License-Identifier: Apache-2.0
"""Interleave closed-loop and fixed-arrival HTTP windows on two private joint Qwen3-8B services."""

import argparse
import asyncio
import json
import os
import subprocess
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling import arrival_mxfp8 as arrival
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.bench_stream_hif8 import CASES, SIZES
from tools.profiling.bench_stream_int8 import ORDER, REPEATS
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.verify_online_lm_head import head_recipe

SCENARIOS = (*CASES, *arrival.PLANS)


def command(model, socket, scheme, mode):
    if scheme not in ("int8", "mxfp8") or mode not in ORDER:
        raise ValueError("unknown joint checkpoint")
    cmd = [
        "vllm",
        "serve",
        str(model),
        "--uds",
        str(socket),
        "--served-model-name",
        "qwen3",
        "--worker-cls",
        "tools.profiling.joint_stream_worker.JointStreamWorker",
        "--tensor-parallel-size",
        "1",
        "--no-enable-prefix-caching",
        "--seed",
        "42",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8448",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "8448",
        "--kv-cache-memory-bytes",
        str(8 * 1024**3),
        "--gpu-memory-utilization",
        "0.35",
        "--shutdown-timeout",
        "30",
        "--compilation-config",
        json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES)),
    ]
    if mode == "online":
        cmd.extend(["--load-format", "ascend_online", "--quantization-config", json.dumps(head_recipe(scheme, True))])
    elif scheme == "int8":
        cmd.extend(["--quantization", "ascend"])
    return cmd


def schedule():
    # Swap the order of the two matched pairs to balance the early and late windows.
    for repeat in range(1, REPEATS + 1):
        cases = SCENARIOS[::-1] if repeat % 2 == 0 else SCENARIOS
        for i, case in enumerate(cases):
            for index in (0, 1, 2, 3) if (repeat + i) % 2 else (2, 3, 0, 1):
                yield repeat, case, index, ORDER[index]


def stop(server):
    if server.poll() is None:
        server.terminate()
    try:
        server.wait(120)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
        raise


def read(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


async def start(stack, args, mode):
    model = args.model if mode == "online" else args.offline
    root = args.directory.resolve() / mode
    root.mkdir(mode=0o700)
    socket = root / "api.sock"
    (root / "source.json").write_text(json.dumps(dict(scheme=args.scheme, mode=mode)))
    env = dict(
        os.environ,
        OQ_STREAM_EVIDENCE=str(root),
        VLLM_CACHE_ROOT=str(root / "cache"),
        TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
    )
    out = stack.enter_context((root / "server.log").open("xb"))
    before = perf_counter()
    child = subprocess.Popen(
        command(model.resolve(), socket, args.scheme, mode), stdout=out, stderr=subprocess.STDOUT, env=env
    )
    stack.callback(stop, child)
    old = read(root, "source")
    print("START", mode, child.pid, flush=True)
    await stream.run(child, socket, 0, cases=CASES, fresh_connections=True)
    await stream.run(child, socket, 0, arrivals=True)
    meta = dict(
        **old,
        pid=child.pid,
        worker=read(root, "worker"),
        decode=read(root, "decode"),
        start=before,
        ready=perf_counter(),
        command=command("MODEL", "SOCKET", args.scheme, mode),
    )
    return child, socket, meta


async def run(args):
    import aiohttp

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or args.model.name != "Qwen3-8B" or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise ValueError("expected Qwen3-8B on one idle card with spawn")
    args.directory.mkdir(mode=0o700)
    children = {}
    clients = {}
    reports = {}
    rows = []
    order = ("online", "offline") if args.first == "online" else ("offline", "online")
    async with AsyncExitStack() as stack:
        for mode in order:
            child, socket, meta = await start(stack, args, mode)
            children[mode] = child
            reports[mode] = meta
            trace = aiohttp.TraceConfig()
            trace.on_request_chunk_sent.append(arrival.sent)
            connector = aiohttp.UnixConnector(path=str(socket), force_close=True, limit=0)
            clients[mode] = await stack.enter_async_context(
                aiohttp.ClientSession(
                    connector=connector, trace_configs=[trace], timeout=aiohttp.ClientTimeout(total=120)
                )
            )
        a, b = [weights(reports[m]["worker"]["audit"], args.scheme, m) for m in order]
        if a != b:
            raise ValueError("different parameter snapshots")
        # Warm both again after the second service is ready.
        for mode in order:
            await stream.measure(clients[mode], "low1", 0, warm=True, cases=CASES)
        for repeat, case, index, mode in schedule():
            start_at = perf_counter()
            if case in arrival.PLANS:
                trial = await arrival.measure(clients[mode], case, repeat)
                arrival.summarize(trial)
            else:
                trial = await stream.measure(clients[mode], case, repeat, cases=CASES)
                stream.summarize(trial, cases=CASES)
            rows.append(dict(index=index, mode=mode, trial=trial, start=start_at, end=perf_counter()))
            print("WINDOW", repeat, case, index, mode, round(trial["duration"], 3), flush=True)
        if any(c.poll() is not None for c in children.values()):
            raise RuntimeError("service stopped early")
        end_at = perf_counter()
    for mode, meta in reports.items():
        lines = (args.directory / mode / "server.log").read_text(errors="replace").splitlines()
        meta.update(
            shutdown=children[mode].returncode,
            loads=[json.loads(line.split(" OQ_SUMMARY ")[1]) for line in lines if " OQ_SUMMARY " in line],
            preemptions=sum("preempted" in line.lower() and "WARNING" in line for line in lines),
        )
    record = dict(card=card, scheme=args.scheme, order=order, reports=reports, rows=rows, end=end_at)
    with (args.directory / "run.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
    print("PASS", args.scheme, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    p.add_argument("first", choices=("online", "offline"))
    p.add_argument("directory", type=Path)
    os.umask(0o077)
    asyncio.run(run(p.parse_args()))
