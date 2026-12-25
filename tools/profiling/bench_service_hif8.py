# SPDX-License-Identifier: Apache-2.0
"""Time private vllm serve launches and the first real streamed completion on one A5."""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_load_hif8 import ORDER, config, disk_identity, offline_copy, stage
from tools.profiling.bench_load_mxfp8 import GIB, guard, residency, shards
from tools.profiling.export_glm5_hif8 import check_memory

NAME = "qwen-oq"
PROMPT = "The capital of France is"
SIZES = [1, 2]


def process_start(stat, ticks, boot_time, counter):
    """Map Linux /proc/self/stat field 22 to the service's monotonic clock."""
    # The executable name may contain spaces or closing parentheses.
    fields = stat.rsplit(")", 1)[1].split()
    birth_ticks = int(fields[19])
    if not 0 < birth_ticks <= boot_time * ticks:
        raise ValueError("Invalid process creation timestamp")
    return counter - (boot_time - birth_ticks / ticks)


def command(model, socket, mode, moe, *, sizes=SIZES, worker="ServiceHiF8Worker", **overrides):
    cfg = config(mode, moe, cold=True)
    cfg.update(overrides)
    cmd = [
        "vllm",
        "serve",
        str(model),
        "--uds",
        str(socket),
        "--served-model-name",
        NAME,
        "--worker-cls",
        "tools.profiling.load_interval_worker." + worker,
        "--compilation-config",
        json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes)),
        "--no-enable-prefix-caching",
        "--shutdown-timeout",
        "30",
    ]
    for key in (
        "dtype",
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "gpu_memory_utilization",
        "kv_cache_memory_bytes",
        "safetensors_load_strategy",
        "tensor_parallel_size",
        "seed",
        "load_format",
        "quantization",
        "quantization_config",
    ):
        if key in cfg:
            value = cfg[key]
            cmd.extend(["--" + key.replace("_", "-"), json.dumps(value) if isinstance(value, dict) else str(value)])
    if moe:
        cmd.append("--language-model-only")
    return cmd


async def client(server, socket, start):
    import aiohttp

    connector = aiohttp.UnixConnector(path=str(socket))
    url = "http://localhost"
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        previous = 0
        async with asyncio.timeout(750):
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"server stopped before health check: {server.returncode}")
                attempt = perf_counter() - start
                try:
                    async with session.get(url + "/health") as answer:
                        if answer.status == 200:
                            ready = perf_counter() - start
                            break
                except aiohttp.ClientConnectionError:
                    pass
                previous = attempt
                await asyncio.sleep(0.05)
        async with session.get(url + "/v1/models") as answer:
            answer.raise_for_status()
            if NAME not in [entry["id"] for entry in (await answer.json())["data"]]:
                raise ValueError("Wrong served model")
        payload = dict(
            model=NAME,
            prompt=PROMPT,
            max_tokens=8,
            temperature=0,
            ignore_eos=True,
            stream=True,
            return_token_ids=True,
            stream_options=dict(include_usage=True),
        )
        send = perf_counter()
        async with session.post(url + "/v1/completions", json=payload) as answer:
            if answer.status != 200:
                raise RuntimeError((await answer.text())[:400])
            return dict(
                previous_s=previous, ready_s=ready, send_s=send - start, **await completion(answer.content, send)
            )


async def completion(lines, send):
    first = usage = finish = None
    tokens = []
    async for line in lines:
        if not line.strip():
            continue
        if not line.startswith(b"data: "):
            raise ValueError("Unexpected stream framing")
        value = line[6:].strip()
        if value == b"[DONE]":
            break
        chunk = json.loads(value)
        if "error" in chunk:
            raise ValueError("Completion failed")
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk["choices"]:
            (choice,) = chunk["choices"]
            if choice.get("token_ids"):
                if first is None:
                    first = perf_counter() - send
                tokens.extend(choice["token_ids"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    else:
        raise ValueError("Incomplete event stream")
    if not usage or usage["completion_tokens"] != 8 or len(tokens) != 8 or finish != "length":
        raise ValueError("Invalid first completion")
    return dict(tokens=tokens, ttft_s=first, request_s=perf_counter() - send)


def launch(model, mode, moe):
    return launch_service(model, mode, moe, command, client)


def launch_service(model, mode, moe, build_command, workload):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        socket = path / "server.sock"
        cmd = build_command(model, socket, mode, moe)
        log = path / "server.log"
        try:
            with log.open("xb") as output:
                start = perf_counter()
                with subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT) as proc:
                    try:
                        response = asyncio.run(workload(proc, socket, start))
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                        try:
                            proc.wait(timeout=100)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                            raise
            if proc.returncode not in (0, -15):
                raise RuntimeError(f"unexpected shutdown {proc.returncode}")
            lines = log.read_text(errors="replace").splitlines()

            def events(key):
                return [json.loads(line.split(key + " ", 1)[1]) for line in lines if key + " " in line]

            (worker,) = events("OQ_HTTP_WORKER")
            (replay,) = events("OQ_HTTP_REPLAY")
            summaries = events("OQ_SUMMARY")
            return dict(
                argv=["MODEL" if arg == str(model) else "SOCKET" if arg == str(socket) else arg for arg in cmd],
                server_pid=proc.pid,
                start=start,
                shutdown=proc.returncode,
                response=response,
                worker=worker,
                replay=replay,
                summaries=summaries,
            )
        except Exception:
            print("\\n".join(log.read_text(errors="replace").splitlines()[-32:]), flush=True)
            raise


def schedule():
    for i, order in enumerate(ORDER, 1):
        for mode in order:
            for cache in ("cold", "warm") if i % 2 else ("warm", "cold"):
                yield i, mode, cache


def run(args):
    size = sum(f.stat().st_size for f in shards(args.model))
    if not ((66 if args.moe else 15) * GIB < size < (68 if args.moe else 16) * GIB):
        raise ValueError("Expected Qwen3-8B or Qwen3.5-35B-A3B BF16")
    if not args.scratch.is_dir() or args.scratch.resolve().is_relative_to(args.model.resolve()):
        raise ValueError("Use a separate scratch filesystem or directory")
    check_memory(3 * size)
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    journal = args.output.with_suffix(".jsonl")
    if args.output.suffix != ".json" or args.output.exists() or journal.exists():
        raise ValueError("Choose a new JSON output")
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.scratch, prefix="oq-serve-")))
        guard(root, 2 * size, idle_timeout=600)
        meta = {"source": stage(args.model, root / "source", stack, disk=True)}
        print("STAGED", size, flush=True)
        if not args.smoke:
            guard(root, idle_timeout=600)
            meta["offline"] = offline_copy(root / "source", args.moe, root / "offline", stack, disk=True)
        ids = {k: disk_identity(root, root / k) for k in meta}
        plan = [(1, "online", "cold")] if args.smoke else list(schedule())
        result = dict(meta=meta, identities=ids, card=card, moe=args.moe, smoke=args.smoke, startup_version=2)
        rows = []
        with journal.open("x") as journal_out:
            print(json.dumps(result), file=journal_out, flush=True)
            for number, mode, cache in plan:
                key = "offline" if mode == "offline" else "source"
                model = root / key
                guard(root, idle_timeout=900)
                if disk_identity(root, model, evict=cache == "cold") != ids[key]:
                    raise ValueError("Changed staged weights")
                if cache == "warm":
                    residency(model, refill=True)
                print("START", number, mode, cache, flush=True)
                row = dict(round=number, mode=mode, cache=cache, **launch(model, mode, args.moe))
                print(json.dumps(row, allow_nan=False), file=journal_out, flush=True)
                rows.append(row)
                print("TRIAL", number, mode, cache, row["response"]["ready_s"], flush=True)
        if any(disk_identity(root, root / k) != ids[k] for k in meta):
            raise ValueError("Changed files after loading")
        result["rows"] = rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--moe", action="store_true")
    args = parser.parse_args()
    data = run(args)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
