# SPDX-License-Identifier: Apache-2.0
"""Stream fixed-length OpenAI completions against a private local vLLM server on one or two A5 NPUs."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

CASES = {
    # Prompt, output, concurrency, offered requests/s (0 = closed loop), samples.
    "short8": (128, 64, 8, 0, 96),
    "short32": (128, 64, 32, 0, 192),
    "long8": (1024, 64, 8, 0, 64),
    "paced": (128, 64, 8, 8, 64),
}


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def make_body(i, prompt, output):
    rng = random.Random(20261224 + i)
    return dict(
        model="qwen3",
        prompt=[rng.randrange(1000, 30000) for _ in range(prompt)],
        max_tokens=output,
        ignore_eos=True,
        temperature=0,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
    )


async def stream(lines, body, start):
    first = last = usage = finish = prompt = None
    ids = []
    async for line in lines:
        if not line.strip():
            continue
        if not line.startswith(b"data: "):
            raise ValueError("unexpected server-sent event")
        data = line[6:].strip()
        if data == b"[DONE]":
            break
        part = json.loads(data)
        if "error" in part:
            raise RuntimeError(part["error"])
        if part.get("usage"):
            usage = part["usage"]
        if not part["choices"]:
            continue
        (choice,) = part["choices"]
        if choice.get("prompt_token_ids") is not None:
            prompt = choice["prompt_token_ids"]
        if choice.get("token_ids"):
            last = perf_counter()
            if first is None:
                first = last
            ids.extend(choice["token_ids"])
        if choice.get("finish_reason"):
            finish = choice["finish_reason"]
    else:
        raise ValueError("missing terminal event")
    end = perf_counter()
    if (
        not usage
        or usage["prompt_tokens"] != len(body["prompt"])
        or usage["completion_tokens"] != len(ids)
        or len(ids) != body["max_tokens"]
        or finish != "length"
        or prompt != body["prompt"]
    ):
        raise ValueError(
            f"invalid completion {usage} generated={len(ids)} finish={finish} prompt_equal={prompt == body['prompt']}"
        )
    return dict(
        start=start,
        ttft=first - start,
        tpot=(last - first) / (len(ids) - 1),
        latency=end - start,
        output=len(ids),
        prompt=usage["prompt_tokens"],
        tokens=digest(ids),
    )


async def measure(session, case, repeat, *, warm=False, cases=CASES, model="qwen3"):
    prompt, output, width, rate, n = cases[case]
    if warm:
        rate, n = 0, width
    bodies = [make_body(i + repeat * 1000, prompt, output) for i in range(n)]
    for body in bodies:
        body["model"] = model
    gate = asyncio.Semaphore(width)

    async def one(i):
        if rate:
            await asyncio.sleep(max(0, begin + i / rate - perf_counter()))
        async with gate:
            start = perf_counter()
            async with session.post("http://localhost/v1/completions", json=bodies[i]) as response:
                if response.status != 200:
                    raise RuntimeError((await response.text())[:350])
                result = await stream(response.content, bodies[i], start)
            result["start"] -= begin
            return result

    begin = perf_counter()
    rows = await asyncio.gather(*(one(i) for i in range(n)))
    elapsed = perf_counter() - begin
    return dict(case=case, repeat=repeat, duration=elapsed, requests=rows, inputs=digest([b["prompt"] for b in bodies]))


def summarize(trial, *, cases=CASES):
    prompt, output, width, rate, n = cases[trial["case"]]
    rows = trial["requests"]
    duration = trial["duration"]
    if len(rows) != n or not 0 < duration < math.inf:
        raise ValueError("incomplete window")
    events = []
    for r in rows:
        if (
            r["output"] != output
            or r["prompt"] != prompt
            or not 0 <= r["start"] < duration
            or not 0 < r["ttft"] <= r["latency"] <= duration
            or not 0 < r["tpot"] < duration
            or r["ttft"] + r["tpot"] * (output - 1) > r["latency"] + 1e-6
            or not r["start"] + r["latency"] <= duration + 1e-6
        ):
            raise ValueError("inconsistent request record")
        events.extend([(r["start"], 1), (r["start"] + r["latency"], -1)])
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    if peak > width or (not rate and peak != width):
        raise ValueError("concurrency did not match workload")
    if rate and any(row["start"] + 0.002 < i / rate for i, row in enumerate(rows)):
        raise ValueError("request ahead of schedule")
    stats = dict(
        prompt=prompt,
        output=output,
        concurrency=width,
        rate=rate,
        peak=peak,
        count=n,
        duration=duration,
        rps=n / duration,
        tps=n * output / duration,
    )
    for key in ("ttft", "tpot", "latency"):
        values = sorted(r[key] * 1000 for r in rows)
        stats[key + "_median_ms"] = statistics.median(values)
        for q in (95, 99):
            stats[f"{key}_p{q}_ms"] = values[math.ceil(n * q / 100) - 1]
    return stats


def compare(reports, *, cases=CASES):
    """Pair two online/offline runs in reverse order and retain a floating-point baseline."""
    sequence = ["online", "offline", "offline", "online", "bf16"]
    if len(reports) != len(sequence) or len({r["card"] for r in reports}) != 1:
        raise ValueError("expected five runs on the same card")
    expected = [(case, i) for i in range(1, 4) for case in cases]
    for source, r in zip(sequence, reports, strict=True):
        if r["source"] != source or r["shutdown"] not in (0, -15):
            raise ValueError("wrong recipe or shutdown")
        if [(t["case"], t["repeat"]) for t in r["trials"]] != expected:
            raise ValueError("missing or reordered measurements")
    windows = []
    for group in zip(*(r["trials"] for r in reports), strict=True):
        case = group[0]["case"]
        repeat = group[0]["repeat"]
        prompt, out, _, _, n = cases[case]
        inputs = digest([make_body(i + repeat * 1000, prompt, out)["prompt"] for i in range(n)])
        if any(t["inputs"] != inputs for t in group):
            raise ValueError("different input sequence")
        stats = [summarize(t, cases=cases) for t in group]
        for i, (online, offline) in enumerate([(0, 1), (3, 2)], 1):
            pairs = zip(group[online]["requests"], group[offline]["requests"], strict=True)
            same = sum(left["tokens"] == right["tokens"] for left, right in pairs)
            windows.append(
                dict(
                    case=case,
                    repeat=repeat,
                    pair=i,
                    online=stats[online],
                    offline=stats[offline],
                    bf16=stats[4],
                    ratio=stats[online]["tps"] / stats[offline]["tps"],
                    same=same,
                )
            )
    return windows


async def run(shell, path, repeats, *, arrivals=False, cases=CASES, model="qwen3", fresh_connections=False):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=120)
    options = {}
    if arrivals:
        from tools.profiling import arrival_mxfp8 as replay

        trace = aiohttp.TraceConfig()
        trace.on_request_chunk_sent.append(replay.sent)
        options["trace_configs"] = [trace]
    # A pressure window can leave many idle UDS connections past server keepalive.
    # Use a fresh connection per request; never retry a POST on a stale socket.
    connector = aiohttp.UnixConnector(
        path=str(path), limit=0 if arrivals else 100, force_close=arrivals or fresh_connections
    )
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, **options) as session:
        async with asyncio.timeout(450):
            while True:
                if shell.poll() is not None:
                    raise RuntimeError(f"server exited before ready {shell.returncode}")
                try:
                    async with session.get("http://localhost/health") as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientConnectionError:
                    pass
                await asyncio.sleep(1)
        print("READY", flush=True)
        if arrivals:
            for _ in range(2):
                await replay.measure(session, "burst", 0)
            trials = []
            for i in range(1, repeats + 1):
                for case in replay.PLANS:
                    trial = await replay.measure(session, case, i)
                    print("WINDOW", case, i, replay.summarize(trial), flush=True)
                    trials.append(trial)
            return trials
        for case in cases:
            await measure(session, case, 0, warm=True, cases=cases, model=model)
            print("WARM", case, flush=True)
        trials = []
        for i in range(1, repeats + 1):
            for case in cases:
                trial = await measure(session, case, i, cases=cases, model=model)
                print("WINDOW", case, i, summarize(trial, cases=cases), flush=True)
                trials.append(trial)
        return trials


def main(args):
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    tp = 2 if args.tp2_arrivals else 1
    ids = card.split(",")
    if len(ids) != tp or not all(x.isdecimal() for x in ids) or (tp == 2 and int(ids[0]) >= int(ids[1])):
        raise ValueError("Expose the required number of devices in ascending order")
    if args.output.exists() or args.repeats < 1 or (tp == 2 and (args.repeats != 3 or args.source == "bf16")):
        raise ValueError("Need a new file and positive repeats, with three repeats and MXFP8 for TP2")
    sizes = [1, 2, 4, 8] if tp == 2 else [1, 2, 4, 8, 16, 24, 32]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "vllm.sock"
        cmd = [
            "vllm",
            "serve",
            str(args.model),
            "--served-model-name",
            "qwen3",
            "--uds",
            str(path),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "512" if tp == 2 else "2048",
            "--max-num-seqs",
            "8" if tp == 2 else "32",
            "--max-num-batched-tokens",
            "1024" if tp == 2 else "4096",
            "--kv-cache-memory-bytes",
            str((1 if tp == 2 else 4) * 1024**3),
            "--gpu-memory-utilization",
            "0.45",
            "--no-enable-prefix-caching",
            "--seed",
            "42",
            "--compilation-config",
            json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": sizes}),
        ]
        if tp == 2:
            cmd.extend(["--tensor-parallel-size", "2", "--shutdown-timeout", "30"])
        if args.source == "online":
            cmd.extend(["--quantization-config", json.dumps({"linear": "mxfp8"})])
        config = json.loads((args.model / "config.json").read_text())
        if (
            config["model_type"] != "qwen3"
            or config["num_hidden_layers"] != 36
            or (config.get("quantization_config") or {}).get("quant_method")
            != ("mxfp8" if args.source == "offline" else None)
        ):
            raise ValueError("wrong Qwen3 model or checkpoint format")
        with subprocess.Popen(cmd) as server:
            try:
                trials = asyncio.run(run(server, path, args.repeats, arrivals=tp == 2))
            finally:
                if server.poll() is None:
                    server.terminate()
                try:
                    server.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise
        if server.returncode not in (0, -15):
            raise RuntimeError(f"unexpected shutdown {server.returncode}")
    with args.output.open("x") as f:
        json.dump(
            dict(
                card=card,
                source=args.source,
                trials=trials,
                shutdown=server.returncode,
                tp=tp,
                capture=sizes,
                cpus=sorted(os.sched_getaffinity(0)),
            ),
            f,
            allow_nan=False,
        )
    print("PASS", args.output.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", choices=("online", "offline", "bf16"))
    p.add_argument("output", type=Path)
    p.add_argument("--tp2-arrivals", action="store_true", help="Replay fixed open-loop arrivals on two A5 devices")
    p.add_argument("--repeats", type=int, default=3)
    main(p.parse_args())
