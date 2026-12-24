# SPDX-License-Identifier: Apache-2.0
"""Repeatable open-loop arrivals for the Qwen3-8B TP2 streaming benchmark."""

import argparse
import asyncio
import json
import math
import re
import statistics
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_stream_mxfp8 import digest, make_body, stream

# Count, burst size, time between bursts in seconds. No completion-dependent gate.
PLANS = {"steady": (48, 1, 1 / 8), "burst": (64, 8, 0.650), "pressure": (120, 1, 1 / 48)}
SIZES = [1, 2, 4, 8]


def arrivals(case):
    count, burst, interval = PLANS[case]
    return [(i // burst) * interval for i in range(count)]


async def sent(session, ctx, params):
    # Use the client body callback as a dispatch timestamp, not server receipt.
    if ctx.trace_request_ctx is not None and params.chunk:
        ctx.trace_request_ctx.setdefault("body", perf_counter())


async def measure(session, case, repeat):
    offsets = arrivals(case) if repeat else [0.0] * 8
    bodies = [make_body(i + repeat * 1000, 128, 64) for i in range(len(offsets))]

    async def one(i):
        await asyncio.sleep(max(0, begin + offsets[i] - perf_counter()))
        ctx = {}
        start = perf_counter()
        async with session.post("http://localhost/v1/completions", json=bodies[i], trace_request_ctx=ctx) as response:
            if response.status != 200:
                raise RuntimeError((await response.text())[:350])
            result = await stream(response.content, bodies[i], start)
        result["start"] -= begin
        result.update(target=offsets[i], body=ctx["body"] - begin)
        return result

    begin = perf_counter() + 0.03
    rows = await asyncio.gather(*(one(i) for i in range(len(offsets))))
    return dict(
        case=case,
        repeat=repeat,
        duration=perf_counter() - begin,
        requests=rows,
        inputs=digest([b["prompt"] for b in bodies]),
    )


def percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def summarize(trial):
    case = trial["case"]
    offsets = arrivals(case)
    rows = trial["requests"]
    duration = trial["duration"]
    n = len(offsets)
    expected = digest([make_body(i + trial["repeat"] * 1000, 128, 64)["prompt"] for i in range(n)])
    if trial["inputs"] != expected or len(rows) != n or not 0 < duration < math.inf:
        raise ValueError("Incomplete arrival window or changed inputs")
    events = []
    for offset, r in zip(offsets, rows, strict=True):
        if (
            r["target"] != offset
            or not offset - 0.002 <= r["start"] <= r["body"] <= r["start"] + r["ttft"]
            or not 0 < r["ttft"] < r["latency"]
            or not 0 < r["tpot"] <= r["latency"]
            or not r["ttft"] + r["tpot"] * 63 <= r["latency"] + 1e-6
            or not r["start"] + r["latency"] <= duration + 1e-6
            or r["prompt"] != 128
            or r["output"] != 64
            or not re.fullmatch("[0-9a-f]{64}", r["tokens"])
        ):
            raise ValueError("Invalid request or dispatch timing")
        events.extend([(r["start"], 1), (r["start"] + r["latency"], -1)])
    peak = active = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    result = dict(count=n, peak=peak, tps=n * 64 / duration, duration=duration, drain=duration - offsets[-1])
    for key in ("ttft", "tpot", "latency", "dispatch"):
        values = [1000 * (r["body"] - r["target"] if key == "dispatch" else r[key]) for r in rows]
        result[key + "_median_ms"] = statistics.median(values)
        result[key + "_p95_ms"] = percentile(values, 0.95)
        result[key + "_p99_ms"] = percentile(values, 0.99)
    return result


def compare(offline, online):
    expected = [(case, i) for i in range(1, 4) for case in PLANS]
    for r, source in ((offline, "offline"), (online, "online")):
        if (
            r["source"] != source
            or r["shutdown"] not in (0, -15)
            or r["tp"] != 2
            or r["capture"] != SIZES
            or not r["cpus"]
            or [(t["case"], t["repeat"]) for t in r["trials"]] != expected
        ):
            raise ValueError("Invalid TP2 run or window order")
        ids = r["card"].split(",")
        if len(ids) != 2 or not all(i.isdecimal() for i in ids) or int(ids[0]) >= int(ids[1]):
            raise ValueError("Expected two ordered devices")
    if any(offline[k] != online[k] for k in ("card", "cpus")):
        raise ValueError("Device or CPU affinity mismatch")
    result = []
    for ref, run in zip(offline["trials"], online["trials"], strict=True):
        left, right = summarize(ref), summarize(run)
        pairs = list(zip(ref["requests"], run["requests"], strict=True))
        skew = [1000 * abs(a["body"] - b["body"]) for a, b in pairs]
        result.append(
            dict(
                case=run["case"],
                repeat=run["repeat"],
                offline=left,
                online=right,
                ratio=right["tps"] / left["tps"],
                equal=sum(a["tokens"] == b["tokens"] for a, b in pairs),
                dispatch_delta_p95_ms=percentile(skew, 0.95),
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("offline", type=Path)
    p.add_argument("online", type=Path)
    args = p.parse_args()
    print(
        json.dumps(compare(*(json.loads(f.read_text(encoding="utf-8")) for f in (args.offline, args.online))), indent=2)
    )
