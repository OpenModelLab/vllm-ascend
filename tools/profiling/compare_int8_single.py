# SPDX-License-Identifier: Apache-2.0
"""Check matched INT8 generation and split batch-one graph intervals into kernel and gap times."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from tools.profiling.bench_checkpoint_pair import settings
from tools.profiling.bench_int8_single import ROUNDS, SLOTS, STEPS, launch_order, schedule
from tools.profiling.compare_checkpoint_pair import p95
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.compare_joint_head_gpqa import is_hash
from tools.profiling.compare_tp2_mxfp8 import DURATION, FIELDS, OUTSIDE, START, time_us
from tools.profiling.eval_joint_head_gpqa import signature


def read_trace(path):
    files = list(path.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise ValueError("expected one kernel trace")
    keys = {}
    events = []
    graph_ids = set()
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mid = row["Model ID"].strip()
            graph = mid != OUTSIDE
            if graph:
                graph_ids.add(int(mid))
            key = ("graph" if graph else "outside", *(row[k].strip().strip('"') for k in FIELDS))
            index = keys.setdefault(key, len(keys))
            events.append((round(time_us(row, START) * 1000), round(time_us(row, DURATION) * 1000), index))
    if len(graph_ids) != 1 or not events:
        raise ValueError("missing or ambiguous graph")
    events.sort()
    start = events[0][0]
    return dict(keys=list(keys), events=[[t - start, d, i] for t, d, i in events])


def coverage(intervals, lo, hi):
    """Union of half-open kernel intervals, clipped to the measurement window."""
    total = 0
    cursor = lo
    for a, b in sorted(intervals):
        if a >= hi:
            break
        total += max(0, min(b, hi) - max(cursor, a))
        cursor = max(cursor, b)
    return total


def trace_stats(trace, steps=STEPS):
    keys = [tuple(x) for x in trace["keys"]]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(len(x) != len(FIELDS) + 1 or x[0] not in ("graph", "outside") for x in keys)
    ):
        raise ValueError("invalid kernel dictionary")
    graph = []
    outside = []
    counts = Counter()
    prev = -1
    for t, d, i in trace["events"]:
        if not (0 <= i < len(keys) and t >= prev and t >= 0 and d >= 0 and math.isfinite(t + d)):
            raise ValueError("invalid event time or kernel")
        key = keys[i]
        prev = t
        counts[key] += 1
        if key[0] == "graph":
            graph.append((t, t + d, key))
        else:
            outside.append((t, t + d))
    if not outside or not graph or len(graph) % steps:
        raise ValueError("incomplete graph trace")
    width = len(graph) // steps
    spans = []
    ref = None
    for offset in range(0, len(graph), width):
        chunk = graph[offset : offset + width]
        types = Counter(k for _, _, k in chunk)
        if sum(n for k, n in types.items() if k[1] == "QuantBatchMatmulV3") != 144 or ref is not None and ref != types:
            raise ValueError("different or truncated decoder passes")
        ref = types
        left = chunk[0][0]
        right = max(b for _, b, _ in chunk)
        if right <= left or spans and left < spans[-1][1]:
            raise ValueError("graph windows overlap")
        spans.append((left, right, coverage([(a, b) for a, b, _ in chunk], left, right)))
    intervals = []
    for (a, b, active), (c, _, _) in zip(spans, spans[1:]):
        aux = coverage(outside, b, c)
        intervals.append(
            dict(
                period_us=(c - a) / 1000,
                span_us=(b - a) / 1000,
                graph_busy_us=active / 1000,
                internal_gap_us=(b - a - active) / 1000,
                outside_busy_us=aux / 1000,
                between_gap_us=(c - b - aux) / 1000,
            )
        )
    return dict(graph=len(graph), outside=len(outside), counts=signature(sorted(counts.items())), intervals=intervals)


def validate_run(run):
    order = run["order"]
    if order != launch_order(order.index("online")) or not run["card"].isdecimal() or not is_hash(run["prompt"]):
        raise ValueError("invalid run")
    snapshots = set()
    profiles = set()
    for slot in SLOTS:
        m = run["meta"][slot]
        mode = "online" if slot == "online" else "offline"
        if m["config"] != settings("int8", mode) or m["stable"] != 145 or m["replay"] != {"1": 63}:
            raise ValueError("invalid settings or missing decode calls")
        audit = m["audit"]
        if 1 not in audit["captured"]:
            raise ValueError("missing batch-one graph")
        snapshots.add(signature(weights(audit, "int8", mode)))
        p = run["profile"][slot]
        if p["replay"] != {"1": STEPS} or not is_hash(p["output"]):
            raise ValueError("invalid profile")
        profiles.add(p["output"])
    if len(snapshots) != 1 or len(profiles) != 1:
        raise ValueError("different weights or profiled outputs")
    return snapshots.pop()


def blocks(run):
    rows = run["rows"]
    if len(rows) != ROUNDS * 18 or len(run["warm"]) != 21:
        raise ValueError("incomplete timing set")
    outputs = set(run["warm"])
    results = []
    for i in range(ROUNDS):
        times = {s: [] for s in SLOTS}
        for j, group in enumerate(schedule(i)):
            for pos, s in enumerate(group):
                r = rows[i * 18 + j * 3 + pos]
                if (r["block"], r["group"], r["pos"], r["slot"]) != (i, j, pos, s):
                    raise ValueError("unbalanced order")
                if (
                    len(r["ttft"]) != 1
                    or len(r["tpot"]) != 1
                    or not all(math.isfinite(t) and t > 0 for t in [r["elapsed"], *r["ttft"], *r["tpot"]])
                ):
                    raise ValueError("invalid single-request latency")
                times[s].append(r["elapsed"])
                outputs.add(r["output"])
        a, o, b = (sum(times[s]) for s in SLOTS)
        results.append(
            dict(
                block=i,
                a_s=a,
                online_s=o,
                b_s=b,
                online_a=a / o,
                online_b=b / o,
                a_b=b / a,
                ratio=(a + b) / (2 * o),
                baseline_spread=max(a, b) / min(a, b) - 1,
            )
        )
    if len(outputs) != 1 or not is_hash(next(iter(outputs))):
        raise ValueError("different output tokens")
    return results


def leave_one_out(paired):
    """Report sensitivity to any one full round, never remove data from the primary result."""
    ref = sum((p["a_s"] + p["b_s"]) / 2 for p in paired)
    online = sum(p["online_s"] for p in paired)
    return [(ref - (p["a_s"] + p["b_s"]) / 2) / (online - p["online_s"]) for p in paired]


def analyze(run):
    snap = validate_run(run)
    paired = blocks(run)
    traces = {k: trace_stats(run["traces"][k]) for k in SLOTS}
    slots = {}
    for s in SLOTS:
        rows = [r for r in run["rows"] if r["slot"] == s]
        ttft = [r["ttft"][0] for r in rows]
        tpot = [r["tpot"][0] for r in rows]
        times = [1000 * r["elapsed"] for r in rows]
        slots[s] = dict(
            mean_ms=mean(times),
            median_ms=median(times),
            p95_ms=p95(times),
            tps=64000 / mean(times),
            ttft_ms=mean(ttft),
            tpot_ms=mean(tpot),
            ttft_p95_ms=p95(ttft),
            tpot_p95_ms=p95(tpot),
        )
    a, o, b = (slots[s]["mean_ms"] for s in SLOTS)
    ratios = [p["ratio"] for p in paired]
    sensitivity = leave_one_out(paired)
    for p, value in zip(paired, sensitivity, strict=True):
        p["ratio_without_block"] = value
    summary = dict(
        card=run["card"],
        position=run["order"].index("online") + 1,
        snapshot=snap,
        prompt=run["prompt"],
        output=run["warm"][0],
        online_a=a / o,
        online_b=b / o,
        a_b=b / a,
        ratio=(a + b) / (2 * o),
        median_ratio=median(ratios),
        loo_min=min(sensitivity),
        loo_max=max(sensitivity),
        below98=sum(v < 0.98 for v in ratios),
        baseline_spread=median([p["baseline_spread"] for p in paired]),
        slower_both=sum(p["online_s"] > max(p["a_s"], p["b_s"]) for p in paired),
        equal_counts=len({t["counts"] for t in traces.values()}) == 1,
    )
    return dict(summary=summary, blocks=paired, slots=slots, traces=traces)


def collect(root):
    data = json.loads((root / "timing.json").read_bytes())
    data["profile"] = json.loads((root / "profile.json").read_bytes())
    data["traces"] = {s: read_trace(root / s) for s in SLOTS}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = collect(args.directory)
    result = analyze(data)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(run=data, result=result), f, allow_nan=False)
    print(result["summary"])
