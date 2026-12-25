# SPDX-License-Identifier: Apache-2.0
"""Compare GLM HiF8 TTFT and throughput with two independent starts per path."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling.compare_glm5_drift import check_hash, scores
from tools.profiling.compare_glm5_graph import BATCHES
from tools.profiling.compare_glm5_hif8_pair import public_pair
from tools.profiling.probe_glm5_graph import short_plan

ORDER = ("offline", "online", "online", "offline")


def capacity_bound(record):
    """Lower bound for a non-offloaded deployment with the same per-device KV reservation."""
    ranks = record["ranks"]
    if len(ranks) != 4:
        raise ValueError("Expected four capacity records")
    kv = record["config"]["kv_cache_memory_bytes"]
    cap = max(r["capacity_bytes"] for r in ranks)
    if kv != 2 * 1024**3 or not kv < cap <= 96 * 1024**3:
        raise ValueError("Unexpected memory budget")
    sizes = [sum(row["bytes"] for row in rank["rows"]) for rank in ranks]
    if sizes != [76478939136] * 4 or any(size + kv > r["capacity_bytes"] for size, r in zip(sizes, ranks, strict=True)):
        raise ValueError("Inconsistent projection footprint")
    weight = sum(sizes)
    return dict(
        weight_bytes=weight,
        kv_per_device=kv,
        max_capacity=cap,
        deficit_without_kv=weight - 3 * cap,
        deficit_three=weight - 3 * (cap - kv),
        minimum=math.ceil(weight / (cap - kv)),
    )


def timing_rows(record):
    short = record["short"]
    if short["inputs"] != {str(b): record["bench"][str(b)]["inputs"] for b in BATCHES}:
        raise ValueError("Different short prompts")
    if [(s["cycle"], s["batch"], s["steps"]) for s in short["samples"]] != list(short_plan()):
        raise ValueError("Unexpected rotation")
    for b in BATCHES:
        long = record["bench"][str(b)]["samples"]
        if len(long) != 9:
            raise ValueError("Missing throughput trial")
        for steps in (1, 16, 128):
            samples = long if steps == 128 else [s for s in short["samples"] if s["batch"] == b and s["steps"] == steps]
            for sample in samples:
                check_hash(sample["digest"])
                if not 0 < sample["seconds"] < math.inf:
                    raise ValueError("Invalid trial time")
                for k in ("ttft", "queued", "prefill", "tpot"):
                    expected = 0 if steps == 1 and k == "tpot" else b
                    if len(sample[k]) != expected or any(
                        not math.isfinite(x) or x < 0 or (x == 0 and k != "queued") for x in sample[k]
                    ):
                        raise ValueError(f"Invalid {k} observations")
            yield b, steps, samples


def summarize(samples):
    measured = samples[2:]
    ret = {}
    for k in ("ttft", "queued", "prefill", "tpot"):
        if not measured[0][k]:
            continue
        centers = [median(s[k]) for s in measured]
        ret[k] = median(centers)
        if k == "ttft":
            ret["ttft_mad"] = median(abs(x - ret[k]) for x in centers)
    return ret


def compare_trials(a, b):
    rows = []
    for (batch, steps, left), (batch2, steps2, right) in zip(timing_rows(a), timing_rows(b), strict=True):
        if (batch, steps) != (batch2, steps2):
            raise ValueError("Different cases")
        x, y = map(summarize, (left, right))
        row = dict(
            batch=batch,
            steps=steps,
            measured=len(left) - 2,
            matches=sum(first["digest"] == second["digest"] for first, second in zip(left, right, strict=True)),
        )
        for key in x:
            row[key + "_offline"] = x[key]
            row[key + "_online"] = y[key]
            row[key + "_delta"] = y[key] - x[key]
        rows.append(row)
    return rows


def public_timing(records):
    if tuple(r["source"] for r in records) != ORDER or any(len(r["cards"]) != 4 for r in records):
        raise ValueError("Expected four TP4 starts in offline, online, online, offline order")
    end = 0
    for r in records:
        if not end < r["started_ns"] < r["finished_ns"]:
            raise ValueError("Unordered or overlapping starts")
        end = r["finished_ns"]
    a, b, c, d = records
    if a["checkpoint"] != d["checkpoint"]:
        raise ValueError("Different offline exports")
    caps = [capacity_bound(r) for r in records]
    if caps.count(caps[0]) != 4:
        raise ValueError("Different memory budgets")
    pairs = []
    for left, right in ((a, b), (d, c), (a, c), (d, b)):
        pair = public_pair(left, right)
        if pair["weights"]["different"]:
            raise ValueError("HiF8 digests differ across engines")
        pair["timing"] = compare_trials(left, right)
        pairs.append(pair)
    return dict(capacity=caps[0], pairs=pairs)


def analyze(records):
    result = public_timing(records)
    # Compare every pass directly to the first, including same-engine repeats.
    ref = records[0]["runs"][0]["gpqa"]
    result["gpqa"] = [scores(ref, run["gpqa"]) for rec in records for run in rec["runs"]]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, nargs=4, help="Offline A, online B, online C, offline D")
    args = p.parse_args()
    print(json.dumps(analyze([json.loads(f.read_bytes()) for f in args.records]), indent=2, allow_nan=False))
