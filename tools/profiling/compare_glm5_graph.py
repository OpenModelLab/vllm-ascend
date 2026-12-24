# SPDX-License-Identifier: Apache-2.0
"""Check GLM-5.3-Flash TP4/EP4 graph execution and compare matched FP8 loader trials."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

from tools.profiling.compare_glm5_block_fp8 import compare

BATCHES = (1, 2, 4, 8)


def check_replays(record, graph, *, parameters=498, world=4):
    for field in ("before", "after"):
        snapshots = sorted(record[field], key=lambda x: x["rank"])
        if [r["rank"] for r in snapshots] != list(range(world)) or any(
            r["count"] != parameters or not 0 < r["peak"] < 96 * 2**30 for r in snapshots
        ):
            raise ValueError("Parameter stability audit missing or invalid")
    for r in record["ranks"]:
        if r.get("captured", []) != (list(BATCHES) if graph else []):
            raise ValueError("Unexpected capture sizes")
    trials = record["trials"]
    if [t["batch"] for t in trials] != (list(BATCHES) if graph else []):
        raise ValueError("Unexpected graph probes")
    for t in trials:
        b = t["batch"]
        steps = [[128] * b] + [[1] * b] * 15
        if t["prompt_length"] != 128 or t["steps"] != [steps] * world or t["replays"] != [{str(b): 15}] * world:
            raise ValueError("Incomplete fixed-batch ACL Graph replay")
        if t["finish"] != ["length"] * b or len(t["tokens"]) != b or any(len(row) != 16 for row in t["tokens"]):
            raise ValueError("Truncated graph control")


def check_execution(record, graph, *, parameters=498, world=4):
    check_replays(record, graph, parameters=parameters, world=world)
    if set(record["bench"]) != {str(b) for b in BATCHES}:
        raise ValueError("Missing benchmark batch")


def stats(work, batch):
    prompts = work["inputs"]
    samples = work["samples"]
    if len(prompts) != batch or any(len(p) != 128 for p in prompts) or len(samples) != 9:
        raise ValueError("Unexpected input dimensions or sample count")
    for s in samples:
        if len(s["digest"]) != 64 or set(s["digest"]) - set("0123456789abcdef") or not 0 < s["seconds"] < math.inf:
            raise ValueError("Invalid completion digest or elapsed time")
        for key in ("ttft", "tpot"):
            if len(s[key]) != batch or any(not 0 < x < math.inf for x in s[key]):
                raise ValueError("Missing or invalid request latency")
    measured = samples[2:]
    times = [s["seconds"] for s in measured]
    mid = median(times)
    summary = dict(
        median_tps=128 * batch / mid,
        mad_pct=round(100 * median(abs(t - mid) for t in times) / mid, 3),
        distinct_outputs=len({s["digest"] for s in samples}),
    )
    for key in ("ttft", "tpot"):
        values = sorted(x for s in measured for x in s[key])
        summary[key + "_ms"] = round(median(values), 3)
        summary[key + "_p95_ms"] = round(values[math.ceil(len(values) * 0.95) - 1], 3)
    return summary


def analyze(default, ordered, reference, execution="graph"):
    graph = execution == "graph"
    checks = compare(default, ordered, reference, benchmark=execution)
    if default["cards"] != ordered["cards"]:
        raise ValueError("Trials must use the same physical cards")
    for r in (default, ordered):
        check_execution(r, graph)
    rows = []
    same_replay = [a["tokens"] == b["tokens"] for a, b in zip(default["trials"], ordered["trials"], strict=True)]
    for i, batch in enumerate(BATCHES):
        a, b = (r["bench"][str(batch)] for r in (default, ordered))
        if a["inputs"] != b["inputs"]:
            raise ValueError("Different benchmark inputs")
        base = stats(a, batch)
        test = stats(b, batch)
        match = sum(x["digest"] == y["digest"] for x, y in zip(a["samples"], b["samples"], strict=True))
        for index, (record, summary) in enumerate(((default, base), (ordered, test))):
            row = checks[index]
            rows.append(
                dict(
                    execution=execution,
                    mode=record["mode"],
                    batch=batch,
                    correct110=row["correct110"],
                    same_continuations=row["same_continuations"],
                    same_digits=row["same_digits"],
                    changed_logits=row["changed_logits"],
                    max_abs_delta=row["max_abs_delta"],
                    replays_per_rank=record["trials"][i]["replays"][0][str(batch)] if graph else 0,
                    same_replay_ids=same_replay[i] if graph else "",
                    matching_samples=match,
                    peak_gib=round(max(r["peak"] for r in record["after"]) / 2**30, 4),
                    **(summary | {"median_tps": round(summary["median_tps"], 3)}),
                    ratio_pct=round(100 * summary["median_tps"] / base["median_tps"], 3),
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("default", "ordered", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument("--execution", choices=["graph", "eager"], default="graph")
    args = p.parse_args()
    records = [json.loads(f.read_text(encoding="utf-8")) for f in (args.default, args.ordered, args.reference)]
    rows = analyze(*records, args.execution)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
