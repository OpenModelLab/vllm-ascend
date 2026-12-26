# SPDX-License-Identifier: Apache-2.0
"""Validate raw loader trials, aggregate paired timings and compare NPU kernel signatures."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from tools.profiling.bench_checkpoint_pair import BLOCKS, CASES, MODES, schedule, settings
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.compare_joint_head_gpqa import is_hash
from tools.profiling.eval_joint_head_gpqa import signature


def kernels(path):
    files = list(path.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise ValueError("expected one operator trace per engine")
    fields = (
        "Type",
        "Accelerator Core",
        "Input Shapes",
        "Input Data Types",
        "Input Formats",
        "Output Shapes",
        "Output Data Types",
        "Output Formats",
    )
    ids = set()
    counts = Counter()
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mid = int(row["Model ID"])
            region = "outside" if mid == 4294967295 else "graph"
            if region == "graph":
                ids.add(mid)
            key = tuple(row[k].strip().strip('"') for k in fields)
            counts[(region, *key)] += 1
    if len(ids) != 1:
        raise ValueError("expected one decode graph")
    return [[*k, v] for k, v in sorted(counts.items())]


def check_trace(trace):
    counters = {}
    for mode in MODES:
        rows = trace[mode]
        if not rows or any(len(r) != 10 or not isinstance(r[-1], int) or r[-1] <= 0 for r in rows):
            raise ValueError("invalid trace counts")
        counts = Counter({tuple(r[:-1]): r[-1] for r in rows})
        if len(rows) != len(counts) or {r[0] for r in counts} != {"outside", "graph"}:
            raise ValueError("incomplete or duplicate signatures")
        counters[mode] = counts
    summary = {}
    for region in ("graph", "outside"):
        a, b = [Counter({k: v for k, v in counters[m].items() if k[0] == region}) for m in MODES]
        summary[region] = dict(
            online=a.total(), offline=b.total(), online_extra=(a - b).total(), offline_extra=(b - a).total()
        )
    return summary


def split(run):
    scheme, card, first = run["scheme"], run["card"], run["first"]
    if scheme not in ("mxfp8", "int8") or first not in MODES or not card.isdecimal():
        raise ValueError("invalid run metadata")
    items = run["rows"]
    if len(items) != len(CASES) * 4 * BLOCKS or set(run["checks"]) != set(CASES):
        raise ValueError("incomplete timings")
    blocks = []
    digests = {}
    names = list(CASES)
    if first == "offline":
        names.reverse()
    for name in names:
        batch, _, length = CASES[name]
        check = run["checks"][name]
        # Two long prefills can reach decode one scheduling step apart.
        valid = [{str(batch): length - 1}]
        if name == "prefill":
            valid.append({"2": length - 2, "1": 1})
        if check["replay"] not in [{m: v for m in MODES} for v in valid]:
            raise ValueError(f"{name}: incomplete decode replay")
        if not is_hash(check["prompt"]) or len(check["warm"]) != 10 or not all(is_hash(v) for v in check["warm"]):
            raise ValueError("invalid prompt or warmup")
        outputs = set(check["warm"])
        for i in range(BLOCKS):
            base = len(blocks) * 4
            times = {m: [] for m in MODES}
            for pos, mode in enumerate(schedule(first, i)):
                r = items[base + pos]
                if (r["case"], r["block"], r["pos"], r["mode"]) != (name, i, pos, mode):
                    raise ValueError("incorrect order")
                if (
                    not is_hash(r["output"])
                    or len(r["ttft"]) != batch
                    or len(r["tpot"]) != batch
                    or not all(math.isfinite(t) and t > 0 for t in [r["elapsed"], *r["ttft"], *r["tpot"]])
                ):
                    raise ValueError("invalid measurement")
                times[mode].append(r["elapsed"])
                outputs.add(r["output"])
            a, b = times["online"], times["offline"]
            blocks.append(
                dict(
                    scheme=scheme,
                    card=card,
                    first=first,
                    case=name,
                    block=i,
                    starts=items[base]["mode"],
                    online_s=sum(a),
                    offline_s=sum(b),
                    ratio=sum(b) / sum(a),
                    offline_spread=max(b) / min(b) - 1,
                    online_spread=max(a) / min(a) - 1,
                )
            )
        digests[name] = dict(prompt=check["prompt"], outputs=sorted(outputs))
    return blocks, digests


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def summarize(rows, blocks):
    n = len(blocks)
    if n < BLOCKS or n % BLOCKS or len(rows) != 4 * n:
        raise ValueError("invalid block count")
    batch, prompt, output = CASES[blocks[0]["case"]]
    ratio = sorted(b["ratio"] for b in blocks)
    # Two-sided nonparametric median interval based on the binomial sign test.
    tail = 0
    k = 0
    while k < n and 2 * (tail + math.comb(n, k)) <= 0.05 * 2**n:
        tail += math.comb(n, k)
        k += 1
    report = dict(
        batch=batch,
        input_len=prompt,
        output_len=output,
        blocks=n,
        ratio=median(ratio),
        low=ratio[k - 1],
        high=ratio[-k],
        below98=sum(x < 0.98 for x in ratio),
    )
    for m in MODES:
        samples = [r for r in rows if r["mode"] == m]
        times = [r["elapsed"] for r in samples]
        if len(times) != 2 * n:
            raise ValueError("unbalanced modes")
        rps = len(times) * batch / sum(times)
        report[m + "_rps"] = rps
        report[m + "_tps"] = rps * output
        report[m + "_batch_p95_ms"] = p95(times) * 1000
        for key in ("ttft", "tpot"):
            values = [v for r in samples for v in r[key]]
            report[m + "_" + key + "_ms"] = median(values)
            report[m + "_" + key + "_p95_ms"] = p95(values)
        report[m + "_spread"] = median([b[m + "_spread"] for b in blocks])
        report[m + "_starts_ratio"] = median([b["ratio"] for b in blocks if b["starts"] == m])
    report["pooled_ratio"] = report["online_tps"] / report["offline_tps"]
    return report


def check_run(run):
    scheme = run["scheme"]
    snapshots = []
    for mode in MODES:
        meta = run["meta"][mode]
        if meta["config"] != settings(scheme, mode) or meta["stable"] != 145:
            raise ValueError("configuration or address mismatch")
        a = meta["audit"]
        if sorted(a["captured"]) != meta["config"]["compilation_config"]["cudagraph_capture_sizes"]:
            raise ValueError("graph set mismatch")
        snapshots.append((weights(a, scheme, mode), a["device"], a["total"]))
    if snapshots[0] != snapshots[1]:
        raise ValueError("online/offline parameter mismatch")
    blocks, digests = split(run)
    profile = run["profile"]
    if (
        profile["online"] != profile["offline"]
        or profile["online"]["replay"] != {"8": 3}
        or not is_hash(profile["online"]["output"])
    ):
        raise ValueError("different profiled output or incomplete graph")
    summary = check_trace(run["kernels"])
    for trace in run["kernels"].values():
        if sum(r[-1] for r in trace if r[0] == "graph" and r[1] == "QuantBatchMatmulV3") != 144 * 3:
            raise ValueError("expected three complete decoder passes")
    return blocks, digests, signature(snapshots[0]), summary


def compare(runs):
    if len({(r["scheme"], r["card"]) for r in runs}) != 1 or sorted(r["first"] for r in runs) != sorted(MODES):
        raise ValueError("need one trial per launch order on the same card")
    combined = []
    groups = []
    results = []
    for r in runs:
        blocks, digests, snapshot, trace = check_run(r)
        combined.extend(blocks)
        groups.append(dict(card=r["card"], first=r["first"], trace=trace, snapshot=snapshot, digests=digests))
    if groups[0]["snapshot"] != groups[1]["snapshot"]:
        raise ValueError("cross-run model mismatch")
    for name in CASES:
        if len({g["digests"][name]["prompt"] for g in groups}) > 1:
            raise ValueError("different prompt batches")
        for phase in (*MODES, "combined"):
            selected = [r for r in runs if phase in (r["first"], "combined")]
            blocks = [b for b in combined if b["case"] == name and phase in (b["first"], "combined")]
            rows = [x for r in selected for x in r["rows"] if x["case"] == name]
            outputs = {v for g in groups if phase in (g["first"], "combined") for v in g["digests"][name]["outputs"]}
            results.append(
                dict(scheme=runs[0]["scheme"], case=name, first=phase, outputs=len(outputs), **summarize(rows, blocks))
            )
    return dict(trials=groups, summary=results, blocks=combined)


def read_trial(path):
    run = json.loads((path / "timing.json").read_bytes())
    run["profile"] = json.loads((path / "profile.json").read_bytes())
    run["kernels"] = {m: kernels(path / m) for m in MODES}
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=2, type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    runs = [read_trial(path) for path in args.paths]
    result = compare(runs)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(runs=runs, result=result), f, allow_nan=False)
