# SPDX-License-Identifier: Apache-2.0
"""Release only aggregate GPQA counts for matched BF16 and online MXFP8 runs."""

import argparse
import json
import math
import re
from pathlib import Path

from tools.profiling.eval_qwen3_mxfp8 import predictions
from tools.profiling.eval_qwen35_hif8 import DATASET


def top(row):
    return {i for i, x in enumerate(row) if x == max(row)}


def margin(row):
    first, second = sorted(row, reverse=True)[:2]
    return first - second


def paired(a, b):
    """Count flips. When tops tie, predictions() chooses the first A-D token."""
    if any(a[k] != b[k] for k in ("dataset", "gold", "labels", "prompt_hash")):
        raise ValueError("different questions, answers, or tokens")
    pa, pb = predictions(a), predictions(b)
    rows = list(zip(a["scores"], b["scores"], pa, pb, a["gold"], strict=True))
    lost = sum(i == g and j != g for _, _, i, j, g in rows)
    gained = sum(i != g and j == g for _, _, i, j, g in rows)
    n = lost + gained
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n)
    flips = [(x, y) for x, y, i, j, _ in rows if i != j]
    return dict(
        same_answer=len(rows) - len(flips),
        flips=len(flips),
        lost=lost,
        gained=gained,
        wrong_to_wrong=len(flips) - n,
        net_correct=gained - lost,
        paired_exact_p=p,
        disjoint_top=sum(top(x).isdisjoint(top(y)) for x, y in flips),
        unique_flip=sum(len(top(x)) == len(top(y)) == 1 for x, y in flips),
        either_tied=sum(not margin(x) or not margin(y) for x, y in flips),
        both_margins_gt_half=sum(min(margin(x), margin(y)) > 0.5 for x, y in flips),
        equal_scores=sum(u == v for x, y, *_ in rows for u, v in zip(x, y, strict=True)),
        max_abs=max(abs(u - v) for x, y, *_ in rows for u, v in zip(x, y, strict=True)),
    )


def describe(data):
    if (
        data["dataset"] != DATASET
        or not re.fullmatch("[0-9a-f]{64}", data["prompt_hash"])
        or len(data["labels"]) != 4
        or len(set(data["labels"])) != 4
    ):
        raise ValueError("unknown dataset or invalid labels")
    pred = predictions(data)
    samples = list(zip(data["scores"], pred, data["gold"], strict=True))
    return dict(
        correct=sum(i == g for _, i, g in samples),
        ties=sum(not margin(x) for x, _, _ in samples),
        unique_correct=sum(top(x) == {g} for x, _, g in samples),
        gold_in_top=sum(g in top(x) for x, _, g in samples),
    )


def aggregate(reports):
    groups = {}
    summary = {}
    devices = {}
    for r in reports:
        key = r["precision"] + "_" + r["topology"]
        cards = r["cards"]
        if key in groups or len(cards) != (1 if r["topology"] == "tp1" else 2) or len(set(cards)) != len(cards):
            raise ValueError("duplicate result or invalid rank map")
        groups[key] = r["gpqa"]
        devices[key] = cards
        summary[key] = describe(groups[key])
    topologies = ["tp2", "ep2"]
    if any(r["topology"] == "tp1" for r in reports):
        topologies.insert(0, "tp1")
    precisions = ["bf16", "mxfp8"]
    if set(groups) != {f"{p}_{t}" for p in precisions for t in topologies}:
        raise ValueError("incomplete comparison")
    comparisons = {}

    def compare(a, b):
        if a.split("_")[1] == b.split("_")[1] and devices[a] != devices[b]:
            raise ValueError("device mismatch across precisions")
        comparisons[a + "_vs_" + b] = paired(groups[a], groups[b])

    for t in topologies:
        compare("bf16_" + t, "mxfp8_" + t)
    for p in precisions:
        for i, t in enumerate(topologies):
            for other in topologies[i + 1 :]:
                compare(p + "_" + t, p + "_" + other)
    # Which TP2/EP2 answer changes occur at both precisions?
    flips = {}
    for p in precisions:
        a, b = [predictions(groups[p + "_" + t]) for t in ("tp2", "ep2")]
        flips[p] = {i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y}
    return dict(
        dataset=DATASET,
        prompt_hash=groups["bf16_tp2"]["prompt_hash"],
        samples=198,
        runs=summary,
        comparisons=comparisons,
        both_flip=len(flips["bf16"] & flips["mxfp8"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("private", type=Path, nargs="+")
    args = p.parse_args()
    result = aggregate([json.loads(path.read_text()) for path in args.private])
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
    print("PASS", args.output)
