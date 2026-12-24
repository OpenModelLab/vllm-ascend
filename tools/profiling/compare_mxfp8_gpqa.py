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


def reference(reports):
    """Compare one topology against its independently serialized control."""
    if len(reports) not in (3, 4):
        raise ValueError("expected BF16, online, offline and optional online repeat")
    base = reports[0]
    topology = base["topology"]
    if topology not in ("tp1", "tp2", "ep2"):
        raise ValueError("unknown topology")
    sources = ["bf16", "mxfp8", "offline_mxfp8", "mxfp8"]
    data = []
    for i, report in enumerate(reports):
        cards = report["cards"]
        if (
            report["precision"] != sources[i]
            or report["topology"] != topology
            or cards != base["cards"]
            or len(cards) != (1 if topology == "tp1" else 2)
            or len(set(cards)) != len(cards)
        ):
            raise ValueError("mismatched reference or rank assignment")
        describe(report["gpqa"])
        data.append(report["gpqa"])
    b, m, o = data[:3]
    comparisons = {"online_offline": paired(m, o), "bf16_online": paired(b, m), "bf16_offline": paired(b, o)}
    if len(data) == 4:
        comparisons["online_repeat"] = paired(m, data[3])
    lost = [
        (online_id, offline_id)
        for baseline, online_id, offline_id, gold in zip(
            predictions(b), predictions(m), predictions(o), b["gold"], strict=True
        )
        if baseline == gold and online_id != gold
    ]
    return dict(
        topology=topology,
        dataset=b["dataset"],
        prompt_hash=b["prompt_hash"],
        samples=len(b["gold"]),
        bf16=describe(b),
        online=describe(m),
        offline=describe(o),
        comparisons=comparisons,
        lost_same_wrong=sum(i == j for i, j in lost),
        exact=all(
            row["equal_scores"] == 4 * len(b["gold"]) for name, row in comparisons.items() if name.startswith("online_")
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("private", type=Path, nargs="+")
    p.add_argument(
        "--reference", action="store_true", help="Pass BF16, online, offline, optional repeat for one topology"
    )
    args = p.parse_args()
    compare = reference if args.reference else aggregate
    result = compare([json.loads(path.read_text()) for path in args.private])
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
    print("PASS", args.output)
