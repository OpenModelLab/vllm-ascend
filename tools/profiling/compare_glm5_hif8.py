# SPDX-License-Identifier: Apache-2.0
"""Require matched GLM BF16 and HiF8 runs, complete TP8/EP8 reconstruction and actual graph replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.profiling.compare_glm5_arithmetic import layout, validate_weights
from tools.profiling.compare_glm5_drift import SCHEDULE, check_hash, scores
from tools.profiling.compare_glm5_graph import BATCHES, check_execution, stats
from tools.profiling.compare_mxfp8_gpqa import margin
from tools.profiling.eval_qwen3_mxfp8 import predictions
from tools.profiling.probe_glm5_hif8 import settings


def check_reference(records):
    if [r["rank"] for r in records] != list(range(8)):
        raise ValueError("Expected eight independent reference ranks")
    sizes = layout(True)
    keys = {name + "." + key for name, key in sizes}
    layers = {str(i) for i in range(3, 45)}
    different = scale_changes = 0
    for rec in records:
        if rec["source_count"] != 45 * 3 + 42 * 36 * 3 or set(rec["checks"]) != keys or set(rec["placement"]) != layers:
            raise ValueError("Incomplete GLM reference")
        for (name, key), (shape, scales) in sizes.items():
            item = rec["checks"][name + "." + key]
            if (item["elements"], item["scales"], item["matrices"]) != (
                math.prod(shape),
                scales,
                36 if len(shape) == 3 else 1,
            ):
                raise ValueError("Mismatched GLM reconstruction dimensions")
            check_hash(item["observed"])
            check_hash(item["reference"])
            a, b = item["changed"], item["scale_changes"]
            if (
                not 0 <= a <= item["elements"]
                or not 0 <= b <= scales
                or (a == b == 0) != (item["observed"] == item["reference"])
            ):
                raise ValueError("Inconsistent reference digest or change count")
            different += a
            scale_changes += b
    for layer in layers:
        slots = [r["placement"][layer] for r in records]
        if any(len(s) != 36 for s in slots) or sorted(i for s in slots for i in s) != list(range(288)):
            raise ValueError("Overlapping or missing GLM expert ownership")
    return dict(changed=different, scale_changes=scale_changes)


def check_runs(record, source, world=8):
    validate_weights(record, source, world)
    if (world == 8 and record["cards"] != list("01234567")) or record["config"] != settings(source, world):
        raise ValueError("Unexpected GLM configuration")
    check_execution(record, True, parameters=174 if source == "bf16" else 348, world=world)
    if len(record["runs"]) != 2:
        raise ValueError("Missing GPQA repeat")
    for run in record["runs"]:
        if len(run["steps"]) != world or any(
            hashlib.sha256(json.dumps(s).encode()).hexdigest() != SCHEDULE for s in run["steps"]
        ):
            raise ValueError("Unexpected GPQA prefill schedule")


def public_results(bf16, online):
    for src, r in (("bf16", bf16), ("online", online)):
        check_runs(r, src)
    if bf16["hashes"] != online["hashes"]:
        raise ValueError("Different checkpoints")
    return dict(benchmark=benchmark_rows(bf16, online, "bf16"), reference=check_reference(online["checks"]))


def benchmark_rows(baseline, online, baseline_name):
    rows = []
    for i, b in enumerate(BATCHES):
        a, c = [r["bench"][str(b)] for r in (baseline, online)]
        if a["inputs"] != c["inputs"]:
            raise ValueError("Unpaired benchmark prompts")
        base = stats(a, b)
        test = stats(c, b)
        match = sum(left["digest"] == right["digest"] for left, right in zip(a["samples"], c["samples"], strict=True))
        same = sum(x == y for x, y in zip(baseline["trials"][i]["tokens"], online["trials"][i]["tokens"], strict=True))
        for source, summary in ((baseline_name, base), ("online", test)):
            rows.append(
                dict(
                    source=source,
                    batch=b,
                    matching_samples=match,
                    matching_replay_sequences=same,
                    **summary,
                    ratio_pct=100 * summary["median_tps"] / base["median_tps"],
                )
            )
    return rows


def by_bf16_margin(base, online):
    """Group choice changes by the BF16 gap before observing the online decision."""
    if base["gold"] != online["gold"]:
        raise ValueError("Different GPQA targets")
    groups = {k: dict(total=0, flips=0, lost=0, gained=0) for k in ("le_0.5", "gt_0.5")}
    for row, gold, a, b in zip(base["scores"], base["gold"], predictions(base), predictions(online), strict=True):
        group = groups["le_0.5" if margin(row) <= 0.5 else "gt_0.5"]
        group["total"] += 1
        group["flips"] += int(a != b)
        group["lost"] += int(a == gold and b != gold)
        group["gained"] += int(a != gold and b == gold)
    return groups


def analyze(bf16, online):
    result = public_results(bf16, online)
    a, b = [r["gpqa"] for r in bf16["runs"]]
    c, d = [r["gpqa"] for r in online["runs"]]
    result["gpqa"] = dict(primary=scores(a, c), repeat=scores(b, d), bf16=scores(a, b), online=scores(c, d))
    result["by_bf16_margin"] = dict(primary=by_bf16_margin(a, c), repeat=by_bf16_margin(b, d))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bf16", type=Path)
    p.add_argument("online", type=Path)
    args = p.parse_args()
    report = analyze(json.loads(args.bf16.read_bytes()), json.loads(args.online.read_bytes()))
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(report["reference"].values()):
        raise SystemExit("HiF8 code or scale mismatch")
