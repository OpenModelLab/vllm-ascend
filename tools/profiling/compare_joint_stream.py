# SPDX-License-Identifier: Apache-2.0
"""Verify the joint stream experiment and compare six matched windows per workload."""

import argparse
import json
import math
from pathlib import Path

from tools.profiling.bench_joint_stream import SCENARIOS, command, schedule
from tools.profiling.bench_stream_int8 import ORDER, REPEATS, SIZES
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.compare_joint_head_gpqa import validate_load
from tools.profiling.compare_stream_int8 import aggregate, agreement, pair, pooled


def services(data):
    order = data["order"]
    if (
        sorted(order) != ["offline", "online"]
        or sorted(data["reports"]) != sorted(order)
        or not data["card"].isdecimal()
    ):
        raise ValueError("missing service or invalid device")
    seen = set()
    snapshots = []
    ready = 0
    for mode in order:
        report = data["reports"][mode]
        worker, decode = report["worker"], report["decode"]
        if (
            report["mode"] != mode
            or report["scheme"] != data["scheme"]
            or worker["card"] != data["card"]
            or report["shutdown"] not in (0, -15)
            or report["preemptions"] != 0
            or report["command"] != command("MODEL", "SOCKET", data["scheme"], mode)
        ):
            raise ValueError("unexpected service configuration, preemption or shutdown")
        if not ready < report["start"] < worker["at"] < decode["at"] < report["ready"] < data["end"] < math.inf:
            raise ValueError("invalid service lifecycle")
        ready = report["ready"]
        seen.update([report["pid"], worker["pid"]])
        audit = worker["audit"]
        if (
            decode["pid"] != worker["pid"]
            or decode["tokens"] != 1
            or decode["stable"] != 145
            or sorted(audit["captured"]) != SIZES
            or not audit["graph_mode"].endswith("FULL_DECODE_ONLY")
        ):
            raise ValueError("missing batch-one replay or incorrect worker")
        if mode == "online":
            (summary,) = report["loads"]
            validate_load(data["scheme"] + "-graph", summary)
        elif report["loads"]:
            raise ValueError("offline service performed online conversion")
        snapshots.append((weights(audit, data["scheme"], mode), audit["total"], audit["device"]))
    if len(seen) != 4 or snapshots[0] != snapshots[1]:
        raise ValueError("engines share a process or use different tensors")
    return ready


def windows(rows, ready, end):
    groups = [dict(mode=m, trials=[]) for m in ORDER]
    for row, (repeat, case, index, mode) in zip(rows, schedule(), strict=True):
        trial = row["trial"]
        if (row["index"], row["mode"], trial["repeat"], trial["case"]) != (index, mode, repeat, case):
            raise ValueError("incorrect window order")
        if (
            not ready <= row["start"] < row["end"] <= end
            or not 0 < trial["duration"] <= row["end"] - row["start"] + 1e-6
        ):
            raise ValueError("overlapping or invalid window")
        groups[index]["trials"].append(trial)
        ready = row["end"]
    return groups


def compare(data):
    ready = services(data)
    runs = windows(data["rows"], ready, data["end"])
    pairs = []
    for left, right, title in ((0, 1, "online-first"), (3, 2, "offline-first")):
        for a, b in zip(runs[left]["trials"], runs[right]["trials"], strict=True):
            pairs.append(pair(data["scheme"], title, a, b))
    summary = []
    for case in SCENARIOS:
        subset = [x for x in pairs if x["case"] == case]
        row = aggregate(subset)
        row["scheme"] = row.pop("topology")
        row.update(pooled(runs, case))
        row.update(agreement(runs, case))
        row["total_ratio"] = sum(x["offline_duration"] for x in subset) / sum(x["online_duration"] for x in subset)
        if row["count"] != 2 * (row["all_four_equal"] + row["stable_recipe_split"] + row["repeat_variation"]):
            raise ValueError("unequal grouped counts")
        row["repetitions"] = REPEATS
        summary.append(row)
    for row in pairs:
        row["scheme"] = row.pop("topology")
    return summary, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary, pairs = compare(json.loads(args.trial.read_bytes()))
    with args.output.open("x") as f:
        json.dump(dict(summary=summary, pairs=pairs), f, allow_nan=False)
