# SPDX-License-Identifier: Apache-2.0
"""Check streamed HiF8 service evidence and compare matched online and offline windows."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.bench_stream_hif8 import CASES, ORDER, SIZES, command
from tools.profiling.bench_stream_mxfp8 import compare
from tools.profiling.compare_service_hif8 import validate_workers


def paired_windows(data):
    plan = [(n, mode, "warm") for n, mode in enumerate(ORDER, 1)]
    validate_workers(data, True, plan, command, SIZES)
    reports = []
    previous_stop = 0
    for row in data["rows"]:
        worker = row["worker"]
        response = row["response"]
        replay = row["replay"]
        trials = response["trials"]
        start, stop = row["start"], row["stop"]
        warmup = worker["phases"]["warmup"][1]
        if not (
            previous_stop < start < warmup <= replay["at"] < response["end"] <= stop < math.inf
            and replay["worker_pid"] == worker["worker_pid"]
            and replay["tokens"] == 1
            and sum(t["duration"] for t in trials) <= response["end"] - warmup
        ):
            raise ValueError("Invalid service lifetime, first graph replay or window duration")
        previous_stop = stop
        for trial in trials:
            if any(not re.fullmatch("[a-f0-9]{64}", r["tokens"]) for r in trial["requests"]):
                raise ValueError("Missing output token digest")
        reports.append(dict(source=row["mode"], card=data["card"], shutdown=row["shutdown"], trials=trials))
    return compare(reports, cases=CASES)


def compare_suites(suites):
    """Combine complete runs on the same host in chronological order."""
    if not suites:
        raise ValueError("Expected at least one service suite")
    all_pairs = []
    previous_stop = 0
    for number, data in enumerate(suites, 1):
        if data["meta"] != suites[0]["meta"] or data["card"] != suites[0]["card"]:
            raise ValueError("Changed device or checkpoint between suites")
        if data["rows"] and data["rows"][0]["start"] <= previous_stop:
            raise ValueError("Overlapping or repeated service suites")
        pairs = paired_windows(data)
        previous_stop = data["rows"][-1]["stop"]
        all_pairs.extend(dict(pair, suite=number) for pair in pairs)
    return dict(summary=summary(all_pairs), windows=all_pairs)


def summary(windows):
    """Median of paired ratios, preserving both launch orders and offline variability."""
    results = []
    size = len(CASES) * 6
    if not windows or len(windows) % size:
        raise ValueError("Expected complete service suites")
    expected = [(s, i, j) for s in range(1, len(windows) // size + 1) for i in (1, 2, 3) for j in (1, 2)]
    for case in CASES:
        subset = [w for w in windows if w["case"] == case]
        if [(w.get("suite", 1), w["repeat"], w["pair"]) for w in subset] != expected:
            raise ValueError("Expected both launch orders for three repeats")
        baseline = [w["offline"]["tps"] for w in subset]
        results.append(
            dict(
                case=case,
                pairs=len(subset),
                online_tps=median(w["online"]["tps"] for w in subset),
                offline_tps=median(baseline),
                bf16_tps=median(w["bf16"]["tps"] for w in subset if w["pair"] == 1),
                median_ratio=median(w["ratio"] for w in subset),
                forward_ratio=median(w["ratio"] for w in subset if w["pair"] == 1),
                reverse_ratio=median(w["ratio"] for w in subset if w["pair"] == 2),
                offline_range=(max(baseline) - min(baseline)) / median(baseline),
                same=sum(w["same"] for w in subset),
                requests=sum(w["online"]["count"] for w in subset),
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="+", help="Complete JSON records from the same host, in launch order")
    args = parser.parse_args()
    print(json.dumps(compare_suites([json.loads(path.read_bytes()) for path in args.data]), allow_nan=False))
