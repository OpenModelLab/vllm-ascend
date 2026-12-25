# SPDX-License-Identifier: Apache-2.0
"""Validate paired A5 INT8 services and aggregate closed-loop and fixed-arrival results."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling import arrival_mxfp8 as arrival
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.bench_stream_int8 import CASES, ORDER, REPEATS, SIZES, command
from tools.profiling.compare_int8_startup import check_manifest, expected_layout, manifest_id, write
from tools.profiling.compare_parallel_load_memory import (
    check_scale_summary,
    expected_shapes,
    int8_derived_scales,
    int8_storage,
)
from tools.profiling.run_int8_startup import check_cards

SCENARIOS = (*CASES, *arrival.PLANS)
METRICS = ("ttft", "tpot", "latency")


def check_worker(worker, replay, topo, mode, manifest, start, end):
    rank = worker["rank"]
    it = worker["interval"]
    ep = topo == "ep2"
    if (
        worker["tp"] != 2
        or worker["ep"] is not ep
        or worker["cards"] != ",".join(manifest["cards"])
        or worker["captured"] != SIZES
        or worker["graph"] != "FULL_DECODE_ONLY"
        or replay["pid"] != worker["pid"]
        or replay["rank"] != rank
        or replay["tokens"] != 1
        or not start < it["start_s"] < it["end_s"] <= worker["at"] <= replay["at"] < end
    ):
        raise ValueError("unexpected graph capture, timing or parallel settings")
    if (
        it["rank"] != rank
        or it["device"] != rank
        or any(it[k] != manifest[mode]["status"][k] for k in ("identity", "resident", "pages", "checkpoint_bytes"))
    ):
        raise ValueError("wrong checkpoint or rank")
    if it["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader"):
        raise ValueError("wrong checkpoint loader")
    if it["layout"] != expected_layout(topo, "int8" if mode == "online" else mode):
        raise ValueError("wrong weight layout")
    n = 128 if ep else 256
    first = n * rank if ep else 0
    owners = {
        f"language_model.model.layers.{i}.mlp.experts.routed_experts": list(range(first, first + n)) for i in range(40)
    }
    if it["ownership"] != owners:
        raise ValueError("wrong expert ownership")


def validate(manifest, runs):
    topo = manifest["topology"]
    if topo not in ("ep2", "tp2") or not manifest["cpus"]:
        raise ValueError("unexpected topology or affinity")
    check_cards(topo, ",".join(manifest["cards"]))
    source, export = manifest["online"], manifest["offline"]
    check_manifest(source, 14)
    check_manifest(export, 41)
    if (
        any(m.get("cache", "warm") != "warm" for m in (source, export))
        or source["status"]["identity"] == export["status"]["identity"]
        or export["source"] != manifest_id(source)
        or not re.fullmatch("[a-f0-9]{64}", export["description"])
    ):
        raise ValueError("mismatched INT8 export")
    if tuple(r["mode"] for r in runs) != ORDER:
        raise ValueError("expected balanced forward and reverse service pairs")
    schedule = [(case, i) for group in (CASES, arrival.PLANS) for i in range(1, REPEATS + 1) for case in group]
    pids = set()
    previous = 0
    for row in runs:
        mode = row["mode"]
        if (
            row["argv"] != command("MODEL", "SOCKET", topo, mode)
            or row["shutdown"] not in (0, -15)
            or not previous < row["start"] < row["end"] <= row["stop"] < math.inf
        ):
            raise ValueError("changed service settings, lifecycle or shutdown")
        previous = row["stop"]
        if [w["rank"] for w in row["workers"]] != [0, 1] or len(row["replays"]) != 2:
            raise ValueError("missing rank")
        for pid in [row["pid"], *(w["pid"] for w in row["workers"])]:
            if type(pid) is not int or pid <= 0 or pid in pids:
                raise ValueError("expected fresh processes")
            pids.add(pid)
        for worker, replay in zip(row["workers"], row["replays"], strict=True):
            check_worker(worker, replay, topo, mode, manifest, row["start"], row["end"])
        summaries = sorted(row["summaries"], key=lambda x: x["rank"])
        if [r["rank"] for r in summaries] != ([0, 1] if mode == "online" else []):
            raise ValueError("wrong online summaries")
        shapes = expected_shapes("moe", 2, topo == "ep2")
        for r in summaries:
            if (
                r["status"] != "ok"
                or r["phase"] != "load"
                or r["stats_errors"]
                or r["failed"]
                or r["converted"] != 230
                or r["targets"] != 230
                or r["schemes"] != {"AscendW8A8DynamicFusedMoEMethod": 40, "AscendW8A8DynamicLinearMethod": 190}
                or r["target_bytes"] != sum(int8_storage(shapes))
            ):
                raise ValueError("failed or incomplete conversion")
            check_scale_summary(r, int8_derived_scales(shapes))
        if [(t["case"], t["repeat"]) for t in row["trials"]] != schedule or sum(
            t["duration"] for t in row["trials"]
        ) > row["end"] - max(r["at"] for r in row["replays"]):
            raise ValueError("missing, reordered or overlapping windows")


def window(trial):
    case = trial["case"]
    if case in arrival.PLANS:
        stats = arrival.summarize(trial)
        stats["rps"] = stats["count"] / stats["duration"]
        return stats
    prompt, out, _, _, count = CASES[case]
    expected = stream.digest(
        [stream.make_body(i + trial["repeat"] * 1000, prompt, out)["prompt"] for i in range(count)]
    )
    if trial["inputs"] != expected or any(not re.fullmatch("[a-f0-9]{64}", r["tokens"]) for r in trial["requests"]):
        raise ValueError("bad request or result digest")
    return stream.summarize(trial, cases=CASES)


def pair(topo, order, online, offline):
    if any(online[k] != offline[k] for k in ("case", "repeat", "inputs")):
        raise ValueError("unmatched request window")
    case = online["case"]
    a, b = map(window, (online, offline))
    reqs = list(zip(online["requests"], offline["requests"], strict=True))
    result = dict(
        topology=topo,
        case=case,
        order=order,
        repeat=online["repeat"],
        count=a["count"],
        equal=sum(x["tokens"] == y["tokens"] for x, y in reqs),
        ratio=a["tps"] / b["tps"],
        dispatch_gap_p95_ms=arrival.percentile([1000 * abs(x["body"] - y["body"]) for x, y in reqs], 0.95)
        if case in arrival.PLANS
        else None,
    )
    for mode, stats in (("online", a), ("offline", b)):
        for k in (
            "tps",
            "rps",
            "peak",
            "duration",
            "drain",
            "dispatch_p95_ms",
            *(f"{key}_{suffix}_ms" for key in METRICS for suffix in ("median", "p95", "p99")),
        ):
            result[f"{mode}_{k}"] = stats.get(k)
    return result


def aggregate(rows):
    if len({(r["topology"], r["case"]) for r in rows}) != 1 or sorted((r["order"], r["repeat"]) for r in rows) != [
        (order, i) for order in ("offline-first", "online-first") for i in range(1, REPEATS + 1)
    ]:
        raise ValueError("need both orders and all repetitions")
    ratios = [r["ratio"] for r in rows]
    result = dict(
        topology=rows[0]["topology"],
        case=rows[0]["case"],
        windows=len(rows),
        count=sum(r["count"] for r in rows),
        equal=sum(r["equal"] for r in rows),
        ratio=median(ratios),
        minimum=min(ratios),
        maximum=max(ratios),
        at_least_98=sum(x >= 0.98 for x in ratios),
    )
    for order in ("online-first", "offline-first"):
        result[order] = median(r["ratio"] for r in rows if r["order"] == order)
    for k in rows[0]:
        if k.startswith(("online_", "offline_", "dispatch_")):
            result[k] = None if rows[0][k] is None else median(r[k] for r in rows)
    return result


def pooled(runs, case):
    """Tail percentiles across requests, distinct from medians of window P95s."""
    result = {}
    for mode in ("online", "offline"):
        rows = [
            r
            for run in runs
            if run["mode"] == mode
            for trial in run["trials"]
            if trial["case"] == case
            for r in trial["requests"]
        ]
        for key in METRICS:
            values = [r[key] * 1000 for r in rows]
            for percentile in (95, 99):
                result[f"{mode}_{key}_pooled_p{percentile}_ms"] = arrival.percentile(values, percentile / 100)
    return result


def agreement(runs, case):
    """Separate repeat variation from a repeatable split by recipe for the same input."""
    if tuple(r["mode"] for r in runs) != ORDER:
        raise ValueError("expected online/offline/offline/online order")
    groups = [[t for t in r["trials"] if t["case"] == case] for r in runs]
    same = split = variable = online = offline = 0
    for trials in zip(*groups, strict=True):
        if len({(t["inputs"], t["repeat"]) for t in trials}) != 1:
            raise ValueError("unmatched repeat inputs")
        for requests in zip(*(t["requests"] for t in trials), strict=True):
            a, b, c, d = (r["tokens"] for r in requests)
            online += a == d
            offline += b == c
            if a != d or b != c:
                variable += 1
            elif a == b:
                same += 1
            else:
                split += 1
    if not same + split + variable:
        raise ValueError("no matching requests")
    return dict(
        online_repeat_equal=online,
        offline_repeat_equal=offline,
        all_four_equal=same,
        stable_recipe_split=split,
        repeat_variation=variable,
    )


def compare(manifest, runs):
    validate(manifest, runs)
    pairs = []
    for index, order in ((0, "online-first"), (3, "offline-first")):
        for a, b in zip(runs[index]["trials"], runs[1 if index == 0 else 2]["trials"], strict=True):
            pairs.append(pair(manifest["topology"], order, a, b))
    results = []
    for case in SCENARIOS:
        result = aggregate([r for r in pairs if r["case"] == case])
        result.update(pooled(runs, case))
        result.update(agreement(runs, case))
        results.append(result)
    return results, pairs


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    runs = [json.loads((folder / f"run-{i}.json").read_bytes()) for i in range(1, len(ORDER) + 1)]
    return compare(manifest, runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results, pairs = read(folder)
    write(folder / "results.csv", results)
    write(folder / "pairs.csv", pairs)
