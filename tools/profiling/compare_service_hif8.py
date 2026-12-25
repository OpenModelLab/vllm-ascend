# SPDX-License-Identifier: Apache-2.0
"""Verify independent HTTP launches, device timings and first decode graph replay."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.bench_load_hif8 import SPEC
from tools.profiling.bench_load_mxfp8 import MODES
from tools.profiling.bench_service_hif8 import SIZES, command, schedule
from tools.profiling.compare_load_hif8 import check_conversion, check_meta, conversion_metrics


def timings(row):
    worker = row["worker"]
    phases = worker["phases"]
    interval = worker["interval"]
    client = row["response"]
    replay = row["replay"]
    start = row["start"]
    if not math.isfinite(start) or start <= 0:
        raise ValueError("Invalid launch timestamp")
    if set(phases) != {"load_model", "profile", "kv", "warmup", "capture"}:
        raise ValueError("Missing or unexpected worker phases")
    durations = {}
    stop = start
    for name in ("load_model", "profile", "kv", "warmup"):
        a, b = phases[name]
        if not stop <= a < b < math.inf:
            raise ValueError(f"Out-of-order phase: {name}")
        durations[name] = b - a
        stop = b
    cap, done = phases["capture"]
    if not phases["warmup"][0] <= cap < done <= stop:
        raise ValueError("Graph capture must belong to worker warmup")
    load_s = interval["seconds"]
    if not (
        0 < interval["load_return_s"] <= load_s and 0 <= interval["cache_check_s"] <= durations["load_model"] - load_s
    ):
        raise ValueError("Load outside worker initialization")
    ready = client["ready_s"]
    send = client["send_s"]
    ttft = client["ttft_s"]
    duration = client["request_s"]
    if not (stop - start <= ready <= send and 0 <= client["previous_s"] <= ready and 0 < ttft <= duration < math.inf):
        raise ValueError("Invalid readiness or stream timing")
    if not (
        replay["worker_pid"] == worker["worker_pid"]
        and replay["tokens"] == 1
        and send <= replay["at"] - start <= send + duration < math.inf
    ):
        raise ValueError("Missing graph replay during the first request")
    if not 0 <= worker["compiled_s"] <= durations["profile"] + durations["warmup"] + durations["load_model"]:
        raise ValueError("Invalid reported compile time")
    return dict(
        ready_s=ready,
        poll_gap_s=ready - client["previous_s"],
        before_load_s=phases["load_model"][0] - start,
        load_model_s=durations["load_model"],
        load_s=load_s,
        profile_s=durations["profile"],
        kv_s=durations["kv"],
        capture_s=done - cap,
        warmup_ex_capture_s=durations["warmup"] - (done - cap),
        reported_compile_s=worker["compiled_s"],
        after_warmup_s=ready - (stop - start),
        ttft_s=ttft,
        first_token_s=send + ttft,
        first_completion_s=send + duration,
    )


def startup_timings(row):
    """Split wall time before load_model, without attributing overlapping API work."""
    startup = row["worker"].get("startup")
    if not isinstance(startup, dict) or set(startup) != {"engine_start", "construct", "device", "ticks_per_s"}:
        raise ValueError("Missing pre-load timing data")
    start = row["start"]
    engine = startup["engine_start"]
    ctor, constructed = startup["construct"]
    device, initialized = startup["device"]
    load = row["worker"]["phases"]["load_model"][0]
    ticks = startup["ticks_per_s"]
    if type(ticks) is not int or ticks <= 0 or not start < engine <= ctor < constructed <= device < initialized <= load:
        raise ValueError("Invalid pre-load timing sequence")
    return dict(
        launch_to_engine_s=engine - start,
        engine_to_worker_s=ctor - engine,
        worker_construct_s=constructed - ctor,
        wait_for_device_s=device - constructed,
        init_device_s=initialized - device,
        device_to_load_s=load - initialized,
        engine_clock_tick_s=1 / ticks,
    )


def validate_workers(data, moe, plan, build_command, capture_sizes):
    """Audit the model, weights, processes and graph for each independent service."""
    rows = data["rows"]
    if len(rows) != len(plan):
        raise ValueError("Missing or extra service launches")
    if type(moe) is not bool or not data["card"].isdecimal():
        raise ValueError("Unexpected model or card")
    totals = check_meta(data["meta"], moe)
    ids = data["identities"]
    if (
        set(ids) != set(totals)
        or len(set(ids.values())) != 2
        or any(not re.fullmatch("[0-9a-f]{64}", i) for i in ids.values())
    ):
        raise ValueError("Invalid checkpoint identities")
    expected, metrics = conversion_metrics(moe)
    pids = set()
    page_sizes = {4096, 16384, 65536}
    for row, trial in zip(rows, plan, strict=True):
        number, mode, cache = trial
        if row["mode"] != mode or row["argv"] != build_command("MODEL", "SOCKET", mode, moe):
            raise ValueError("Unexpected order or server arguments")
        worker = row["worker"]
        for pid in (row["server_pid"], worker["worker_pid"]):
            if type(pid) is not int or pid <= 0 or pid in pids:
                raise ValueError("Expected fresh API server and worker processes")
            pids.add(pid)
        if (
            row["shutdown"] not in (0, -15)
            or worker["mode"] != mode
            or worker["moe"] is not moe
            or worker["projections"] != metrics["tensors"]
            or worker["captured"] != capture_sizes
            or worker["graph"] != "FULL_DECODE_ONLY"
        ):
            raise ValueError("Unexpected worker mode, graph, layout or shutdown")
        it = worker["interval"]
        key = "offline" if mode == "offline" else "source"
        sizes = [v[0] for v in data["meta"][key]["files"].values()]
        pages = it["pages"]
        page_sizes = {p for p in page_sizes if sum((n + p - 1) // p for n in sizes) == pages}
        if (
            not page_sizes
            or it["checkpoint_bytes"] != totals[key]
            or it["identity"] != ids[key]
            or not 0 <= it["resident"] <= pages
            or (it["resident"] != pages if cache == "warm" else it["resident"] * 100 > pages)
        ):
            raise ValueError("Unexpected weight file or page residency")
        if it["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader"):
            raise ValueError("Unexpected load path")
        if not (
            0 <= it["before"] <= it["peak"]
            and metrics["source_bytes" if mode == "bf16" else "target_bytes"] <= it["allocated"] <= it["peak"]
        ):
            raise ValueError("Missing or inconsistent device allocation")
        if len(row["summaries"]) != int(mode == "online"):
            raise ValueError("Unexpected number of online conversion summaries")
        if mode == "online":
            check_conversion(row["summaries"][0], expected, SPEC, number)


def measurements(data, *, prefix=False):
    rows = data["rows"]
    plan = list(schedule())
    # The original service records have only the aggregate before_load_s.
    version = data.get("startup_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unknown service startup timing version")
    if data["smoke"] is not False or not 0 < len(rows) <= len(plan) or (not prefix and len(rows) != len(plan)):
        raise ValueError("Expected complete HTTP schedule")
    moe = data["moe"]
    plan = plan[: len(rows)]
    validate_workers(data, moe, plan, command, SIZES)
    outputs = {}
    results = []
    last = 0
    for row, trial in zip(rows, plan, strict=True):
        number, mode, cache = trial
        if (row["round"], row["mode"], row["cache"]) != trial:
            raise ValueError("Unexpected order or server arguments")
        worker = row["worker"]
        it = worker["interval"]
        pages = it["pages"]
        tokens = row["response"]["tokens"]
        policy = "bf16" if mode == "bf16" else "hif8"
        if (
            len(tokens) != 8
            or any(type(x) is not int or x < 0 for x in tokens)
            or outputs.setdefault(policy, tokens) != tokens
        ):
            raise ValueError("Inconsistent streamed token IDs")
        times = timings(row)
        if version == 2:
            times.update(startup_timings(row))
        elif "startup" in worker:
            raise ValueError("Unexpected pre-load timing data in legacy record")
        if row["start"] <= last:
            raise ValueError("Overlapping or reordered server launches")
        last = row["start"] + times["first_completion_s"]
        results.append(
            dict(
                round=number,
                mode=mode,
                cache=cache,
                api_pid=row["server_pid"],
                worker_pid=worker["worker_pid"],
                pages=pages,
                resident=it["resident"],
                peak_bytes=it["peak"],
                **times,
            )
        )
    return results


def compare(data):
    samples = measurements(data)
    groups = []
    for cache in ("cold", "warm"):
        for metric in ("load_s", "ready_s", "first_token_s"):
            series = {m: [q[metric] for q in samples if q["cache"] == cache and q["mode"] == m] for m in MODES}
            mid = {k: median(v) for k, v in series.items()}
            item = dict(
                cache=cache,
                metric=metric,
                median=mid,
                vs_bf16=mid["online"] / mid["bf16"] - 1,
                vs_offline=mid["online"] / mid["offline"] - 1,
                ranges={k: [min(v), max(v)] for k, v in series.items()},
            )
            if metric == "load_s":
                item["within_20pct"] = mid["online"] <= 1.2 * mid["bf16"]
            groups.append(item)
    return dict(groups=groups, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.record.read_bytes())), allow_nan=False))
