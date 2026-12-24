# SPDX-License-Identifier: Apache-2.0
"""Align TP2 graph launches with the previous sample and first logical AllReduce."""

import argparse
import csv
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

from tools.profiling.compare_tp2_mxfp8 import DURATION, OUTSIDE, START, compare, time_us
from tools.profiling.profile_tp2_mxfp8 import STEPS

LAUNCH = "AscendCL@aclmdlRIExecuteAsync"
EXECUTE = "MODEL_EXECUTE"
SAMPLE = "_categorical_sample_kernel"
FIRST = "aclnnGeScalar_GreaterEqual_GreaterEqual"
SYNC = "AscendCL@aclrtSynchronizeEvent"


def timestamp(value):
    t = Decimal(str(value))
    if not t.is_finite() or t <= 0:
        raise ValueError("Invalid timestamp")
    return t


def extract(events):
    """Keep only paired graph flow times, clock anchors and synchronization counts."""
    flows = {}
    ops = {name: [] for name in (LAUNCH, EXECUTE, FIRST, SAMPLE, SYNC)}
    threads = {LAUNCH: set(), SYNC: set()}
    for e in events:
        if e.get("cat") == "HostToDevice(Graph)":
            edge = flows.setdefault(e["id"], {})
            if e["ph"] not in ("s", "f") or e["ph"] in edge:
                raise ValueError("Unexpected or duplicate graph flow")
            edge[e["ph"]] = timestamp(e["ts"])
        name = e.get("name")
        if name in ops and e.get("cat") is None and e.get("ph") == "X":
            ops[name].append(timestamp(e["ts"]))
            if name in threads:
                threads[name].add(e["tid"])
    if len(flows) != STEPS or any(set(f) != {"s", "f"} for f in flows.values()):
        raise ValueError("Missing graph flow")
    pairs = sorted((f["s"], f["f"]) for f in flows.values())
    for field, name in enumerate((LAUNCH, EXECUTE)):
        if [p[field] for p in pairs] != sorted(ops[name]) or len(set(ops[name])) != STEPS:
            raise ValueError("Unmatched or reordered graph launch")
    return dict(
        launches=[[str(x), str(y)] for x, y in pairs],
        samples=list(map(str, sorted(ops[SAMPLE]))),
        markers=list(map(str, sorted(ops[FIRST]))),
        sync_calls=len(ops[SYNC]),
        shared_thread=bool(threads[SYNC] & threads[LAUNCH]),
    )


def end(r):
    return time_us(r, START) + time_us(r, DURATION)


def timeline(rows, host):
    # compare() already validated the model, the graph windows and all AIV aliases.
    samples = [r for r in rows if r["Type"] == SAMPLE]
    markers = [i for i, r in enumerate(rows) if r["Name"] == FIRST]
    graphs = [i for i in markers if rows[i]["Model ID"] != OUTSIDE]
    gathers = [r for r in rows if r["Name"].startswith("hcom_allGather_")]
    if len(graphs) != STEPS or len(samples) != STEPS + 1 or len(gathers) != STEPS + 1 or len(markers) != STEPS + 1:
        raise ValueError("Incomplete decode anchors")
    for key, anchors in (("samples", samples), ("markers", [rows[i] for i in markers])):
        if [timestamp(t) for t in host[key]] != [time_us(r, START) for r in anchors]:
            raise ValueError("Trace clock or rank mismatch")
    launches = [timestamp(pair[0]) for pair in host["launches"]]
    if len(set(launches)) != STEPS or launches != sorted(launches):
        raise ValueError("Invalid launch sequence")
    result = []
    for i, (left, right, flow) in enumerate(zip(graphs, graphs[1:] + [len(rows)], host["launches"], strict=True)):
        launch, execute = map(timestamp, flow)
        start = time_us(rows[left], START)
        previous = samples[i]
        last = rows[left - 1]
        reductions = [
            r for r in rows[left:right] if r["Name"].startswith("hcom_allReduce_") and r["Model ID"] != OUTSIDE
        ]
        if len(reductions) != 73 or last["Type"] != "_compute_slot_mappings_kernel":
            raise ValueError("Missing graph input preparation or reductions")
        first = reductions[0]
        if not (
            launch <= execute <= start
            and end(gathers[i]) <= time_us(previous, START) <= end(previous) <= time_us(last, START)
            and end(last) <= start <= time_us(first, START)
            and end(reductions[-1]) <= time_us(gathers[i + 1], START)
        ):
            raise ValueError("Misordered decode events")
        result.append(
            dict(
                gather_end=end(gathers[i]),
                sample_end=end(previous),
                slots_end=end(last),
                launch=launch,
                execute=execute,
                graph=start,
                reduce_start=time_us(first, START),
                reduce_end=end(first),
                duration=time_us(first, DURATION),
                later=[end(r) for r in reductions[1:]],
            )
        )
    return result


def align(left, right):
    """Report signed rank 0 minus rank 1 deltas and rank-local intervals in us."""
    result = {}
    for key in ("gather_end", "sample_end", "slots_end", "launch", "execute", "graph", "reduce_start", "reduce_end"):
        result[key + "_delta_us"] = left[key] - right[key]
    # Subtract a common previous collective boundary to cancel constant clock offsets.
    for key in ("graph", "reduce_start", "reduce_end"):
        result[key + "_from_gather_delta_us"] = (left[key] - left["gather_end"]) - (right[key] - right["gather_end"])
    result["later_max_abs_end_delta_us"] = max(abs(x - y) for x, y in zip(left["later"], right["later"], strict=True))
    for rank, r in enumerate((left, right)):
        for src, dst in (
            ("sample_end", "launch"),
            ("launch", "execute"),
            ("slots_end", "graph"),
            ("graph", "reduce_start"),
        ):
            result[f"r{rank}_{src}_to_{dst}_us"] = r[dst] - r[src]
        result[f"r{rank}_first_allreduce_us"] = r["duration"]
    return result


def run(offline, online, cache=None):
    compare(offline, online)
    records = []
    evidence = {}
    for source, root in (("offline", offline), ("online", online)):
        batch = json.loads((root / "probe.json").read_text())["batch"]
        ranks = []
        for rank in range(2):
            folder = next(root.glob(f"*_rank{rank}_*/ASCEND_PROFILER_OUTPUT"))
            key = f"{source}-{rank}"
            kernels = folder / "kernel_details.csv"
            digest = hashlib.sha256(kernels.read_bytes()).hexdigest()
            if cache is None:
                with (folder / "trace_view.json").open(encoding="utf-8") as f:
                    host = extract(json.load(f, parse_float=Decimal))
                host["kernel_sha256"] = digest
            else:
                host = cache[key]
                if host["kernel_sha256"] != digest:
                    raise ValueError("Host evidence from another export")
            evidence[key] = host
            with kernels.open(encoding="utf-8-sig", newline="") as f:
                ranks.append(timeline(list(csv.DictReader(f)), host))
        for step, (x, y) in enumerate(zip(*ranks, strict=True), 1):
            records.append(dict(batch=batch, source=source, step=step, **align(x, y)))
    return records, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offline", type=Path)
    parser.add_argument("online", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-host", type=Path, help="Export a minimal subset of each trace_view.json")
    group.add_argument("--host", type=Path, help="Reuse a saved subset instead of full traces")
    args = parser.parse_args()
    rows, host = run(args.offline, args.online, json.loads(args.host.read_text()) if args.host else None)
    if args.save_host:
        args.save_host.write_text(json.dumps(host, indent=2) + "\n")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
