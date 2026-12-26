# SPDX-License-Identifier: Apache-2.0
"""Check LM head lifetimes and interleaved BF16/online projections on a fixed backbone."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling.bench_joint_head import BLOCKS, VARIANTS, order, settings
from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_joint_head_gpqa import is_hash, validate_load
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_parallel_load_memory import check_lifetimes, expected_shapes
from tools.profiling.eval_joint_head_gpqa import BATCHES
from tools.profiling.online_quant_memory import PROJECTIONS, expected_bf16

SCHEMES = ("int8", "mxfp8")
RUNS = ("int8-trace", "mxfp8-trace", "mxfp8-control", "int8-control")


def check_fragment(key, shape, layer, unit, experts, world):
    dims, rows = (K, {None: N}) if key == "lm_head" else PROJECTIONS[key.split(".", 3)[3]]
    shards = unit["shards"]
    if len(shards) != len(rows) or {s[0]: s[3] for s in shards} != {name: count * dims for name, count in rows.items()}:
        raise ValueError(f"bad source split at {key}")


def check_engine(meta, summary, scheme, v, trace):
    load = meta["load"]
    validate_load(f"{scheme}-{v}", summary)
    if (
        meta["settings"] != settings(scheme, v, trace)
        or meta["fusion"] is not True
        or load["loader"] != "AscendOnlineLoader"
    ):
        raise ValueError("unmatched settings or loader")
    shapes = expected_shapes("dense", 1, False)
    backbone = meta["backbone"]
    fields = {"weight", "weight_scale"}
    if scheme == "int8":
        fields.update(["weight_offset", "weight_scale_fp32"])
    if backbone.keys() != shapes.keys() or any(
        set(d) != fields or not all(map(is_hash, d.values())) for d in backbone.values()
    ):
        raise ValueError("incomplete backbone evidence")
    retained = expected_bf16()
    storage = dict(weight=N * K * 2)
    if v == "graph":
        shapes["lm_head"] = [N, K]
        del retained["lm_head.weight"]
        storage = expected(scheme)[0]
        if meta["head"] != {"int8": "AscendOnlineInt8LMHeadMethod", "mxfp8": "AscendOnlineMXFP8LMHeadMethod"}[scheme]:
            raise ValueError("wrong online head")
    elif meta["head"] not in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
        raise ValueError("wrong BF16 head")
    if scheme == "int8":
        for key, (n, _) in shapes.items():
            retained[key + ".weight_scale"] = n * 2
            retained[key + ".weight_offset"] = n * 2
    if (
        meta["storage"] != storage
        or load["bf16"] != retained
        or sorted(load["converted"]) != sorted(shapes)
        or load["hif8"]
    ):
        raise ValueError("unexpected retained parameters or head storage")
    before = load["before"]["allocated"]
    after = load["after"]["allocated"]
    peak = load["after"]["peak_allocated"]
    if (
        not 0 <= before < after <= peak <= load["after"]["peak_reserved"]
        or not math.isfinite(load["load_seconds"])
        or load["load_seconds"] <= 0
    ):
        raise ValueError("invalid allocator statistics")
    row = dict(
        scheme=scheme,
        variant=v,
        trace=trace,
        targets=len(shapes),
        head_bytes=sum(storage.values()),
        live_bytes=after - before,
        peak_bytes=peak - before,
        above_live=peak - after,
        seconds=load["load_seconds"],
        source_count=None,
        source_peak=None,
        head_order=None,
        pending=None,
        lifetime_pass=None,
    )
    if trace:
        if load["history_limit"] != 500000:
            raise ValueError("invalid trace limit")
        report = check_lifetimes(dict(load, world=1), shapes, {}, check_fragments=check_fragment)
        if report["source_bytes"] != summary["source_bytes"]:
            raise ValueError("inconsistent BF16 source bytes")
        units = load["units"]
        names = sorted(units, key=lambda name: units[name]["alloc"])
        row.update(
            source_count=report["peak_layers"],
            source_peak=report["peak_source_bytes"],
            head_order=names.index("lm_head") + 1 if v == "graph" else None,
            pending=report["pending_reads"],
            lifetime_pass=report["passed"],
        )
    elif any(k in load for k in ("units", "trace_length", "history_limit")):
        raise ValueError("control recorded history")
    return row


def timing(run, scheme, trace):
    reverse = not trace
    variants = list(reversed(VARIANTS)) if reverse else list(VARIANTS)
    if (
        run["order"] != variants
        or run["trace"] is not trace
        or run["scheme"] != scheme
        or not run["card"].isdecimal()
        or set(run["prompts"]) != {"1", "8"}
        or not all(map(is_hash, run["prompts"].values()))
    ):
        raise ValueError("wrong workload or launch order")
    if set(run["replay"]) != set(VARIANTS):
        raise ValueError("incomplete graph evidence")
    for replay in run["replay"].values():
        if not {"1", "8"} <= replay.keys() <= {"1", "2", "4", "8"} or any(
            type(n) is not int or n <= 0 for n in replay.values()
        ):
            raise ValueError("invalid graph replay")
    times = run["times"]
    if len(times) != len(BATCHES) * BLOCKS * 4:
        raise ValueError("incomplete timings")
    blocks = []
    offset = 0
    for batch in reversed(BATCHES) if reverse else BATCHES:
        for i in range(BLOCKS):
            group = times[offset : offset + 4]
            offset += 4
            for p, (r, v) in enumerate(zip(group, order(i, reverse), strict=True)):
                if (r["batch"], r["block"], r["position"], r["variant"]) != (batch, i, p, v):
                    raise ValueError("wrong measurement order")
                if (
                    not is_hash(r["output"])
                    or len(r["ttft"]) != batch
                    or len(r["tpot"]) != batch
                    or not all(math.isfinite(t) and t > 0 for t in [r["elapsed"], *r["ttft"], *r["tpot"]])
                ):
                    raise ValueError("bad timing sample")
            elapsed = {v: sum(r["elapsed"] for r in group if r["variant"] == v) for v in VARIANTS}
            blocks.append(
                dict(
                    scheme=scheme,
                    trace=trace,
                    batch=batch,
                    block=i,
                    first=group[0]["variant"],
                    base_seconds=elapsed["base"],
                    joint_seconds=elapsed["graph"],
                    ratio=elapsed["base"] / elapsed["graph"],
                )
            )
    return blocks


def summarize(runs, blocks):
    summaries = []
    for scheme in SCHEMES:
        for batch in BATCHES:
            for phase in ("trace", "control", "combined"):
                trials = [
                    r
                    for r in runs
                    if r["scheme"] == scheme and (phase == "combined" or r["trace"] == (phase == "trace"))
                ]
                rows = [x for r in trials for x in r["times"] if x["batch"] == batch]
                matched = [
                    r
                    for r in blocks
                    if r["scheme"] == scheme
                    and r["batch"] == batch
                    and (phase == "combined" or r["trace"] == (phase == "trace"))
                ]
                if len(matched) != (16 if phase == "combined" else 8):
                    raise ValueError("incomplete block coverage")
                row = dict(
                    scheme=scheme,
                    batch=batch,
                    phase=phase,
                    blocks=len(matched),
                    faster=sum(x["ratio"] > 1 for x in matched),
                    median_ratio=median(x["ratio"] for x in matched),
                    min_ratio=min(x["ratio"] for x in matched),
                    max_ratio=max(x["ratio"] for x in matched),
                )
                for v, key in zip(VARIANTS, ("base", "joint"), strict=True):
                    sub = [x for x in rows if x["variant"] == v]
                    row[key + "_first_ratio"] = median(x["ratio"] for x in matched if x["first"] == v)
                    row[key + "_tps"] = batch * 64 / median(r["elapsed"] for r in sub)
                    row[key + "_ttft_ms"] = median(t for r in sub for t in r["ttft"])
                    row[key + "_tpot_ms"] = median(t for r in sub for t in r["tpot"])
                    row[key + "_distinct_outputs"] = len({x["output"] for x in sub})
                summaries.append(row)
    return summaries


def compare(root):
    runs = []
    blocks = []
    memory = []
    engines = set()
    weights = {}
    for tag in RUNS:
        scheme, mode = tag.split("-")
        trace = mode == "trace"
        path = root / tag
        run = json.loads((path / "run.json").read_bytes())
        blocks.extend(timing(run, scheme, trace))
        runs.append(run)
        lines = (path / "load.log").read_text(encoding="utf8").splitlines()
        if sum(line == f"PASS {scheme} {trace}" for line in lines) != 1 or [
            line for line in lines if line.startswith("ENGINE ")
        ] != [f"ENGINE {scheme}-{v}" for v in run["order"]]:
            raise ValueError("wrong engine order or missing completion")
        loads = [json.loads(line.split("OQ_SUMMARY ", 1)[1]) for line in lines if "OQ_SUMMARY " in line]
        for v, summary in zip(run["order"], loads, strict=True):
            meta = json.loads((path / (v + ".json")).read_bytes())
            if type(meta["pid"]) is not int or meta["pid"] <= 0 or meta["pid"] in engines:
                raise ValueError("expected independent engines")
            engines.add(meta["pid"])
            memory.append(check_engine(meta, summary, scheme, v, trace))
            if weights.setdefault(scheme, meta["backbone"]) != meta["backbone"]:
                raise ValueError("different backbone contents")
    if any(r["prompts"] != runs[0]["prompts"] or r["card"] != runs[0]["card"] for r in runs):
        raise ValueError("different input or device")
    return dict(results=summarize(runs, blocks), blocks=blocks, memory=memory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    tables = compare(root)
    for name, rows in tables.items():
        write(root / (name + ".csv"), rows)
    if any(r["lifetime_pass"] is False for r in tables["memory"]):
        raise ValueError("overlapping short-lived BF16 sources or pending reads")
