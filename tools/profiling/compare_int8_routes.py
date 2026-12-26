# SPDX-License-Identifier: Apache-2.0
"""Validate EP2 INT8 schedule controls and compare both workers' device traces."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from tools.profiling.compare_int8_schedule import MODES, expected_steps
from tools.profiling.compare_int8_startup import check_manifest, manifest_id, write
from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes
from tools.profiling.compare_tp2_mxfp8 import DURATION, OUTSIDE, START, deduplicate, signature, time_us
from tools.profiling.probe_int8_schedule import SIZES
from tools.profiling.profile_int8_routes import BASE, ENGINES, SELECTED, SWITCH, digest, inputs, schedule, settings
from tools.profiling.run_int8_startup import check_cards


def validate_steps(steps, case, engine):
    expected = expected_steps(schedule(case), True)
    if len(steps) != 4 or [s["tokens"] for s in steps] != expected:
        raise ValueError("unexpected schedule")
    for pos, s in enumerate(steps, 1):
        graphs = s["graphs"]
        tokens = s["tokens"]
        should_replay = engine == "graph" and 128 not in tokens
        if graphs != ([32] if should_replay else []):
            raise ValueError("unexpected graph")
        if len(s["routes"]) > 1 or (not graphs and not s["routes"]):
            raise ValueError("ambiguous communication trace")
        for route in s["routes"]:
            n = route["tokens"]
            if n != sum(tokens) and n != sum(tokens) + sum(tokens) % 2 and not (graphs and n == 32):
                raise ValueError("unexpected token budget")
            normal = "MC2" if n <= route["capacity"] else "ALLGATHER"
            expected_route = "ALLGATHER" if case in SWITCH and pos >= 3 else normal
            if route["default"] != normal or route["used"] != expected_route:
                raise ValueError("wrong communication policy")


def validate_trial(r, engine):
    if r["profiled"] is not (tuple(r["target"]) == SELECTED[0]):
        raise ValueError("wrong trace selection")
    validate_batch(r, engine)


def validate_batch(r, engine):
    target = tuple(r["target"])
    case = r["case"]
    if (
        r["inputs"] != digest(inputs(target, case))
        or r["lengths"] != schedule(case)
        or not re.fullmatch("[a-f0-9]{64}", r["peers"])
    ):
        raise ValueError("wrong input or peer digest")
    if len(r["tokens"]) != 4 or len(r["scores"]) != 4:
        raise ValueError("incomplete decision trace")
    for token, scores in zip(r["tokens"], r["scores"], strict=True):
        choices = dict(scores)
        if (
            not 5 <= len(scores) <= 6
            or len(choices) != len(scores)
            or type(token) is not int
            or any(type(k) is not int or not 0 <= k < 248320 or not math.isfinite(v) or v > 1e-5 for k, v in scores)
            or scores != sorted(scores, key=lambda p: (-p[1], p[0]))
            or choices.get(token) != scores[0][1]
        ):
            raise ValueError("invalid greedy candidates")
    traces = r["traces"]
    if (
        [w["rank"] for w in traces] != [0, 1]
        or traces[0]["steps"] != traces[1]["steps"]
        or len({w["pid"] for w in traces}) != 2
    ):
        raise ValueError("inconsistent workers")
    validate_steps(traces[0]["steps"], case, engine)


def validate_run(run, engine, mode, cards):
    if (
        run["mode"] != mode
        or run["engine"] != engine
        or run["config"] != settings(mode, engine)
        or run["cards"] != cards
        or run["stable"] != [270, 270]
        or len(run["audits"]) != 2
    ):
        raise ValueError("invalid engine")
    for rank, audit in enumerate(run["audits"]):
        owners = {
            f"language_model.model.layers.{i}.mlp.experts.routed_experts": list(range(128 * rank, 128 * (rank + 1)))
            for i in range(40)
        }
        if (
            audit["rank"] != rank
            or audit["experts"] != owners
            or audit["captured"] != (SIZES if engine == "graph" else [])
        ):
            raise ValueError("wrong workers or captured sizes")
        check_projections(audit, expected_shapes("moe", 2, True), "int8")
    cases = BASE if engine == "graph" else BASE + SWITCH
    if [(tuple(r["target"]), r["case"]) for r in run["rows"]] != [(t, c) for t in SELECTED for c in cases]:
        raise ValueError("missing or reordered route trials")
    for r in run["rows"]:
        validate_trial(r, engine)
    ids = {tuple(w["pid"] for w in r["traces"]) for r in run["rows"]}
    if len(ids) != 1:
        raise ValueError("worker pid changed")
    return [run["pid"], *next(iter(ids))]


def compare_decisions(label, engine, mode, left, right):
    if left["target"] != right["target"]:
        raise ValueError("different target")
    if label in ("recipe", "execution") and (left["inputs"] != right["inputs"] or left["lengths"] != right["lengths"]):
        raise ValueError("inconsistent inputs")
    if label == "switch" and (left["inputs"] != right["inputs"] or left["lengths"] != right["lengths"]):
        raise ValueError("intervention changed the inputs")
    if label == "recipe" and left["traces"][0]["steps"] != right["traces"][0]["steps"]:
        raise ValueError("schedule or route mismatch across recipes")

    def first(k, end=None):
        return next((i for i, (x, y) in enumerate(zip(left[k][:end], right[k][:end], strict=True), 1) if x != y), None)

    pos = first("tokens")
    return dict(
        kind=label,
        engine=engine,
        mode=mode,
        index=left["target"][2],
        base=left["case"],
        case=right["case"],
        first_score=first("scores", pos),
        first_token=pos,
        left_id=left["tokens"][-1],
        right_id=right["tokens"][-1],
        score3_equal=left["scores"][:3] == right["scores"][:3] if pos is None or pos >= 3 else None,
        peer_equal=left["peers"] == right["peers"] if left["inputs"] == right["inputs"] else None,
    )


def compare(runs):
    values = {(e, m, tuple(r["target"]), r["case"]): r for (e, m), run in runs.items() for r in run["rows"]}
    pairs = []
    for t in SELECTED:
        for e in ENGINES:
            for c in BASE if e == "graph" else BASE + SWITCH:
                pairs.append(
                    compare_decisions("recipe", e, "both", values[e, "online", t, c], values[e, "offline", t, c])
                )
        for m in MODES:
            for c in BASE:
                pairs.append(
                    compare_decisions("execution", "both", m, values["graph", m, t, c], values["eager", m, t, c])
                )
            for e in ENGINES:
                for c in ("retire", "mixed"):
                    pairs.append(compare_decisions("schedule", e, m, values[e, m, t, "full"], values[e, m, t, c]))
            for c in SWITCH:
                forced = values["eager", m, t, c]
                pairs.append(
                    compare_decisions("switch", "eager", m, values["eager", m, t, c.removesuffix("_ag")], forced)
                )
                pairs.append(compare_decisions("mixed_control", "eager", m, values["eager", m, t, "mixed"], forced))
    return pairs


def read_runs(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    check_manifest(manifest["online"], 14)
    check_manifest(manifest["offline"], 41)
    if (
        manifest["topologies"] != ["ep2"]
        or manifest["offline"]["source"] != manifest_id(manifest["online"])
        or not re.fullmatch("[a-f0-9]{64}", manifest["offline"]["description"])
    ):
        raise ValueError("inconsistent source")
    cards = check_cards("ep2", ",".join(manifest["cards"]))
    runs = {}
    workers = set()
    expected = None
    for e in ENGINES:
        for mode in MODES:
            r = json.loads((root / f"{e}-{mode}" / "probe.json").read_bytes())
            pids = validate_run(r, e, mode, cards)
            if len(set(pids) - workers) != 3:
                raise ValueError("duplicate worker")
            workers.update(pids)
            layout = [(a["rank"], a["experts"], a["projections"]) for a in r["audits"]]
            if expected is not None and layout != expected:
                raise ValueError("weights or scales changed")
            expected = layout
            runs[e, mode] = r
    return runs


def identify(counts):
    """Classify only complete 40-layer dispatch/combine pairs, not HCCL names."""
    markers = ("MoeDistributeDispatchV3", "MoeDistributeCombineV3", "MoeInitRoutingV3", "MoeFinalizeRoutingV2")
    seen = tuple(counts[k] for k in markers)
    if seen == (40, 40, 0, 0):
        return "MC2"
    if seen == (0, 0, 40, 40):
        return "ALLGATHER"
    raise ValueError(f"unexpected expert kernels {seen}")


def split_trace(rows, comm, card):
    if {r["Device_id"] for r in rows} != {card}:
        raise ValueError("wrong NPU")
    rows = deduplicate(rows, comm)
    starts = [time_us(r, START) for r in rows]
    if starts != sorted(starts):
        raise ValueError("out of order trace")
    stops = [i for i, r in enumerate(rows) if r["Type"] == "_categorical_sample_kernel"]
    if len(stops) != 4 or any(
        r["Type"] in ("RmsNorm", "QuantBatchMatmulV3", "GroupedMatmul") for r in rows[stops[-1] + 1 :]
    ):
        raise ValueError("expected four sampling boundaries")
    steps = []
    for i, stop in enumerate(stops):
        begin = 0 if i == 0 else stops[i - 1] + 1
        window = rows[begin : stop + 1]
        counts = Counter(r["Type"] for r in window)
        route = identify(counts)
        if (
            counts["RmsNorm"] != 1
            or counts["AddRmsNorm"] + counts["AddRmsNormDynamicQuant"] != 80
            or counts["QuantBatchMatmulV3"] != 190
            or counts["GroupedMatmul"] != 40
            or counts["GroupedMatmulSwigluQuantV2"] != 40
        ):
            raise ValueError(f"incomplete layer trace at {i + 1}")
        # Model ID is only meaningful for captured operations, not every Triton or HCCL task.
        models = {r["Model ID"] for r in window} - {OUTSIDE}
        if len(models) > 1:
            raise ValueError("multiple captured models in one step")
        comm_rows = [r for r in window if r["Accelerator Core"] == "COMMUNICATION"]
        info = dict(
            step=i + 1,
            route=route,
            graph=bool(models),
            operators=len(window),
            linear=counts["QuantBatchMatmulV3"],
            expert=counts["GroupedMatmul"] + counts["GroupedMatmulSwigluQuantV2"],
            dispatch=counts["MoeDistributeDispatchV3"],
            combine=counts["MoeDistributeCombineV3"],
            init=counts["MoeInitRoutingV3"],
            finalize=counts["MoeFinalizeRoutingV2"],
            collectives=len(comm_rows),
            allreduce=sum(r["Type"].startswith("hcom_allReduce") for r in comm_rows),
            allgather=sum(r["Type"].startswith("hcom_allGather") for r in comm_rows),
            elapsed_us=float(time_us(window[-1], START) + time_us(window[-1], DURATION) - time_us(window[0], START)),
        )
        steps.append((info, signature(window), signature(comm_rows), counts))
    return steps, signature(rows)


def trace_file(folder, case, rank, card):
    base = folder / f"{case}-{rank}-kernel_details.csv.gz"
    with gzip.open(base, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(folder / f"{case}-{rank}-communication.json.gz", "rb") as f:
        comm = json.load(f)
    return split_trace(rows, comm, card)


def compare_traces(root, runs):
    rows = []
    diffs = []
    for engine in ENGINES:
        for case in BASE if engine == "graph" else BASE + SWITCH:
            for rank in (0, 1):
                by_mode = []
                for mode in MODES:
                    run = runs[engine, mode]
                    (record,) = [r for r in run["rows"] if r["case"] == case and r["profiled"]]
                    trace = record["traces"][rank]["steps"]
                    steps, whole = trace_file(root / f"{engine}-{mode}", case, rank, run["cards"][rank])
                    for (data, _, _, _), s in zip(steps, trace, strict=True):
                        if data["graph"] != bool(s["graphs"]):
                            raise ValueError("graph marker disagrees with replay hook")
                        if s["routes"] and data["route"] != s["routes"][0]["used"]:
                            raise ValueError("kernel dispatch disagrees with route hook")
                    by_mode.append((steps, whole))
                (left, base), (right, ref) = by_mode
                for (x, a, h1, c1), (y, b, h2, c2) in zip(left, right, strict=True):
                    if x["route"] != y["route"]:
                        raise ValueError("different kernel routes")
                    key = dict(engine=engine, case=case, rank=rank, step=x["step"])
                    for mode, delta in (("online", a - b), ("offline", b - a)):
                        for sig, num in sorted(delta.items()):
                            diffs.append(dict(**key, mode=mode, count=num, operator=sig[0], signature=json.dumps(sig)))
                    step_trace = trace[x["step"] - 1]
                    rows.append(
                        dict(
                            engine=engine,
                            case=case,
                            rank=rank,
                            tokens=sum(step_trace["tokens"]),
                            **x,
                            offline_operators=y["operators"],
                            offline_elapsed_us=y["elapsed_us"],
                            hccl_equal=h1 == h2,
                            counts_equal=c1 == c2,
                            signatures_equal=a == b,
                            whole_equal=base == ref,
                            online_only=sum((a - b).values()),
                            offline_only=sum((b - a).values()),
                        )
                    )
    return rows, diffs


def report(path):
    runs = read_runs(path)
    pairs = compare(runs)
    traces, diffs = compare_traces(path, runs)
    return pairs, traces, diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    path = p.parse_args().folder
    pairs, traces, diffs = report(path)
    write(path / "pairs.csv", pairs)
    write(path / "traces.csv", traces)
    if diffs:
        write(path / "differences.csv", diffs)
    print("Checked", len(pairs), "comparisons,", len(traces), "paired rank steps,", len(diffs), "signature differences")
