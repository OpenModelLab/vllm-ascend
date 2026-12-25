# SPDX-License-Identifier: Apache-2.0
"""Compare schedule, scores and first differing greedy decisions for matched INT8 engines."""

import argparse
import json
import math
import re
from pathlib import Path

from tools.profiling.bench_stream_mxfp8 import digest
from tools.profiling.compare_int8_startup import check_manifest, manifest_id, write
from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes
from tools.profiling.probe_int8_schedule import CASES, OUTPUT, SIZES, TARGETS, config, plan, prompts
from tools.profiling.run_int8_startup import check_cards

MODES = ("online", "offline")


def expected_steps(lengths, delayed):
    """A completed slot can be reused immediately or one scheduler iteration later."""
    running = []
    waiting = list(lengths)
    reserved = 0
    trace = []
    while waiting or running:
        count = 32 - (reserved if delayed else len(running))
        incoming = waiting[:count]
        del waiting[: len(incoming)]
        trace.append([1] * len(running) + [128] * len(incoming))
        active = running + incoming
        reserved = len(active)
        running = [n - 1 for n in active if n > 1]
    return trace


def check_trace(row):
    case = row["case"]
    lengths = plan(case)
    steps = row["steps"]
    events = row["events"]
    if len(steps) != 2 or steps[0] != steps[1] or len(events) != 2 or events[0] != events[1]:
        raise ValueError("unmatched ranks")
    trace = steps[0]
    if (
        row["lengths"] != lengths
        or len(trace) < OUTPUT
        or trace[0] != [128] * min(32, len(lengths))
        or any(len(s) > 32 or not s or any(n not in (1, 128) for n in s) for s in trace)
        or sum(s.count(128) for s in trace) != len(lengths)
        or sum(s.count(1) for s in trace) != sum(lengths) - len(lengths)
    ):
        raise ValueError("unexpected scheduled tokens")
    if not any(trace == expected_steps(lengths, delayed) for delayed in (False, True)):
        raise ValueError("unexpected admission, retirement or target step")
    if len(lengths) > 32 and not any(1 in s and 128 in s for s in trace):
        raise ValueError("no mixed step")
    decoded = [[i, next(size for size in SIZES if size >= len(s))] for i, s in enumerate(trace) if 128 not in s]
    if events[0] != decoded:
        raise ValueError("incorrect graph events")


def check_scores(row):
    if len(row["tokens"]) != OUTPUT or len(row["scores"]) != OUTPUT:
        raise ValueError("incomplete sequence")
    for token, scores in zip(row["tokens"], row["scores"], strict=True):
        choices = dict(scores)
        if (
            len(choices) != len(scores)
            or not 5 <= len(choices) <= 6
            or type(token) is not int
            or token not in choices
            or any(type(k) is not int or not 0 <= k < 248320 or not math.isfinite(v) or v > 1e-5 for k, v in scores)
            or scores != sorted(scores, key=lambda p: (-p[1], p[0]))
            or choices[token] != scores[0][1]
        ):
            raise ValueError("invalid greedy score")


def check_run(run, topology, mode, cards):
    if (
        run["topology"] != topology
        or run["mode"] != mode
        or run["cards"] != cards
        or run["config"] != config(topology, mode)
        or run["stable"] != [270, 270]
        or type(run["pid"]) is not int
        or run["pid"] <= 0
        or len(run["audits"]) != 2
    ):
        raise ValueError("engine or config mismatch")
    ep = topology == "ep2"
    for rank, audit in enumerate(run["audits"]):
        ids = list(range(rank * 128, (rank + 1) * 128)) if ep else list(range(256))
        owners = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": ids for i in range(40)}
        if audit["rank"] != rank or audit["captured"] != SIZES or audit["experts"] != owners:
            raise ValueError("unexpected capture or experts")
        check_projections(audit, expected_shapes("moe", 2, ep), "int8")
    expected = [(i, t, c) for i in (1, 2) for t in TARGETS for c in (CASES if i == 1 else reversed(CASES))]
    if [(r["loop"], tuple(r["target"]), r["case"]) for r in run["rows"]] != expected:
        raise ValueError("missing or reordered probes")
    for row in run["rows"]:
        if row["prompts"] != digest(prompts(row["target"], row["case"])) or not re.fullmatch(
            "[a-f0-9]{64}", row["peers"]
        ):
            raise ValueError("unmatched inputs or invalid peer digest")
        check_trace(row)
        check_scores(row)


def decision(left, right):
    """Only compare scores while both greedy sequences have the same input prefix."""

    def first(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None)

    pos = first(left["tokens"], right["tokens"])
    score = first(left["scores"][:pos], right["scores"][:pos])
    result = dict(
        equal=pos is None, first_score=score, first_token=pos, common_prefix=OUTPUT if pos is None else pos - 1
    )
    for label, r, other in (("left", left, right), ("right", right, left)):
        data = dict(token=None, runner_up=None, margin=None, alternate_gap=None, step=None, graph=None)
        if pos is not None:
            candidates = r["scores"][pos - 1]
            token = r["tokens"][pos - 1]
            runner = next(k for k, v in candidates if k != token)
            gap = dict(candidates).get(other["tokens"][pos - 1])
            step = r["steps"][0][pos - 1]
            data.update(
                token=token,
                runner_up=runner,
                margin=candidates[0][1] - dict(candidates)[runner],
                alternate_gap=None if gap is None else candidates[0][1] - gap,
                step=f"{step.count(128)}P+{step.count(1)}D",
                graph=dict(r["events"][0]).get(pos - 1, 0),
            )
        result.update({label + "_" + k: v for k, v in data.items()})
    return result


def compare(topology, runs):
    if runs["online"]["audits"] != runs["offline"]["audits"]:
        raise ValueError("different INT8 weights, scales or placements")
    rows = {(m, tuple(r["target"]), r["case"], r["loop"]): r for m in MODES for r in runs[m]["rows"]}
    pairs = []
    for target in TARGETS:

        def add(kind, left, right, target=target):
            a, b = [rows[m, target, c, i] for m, c, i in (left, right)]
            same_schedule = a["steps"] == b["steps"] and a["events"] == b["events"]
            pairs.append(
                dict(
                    topology=topology,
                    source=target[0],
                    rep=target[1],
                    index=target[2],
                    kind=kind,
                    mode=left[0],
                    other_mode=right[0],
                    base=left[1],
                    case=right[1],
                    loop=left[2],
                    other_loop=right[2],
                    same_schedule=same_schedule,
                    same_peers=(a["peers"] == b["peers"] if left[1] == right[1] else None),
                    **decision(a, b),
                )
            )

        for case in CASES:
            for i in (1, 2):
                add("recipe", ("online", case, i), ("offline", case, i))
            for mode in MODES:
                add("repeat", (mode, case, 1), (mode, case, 2))
                if case != "full":
                    for i in (1, 2):
                        add("schedule", (mode, "full", i), (mode, case, i))
    return pairs


def summary(pairs):
    result = []
    for t in dict.fromkeys(p["topology"] for p in pairs):
        for c in CASES:
            row = dict(topology=t, case=c)
            for kind in ("recipe", "repeat", "schedule"):
                group = [x for x in pairs if (x["topology"], x["case"], x["kind"]) == (t, c, kind)]
                row.update(
                    {
                        kind + "_" + key: v
                        for key, v in dict(
                            count=len(group),
                            same_schedule=sum(x["same_schedule"] for x in group),
                            equal=sum(x["equal"] for x in group),
                            equal_scores=sum(x["first_score"] is None for x in group),
                            first_change=min((x["first_token"] for x in group if not x["equal"]), default=None),
                        ).items()
                    }
                )
            result.append(row)
    return result


def read(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    check_manifest(meta["online"], 14)
    check_manifest(meta["offline"], 41)
    if (
        meta["offline"]["source"] != manifest_id(meta["online"])
        or not meta["topologies"]
        or len(set(meta["topologies"])) != len(meta["topologies"])
    ):
        raise ValueError("unexpected source or topology")
    pairs = []
    pids = set()
    for t in meta["topologies"]:
        if t not in ("ep2", "tp2"):
            raise ValueError("need two devices")
        cards = check_cards(t, ",".join(meta["cards"]))
        runs = {m: json.loads((folder / f"{t}-{m}.json").read_bytes()) for m in MODES}
        for mode, run in runs.items():
            check_run(run, t, mode, cards)
            if run["pid"] in pids:
                raise ValueError("expected fresh engines")
            pids.add(run["pid"])
        pairs.extend(compare(t, runs))
    return summary(pairs), pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    path = p.parse_args().folder
    table, pairs = read(path)
    write(path / "results.csv", table)
    write(path / "pairs.csv", pairs)
