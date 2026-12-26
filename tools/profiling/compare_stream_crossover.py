# SPDX-License-Identifier: Apache-2.0
"""Audit paired streaming experiments with a fresh online service and long-lived controls."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling import bench_joint_stream as joint
from tools.profiling.arrival_mxfp8 import percentile
from tools.profiling.bench_stream_crossover import CASES, CONTROLS, MODES, ONLINE, schedule
from tools.profiling.compare_joint_stream import services
from tools.profiling.compare_stream_int8 import window


def lifecycle(data):
    reports = data["reports"]
    scheme = data["scheme"]
    if set(reports) != set(MODES) or len({p for r in reports.values() for p in (r["pid"], r["worker"]["pid"])}) != 8:
        raise ValueError("expected four distinct service and worker pairs")
    first, a, b, last = (reports[key] for key in MODES)
    if not (
        first["ready"] < a["start"]
        and a["ready"] < b["start"]
        and b["ready"] < first["end"] < last["start"] < last["ready"] < last["end"] < a["end"] < b["end"] < math.inf
    ):
        raise ValueError("offline controls must span both phases")
    for phase in ONLINE:
        for control in CONTROLS:
            order = ["online", "offline"] if phase == "first" else ["offline", "online"]
            services(
                dict(
                    scheme=scheme,
                    card=data["card"],
                    order=order,
                    end=reports[phase]["end"],
                    reports={"online": reports[phase], "offline": reports[control]},
                )
            )
    # Initial warmup covers all closed-loop widths plus two bursts of eight.
    warm = sum(v[2] for v in joint.CASES.values()) + 16
    measured = 6 * sum(joint.CASES[c][-1] for c in CASES[scheme])
    for slot, report in reports.items():
        phases = 2 if slot in CONTROLS else 1
        expected = warm + phases * (1 + measured)
        if report["posts"] != expected or report["success"] != expected or report["shutdown"] != 0:
            raise ValueError("incomplete HTTP log or service shutdown")


def telemetry(row, hz, history):
    result = {}
    device = row["device"]
    if not 0 < device["power"] < math.inf or not 0 < device["temp"] < math.inf or not 0 < hz < math.inf:
        raise ValueError("invalid device or CPU counter")
    for role in ("client", "api", "worker"):
        before, after = row["before"][role], row["after"][role]
        key = role, "driver" if role == "client" else row["slot"]
        prev = history.get(key, before)
        if prev["born"] != before["born"] or before["born"] != after["born"]:
            raise ValueError("process changed")
        for metric in ("ticks", "voluntary", "involuntary"):
            if not 0 <= prev[metric] <= before[metric] <= after[metric] < math.inf:
                raise ValueError("decreasing CPU counter")
        history[key] = after
        result[role + "_cpu_s"] = (after["ticks"] - before["ticks"]) / hz
        result[role + "_involuntary"] = after["involuntary"] - before["involuntary"]
        result[role + "_core_start"] = before["core"]
        result[role + "_core_end"] = after["core"]
    return dict(result, watts=device["power"], celsius=device["temp"])


def collect(data):
    lifecycle(data)
    scheme = data["scheme"]
    reports = data["reports"]
    groups = {}
    windows = []
    history = {}
    plan = [(p, *item) for p in ONLINE for item in schedule(scheme, p)]
    end = 0
    for pos, (row, expected) in enumerate(zip(data["rows"], plan, strict=True)):
        t = row["trial"]
        phase, repeat, case, slot = expected
        if (row["phase"], t["repeat"], t["case"], row["slot"]) != expected:
            raise ValueError("incorrect rotation")
        ready = reports["b" if phase == "first" else "last"]["ready"]
        if not max(ready, end) <= row["start"] < row["end"] <= reports[phase]["end"] or not (
            0 < t["duration"] <= row["end"] - row["start"] + 1e-6
        ):
            raise ValueError("overlap or invalid duration")
        end = row["end"]
        stats = window(t)
        metrics = telemetry(row, data["hz"], history)
        windows.append(
            dict(
                scheme=scheme,
                phase=phase,
                case=case,
                repeat=repeat,
                slot=slot,
                position=1 + pos % 3,
                **metrics,
                **{k: v for k, v in stats.items() if k not in ("case", "repeat")},
            )
        )
        group = groups.setdefault((case, repeat), {})
        if group and t["inputs"] != next(iter(group.values()))["inputs"]:
            raise ValueError("input mismatch")
        group[phase, slot] = t
    return groups, windows


def block(scheme, case, repeat, group, phase):
    trials = [group[phase, s] for s in (phase, *CONTROLS)]
    rows = [t["requests"] for t in trials]
    dur, a, b = [t["duration"] for t in trials]
    same = sum(x["tokens"] == y["tokens"] == z["tokens"] for x, y, z in zip(*rows, strict=True))
    return dict(
        scheme=scheme,
        phase=phase,
        case=case,
        repeat=repeat,
        count=len(rows[0]),
        same=same,
        online=dur,
        a=a,
        b=b,
        ratio=(a + b) / (2 * dur),
        ratio_a=a / dur,
        ratio_b=b / dur,
        control_ratio=b / a,
        slower_both=dur > max(a, b),
    )


def summarize(scheme, case, phase, blocks, groups):
    subset = [r for r in blocks if r["case"] == case and (phase == "both" or phase == r["phase"])]
    totals = {k: sum(r[k] for r in subset) for k in ("online", "a", "b")}
    dur, a, b = totals.values()
    ratios = [r["ratio"] for r in subset]
    count = sum(r["count"] for r in subset)
    result = dict(
        scheme=scheme,
        case=case,
        phase=phase,
        blocks=len(subset),
        count=count,
        same=sum(r["same"] for r in subset),
        ratio=(a + b) / (2 * dur),
        ratio_a=a / dur,
        ratio_b=b / dur,
        control_ratio=b / a,
        median=median(ratios),
        minimum=min(ratios),
        maximum=max(ratios),
        at_least_98=sum(v >= 0.98 for v in ratios),
        slower_both=sum(r["slower_both"] for r in subset),
    )
    for role, seconds in totals.items():
        requests = [
            req
            for r in subset
            for req in groups[case, r["repeat"]][r["phase"], r["phase"] if role == "online" else role]["requests"]
        ]
        result[role + "_tps"] = count * joint.CASES[case][1] / seconds
        result[role + "_rps"] = count / seconds
        for metric in ("ttft", "tpot", "latency"):
            values = [r[metric] * 1000 for r in requests]
            result[role + "_" + metric + "_p95_ms"] = percentile(values, 0.95)
            result[role + "_" + metric + "_p99_ms"] = percentile(values, 0.99)
    return result


def activity(data, windows, samples):
    """Use only samples taken wholly inside the window. Ticks cover all threads in a worker."""
    prev = 0
    for s in samples:
        if not prev < s["start"] <= s["end"] < math.inf:
            raise ValueError("out of order sample")
        prev = s["end"]
    for row, result in zip(data["rows"], windows, strict=True):
        section = [s for s in samples if row["start"] <= s["start"] and s["end"] <= row["end"]]
        if len(section) < 2 or section[-1]["start"] - section[0]["start"] < row["trial"]["duration"] / 2:
            raise ValueError("insufficient process sampling")
        elapsed = section[-1]["start"] - section[0]["start"]
        active = row["slot"]
        occupied = {}
        affinity = []
        for slot in (*CONTROLS, row["phase"]):
            records = [s["workers"][slot] for s in section]
            ticks = records[0]["ticks"]
            born = records[0]["born"]
            for record in records:
                if (
                    record["pid"] != data["reports"][slot]["worker"]["pid"]
                    or record["born"] != born
                    or not 0 <= ticks <= record["ticks"] < math.inf
                    or not record["cores"]
                ):
                    raise ValueError("inconsistent worker sample")
                ticks = record["ticks"]
                affinity.append(set(record["cores"]))
            if slot == active:
                start = row["before"]["worker"]
                if not (
                    born == start["born"]
                    and start["ticks"] <= records[0]["ticks"] <= ticks <= row["after"]["worker"]["ticks"]
                ):
                    raise ValueError("sample outside active process counters")
            occupied[slot] = (ticks - records[0]["ticks"]) / data["hz"] / elapsed
        result.update(
            samples=len(section),
            sample_s=elapsed,
            shared_cores=len(set.intersection(*affinity)),
            union_cores=len(set.union(*affinity)),
            active_cores=occupied.pop(active),
        )
        result.update(inactive_cores=sum(occupied.values()))


def compare(data, samples=None):
    groups, windows = collect(data)
    if samples is not None:
        activity(data, windows, samples)
    scheme = data["scheme"]
    blocks = []
    agreement = []
    for (case, repeat), group in groups.items():
        blocks.extend(block(scheme, case, repeat, group, p) for p in ONLINE)
        sequences = [t["requests"] for t in group.values()]
        matches = sum(len({r["tokens"] for r in rows}) == 1 for rows in zip(*sequences, strict=True))
        agreement.append(dict(scheme=scheme, case=case, repeat=repeat, count=len(sequences[0]), same=matches))
    summary = [summarize(scheme, c, p, blocks, groups) for c in CASES[scheme] for p in (*ONLINE, "both")]
    return dict(summary=summary, blocks=blocks, windows=windows, agreement=agreement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    samples = None if args.samples is None else [json.loads(line) for line in args.samples.read_text().splitlines()]
    result = compare(json.loads(args.trial.read_bytes()), samples)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
