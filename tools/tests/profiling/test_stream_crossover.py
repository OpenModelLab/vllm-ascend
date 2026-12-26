# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from itertools import permutations

import pytest

from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling import compare_joint_stream as joint
from tools.profiling import compare_stream_crossover as cross
from tools.profiling.bench_joint_stream import CASES, SIZES, command
from tools.profiling.bench_stream_crossover import MODES, ONLINE, schedule
from tools.profiling.compare_joint_lm_head import expected


def test_schedule():
    for phase in ONLINE:
        plan = list(schedule("mxfp8", phase))
        assert len(plan) == 54
        for case in ("low1", "high32", "long_output"):
            order = [slot for _, key, slot in plan if case == key]
            triples = [tuple(order[i : i + 3]) for i in range(0, len(order), 3)]
            assert Counter(triples) == Counter(permutations((phase, "a", "b")))


def history(when):
    return {
        role: dict(born=1, ticks=when, voluntary=when, involuntary=when, core=5) for role in ("worker", "client", "api")
    }


@pytest.fixture
def record(monkeypatch):
    monkeypatch.setattr(joint, "weights", lambda *args: 1)
    reports = {}
    for i, (slot, mode) in enumerate(MODES.items()):
        start = (1, 6, 11, 100)[i]
        posts = 162 if mode == "online" else 259
        audit = dict(graph_mode="FULL_DECODE_ONLY", captured=SIZES, total=42, device="A5")
        worker = dict(pid=10 + i, card="0", at=start + 1, audit=audit)
        decode = dict(pid=10 + i, tokens=1, stable=145, at=start + 2)
        reports[slot] = dict(
            mode=mode,
            scheme="int8",
            start=start,
            ready=start + 3,
            end=(90, 200, 201, 190)[i],
            pid=20 + i,
            shutdown=0,
            worker=worker,
            decode=decode,
            preemptions=0,
            posts=posts,
            success=posts,
            command=command("MODEL", "SOCKET", "int8", mode),
            loads=[expected("int8")[1]] if mode == "online" else [],
        )
    rows = []
    for phase, offset in zip(ONLINE, [20, 110], strict=True):
        for i, (repeat, case, slot) in enumerate(schedule("int8", phase)):
            p, n, width, _, count = CASES[case]
            digest = stream.digest([stream.make_body(repeat * 1000 + j, p, n)["prompt"] for j in range(count)])
            requests = [
                dict(
                    start=j // width * 0.2, ttft=0.01, tpot=0.0001, latency=0.1, prompt=p, output=n, tokens=f"{j:064x}"
                )
                for j in range(count)
            ]
            t = offset + 3 * i
            trial = dict(
                case=case, repeat=repeat, requests=requests, inputs=digest, duration=2 if slot == "first" else 1
            )
            rows.append(
                dict(
                    phase=phase,
                    slot=slot,
                    trial=trial,
                    device=dict(power=398, temp=45),
                    before=history(t),
                    after=history(t + 2),
                    start=t,
                    end=t + 2,
                )
            )
    return dict(card="0", scheme="int8", hz=100, rows=rows, reports=reports)


def test_crossover(record):
    record["rows"][0]["trial"]["requests"][0]["tokens"] = "a" * 64
    result = cross.compare(record)
    first, last, both = result["summary"]
    assert first["ratio"] == 0.5 and last["ratio"] == 1
    assert both["ratio"] == pytest.approx(2 / 3)
    assert both["same"] == 191 and both["slower_both"] == 6
    assert both["online_latency_p95_ms"] == 100
    assert sum(x["same"] for x in result["agreement"]) == 95
    assert len(result["windows"]) == 36 and len(result["blocks"]) == 12


@pytest.mark.parametrize(
    "bad",
    [
        "inputs",
        "phase",
        "pid",
        "decode",
        "exit",
        "control",
        "success",
        "power",
        "missing",
        "counter",
        "born",
        "timer",
        "audit",
        "overlap",
        "digest",
    ],
)
def test_reject(record, bad):
    row = record["rows"][0]
    meta = record["reports"]["a"]
    if bad == "inputs":
        row["trial"]["inputs"] = "0" * 64
    elif bad == "phase":
        row["phase"] = "last"
    elif bad == "pid":
        meta["pid"] = record["reports"]["b"]["pid"]
    elif bad == "decode":
        meta["decode"]["stable"] = 144
    elif bad == "exit":
        meta["shutdown"] = -15
    elif bad == "control":
        meta["end"] = 120
    elif bad == "success":
        meta["success"] -= 1
    elif bad == "power":
        row["device"]["power"] = float("nan")
    elif bad == "missing":
        record["rows"].pop()
    elif bad == "counter":
        row["after"]["worker"]["ticks"] = 1
    elif bad == "born":
        row["before"]["api"]["born"] = 2
    elif bad == "timer":
        record["hz"] = 0
    elif bad == "audit":
        meta["worker"]["audit"]["total"] = 43
    elif bad == "overlap":
        row["end"] += 2
    else:
        row["trial"]["requests"][0]["tokens"] = "bad"
    with pytest.raises(ValueError):
        cross.compare(record)


def samples(record):
    for row in record["rows"]:
        for offset in (0.1, 1.3):
            readings = {
                slot: dict(
                    pid=record["reports"][slot]["worker"]["pid"], born=1, cores=[0, 1], ticks=row["start"] + int(offset)
                )
                for slot in (row["phase"], "a", "b")
            }
            yield dict(start=row["start"] + offset, end=row["start"] + offset + 0.01, workers=readings)


def test_samples(record):
    readings = list(samples(record))
    row = cross.compare(record, readings)["windows"][0]
    assert row["samples"] == 2 and row["shared_cores"] == row["union_cores"] == 2
    assert row["active_cores"] == pytest.approx(1 / 120)
    assert row["inactive_cores"] == pytest.approx(1 / 60)


@pytest.mark.parametrize("bad", ["missing", "order", "pid", "born", "counter", "too_early"])
def test_bad_samples(record, bad):
    readings = list(samples(record))
    if bad == "missing":
        readings.pop()
    elif bad == "order":
        readings.reverse()
    elif bad == "pid":
        readings[0]["workers"]["a"]["pid"] += 1
    elif bad == "born":
        readings[0]["workers"]["b"]["born"] += 1
    elif bad == "counter":
        readings[1]["workers"]["a"]["ticks"] = 0
    else:
        readings[0]["workers"]["first"]["ticks"] = 0
    with pytest.raises(ValueError):
        cross.compare(record, readings)
