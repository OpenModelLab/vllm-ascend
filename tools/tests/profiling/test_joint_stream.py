# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from copy import deepcopy

import pytest

from tools.profiling import arrival_mxfp8 as arrival
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling import compare_joint_stream as joint
from tools.profiling.bench_joint_stream import CASES, ORDER, SCENARIOS, SIZES, command, schedule
from tools.profiling.compare_joint_lm_head import expected


def records():
    trials = {}
    output = []
    t = 12
    for repeat, case, index, mode in schedule():
        if (case, repeat) not in trials:
            if case in CASES:
                p, n, width, _, count = CASES[case]
                offsets = [(i // width) * 1.2 for i in range(count)]
            else:
                p, n = 128, 64
                offsets = arrival.arrivals(case)
            requests = []
            for i, offset in enumerate(offsets):
                r = dict(
                    start=offset, prompt=p, output=n, ttft=0.01, tpot=0.001, latency=0.1 + 0.001 * n, tokens=f"{i:064x}"
                )
                if case in arrival.PLANS:
                    r.update(target=offset, body=offset + 0.001)
                requests.append(r)
            inputs = stream.digest([stream.make_body(i + repeat * 1000, p, n)["prompt"] for i in range(len(requests))])
            trials[case, repeat] = dict(
                case=case, repeat=repeat, requests=requests, duration=offsets[-1] + 1, inputs=inputs
            )
        trial = deepcopy(trials[case, repeat])
        end = t + trial["duration"]
        output.append(dict(trial=trial, index=index, mode=mode, start=t, end=end))
        t = end
    return output


def trial(scheme="int8"):
    meta = {}
    for j, mode in enumerate(("online", "offline")):
        audit = dict(graph_mode="FULL_DECODE_ONLY", captured=SIZES, total=42, device="A5")
        worker = dict(pid=7 + j, card="0", at=2 + 5 * j, audit=audit)
        decode = dict(pid=7 + j, tokens=1, stable=145, at=3 + 5 * j)
        meta[mode] = dict(
            pid=20 + j,
            scheme=scheme,
            mode=mode,
            shutdown=0,
            preemptions=0,
            worker=worker,
            decode=decode,
            start=1 + 5 * j,
            ready=4 + 5 * j,
            command=command("MODEL", "SOCKET", scheme, mode),
            loads=[expected(scheme)[1]] if mode == "online" else [],
        )
    return dict(card="0", order=list(meta), reports=meta, scheme=scheme, end=1000)


def test_interleaving():
    plan = list(schedule())
    assert len(plan) == 84
    assert Counter(x[3] for x in plan) == {"online": 42, "offline": 42}
    for case in SCENARIOS:
        for repeat in range(1, 4):
            seq = [v for r, c, _, v in plan if (r, c) == (repeat, case)]
            assert tuple(seq) in (ORDER, ORDER[2:] + ORDER[:2])


@pytest.mark.parametrize("scheme", ["int8", "mxfp8"])
def test_flags(scheme):
    a, b = [command("MODEL", "SOCKET", scheme, m) for m in ORDER[:2]]
    assert a[:5] == b[:5] == ["vllm", "serve", "MODEL", "--uds", "SOCKET"]
    assert "lm_head" in a[-1] and "ascend_online" in a and "--quantization-config" not in b
    assert ("--quantization" in b) == (scheme == "int8")


@pytest.mark.parametrize("field", ["overlap", "duration", "case", "mode", "index", "missing"])
def test_invalid_windows(field):
    rows = records()
    if field == "overlap":
        rows[0]["end"] += 1
    elif field == "duration":
        rows[0]["trial"]["duration"] += 5
    elif field == "case":
        rows[0]["trial"]["case"] = "pressure"
    elif field == "missing":
        rows.pop()
    else:
        rows[0][field] = None
    with pytest.raises(ValueError):
        joint.windows(rows, 9, 1000)


@pytest.mark.parametrize("field", ["preemptions", "loads", "stable", "card", "pid", "at"])
def test_service_guard(monkeypatch, field):
    monkeypatch.setattr(joint, "weights", lambda *a: 42)
    data = trial()
    assert joint.services(data) == 9
    r = data["reports"]["offline"]
    if field in ("preemptions", "loads"):
        r[field] = 1
    elif field == "card":
        r["worker"][field] = "1"
    else:
        r["decode"][field] = 0
    with pytest.raises(ValueError):
        joint.services(data)


def test_combined(monkeypatch):
    monkeypatch.setattr(joint, "weights", lambda *a: 42)
    data = trial()
    data["rows"] = records()
    data["rows"][0]["trial"]["requests"][0]["tokens"] = "a" * 64
    summary, pairs = joint.compare(data)
    assert len(pairs) == 42 and len(summary) == 7
    assert sum(x["count"] for x in summary) == 3000
    assert sum(x["equal"] for x in summary) == 2999
    assert all(x["total_ratio"] == 1 and x["at_least_98"] == 6 for x in summary)
    assert summary[0]["repeat_variation"] == 1 and not summary[0]["stable_recipe_split"]
