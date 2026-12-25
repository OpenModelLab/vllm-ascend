# SPDX-License-Identifier: Apache-2.0
"""CPU validation for EP2 mixed decode, route overrides and profiler matching."""

from copy import deepcopy

import pytest

from tools.profiling.compare_int8_routes import compare_decisions, validate_trial
from tools.profiling.compare_int8_schedule import expected_steps
from tools.profiling.profile_int8_routes import BASE, ENGINES, SELECTED, SWITCH, digest, inputs, schedule


def fake(case, engine):
    target = SELECTED[0]
    steps = []
    for i, tokens in enumerate(expected_steps(schedule(case), True)):
        normal = "MC2" if sum(tokens) <= 32 else "ALLGATHER"
        chosen = "ALLGATHER" if case in SWITCH and i >= 2 else normal
        steps.append(
            dict(
                tokens=tokens,
                graphs=[32] if 128 not in tokens and engine == "graph" else [],
                routes=[dict(tokens=sum(tokens), capacity=32, default=normal, used=chosen)],
            )
        )
    return dict(
        target=target,
        case=case,
        profiled=True,
        inputs=digest(inputs(target, case)),
        lengths=schedule(case),
        peers="a" * 64,
        traces=[dict(rank=i, pid=i + 5, steps=deepcopy(steps)) for i in (0, 1)],
        tokens=[0] * 4,
        scores=[[[n, -0.4 - n] for n in range(5)] for i in range(4)],
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", BASE)
def test_schedule(case, engine):
    row = fake(case, engine)
    steps = row["traces"][0]["steps"]
    assert len(steps) == 4
    assert sum(steps[2]["tokens"]) == dict(full=32, retire=30, mixed=158)[case]
    validate_trial(row, engine)


@pytest.mark.parametrize("case", SWITCH)
def test_route_change(case):
    base = fake(case.removesuffix("_ag"), "eager")
    row = fake(case, "eager")
    validate_trial(row, "eager")
    assert row["inputs"] == base["inputs"] and row["lengths"] == base["lengths"]
    assert row["traces"][0]["steps"][:2] == base["traces"][0]["steps"][:2]
    assert row["traces"][0]["steps"][2]["routes"][0]["used"] == "ALLGATHER"
    assert base["traces"][0]["steps"][2]["routes"][0]["used"] == "MC2"


@pytest.mark.parametrize(
    "key",
    [
        "worker",
        "pid",
        "wrong_step",
        "route",
        "size",
        "missing",
        "graph",
        "capacity",
        "prompt",
        "peer",
        "short",
        "profile",
        "nonfinite",
        "greedy",
        "duplicate",
    ],
)
def test_reject(key):
    r = fake("mixed", "graph")
    for t in r["traces"]:
        step = t["steps"][2]
        if key == "wrong_step":
            step["tokens"] = [1] * 30
        if key == "route":
            step["routes"][0]["used"] = "MC2"
        if key == "size":
            step["routes"][0]["tokens"] = 32
        if key == "capacity":
            step["routes"][0]["capacity"] = 170
        if key == "missing":
            step["routes"].clear()
        if key == "graph":
            step["graphs"].append(32)
    if key == "worker":
        r["traces"][1]["steps"].pop()
    if key == "pid":
        r["traces"][1]["pid"] = 5
    if key == "prompt":
        r["inputs"] = "a" * 64
    if key == "peer":
        r["peers"] = "a"
    if key == "short":
        r["scores"].pop()
    if key == "profile":
        r["profiled"] = False
    if key == "nonfinite":
        r["scores"][0][0][1] = float("nan")
    if key == "greedy":
        r["tokens"][0] = 1
    if key == "duplicate":
        r["scores"][2][1][0] = 0
    with pytest.raises(ValueError):
        validate_trial(r, "graph")


def test_compare():
    a, b = fake("full", "eager"), fake("full_ag", "eager")
    b["scores"][2][0][1] = -0.1
    b["tokens"][3] = 1
    r = compare_decisions("switch", "eager", "online", a, b)
    assert r["first_score"] == 3 and r["first_token"] == 4 and not r["score3_equal"]
    with pytest.raises(ValueError, match="route mismatch"):
        compare_decisions("recipe", "eager", "both", a, b)
    b["inputs"] = "0" * 64
    with pytest.raises(ValueError, match="intervention"):
        compare_decisions("switch", "eager", "online", a, b)


@pytest.mark.parametrize(
    "dispatch,combine,start,finish,expected",
    [
        (40, 40, 0, 0, "MC2"),
        (0, 0, 40, 40, "ALLGATHER"),
        (40, 39, 0, 0, None),
        (0, 0, 40, 39, None),
        (39, 39, 1, 1, None),
        (40, 40, 40, 40, None),
        (0, 0, 0, 0, None),
    ],
)
def test_device_route(dispatch, combine, start, finish, expected):
    from collections import Counter

    from tools.profiling.compare_int8_routes import identify

    counts = Counter(
        MoeDistributeDispatchV3=dispatch,
        MoeDistributeCombineV3=combine,
        MoeInitRoutingV3=start,
        MoeFinalizeRoutingV2=finish,
        hcom_allGather_=40,
    )
    if expected:
        assert identify(counts) == expected
    else:
        with pytest.raises(ValueError):
            identify(counts)


@pytest.mark.parametrize("missing", ["worker", "clock", "stop", "layer", ""])
def test_operator_boundaries(missing):
    from tools.profiling.compare_int8_routes import split_trace
    from tools.profiling.compare_tp2_mxfp8 import DURATION, FIELDS, OUTSIDE, START

    rows = []
    for _ in range(4):
        for op, count in [
            ("RmsNorm", 1),
            ("AddRmsNorm", 80),
            ("QuantBatchMatmulV3", 190),
            ("GroupedMatmul", 40),
            ("GroupedMatmulSwigluQuantV2", 40),
            ("MoeInitRoutingV3", 40),
            ("MoeFinalizeRoutingV2", 40),
            ("_categorical_sample_kernel", 1),
        ]:
            for _ in range(count):
                r = dict.fromkeys(FIELDS, "")
                r.update(Type=op, Device_id="1")
                r.update({"Model ID": OUTSIDE, START: str(len(rows)), DURATION: "1"})
                rows.append(r)
    if missing == "worker":
        rows[3]["Device_id"] = "2"
    if missing == "clock":
        rows[3][START] = "0"
    if missing == "stop":
        rows.pop()
    if missing == "layer":
        rows.pop(1)
    comm = {"step": {"p2p": {}, "collective": {}}}
    if missing:
        with pytest.raises(ValueError):
            split_trace(rows, comm, "1")
    else:
        steps, all_ops = split_trace(rows, comm, "1")
        assert len(steps) == 4 and sum(all_ops.values()) == len(rows)
        assert all(row["linear"] == 190 and row["expert"] == 80 and row["route"] == "ALLGATHER" for row, *_ in steps)
