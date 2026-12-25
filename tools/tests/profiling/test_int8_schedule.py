# SPDX-License-Identifier: Apache-2.0
"""CPU checks for controlled mixed-prefill diagnosis of INT8 output differences."""

from copy import deepcopy

import pytest

from tools.profiling.compare_int8_schedule import check_scores, check_trace, decision, summary
from tools.profiling.probe_int8_schedule import CASES, SIZES, TARGETS, plan, prompts


def sample(case):
    lengths = plan(case)
    todo = list(lengths)
    running = []
    trace = []
    while todo or running:
        new = todo[: 32 - len(running)]
        del todo[: len(new)]
        trace.append([1] * len(running) + [128] * len(new))
        running = [n - 1 for n in running + new if n > 1]
    calls = [[i, next(size for size in SIZES if size >= len(s))] for i, s in enumerate(trace) if 128 not in s]
    return dict(
        case=case,
        lengths=lengths,
        steps=[trace, deepcopy(trace)],
        events=[calls, deepcopy(calls)],
        scores=[[[n, -0.5 - n] for n in range(5)] for i in range(64)],
        tokens=[0] * 64,
    )


@pytest.mark.parametrize("case", CASES)
def test_schedule(case):
    row = sample(case)
    assert len(row["steps"][0]) == 64
    check_trace(row)
    check_scores(row)
    for t in TARGETS:
        assert prompts(t, case)[0] == prompts(t, "single")[0]


@pytest.mark.parametrize("field", ["wrong_size", "missing", "rank", "order", "input", "retire", "mix", "lengths"])
def test_bad_graph(field):
    r = sample("retire")
    if field == "wrong_size":
        for events in r["events"]:
            events[0][1] = 16
    elif field == "missing":
        for events in r["events"]:
            events.pop()
    elif field == "rank":
        r["steps"][1].pop()
    elif field == "order":
        for events in r["events"]:
            events.reverse()
    elif field == "input":
        for trace in r["steps"]:
            trace[0][0] = 129
    elif field == "retire":
        for trace in r["steps"]:
            trace[2], trace[3] = trace[3], trace[2]
    elif field == "mix":
        r = sample("mixed")
        for trace in r["steps"]:
            trace[1].pop()
    else:
        r["lengths"].pop()
    with pytest.raises(ValueError):
        check_trace(r)


@pytest.mark.parametrize("defect", ["pos", "nan", "repeat", "negative", "ids", "short", "order", "not_greedy"])
def test_invalid_scores(defect):
    r = sample("eight")
    step = r["scores"][12]
    if defect == "pos":
        step[0][1] = 1
    elif defect == "nan":
        step[1][1] = float("nan")
    elif defect == "repeat":
        step[1][0] = 0
    elif defect == "negative":
        step[0][0] = -1
    elif defect == "ids":
        r["tokens"].pop()
    elif defect == "short":
        step.pop()
    elif defect == "order":
        step.reverse()
    else:
        r["tokens"][12] = 1
    with pytest.raises(ValueError):
        check_scores(r)


def test_shared_prefix():
    a, b = sample("full"), sample("mixed")
    b["scores"][4][0][1] = -0.4
    pos = 12
    b["scores"][pos][0][0] = 1
    b["scores"][pos][1][0] = 0
    b["tokens"][pos] = 1
    check_scores(b)
    r = decision(a, b)
    assert r["first_score"] == 5 and r["first_token"] == 13 and r["common_prefix"] == 12
    assert r["left_graph"] == 32 and r["right_graph"] == 0
    assert r["right_step"] == "1P+31D"
    assert r["left_alternate_gap"] == r["right_alternate_gap"] == 1
    assert r["left_runner_up"] == 1 and r["right_runner_up"] == 0


def test_tied_greedy_and_missing_alternative():
    a, b = sample("single"), sample("single")
    b["scores"][0][1][1] = -0.5
    b["tokens"][0] = 1
    check_scores(b)
    assert decision(a, b)["right_margin"] == 0
    b["scores"][0] = [[n, -0.3 - n] for n in range(5, 10)]
    b["tokens"][0] = 5
    check_scores(b)
    assert decision(a, b)["right_alternate_gap"] is None


def test_aggregate():
    a = sample("full")
    r = dict(topology="ep2", case="full", kind="recipe", same_schedule=True, **decision(a, a))
    result = next(row for row in summary([r]) if row["case"] == "full")
    assert result["recipe_equal"] == result["recipe_equal_scores"] == 1
    assert result["recipe_first_change"] is None
    assert result["schedule_count"] == 0


@pytest.mark.parametrize("case", ["replace", "mixed"])
def test_delayed_refill(case):
    from tools.profiling.compare_int8_schedule import expected_steps

    r = sample(case)
    steps = expected_steps(plan(case), True)
    assert len(steps) == (65 if case == "replace" else 66)
    assert steps[2] == ([1] + [128] * 31 if case == "replace" else [1] * 30 + [128])
    events = [[i, next(size for size in SIZES if size >= len(s))] for i, s in enumerate(steps) if 128 not in s]
    r.update(steps=[steps, steps], events=[events, events])
    check_trace(r)
    steps[1], steps[2] = steps[2], steps[1]
    with pytest.raises(ValueError, match="admission"):
        check_trace(r)


@pytest.mark.parametrize("bad", ["loop", "batch", "mode"])
def test_comparison_index(bad):
    from tools.profiling.compare_int8_schedule import compare

    data = {
        mode: dict(
            audits=[],
            rows=[dict(sample(case), loop=i, target=t, peers="a") for t in TARGETS for case in CASES for i in (1, 2)],
        )
        for mode in ("online", "offline")
    }
    item = data["online"]["rows"][0]
    item["scores"][3][0][1] = -0.4
    if bad == "loop":
        item["steps"] = sample("full")["steps"]
    if bad == "batch":
        item["peers"] = "b"
    if bad == "mode":
        data["offline"]["audits"] = [1]
        with pytest.raises(ValueError, match="different INT8"):
            compare("ep2", data)
        return
    rows = compare("ep2", data)
    assert len(rows) == 260
    hits = [r for r in rows if r["first_score"] == 4]
    assert {r["kind"] for r in hits} == {"recipe", "repeat", "schedule"}
    assert all(r["equal"] for r in hits)
    if bad == "loop":
        assert all(not r["same_schedule"] for r in hits)
    else:
        assert all(r["same_peers"] is False for r in hits if r["kind"] != "schedule")
