# SPDX-License-Identifier: Apache-2.0

import csv
from collections import Counter
from itertools import permutations
from math import nan

import pytest

from tools.profiling.bench_int8_single import ROUNDS, SLOTS, launch_order, schedule
from tools.profiling.compare_int8_single import blocks, coverage, leave_one_out, read_trace, trace_stats
from tools.profiling.compare_tp2_mxfp8 import DURATION, FIELDS, OUTSIDE, START


def artificial_run():
    rows = []
    for i in range(ROUNDS):
        for j, g in enumerate(schedule(i)):
            for pos, s in enumerate(g):
                rows.append(
                    dict(
                        block=i,
                        group=j,
                        pos=pos,
                        slot=s,
                        output="1" * 64,
                        ttft=[0.01],
                        tpot=[3.0],
                        elapsed=1 + SLOTS.index(s),
                    )
                )
    return dict(rows=rows, warm=["1" * 64] * 21)


def test_balance():
    for pos in range(3):
        assert launch_order(pos)[pos] == "online"
    for i in range(ROUNDS):
        groups = schedule(i)
        assert sorted(groups) == sorted(permutations(SLOTS))
        for pos in range(3):
            assert Counter(g[pos] for g in groups) == dict.fromkeys(SLOTS, 2)
    measures = blocks(artificial_run())
    assert len(measures) == ROUNDS
    assert all(v["ratio"] == 1 and v["online_a"] == 0.5 and v["online_b"] == 1.5 for v in measures)
    assert measures[0]["a_b"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("slot", "wrong"),
        ("output", "0" * 64),
        ("elapsed", 0),
        ("group", 2),
        ("tpot", [nan]),
        ("ttft", [3, 4]),
        ("pos", 1),
    ],
)
def test_bad_record(field, value):
    run = artificial_run()
    run["rows"][0][field] = value
    with pytest.raises(ValueError):
        blocks(run)


def test_incomplete_run():
    run = artificial_run()
    run["rows"].pop()
    with pytest.raises(ValueError):
        blocks(run)


def test_coverage():
    assert coverage([(0, 5), (4, 12), (10, 11), (22, 24), (25, 100)], 3, 30) == 16
    assert coverage([], 3, 30) == 0


def fake_trace():
    keys = [
        [region, name, *["ND"] * (len(FIELDS) - 1)]
        for region, name in (("graph", "QuantBatchMatmulV3"), ("outside", "Cast"), ("graph", "Foo"))
    ]
    events = []
    for t in [0, 3000, 6000]:
        events.extend([[t + 10 * i, 8, 0] for i in range(144)])
        events.extend([[t + 1500, 100, 2], [t + 1550, 100, 1], [t + 1640, 400, 1]])
    return dict(keys=keys, events=events)


def test_trace_windows():
    data = trace_stats(fake_trace(), 3)
    assert data["graph"] == 435 and data["outside"] == 6 and len(data["intervals"]) == 2
    for v in data["intervals"]:
        assert v["span_us"] == 1.6 and v["graph_busy_us"] == 1.252
        assert v["internal_gap_us"] == 0.348 and v["outside_busy_us"] == 0.44
        assert v["between_gap_us"] == 0.96 and v["period_us"] == 3
        assert sum(
            v[k] for k in ("graph_busy_us", "internal_gap_us", "outside_busy_us", "between_gap_us")
        ) == pytest.approx(3)


@pytest.mark.parametrize("column,value", [(0, -1), (1, -1), (1, 4000), (2, 2), (2, 99)])
def test_reject_invalid_trace(column, value):
    trace = fake_trace()
    trace["events"][0][column] = value
    with pytest.raises(ValueError):
        trace_stats(trace, 3)


def test_trace_timestamp_resolution(tmp_path):
    with (tmp_path / "kernel_details.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model ID", START, DURATION, *FIELDS])
        w.writerow([OUTSIDE, "1734567890123456.321", "0.031", *(["A"] * len(FIELDS))])
        w.writerow([7, "1734567890123456.333", "0.002", *(["B"] * len(FIELDS))])
    data = read_trace(tmp_path)
    assert data["events"] == [[0, 31, 0], [12, 2, 1]]


def test_leave_one_out():
    values = blocks(artificial_run())
    values[2]["online_s"] *= 2
    actual = leave_one_out(values)
    assert actual[2] == 1 and actual[0] == pytest.approx((ROUNDS - 1) / ROUNDS)
    assert len(values) == ROUNDS
