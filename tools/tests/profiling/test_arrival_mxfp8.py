# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.profiling.arrival_mxfp8 import PLANS, arrivals, compare, digest, make_body, sent, summarize


def trial(case="steady", repeat=1):
    offsets = arrivals(case)
    return dict(
        case=case,
        repeat=repeat,
        inputs=digest([make_body(i + repeat * 1000, 128, 64)["prompt"] for i in range(len(offsets))]),
        duration=offsets[-1] + 0.801,
        requests=[
            dict(
                target=t,
                start=t,
                body=t + 0.001,
                ttft=0.1,
                tpot=0.01,
                latency=0.8,
                prompt=128,
                output=64,
                tokens="a" * 64,
            )
            for t in offsets
        ],
    )


def report(source):
    return dict(
        card="6,7",
        source=source,
        tp=2,
        capture=[1, 2, 4, 8],
        cpus=[288, 289],
        shutdown=0,
        trials=[trial(case, i) for i in range(1, 4) for case in PLANS],
    )


def test_fixed_releases_do_not_wait_for_completion():
    assert arrivals("burst")[:9] == [0] * 8 + [0.65]
    assert arrivals("pressure")[48] == 1
    assert summarize(trial("pressure"))["peak"] > 8
    assert summarize(trial())["dispatch_p95_ms"] == pytest.approx(1.0)
    assert summarize(trial())["drain"] == pytest.approx(0.801)


def test_record_first_body_event_only():
    ctx = SimpleNamespace(trace_request_ctx={})
    with patch("tools.profiling.arrival_mxfp8.perf_counter", side_effect=[0.2, 0.3]):
        for chunk in (b"", b"first", b"next"):
            asyncio.run(sent(None, ctx, SimpleNamespace(chunk=chunk)))
    assert ctx.trace_request_ctx == {"body": 0.2}


@pytest.mark.parametrize(
    "key,value",
    [
        ("target", 1.0),
        ("start", 0.4),
        ("body", -0.5),
        ("ttft", float("nan")),
        ("latency", 0.11),
        ("tpot", 0),
        ("tokens", "oops"),
        ("prompt", 127),
        ("output", 63),
    ],
)
def test_bad_arrival(key, value):
    t = trial()
    t["requests"][0][key] = value
    with pytest.raises(ValueError):
        summarize(t)


def test_pairing_preserves_output_and_arrival_discrepancies():
    a, b = report("offline"), report("online")
    b["trials"][0]["requests"][0]["tokens"] = "b" * 64
    for row in b["trials"][0]["requests"]:
        row["body"] += 0.01
    pairs = compare(a, b)
    assert len(pairs) == 9
    assert pairs[0]["equal"] == 47 and pairs[0]["dispatch_delta_p95_ms"] == pytest.approx(10.0)
    b["trials"][2]["inputs"] = "other"
    with pytest.raises(ValueError, match="inputs"):
        compare(a, b)


@pytest.mark.parametrize(
    "field,value",
    [
        ("card", "7,6"),
        ("card", "6,6"),
        ("cpus", [1]),
        ("tp", 1),
        ("capture", [1, 8]),
        ("shutdown", 1),
        ("source", "offline"),
        ("trials", []),
    ],
)
def test_reject_unmatched_pairs(field, value):
    a, b = report("offline"), report("online")
    b[field] = value
    with pytest.raises(ValueError):
        compare(a, b)
