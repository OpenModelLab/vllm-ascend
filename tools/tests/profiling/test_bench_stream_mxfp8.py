# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from unittest.mock import patch

import pytest

from tools.profiling.bench_stream_mxfp8 import CASES, compare, digest, make_body, stream, summarize


def sample():
    body = make_body(0, 128, 2)
    return body, [
        {"choices": [{"prompt_token_ids": body["prompt"], "token_ids": [5]}]},
        {"choices": [{"token_ids": [6], "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 2}},
    ]


def parse(body, events, done=True):
    async def lines():
        for event in events:
            yield b"data: " + json.dumps(event).encode() + b"\n"
            yield b"\n"
        if done:
            yield b"data: [DONE]\n"

    with patch("tools.profiling.bench_stream_mxfp8.perf_counter", side_effect=[1.0, 1.5, 2.0]):
        return asyncio.run(stream(lines(), body, 0.5))


def test_stream():
    body, events = sample()
    r = parse(body, events)
    assert (r["ttft"], r["tpot"], r["latency"]) == (0.5, 0.5, 1.5)
    assert body == make_body(0, 128, 2)
    with pytest.raises(ValueError):
        parse(body, events, False)
    with pytest.raises(ValueError):
        parse(body, events[:-1])


@pytest.mark.parametrize("field,value", [("finish_reason", "stop"), ("token_ids", []), ("prompt_token_ids", [1])])
def test_reject_truncation(field, value):
    body, events = sample()
    events[1]["choices"][0][field] = value
    with pytest.raises(ValueError):
        parse(body, events)


def trial(case):
    p, o, c, rate, n = CASES[case]
    return dict(
        case=case,
        repeat=1,
        duration=(n - 1) / rate + 0.8 if rate else n / c,
        requests=[
            dict(start=(i / rate if rate else i // c), ttft=0.1, tpot=0.01, latency=0.8, output=o, prompt=p)
            for i in range(n)
        ],
    )


@pytest.mark.parametrize("case", list(CASES))
def test_summary(case):
    s = summarize(trial(case))
    assert s["ttft_median_ms"] == 100
    assert s["tpot_p95_ms"] == 10
    assert s["latency_p99_ms"] == 800
    assert s["tps"] == s["rps"] * s["output"]


@pytest.mark.parametrize(
    "field,value", [("output", 63), ("tpot", float("nan")), ("start", 0), ("latency", 0.2), ("ttft", -1)]
)
def test_bad_record(field, value):
    r = trial("paced")
    r["requests"][3][field] = value
    with pytest.raises(ValueError):
        summarize(r)


def test_missing_request():
    r = trial("short32")
    r["requests"].pop()
    with pytest.raises(ValueError):
        summarize(r)


def test_pairing():
    records = []
    for mode in ["online", "offline", "offline", "online", "bf16"]:
        trials = []
        for i in range(1, 4):
            for case, (p, o, _, _, n) in CASES.items():
                s = trial(case)
                s.update(repeat=i, inputs=digest([make_body(j + i * 1000, p, o)["prompt"] for j in range(n)]))
                for row in s["requests"]:
                    row["tokens"] = "same"
                trials.append(s)
        records.append(dict(card="0", source=mode, shutdown=0, trials=trials))
    records[2]["trials"][0]["requests"][0]["tokens"] = "different"
    result = compare(records)
    assert len(result) == 24 and result[1]["same"] == 95
    records[1]["trials"][0]["inputs"] = "different"
    with pytest.raises(ValueError, match="input"):
        compare(records)
    records[0]["trials"].pop()
    with pytest.raises(ValueError, match="measurements"):
        compare(records)
