# SPDX-License-Identifier: Apache-2.0
"""Exercise paired INT8 HTTP validation without an accelerator or a live API."""

from copy import deepcopy

import pytest

from tools.profiling import arrival_mxfp8 as arrival
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.bench_stream_int8 import CASES, SIZES, command
from tools.profiling.compare_int8_startup import expected_layout
from tools.profiling.compare_stream_int8 import aggregate, check_worker, pair, window


def sample(case):
    if case in CASES:
        p, n, width, _, count = CASES[case]
        offsets = [(i // width) * 1.1 for i in range(count)]
    else:
        p, n = 128, 64
        offsets = arrival.arrivals(case)
    requests = []
    for i, offset in enumerate(offsets):
        r = dict(start=offset, prompt=p, output=n, ttft=0.01, tpot=0.001, latency=0.1 + 0.001 * n, tokens=f"{i:064x}")
        if case in arrival.PLANS:
            r.update(target=offset, body=offset + 0.001)
        requests.append(r)
    inputs = stream.digest([stream.make_body(i + 1000, p, n)["prompt"] for i in range(len(requests))])
    return dict(case=case, repeat=1, duration=offsets[-1] + 1, requests=requests, inputs=inputs)


@pytest.mark.parametrize("case", [*CASES, *arrival.PLANS])
def test_window(case):
    online = sample(case)
    offline = deepcopy(online)
    offline["requests"][0]["tokens"] = "d" * 64
    offline["duration"] *= 1.01
    row = pair("tp2", "offline-first", online, offline)
    assert row["ratio"] == pytest.approx(1.01) and row["equal"] == row["count"] - 1
    assert row["online_tpot_p95_ms"] == 1 and row["offline_ttft_p99_ms"] == 10
    assert row["online_rps"] == pytest.approx(row["count"] / online["duration"])
    if case in arrival.PLANS:
        assert row["dispatch_gap_p95_ms"] == 0
        assert row["online_dispatch_p95_ms"] == pytest.approx(1)
    else:
        assert row["online_peak"] == CASES[case][2] and row["dispatch_gap_p95_ms"] is None


def test_order_and_threshold():
    s = sample("low1")
    base = pair("tp2", "offline-first", s, s)
    rows = [dict(base, order=o, repeat=i) for o in ("offline-first", "online-first") for i in (1, 2, 3)]
    for r, ratio in zip(rows, (0.91, 0.97, 0.98, 1, 1.01, 1.1), strict=True):
        r["ratio"] = ratio
    report = aggregate(rows)
    assert report["at_least_98"] == 4 and report["ratio"] == pytest.approx(0.99)
    assert report["offline-first"] == 0.97 and report["online-first"] == 1.01
    rows[-1]["repeat"] = 2
    with pytest.raises(ValueError, match="both orders"):
        aggregate(rows)


@pytest.mark.parametrize("case", ["low1", "pressure"])
@pytest.mark.parametrize(
    "field,value", [("prompt", 129), ("output", 32), ("tpot", 0.5), ("tokens", "x"), ("ttft", float("nan"))]
)
def test_invalid_request(case, field, value):
    trial = sample(case)
    trial["requests"][0][field] = value
    with pytest.raises(ValueError):
        window(trial)


def test_arrival_skew():
    trial = sample("steady")
    trial["requests"][-1]["target"] = 0
    with pytest.raises(ValueError):
        window(trial)


def test_input_sequence():
    a, b = sample("low1"), sample("low1")
    b["inputs"] = "f" * 64
    with pytest.raises(ValueError, match="unmatched"):
        pair("ep2", "online-first", a, b)
    with pytest.raises(ValueError, match="digest"):
        window(b)


@pytest.mark.parametrize("topo", ["tp2", "ep2"])
@pytest.mark.parametrize("mode", ["offline", "online"])
def test_flags(topo, mode):
    cmd = command("MODEL", "SOCKET", topo, mode)
    assert ("--enable-expert-parallel" in cmd) == (topo == "ep2")
    assert ("--quantization-config" in cmd) == (mode == "online")
    assert ("--quantization" in cmd) == (mode == "offline")
    assert cmd[cmd.index("--uds") + 1] == "SOCKET"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "32"


@pytest.mark.parametrize("field", ["rank", "ep", "loader", "layout", "replay", "ownership", "pages", "pid"])
def test_reject_worker(field):
    status = dict(identity="a" * 64, pages=3, resident=3, checkpoint_bytes=123)
    manifest = dict(cards=["0", "1"], online=dict(status=status))
    owners = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": list(range(128, 256)) for i in range(40)}
    it = dict(
        **status,
        rank=1,
        device=1,
        loader="AscendOnlineLoader",
        start_s=2,
        end_s=3,
        ownership=owners,
        layout=expected_layout("ep2", "int8"),
    )
    w = dict(rank=1, interval=it, tp=2, ep=True, cards="0,1", graph="FULL_DECODE_ONLY", captured=SIZES, at=4, pid=345)
    replay = dict(rank=1, pid=345, tokens=1, at=5)
    check_worker(w, replay, "ep2", "online", manifest, 1, 6)
    if field in ("rank", "loader", "layout", "ownership", "pages"):
        it[field] = None
    elif field == "replay":
        replay["tokens"] = 0
    else:
        w[field] = False
    with pytest.raises(ValueError):
        check_worker(w, replay, "ep2", "online", manifest, 1, 6)


def test_tail_and_repeat():
    from tools.profiling.compare_stream_int8 import agreement, pooled

    case = "low1"
    runs = [dict(mode=mode, trials=[sample(case)]) for mode in ("online", "offline", "offline", "online")]
    runs[-1]["trials"][0]["requests"][-1].update(ttft=0.05, tokens="f" * 64)
    assert agreement(runs, case) == dict(
        offline_repeat_equal=12, online_repeat_equal=11, all_four_equal=11, stable_recipe_split=0, repeat_variation=1
    )
    stats = pooled(runs, case)
    assert stats["online_ttft_pooled_p95_ms"] == 10
    assert stats["online_ttft_pooled_p99_ms"] == 50
    assert stats["offline_ttft_pooled_p99_ms"] == 10


@pytest.mark.parametrize(
    "pattern,split,variable", [("abba", 1, 0), ("aabb", 0, 1), ("abca", 0, 1), ("abcd", 0, 1), ("aaaa", 0, 0)]
)
def test_recipe_split(pattern, split, variable):
    from tools.profiling.compare_stream_int8 import agreement

    runs = [dict(mode=m, trials=[sample("low1")]) for m in ("online", "offline", "offline", "online")]
    for r, ch in zip(runs, pattern, strict=True):
        r["trials"][0]["requests"][0]["tokens"] = ch * 64
    result = agreement(runs, "low1")
    assert result["stable_recipe_split"] == split
    assert result["repeat_variation"] == variable
    assert result["all_four_equal"] == 12 - split - variable


@pytest.mark.parametrize("bad", ["empty", "order", "repeat", "inputs", "count"])
def test_recipe_alignment(bad):
    from tools.profiling.compare_stream_int8 import agreement

    runs = [dict(mode=m, trials=[sample("low1")]) for m in ("online", "offline", "offline", "online")]
    if bad == "order":
        runs[0], runs[1] = runs[1], runs[0]
    elif bad == "count":
        runs[1]["trials"][0]["requests"].pop()
    elif bad != "empty":
        runs[1]["trials"][0][bad] = None
    with pytest.raises(ValueError):
        agreement(runs, "high32" if bad == "empty" else "low1")
