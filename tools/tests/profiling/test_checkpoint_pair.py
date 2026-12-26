# SPDX-License-Identifier: Apache-2.0

import csv
import math

import pytest

from tools.profiling.bench_checkpoint_pair import BLOCKS, CASES, MODES, schedule, settings
from tools.profiling.compare_checkpoint_pair import check_trace, compare, kernels, p95, split, summarize


def trial(first):
    rows = []
    checks = {}
    for name in list(CASES)[:: 1 if first == "online" else -1]:
        b, _, t = CASES[name]
        checks[name] = dict(warm=["b" * 64] * 10, prompt="a" * 64, replay={m: {str(b): t - 1} for m in MODES})
        for i in range(BLOCKS):
            for j, mode in enumerate(schedule(first, i)):
                rows.append(
                    dict(
                        case=name,
                        block=i,
                        pos=j,
                        mode=mode,
                        elapsed=2 if mode == "online" else 3,
                        ttft=[10] * b,
                        tpot=[5] * b,
                        output="b" * 64,
                    )
                )
    return dict(scheme="int8", first=first, card="0", rows=rows, checks=checks)


@pytest.mark.parametrize("first", MODES)
def test_order_and_aggregation(first):
    run = trial(first)
    blocks, checks = split(run)
    assert len(blocks) == BLOCKS * len(CASES) and checks["single"]["outputs"] == ["b" * 64]
    assert schedule(first, 0)[0] == first
    for pos in range(4):
        assert sum(schedule(first, i)[pos] == "online" for i in range(BLOCKS)) == BLOCKS // 2
    report = summarize(run["rows"][: 4 * BLOCKS], blocks[:BLOCKS])
    assert report["low"] == report["ratio"] == report["high"] == 1.5 and report["below98"] == 0
    assert report["online_tps"] == report["batch"] * report["output_len"] / 2
    assert report["offline_ttft_p95_ms"] == 10 and report["online_tpot_ms"] == 5
    assert report["offline_spread"] == 0 and report["pooled_ratio"] == pytest.approx(1.5)
    assert p95(list(range(100))) == 94


@pytest.mark.parametrize(
    "key,value",
    [
        ("ttft", [math.nan]),
        ("elapsed", 0),
        ("tpot", []),
        ("output", "xx"),
        ("mode", "offline"),
        ("block", 2),
        ("pos", 3),
        ("case", "decode"),
    ],
)
def test_invalid_data(key, value):
    run = trial("online")
    run["rows"][0][key] = value
    with pytest.raises(ValueError):
        split(run)


def test_coverage_and_tokens():
    run = trial("online")
    run["rows"][0]["output"] = "c" * 64
    assert len(split(run)[1]["single"]["outputs"]) == 2
    run["checks"]["wide"]["replay"]["online"]["64"] -= 1
    with pytest.raises(ValueError):
        split(run)
    run = trial("offline")
    run["rows"].pop()
    with pytest.raises(ValueError):
        split(run)


@pytest.mark.parametrize("scheme", ["mxfp8", "int8"])
def test_equivalent_runtime(scheme):
    a, b = (settings(scheme, m) for m in MODES)
    assert a.pop("load_format") == "ascend_online" and a.pop("quantization_config")
    assert b.pop("quantization", None) == ("ascend" if scheme == "int8" else None)
    assert a == b
    assert all(
        batch in a["compilation_config"]["cudagraph_capture_sizes"]
        and batch * n <= a["max_num_batched_tokens"]
        and n + t <= a["max_model_len"]
        for batch, n, t in CASES.values()
    )


def test_profile(tmp_path):
    header = [
        "Model ID",
        "Type",
        "Accelerator Core",
        "Input Shapes",
        "Input Data Types",
        "Input Formats",
        "Output Shapes",
        "Output Data Types",
        "Output Formats",
    ]

    def write_trace(ids):
        with (tmp_path / "kernel_details.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in ids:
                w.writerow([i, "QuantBatchMatmulV3", "cube", "1", "INT8", "NZ", "1", "BF16", "ND"])

    write_trace([4294967295, 0, 0])
    x = kernels(tmp_path)
    write_trace([4294967295, 4, 4, 4])
    y = kernels(tmp_path)
    d = check_trace(dict(online=y, offline=x))
    assert d["graph"]["online_extra"] == 1 and d["outside"]["online_extra"] == 0
    with pytest.raises(ValueError):
        check_trace(dict(online=y + y, offline=x))
    write_trace([0, 1])
    with pytest.raises(ValueError):
        kernels(tmp_path)


def test_long_prefill_schedule():
    run = trial("online")
    for mode in MODES:
        run["checks"]["prefill"]["replay"][mode] = {"2": 62, "1": 1}
    split(run)
    run["checks"]["prefill"]["replay"]["offline"] = {"2": 63}
    with pytest.raises(ValueError):
        split(run)


def test_same_card_and_opposite_order():
    a = trial("online")
    b = trial("offline")
    with pytest.raises(ValueError, match="same card"):
        compare([a, b | dict(card="1")])
    with pytest.raises(ValueError, match="launch order"):
        compare([a, a])


def test_median_interval():
    run = trial("online")
    blocks = split(run)[0][:BLOCKS]
    for i, block in enumerate(blocks):
        block["ratio"] = i + 1
    report = summarize(run["rows"][: 4 * BLOCKS], blocks)
    assert (report["low"], report["high"]) == (3, 10)
    assert report["ratio"] == 6.5
