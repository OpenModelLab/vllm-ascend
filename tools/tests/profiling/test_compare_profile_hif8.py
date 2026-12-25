# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the A5 Qwen3.5 HiF8 kernel comparison."""

from collections import Counter
from decimal import Decimal

import pytest

from tools.profiling.compare_profile_hif8 import (
    DURATION,
    FIELDS,
    OUTSIDE,
    REPEATS,
    SAMPLE,
    START,
    STEPS,
    backbones,
    category,
    check_layout,
    measure,
    phase_times,
)


def row(kind, shape="", dtype="", output="DT_BF16"):
    data = dict.fromkeys(FIELDS, "ND")
    data.update(
        {
            "Device_id": "0",
            "Stream ID": "3",
            "Model ID": OUTSIDE,
            "Type": kind,
            "Output Shapes": f'"{shape}"',
            "Input Data Types": dtype,
            "Output Data Types": output,
        }
    )
    return data


def projections(tokens):
    dtype = "DT_HIFLOAT8;DT_HIFLOAT8;FLOAT"
    dynamic = row("DynamicQuantV2", "", "DT_BF16", "DT_HIFLOAT8;FLOAT;FLOAT")
    broadcast = row("BroadcastTo", str(tokens), "FLOAT;INT64", "FLOAT")
    for _ in range(190):
        yield dynamic
        if tokens > 1:
            yield broadcast
        yield row("QuantBatchMatmulV3", f"{tokens},2048", dtype)
    for i in range(80):
        width = 1024 if i % 2 else 2048
        yield row("MatMulV3", f"{tokens},256", "DT_BF16;DT_BF16")
        yield dynamic
        yield row("Mul", f"256,{width}", "FLOAT;FLOAT", "FLOAT")
        yield row("GroupedMatmul", f"{tokens * 8},{width}", dtype)


def timeline(*, full=False):
    rows = []
    for i in range(STEPS + 1):
        part = [row("RmsNorm")]
        if full:
            part.extend(projections(1 if i else 128))
        # Triton kernels may have no graph tag in a captured decode.
        part.append(row("Triton"))
        part.extend(row("AddRmsNorm") for _ in range(80))
        for r in part:
            r = r.copy()
            if i and r["Type"] != "Triton":
                r["Model ID"] = "4"
            rows.append(r)
        rows.append(row(SAMPLE))
    for i, r in enumerate(rows):
        r[START] = str(Decimal("1798201234567890.123") + i * Decimal("0.003"))
        r[DURATION] = "0.002"
    return rows


def test_device_timing_and_replay():
    data = measure(timeline(full=True), "low", "online", "0")
    assert len(data) == 9
    assert data[0]["broadcast_count"] == 190
    assert data[-1]["broadcast_count"] == 0
    assert data[-1]["other_count"] == 82
    assert data[-1]["dynamic_linear_us"] == pytest.approx(0.38)
    assert data[-1]["dynamic_gmm_us"] == pytest.approx(0.16)
    assert data[-1]["dynamic_us"] == pytest.approx(0.54)
    assert data[-1]["gap_us"] == pytest.approx(data[-1]["busy_us"] / 2 - 0.001)
    assert len({r["signature"] for r in data[1:]}) == 1


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("Device_id", "1", "NPU"),
        ("Model ID", "9", "graph"),
        ("Stream ID", "2", "stream"),
        (DURATION, "0", "timestamps"),
        (DURATION, "0.004", "timestamps"),
        ("Type", "Drop", "backbone"),
    ],
)
def test_broken_timeline(key, value, match):
    rows = timeline()
    rows[0][key] = value
    with pytest.raises(ValueError, match=match):
        list(backbones(rows, "0"))


def test_truncated_sample():
    with pytest.raises(ValueError, match="sampling"):
        list(backbones(timeline()[:-1], "0"))


def test_changed_graph_layout():
    rows = timeline(full=True)
    rows[-2]["Input Formats"] = "NZ"
    with pytest.raises(ValueError, match="signature changed"):
        measure(rows, "low", "offline", "0")


@pytest.mark.parametrize(
    "kind,dtype,shape,expected",
    [
        ("BroadcastTo", "INT32;INT64", "32", "other"),
        ("BroadcastTo", "FLOAT;INT64", "32", "broadcast"),
        ("Mul", "DT_BF16;DT_BF16", "256,1024", "other"),
        ("Mul", "FLOAT;FLOAT", "256,1024", "rescale"),
        ("MatMulV3", "DT_BF16;DT_BF16", "32,1", "gate"),
        ("MatMulV3", "DT_BF16;DT_BF16", "32,2048", "linear"),
    ],
)
def test_scale_and_gate_attribution(kind, dtype, shape, expected):
    assert category(row(kind, shape, dtype), 32) == expected


@pytest.mark.parametrize(
    "kind,key,value",
    [
        ("Mul", "Output Shapes", "256,2048"),
        ("GroupedMatmul", "Output Shapes", "2,1024"),
        ("DynamicQuantV2", "Output Data Types", "DT_INT8"),
        ("QuantBatchMatmulV3", "Input Data Types", "DT_BF16;DT_BF16"),
        ("BroadcastTo", "Input Data Types", "INT32;INT64"),
    ],
)
def test_missing_or_invalid_conversion(kind, key, value):
    part = list(projections(2))
    part[next(i for i, r in enumerate(part) if r["Type"] == kind and r[key].strip('"') != value)][key] = value
    with pytest.raises(ValueError):
        check_layout(part, Counter(category(r, 2) for r in part), 2, "online")


def trial():
    return [
        {"seconds": 1, "metrics": [{"prefill_ms": i, "tpot_ms": 5.0}, {"prefill_ms": i + 2, "tpot_ms": 7.0}]}
        for i in range(1, REPEATS + 1)
    ]


def test_phase_medians():
    assert phase_times(trial(), 2) == {"prefill_ms": 4.0, "tpot_ms": 6.0}


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), 35])
def test_impossible_engine_times(bad):
    times = trial()
    times[0]["metrics"][0]["tpot_ms"] = bad
    with pytest.raises(ValueError):
        phase_times(times, 2)


def test_missing_measurements():
    with pytest.raises(ValueError):
        phase_times(trial()[:-1], 2)
    with pytest.raises(ValueError):
        phase_times(trial(), 3)


@pytest.mark.parametrize("fault", ["shape", "order"])
def test_ambiguous_dynamic_cost(fault):
    rows = timeline(full=True)
    if fault == "shape":
        rows[1]["Input Shapes"] = "3,4096"
    else:
        rows[3], rows[4] = rows[4], rows[3]
        for k in (START, DURATION):
            rows[3][k], rows[4][k] = rows[4][k], rows[3][k]
    with pytest.raises(ValueError, match="activation"):
        measure(rows, "low", "online", "0")
