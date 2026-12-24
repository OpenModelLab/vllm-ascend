# SPDX-License-Identifier: Apache-2.0
import json
import sys

import pytest

from tools.profiling.bench_load_mxfp8 import check_trial, residency, resume_trials, schedule, summarize


def suite(repeats=5):
    rows = []
    for pid, (i, cache, mode) in enumerate(schedule(repeats), 1):
        bf = mode == "bf16"
        seconds = {"bf16": 10, "online": 11, "offline": 7}[mode]
        layers = [
            dict(
                name=f"model.layers.{n}.{name}",
                weight="torch.bfloat16" if bf else "torch.float8_e4m3fn",
                scale=None if bf else "torch.uint8",
                online=mode == "online",
            )
            for n in range(36)
            for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
        ]
        rows.append(
            dict(
                mode=mode,
                cache=cache,
                round=i,
                card="2",
                pid=pid,
                resident=100 if cache == "warm" else 0,
                pages=100,
                checkpoint_bytes=500,
                loader="DefaultModelLoader",
                before=1,
                allocated=2,
                peak=3,
                load_return_s=1,
                seconds=seconds,
                init_s=50,
                layers=layers,
                tokens=[1] * 8,
            )
        )
    return rows


def test_stratified_medians():
    rows = suite()
    rows[1]["seconds"] = 38
    assert len(rows) == 30
    for stats in summarize(rows, 5).values():
        assert stats["online"] == 11
        assert stats["vs_bf16"] == pytest.approx(0.1)
        assert stats["vs_offline"] == pytest.approx(11 / 7 - 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("resident", 2),
        ("loader", "Other"),
        ("peak", 1),
        ("seconds", 0.5),
        ("init_s", float("inf")),
        ("tokens", []),
        ("layers", []),
    ],
)
def test_invalid_trial(field, value):
    row = suite(1)[0]
    row[field] = value
    with pytest.raises(ValueError):
        check_trial(row)


@pytest.mark.parametrize(
    "fault", ["repeat", "warm", "tokens", "scale", "format", "projection", "missing", "order", "card", "size"]
)
def test_invalid_suite(fault):
    rows = suite(1)
    if fault == "repeat":
        rows[-1]["pid"] = rows[0]["pid"]
    elif fault == "warm":
        rows[-1]["resident"] = 98
    elif fault == "tokens":
        rows[2]["tokens"][0] += 1
    elif fault == "scale":
        rows[1]["layers"][0]["scale"] = None
    elif fault == "format":
        rows[2]["layers"][0]["online"] = True
    elif fault == "projection":
        rows[1]["layers"][0] = rows[1]["layers"][1]
    elif fault == "missing":
        rows.pop()
    elif fault == "card":
        rows[1]["card"] = "5"
    elif fault == "size":
        rows[0]["checkpoint_bytes"] += 1
    else:
        rows.reverse()
    with pytest.raises(ValueError):
        summarize(rows, 1)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux mincore")
def test_residency_rounds_each_file(tmp_path):
    import mmap

    for i in range(2):
        (tmp_path / f"{i}.safetensors").write_bytes(b"x" * (mmap.PAGESIZE + 2))
    stats = residency(tmp_path)
    assert stats["pages"] == 4
    assert stats["checkpoint_bytes"] == 2 * (mmap.PAGESIZE + 2)
    assert 0 <= stats["resident"] <= 4


def test_preallocated_and_released_buffers():
    row = suite(1)[0]
    row["before"] = row["allocated"]
    check_trial(row)
    row["before"] = row["peak"]
    check_trial(row)
    row["before"] += 1
    with pytest.raises(ValueError, match="allocation counters"):
        check_trial(row)


def test_resume_checks_order_card_and_source(tmp_path):
    journal = tmp_path / "trial.jsonl"
    plan = list(schedule(5))
    rows = suite()[:17]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert resume_trials(journal, plan, "2", 500) == rows
    for card, size in [("3", 500), ("2", 501)]:
        with pytest.raises(ValueError, match="different card or source"):
            resume_trials(journal, plan, card, size)
    with pytest.raises(ValueError, match="prefix"):
        resume_trials(journal, plan[1:], "2", 500)
