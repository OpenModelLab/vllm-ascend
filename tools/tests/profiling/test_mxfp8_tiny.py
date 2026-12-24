# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json

import pytest

from tools.profiling import compare_mxfp8_tiny as tiny
from tools.profiling.bench_qwen3_mxfp8 import questions


@pytest.mark.parametrize(
    "bits,scale,expected",
    [
        (0x0000, 0, 0),
        (0x8000, 0, 128),
        (1, 0, 8),
        (0x8080, 0, 192),
        (0x0400, 0, 120),
        (0x047F, 0, 126),
        (0x0480, 1, 120),
        (0x0088, 0, 64),
        (0x0098, 0, 66),
        (0x8001, 4, 128),
    ],
)
def test_encode(bits, scale, expected):
    assert tiny.encode(bits, scale) == expected


def test_grid():
    source, s, a, b = tiny.expected()

    def record(q):
        return dict(
            source=source,
            cases=[
                dict(shape=shape, repeat=r, scales=s.hex(), weights=q.hex())
                for shape in ([32, 2048], [4, 8, 2048])
                for r in range(2)
            ],
        )

    first, second = record(a), record(b)
    rows = tiny.check_grid(first, second)
    assert rows[0]["changed_groups"] == 1151
    assert rows[0]["changed_bytes"] == 11770
    assert not any(r["changed_bytes"] for r in rows[1:])
    second["cases"][-1]["weights"] = a.hex()
    with pytest.raises(ValueError, match="encoding"):
        tiny.check_grid(first, second)
    first["cases"].pop()
    with pytest.raises(ValueError, match="probe"):
        tiny.check_grid(first, second)


@pytest.fixture
def trials(monkeypatch):
    def trial(mode):
        projections = {"qkv": dict(weight=mode, scale="scale")}
        monkeypatch.setitem(
            tiny.MAPS, mode, hashlib.sha256(json.dumps(projections, sort_keys=True).encode()).hexdigest()
        )
        ref = mode == "reference"
        return dict(
            audit=dict(rank=0, projections=projections, captured=[1, 2, 4, 8]),
            config={"enforce_eager": False},
            change=dict(mode=mode, groups=7590177 if ref else 0, changed=242885664 if ref else 0),
            answers=[dict(question=q, target=t, text=t or "abc", ids=[1], logits=[1.5]) for q, t in questions()],
            gpqa=dict(
                dataset=tiny.DATASET,
                prompt_hash="0" * 64,
                labels=[2, 3, 4, 5],
                gold=[0] * 198,
                scores=[[2, 1, 0, -1] for _ in range(198)],
            ),
            calls={"8": 10},
        )

    base = trial("native")
    monkeypatch.setattr(tiny, "PROMPTS", tiny.prompt_digest(base["gpqa"]))
    return [base, trial("reference"), copy.deepcopy(base)]


def test_distinguish_choices_tokens_and_logits(trials):
    ref = trials[1]
    ref["gpqa"]["scores"][0][1] = 3
    ref["answers"][0]["ids"] = [2]
    ref["answers"][2]["logits"] = [2]
    first, row, last = tiny.compare(trials)
    assert first == last
    assert row["correct198"] == 197 and row["correct48"] == 48
    assert row["equal_sequences"] == 59 and row["equal_text"] == 60
    assert row["changed_choices"] == row["changed_logits"] == 1
    assert row["max_logit_delta"] == 0.5 and row["max_score_delta"] == 2


@pytest.mark.parametrize(
    "field,bad",
    [
        (("audit", "projections", "qkv", "scale"), "changed"),
        (("change", "groups"), 0),
        (("gpqa", "prompt_hash"), "1" * 64),
        (("gpqa", "gold"), [0] * 197),
        (("gpqa", "scores", 1, 0), float("inf")),
        (("answers", 0, "logits"), []),
        (("answers", 0, "question"), "other"),
        (("calls",), {}),
        (("config",), {"enforce_eager": False, "seed": 123}),
        (("audit", "captured"), [1, 2]),
        (("config", "enforce_eager"), True),
    ],
)
def test_reject_unmatched(trials, field, bad):
    node = trials[1]
    for k in field[:-1]:
        node = node[k]
    node[field[-1]] = bad
    with pytest.raises(ValueError):
        tiny.compare(trials)


def test_reject_shared_prompt_drift(trials):
    for r in trials:
        r["gpqa"]["gold"][0] = 1
    with pytest.raises(ValueError, match="GPQA"):
        tiny.compare(trials)
