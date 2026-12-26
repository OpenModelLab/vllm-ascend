# SPDX-License-Identifier: Apache-2.0
"""CPU counterexamples for routed EP2 comparisons."""

import numpy as np
import pytest

from tools.profiling.compare_int8_experts import align, bf16, diff, replicated


def example(kind):
    hidden = np.eye(3, dtype=np.float32)
    ids = np.array([[0, 2], [2, 1], [3, 0]])
    parts = []
    for counts, order in (([2, 1], [2, 0, 1]), ([2, 1], [1, 0, 2])):
        parts.append(
            dict(
                groups=np.array(counts) if kind else np.cumsum(counts),
                x=np.concatenate([hidden[order], hidden[:1]]).astype(np.int8),
                scale=np.array([1, 1, 1, np.nan]),
                act=np.array(order + [0], dtype=np.int8)[:, None],
                act_scale=np.ones((4, 1)),
                down=np.concatenate([hidden[order], np.full((1, 3), np.nan)]),
            )
        )
    return hidden, ids, parts


@pytest.mark.parametrize("kind", [0, 1])
def test_padding_and_permutations(kind):
    h, ids, parts = example(kind)
    data, stats = align(h, ids, parts, kind, 2)
    for slot in range(2):
        np.testing.assert_array_equal(data["down"][:, slot], h)
        np.testing.assert_array_equal(data["act"][:, slot, 0], np.arange(3))
    assert data["act_scale"].shape == ids.shape
    assert stats == [dict(active=3, padding=1, max_relative_l2=0, max_steps=0)] * 2


@pytest.mark.parametrize(
    "fault",
    [
        "ambiguous",
        "duplicate",
        "missing",
        "nan",
        "counts",
        "negative",
        "range",
        "same",
        "zero",
        "far",
        "width",
        "group_type",
    ],
)
def test_alignment_rejects(fault):
    h, ids, parts = example(1)
    a = parts[0]
    kind = 1
    if fault == "ambiguous":
        h[2] = h[0]
        a["x"][0] = a["x"][1]
    elif fault == "duplicate":
        a["x"][0] = a["x"][1]
    elif fault == "missing":
        a["down"] = a["down"][:2]
    elif fault == "nan":
        a["down"][0, 0] = np.nan
    elif fault == "counts":
        a["groups"][:] = [1, 2]
    elif fault == "negative":
        ids[0, 0] = -1
    elif fault == "range":
        ids[-1, 0] = 4
    elif fault == "same":
        ids[0, 0] = 2
    elif fault == "zero":
        a["scale"][1] = 0
    elif fault == "far":
        a["scale"][0] = 3
    elif fault == "width":
        a["x"] = a["x"][:, :2]
    else:
        kind = 2
    with pytest.raises(ValueError):
        align(h, ids, parts, kind, 2)


def test_bf16_ties():
    a = np.array([1, 1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256], np.float32)
    b = bf16(a)
    np.testing.assert_array_equal(b, [1, 1, 1 + 1 / 64, -1 - 1 / 64])
    np.testing.assert_array_equal(bf16(b), b)
    assert diff(a, b)["different"] == 3


def test_compare_signed_and_shape():
    a = np.array([-128, 127], dtype=np.int8)
    assert diff(a, a[::-1]) == dict(count=2, different=2, rmse=255, max_abs=255)
    with pytest.raises(ValueError):
        diff(a, a[:, None])
    with pytest.raises(ValueError):
        diff(a, np.full(2, np.nan))
    with pytest.raises(ValueError):
        replicated([{"x": a}, {"x": a[::-1]}], "x")


def test_bounded_idle(monkeypatch):
    from tools.profiling import probe_int8_experts as p

    attempts = []

    def probe(cards):
        attempts.append(cards)
        if len(attempts) <= 2:
            raise RuntimeError("busy")

    monkeypatch.setattr(p, "check_idle", probe)
    monkeypatch.setattr(p.time, "sleep", lambda _: None)
    with pytest.raises(ValueError):
        p.wait_idle(["1", "5"], -1)
    with pytest.raises(RuntimeError):
        p.wait_idle(["1", "5"], 0)
    p.wait_idle(["1", "5"], 30)
    assert attempts == [["1", "5"]] * 3


@pytest.mark.parametrize("variant", ["full", "rounded", "full_ag"])
def test_canonical_split_add(variant):
    from tools.profiling.compare_int8_experts import canonical

    ag = variant == "full_ag"
    hidden = np.ones((32, 2048), dtype=np.float32)
    ids = np.arange(256, dtype=np.int32).reshape(32, 8)
    weights = np.full(ids.shape, 0.125, np.float32)
    parts = []
    for rank in range(2):
        sel = slice(None) if ag else slice(16 * rank, 16 * rank + 16)
        local = hidden * (ids[:, 0:1] // 128 == rank) if ag else hidden
        parts.append(
            dict(
                input=hidden,
                local_x=hidden[sel],
                ids=ids[sel],
                weights=weights[sel],
                logits=np.ones((32, 256)),
                used=weights * (ids // 128 == rank) if ag else weights[sel],
                groups=np.ones(128, dtype=int) if ag else np.arange(1, 129),
                x=np.full((128, 2048), 127, dtype=np.int8),
                scale=np.full(128, 1 / 127, np.float32),
                act=np.ones((128, 512), dtype=np.int8),
                act_scale=np.ones(128, np.float32),
                down=np.ones((128, 2048), np.float32),
                combined=local[sel],
                finalized=local,
                routed=local,
                shared=local,
                sum=local * 2,
                output=hidden * 2,
                next_input=hidden,
            )
        )
    x, stats, refs = canonical(parts, variant)
    assert [s["active"] for s in stats] == [128, 128]
    assert not any(d["different"] for d in refs.values())
    np.testing.assert_array_equal(x["combined_global"], hidden)
    parts[1]["used"] = np.zeros_like(parts[1]["used"])
    with pytest.raises(ValueError, match="mask|combine"):
        canonical(parts, variant)
