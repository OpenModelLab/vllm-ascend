# SPDX-License-Identifier: Apache-2.0
"""Offline regression tests for independent online/offline TP minima."""

import pytest

from tools.profiling.compare_mxfp8_capacity import compare
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.probe_mxfp8_capacity import NO_BLOCKS, SHORT_CACHE, check_cards, rejection, service

GIB = 1 << 30
SHORT = SHORT_CACHE + " (4.5 GiB KV cache is needed, which is larger than the available KV cache memory (2.0 GiB)."


def trial(mode, tp=1, fail=False, kind="dense", profile="limited"):
    online = mode == "online"
    cfg = service(kind, profile)
    u = cfg["gpu_memory_utilization"]
    metadata = "1" * 64 if online else "2" * 64
    shapes = expected_shapes(kind, tp, False)
    projections = {}
    for name, shape in shapes.items():
        *dims, n, k = shape
        projections[name] = dict(
            weight="a" * 64, scale="b" * 64, weight_shape=[*dims, k, n], scale_shape=[*dims, k // 64, n, 2]
        )
    plans = []
    for r in range(tp):
        plans.append(
            dict(
                world=tp,
                rank=r,
                device=r,
                loader="AscendOnlineLoader" if online else "DefaultModelLoader",
                converted=[k for k, v in shapes.items() if len(v) == 2] if online else [],
                max_len=32768,
                max_seqs=4,
                max_batch=2048,
                eager=True,
                prefix_cache=False,
                utilization=u,
                total_bytes=96 * GIB,
                free_bytes=90 * GIB,
                budget_bytes=int(u * 96 * GIB),
                kv_bytes=2 * GIB + 18 * 2**20 if fail else 7 * GIB,
                load_seconds=4,
                before=dict(allocated=100),
                after=dict(allocated=5 * GIB, peak_allocated=6 * GIB, peak_reserved=7 * GIB),
            )
        )
    return dict(
        kind=kind,
        mode=mode,
        profile=profile,
        cards=list(range(tp)),
        plans=plans,
        service=cfg,
        hashes={"config.json": metadata, "model.safetensors.index.json": metadata, "tokenizer.json": "3" * 64},
        code=int(fail),
        status="short_cache" if fail else "ready",
        reason=SHORT if fail else None,
        output=None
        if fail
        else dict(
            text="42",
            short_input=[2],
            short_tokens=[4],
            long_input=32767,
            long_tokens=[111],
            finish="length",
            audits=[dict(rank=r, projections=projections) for r in range(tp)],
        ),
    )


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_regular_minimum_one(kind):
    rows = compare([trial(m, kind=kind, profile="regular") for m in ("online", "offline")])
    assert len(rows) == 2 and all(r["equal_minimum"] and r["minimum"] == 1 for r in rows)


def test_limited_minimum_two():
    results = [trial(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)]
    rows = compare(results)
    assert len(rows) == 6 and all(r["equal_minimum"] and r["minimum"] == 2 for r in rows)
    for r in results[::2]:
        r.update(reason=NO_BLOCKS, status="no_blocks")
        r["plans"][0]["kv_bytes"] = -GIB
    assert compare(results)[0]["minimum"] == 2


def test_higher_online_cost_is_reported():
    rows = compare([trial("offline"), trial("online", 1, True), trial("online", 2)])
    assert not any(r["equal_minimum"] for r in rows)
    assert [r["minimum"] for r in rows] == [1, 2, 2, 2]


@pytest.mark.parametrize(
    "msg,code",
    [
        (NO_BLOCKS, 137),
        ("timeout", 124),
        ("HCCL error " + SHORT, 1),
        ("out of memory " + NO_BLOCKS, 1),
        (SHORT_CACHE, 1),
        (SHORT + NO_BLOCKS, 1),
        ("unrelated", 1),
    ],
)
def test_reject_non_capacity_failure(msg, code):
    with pytest.raises(ValueError):
        rejection(msg, code)


@pytest.mark.parametrize(
    "issue",
    [
        "cache",
        "context",
        "rank",
        "loader",
        "card",
        "tokenizer",
        "scale",
        "token",
        "service",
        "peak",
        "budget",
        "duplicate",
        "no_tp1",
        "no_success",
        "other_version",
        "length",
        "kv",
        "reason",
        "wrong_failure",
    ],
)
def test_missing_or_corrupt_evidence(issue):
    rows = [trial(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)]
    r = rows[1]
    p = r["plans"][1]
    out = r["output"]
    if issue == "cache":
        p["prefix_cache"] = True
    if issue == "context":
        out["long_input"] -= 1
    if issue == "rank":
        p["rank"] = 0
    if issue == "loader":
        p["loader"] = "DefaultModelLoader"
    if issue == "card":
        r["cards"][1] = 3
    if issue == "tokenizer":
        r["hashes"]["tokenizer.json"] = "1" * 64
    if issue == "scale":
        next(iter(out["audits"][1]["projections"].values()))["scale"] = "c" * 64
    if issue == "token":
        out["long_tokens"] = [2]
    if issue == "service":
        r["service"]["max_num_seqs"] = 8
    if issue == "peak":
        p["after"]["peak_allocated"] = 0
    if issue == "budget":
        p["budget_bytes"] += 1
    if issue == "duplicate":
        rows.append(r)
    if issue == "no_tp1":
        rows.pop(0)
    if issue == "no_success":
        rows.pop(1)
    if issue == "other_version":
        r["hashes"]["config.json"] = "8" * 64
    if issue == "length":
        out["finish"] = "stop"
    if issue == "kv":
        rows[0]["plans"][0]["kv_bytes"] = 0
    if issue == "reason":
        rows[0]["reason"] = SHORT.replace("2.0", "3.0")
    if issue == "wrong_failure":
        rows[0]["reason"] = NO_BLOCKS
    with pytest.raises(ValueError):
        compare(rows)


def test_check_budget_excludes_null_block():
    rows = [trial(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)]
    rows[0]["plans"][0]["kv_bytes"] -= 18 * 2**20
    with pytest.raises(ValueError, match="budget"):
        compare(rows)


@pytest.mark.parametrize("cards", [[6, 2], [4, 4], [-1], [0, 2, 4], [], [False]])
def test_invalid_device_list(cards):
    with pytest.raises(ValueError, match="ascending"):
        check_cards(cards)


def test_tp1_can_be_second_in_sorted_pair():
    rows = [trial(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)]
    for r in rows:
        r["cards"] = [6] if len(r["cards"]) == 1 else [2, 6]
    assert compare(rows)[0]["minimum"] == 2
    for r in rows[::2]:
        r["cards"] = [5]
    with pytest.raises(ValueError, match="include"):
        compare(rows)
