# SPDX-License-Identifier: Apache-2.0
"""Offline regression tests for independent online/offline TP minima."""

import pytest

from tools.profiling.compare_mxfp8_capacity import compare
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.probe_mxfp8_capacity import (
    GRAPH_MODE,
    GRAPH_SIZES,
    LENGTH,
    NO_BLOCKS,
    SHORT_CACHE,
    check_cards,
    graph_trial,
    rejection,
    service,
)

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


def graph_record(mode="online", tp=1, fail=False):
    r = trial(mode, tp, fail)
    r["service"] = service(r["kind"], r["profile"], True)
    for p in r["plans"]:
        p.update(eager=False, graph_mode=GRAPH_MODE)
    if not fail:
        out = r["output"]
        for audit in out["audits"]:
            audit["captured"] = list(GRAPH_SIZES)
        out["graph_trials"] = [
            dict(
                batch=n,
                prompt_length=length,
                tokens=[[1, 2, 3, 4] for _ in range(n)],
                finish=["length"] * n,
                replays=[{str(n): 3} for _ in range(tp)],
            )
            for n, length in ((1, 32), (2, 32), (4, 32), (1, LENGTH - 4))
        ]
    return r


def test_graph_two_card_minimum_and_csv_evidence():
    rows = compare([graph_record(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)])
    assert len(rows) == 6
    for r in rows:
        assert r["minimum"] == 2 and r["graph_mode"] == GRAPH_MODE
        for col in ("replay_b1", "replay_b2", "replay_b4", "replay_32k"):
            assert r[col] == (3 if r["tp"] == 2 else None)


@pytest.mark.parametrize(
    "issue",
    [
        "plan",
        "capture",
        "zero",
        "missing",
        "wrong_size",
        "length",
        "tokens",
        "finish",
        "eager",
        "order",
        "duplicate",
        "short",
        "rank",
        "different_ids",
        "mode",
        "config",
    ],
)
def test_graph_evidence_cannot_be_inferred_from_capture(issue):
    rows = [graph_record(m, t, t == 1) for m in ("online", "offline") for t in (1, 2)]
    r = rows[1]
    out = r["output"]
    records = out["graph_trials"]
    long = records[-1]
    if issue == "plan":
        rows[0]["plans"][0]["graph_mode"] = "NONE"
    if issue == "capture":
        out["audits"][1]["captured"] = [1, 2]
    if issue == "zero":
        long["replays"][1] = {"1": 0}
    if issue == "missing":
        del out["graph_trials"]
    if issue == "wrong_size":
        records[2]["replays"][1] = {"2": 3}
    if issue == "length":
        long["prompt_length"] -= 1
    if issue == "tokens":
        long["tokens"][0] = [1]
    if issue == "finish":
        long["finish"] = ["stop"]
    if issue == "eager":
        rows[0] = trial("online", 1, True)
    if issue == "order":
        records.reverse()
    if issue == "duplicate":
        records.append(long)
    if issue == "short":
        records[1]["replays"][0] = {"2": 2}
    if issue == "rank":
        long["replays"].pop()
    if issue == "different_ids":
        records[1]["tokens"][1][1] += 1
    if issue == "mode":
        r["plans"][1]["eager"] = True
    if issue == "config":
        r["service"]["compilation_config"]["cudagraph_capture_sizes"] = [1]
    with pytest.raises(ValueError):
        compare(rows)


def test_trace_stops_even_if_generation_fails():
    class Broken:
        def __init__(self):
            self.calls = []

        def collective_rpc(self, method):
            self.calls.append(method)

        def generate(self, *args, **kwargs):
            raise RuntimeError("generation failed")

    llm = Broken()
    with pytest.raises(RuntimeError, match="generation failed"):
        graph_trial(llm, None, 2, 32)
    assert llm.calls == ["mx_trace_start", "mx_trace_stop"]


def test_eager_output_stays_compatible():
    rows = [trial(m) for m in ("online", "offline")]
    assert "replay_32k" not in compare(rows)[0]
    rows[0]["output"]["graph_trials"] = []
    with pytest.raises(ValueError, match="Eager"):
        compare(rows)


def fixed_record(mode):
    r = graph_record(mode)
    r["fixed_batch"] = True
    for q in r["output"]["graph_trials"]:
        b = q["batch"]
        prefill = [[32] * b] if q["prompt_length"] == 32 else [[2048]] * 15 + [[2044]]
        q["steps"] = [prefill + [[1] * b] * 3]
    return r


def test_partial_admission_is_visible_in_csv():
    rows = [graph_record(m) for m in ("online", "offline")]
    rows[0]["output"]["graph_trials"][1]["replays"] = [{"1": 1, "2": 2}]
    off, on = compare(rows)
    assert (off["replay_b2"], off["b2_as_b1"]) == (3, 0)
    assert (on["replay_b2"], on["b2_as_b1"]) == (2, 1)


def test_fixed_schedule_verified():
    rows = compare([fixed_record(m) for m in ("online", "offline")])
    assert all(r["fixed_batch"] and r["replay_b2"] == 3 and r["b2_as_b1"] == 0 for r in rows)


@pytest.mark.parametrize(
    "issue", ["policy", "decode", "split", "short", "missing", "partial", "extra", "larger", "zero", "boolean"]
)
def test_fixed_trace_corruption(issue):
    rows = [fixed_record(m) for m in ("online", "offline")]
    trials = rows[0]["output"]["graph_trials"]
    q = trials[1]
    if issue == "policy":
        rows[1] = graph_record("offline")
    if issue == "decode":
        q["steps"][0][-1] = [1]
    if issue == "split":
        q["steps"][0][:1] = [[32], [1, 32]]
    if issue == "short":
        trials[-1]["steps"][0][15] = [2043]
    if issue == "missing":
        del q["steps"]
    if issue == "partial":
        q["replays"] = [{"1": 1, "2": 2}]
    if issue == "extra":
        q["replays"] = [{"2": 4}]
    if issue == "larger":
        q["replays"] = [{"4": 3}]
    if issue == "zero":
        q["replays"] = [{"1": 0, "2": 3}]
    if issue == "boolean":
        q["replays"] = [{"2": 2, "1": True}]
    with pytest.raises(ValueError):
        compare(rows)


def test_staggered_completion_can_take_more_than_three_replays():
    rows = [graph_record(m) for m in ("online", "offline")]
    rows[0]["output"]["graph_trials"][1]["replays"] = [{"1": 3, "2": 1}]
    rows[0]["output"]["graph_trials"][2]["replays"] = [{"1": 1, "4": 3}]
    off, on = compare(rows)
    assert off["actual_replays"] == 12 and off["full_batches"]
    assert on["actual_replays"] == 14 and not on["full_batches"]


@pytest.mark.parametrize("counts", [{"1": 6}, {"2": 4}, {"2": 2, "1": 3}, {"1": 1, "4": 2}])
def test_impossible_or_absent_requested_replay(counts):
    rows = [graph_record(m) for m in ("online", "offline")]
    rows[0]["output"]["graph_trials"][1]["replays"] = [counts]
    with pytest.raises(ValueError, match="replay"):
        compare(rows)
