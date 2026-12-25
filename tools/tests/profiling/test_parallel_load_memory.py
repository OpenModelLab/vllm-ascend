# SPDX-License-Identifier: Apache-2.0
"""Offline corruption tests for multi-rank peak and source attribution."""

import copy
import json
import math

import pytest

from tools.profiling.compare_parallel_load_memory import (
    check_lifetimes,
    check_scale_summary,
    compare,
    cross_check,
    expected_shapes,
    int8_derived_scales,
    int8_storage,
    mxfp8_storage,
)


def unit(name, shape, start, world=2):
    elements = math.prod(shape)
    return dict(
        layer=name,
        size=elements * 2,
        shape=shape,
        block_bytes=elements * 2,
        alloc=start,
        free=start + 1,
        conversion=elements * 2,
        prior_read_done=True,
        shards=[[None, "cpu", "torch.bfloat16", elements * world]],
    )


def pair():
    shapes = expected_shapes("dense", 2, False)
    trace = dict(
        model="dense",
        cards=[4, 5],
        ep=False,
        control=False,
        hashes={k: "a" * 64 for k in ("config.json", "model.safetensors.index.json", "tokenizer.json")},
        outputs=[dict(inputs=[i], tokens=[i + 1], text=text) for i, text in enumerate(["Paris", "42", "北京"])],
        loads=[],
        audits=[],
    )
    for rank in range(2):
        weights = {}
        units = {}
        for i, (key, (n, k)) in enumerate(shapes.items()):
            units[key] = unit(key, [n, k], 2 * i)
            weights[key] = dict(weight_shape=[k, n], scale_shape=[k // 64, n, 2], weight="a" * 64, scale="b" * 64)
        trace["audits"].append(dict(rank=rank, projections=weights, experts={}))
        trace["loads"].append(
            dict(
                rank=rank,
                device=rank,
                world=2,
                loader="AscendOnlineLoader",
                converted=list(units),
                hif8=[],
                bf16={},
                units=units,
                trace_length=300,
                load_seconds=1,
                before=dict(allocated=0, peak_allocated=0),
                after=dict(
                    allocated=4 * 1024**3, peak_allocated=5 * 1024**3, reserved=5 * 1024**3, peak_reserved=6 * 1024**3
                ),
            )
        )
    control = copy.deepcopy(trace)
    control["control"] = True
    for row in control["loads"]:
        del row["units"], row["trace_length"]
    return trace, control


def test_rank_local_limits_and_async_reads():
    trace, control = pair()
    base = compare(trace, control)
    assert [r["card"] for r in base] == [4, 5]
    assert all(r["passed"] and r["peak_source_bytes"] == 96 * 1024**2 for r in base)
    next(iter(trace["loads"][1]["units"].values()))["prior_read_done"] = False
    a, b = compare(trace, control)
    assert a["passed"] and not b["passed"] and b["pending_reads"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "rank",
        "device",
        "missing",
        "loader",
        "history",
        "source",
        "size",
        "stub",
        "peak",
        "control",
        "token",
        "hash",
        "packing",
    ],
)
def test_detect_broken_pair(fault):
    trace, control = pair()
    load = trace["loads"][1]
    item = next(iter(load["units"].values()))
    if fault == "rank":
        trace["audits"][1]["rank"] = 0
        control["audits"][1]["rank"] = 0
    elif fault == "device":
        load["device"] = 0
    elif fault == "missing":
        trace["loads"].pop()
    elif fault == "loader":
        load["loader"] = "DefaultModelLoader"
    elif fault == "history":
        load["trace_length"] = 500000
    elif fault == "source":
        item["shards"][0][1] = "npu:1"
    elif fault == "size":
        item["size"] += 2
    elif fault == "stub":
        item["free"] = item["alloc"]
    elif fault == "peak":
        load["after"]["peak_allocated"] = 2
    elif fault == "control":
        control["loads"][0]["units"] = {}
    elif fault == "token":
        control["outputs"][1]["tokens"] = [9]
    elif fault == "hash":
        next(iter(control["audits"][1]["projections"].values()))["weight"] = "b" * 64
    else:
        for run in (trace, control):
            next(iter(run["audits"][0]["projections"].values()))["scale_shape"][-1] = 1
    with pytest.raises(ValueError):
        compare(trace, control)


def test_overlap_below_byte_budget():
    shapes = {"x": [2, 2], "y": [2, 2], "z": [12, 16]}
    units = {key: unit(key, shape, i * 3) for i, (key, shape) in enumerate(shapes.items())}
    units["x"]["free"] = 5
    result = check_lifetimes(dict(units=units, trace_length=10, world=2, after={"peak_allocated": 1000}), shapes, {})
    assert not result["passed"] and result["peak_layers"] == 2 and result["overlap"] == ["x", "y"]
    assert result["peak_source_bytes"] == result["local_limit_bytes"]


@pytest.mark.parametrize(("world", "ep", "rank"), [(2, False, 0), (4, False, 3), (2, True, 0), (4, True, 2)])
def test_local_expert_end_and_shared_lifetime(world, ep, rank):
    stem = "language_model.model.layers.0.mlp.experts"
    shapes = {key: value for key, value in expected_shapes("moe", world, ep).items() if key.startswith(stem + ".")}
    count = 256 // world if ep else 256
    ids = list(range(count * rank, count * (rank + 1))) if ep else list(range(256))
    experts = {stem + ".routed_experts": ids}
    gate, down = shapes
    units = {gate: unit(stem, shapes[gate], 0), down: unit(stem, shapes[down], 1)}
    units[gate]["free"] = 3
    units[gate]["shards"] = [[key, "cpu", "torch.bfloat16", 2048 * 512] for key in ("w1", "w3") for _ in range(256)]
    units[down]["shards"] = [["w2", "cpu", "torch.bfloat16", 2048 * 512]] * (ids[-1] + 1)
    report = dict(units=units, trace_length=5, world=world, after={"peak_allocated": 2**30})
    r = check_lifetimes(report, shapes, experts)
    assert r["passed"] and r["peak_tensors"] == 2 and r["peak_layers"] == 1
    assert r["peak_source_bytes"] == 1536 * 1024**2 // world
    units[down]["shards"].pop()
    with pytest.raises(ValueError, match="expert fragments"):
        check_lifetimes(report, shapes, experts)


def test_punctuation_never_relaxes_control_identity():
    trace, control = pair()
    for run in (trace, control):
        run["outputs"][0]["text"] = "Paris."
        run["outputs"][0]["tokens"].append(13)
    row = compare(trace, control)[0]
    assert row["exact_answers"] == 2 and row["normalized_answers"] == 3
    control["outputs"][0]["tokens"].pop()
    with pytest.raises(ValueError, match="outputs"):
        compare(trace, control)
    for run in (trace, control):
        run["outputs"][0].update(text="London.", tokens=[44, 13])
    with pytest.raises(ValueError, match="Unexpected short answers"):
        compare(trace, control)


def test_source_budget_and_total_peak_have_separate_verdicts():
    trace, control = pair()
    trace["loads"][0]["after"]["peak_allocated"] += 1024
    row = compare(trace, control)[0]
    assert row["passed"] and row["peak_delta_bytes"] == 1024
    for run in (trace, control):
        run["loads"][0]["bf16"]["model.layers.1.mlp.down_proj.weight"] = 4
    with pytest.raises(ValueError, match="Retained BF16"):
        compare(trace, control)


def test_tp4_kv_heads_replicate_before_fusion():
    name = "language_model.model.layers.3.self_attn.qkv_proj"
    local = expected_shapes("moe", 4, False)[name]
    assert local == [2048 + 256 + 256, 2048]
    u = unit(name, local, 0, 4)
    u["shards"] = [[k, "cpu", "torch.bfloat16", n * 2048] for k, n in (("q", 8192), ("k", 512), ("v", 512))]
    report = dict(world=4, units={name: u}, trace_length=10, after={"peak_allocated": 2**30})
    assert check_lifetimes(report, {name: local}, {})["passed"]
    u["shards"][2][3] *= 2
    with pytest.raises(ValueError, match="gated QKV"):
        check_lifetimes(report, {name: local}, {})


def test_independent_summary_cross_check():
    rows = compare(*pair())

    def log(r):
        return "OQ_SUMMARY " + json.dumps(
            dict(
                rank=r,
                phase="load",
                status="ok",
                failed=0,
                stats_errors=0,
                converted=144,
                targets=144,
                source_bytes=6945767424,
                target_bytes=3581411328,
                sampled_peak_allocated_bytes=100,
            )
        )

    text = log(1) + "\n" + log(0)
    cross_check(rows, text, text)
    assert rows[1]["target_bytes"] == 3581411328
    assert "derived_scale_bytes" not in rows[1]
    updated = text.replace(
        '"target_bytes":', '"derived_scale_bytes": 0, "total_target_bytes": 3581411328, "target_bytes":'
    )
    with pytest.raises(ValueError, match="Mixed"):
        cross_check(rows, text, updated)
    cross_check(rows, updated, updated)
    assert rows[1]["total_target_bytes"] == 3581411328
    assert rows[1]["derived_scale_bytes"] == 0
    with pytest.raises(ValueError):
        cross_check(rows, text, log(0))
    with pytest.raises(ValueError, match="storage"):
        cross_check(rows, text.replace("3581411328", "3581411329"), text)


@pytest.mark.parametrize("ep", [False, True])
def test_nz_padding_is_only_on_tp4_in_proj_ba(ep):
    assert mxfp8_storage(expected_shapes("moe", 2, ep))[1] == 0
    shapes = expected_shapes("moe", 4, ep)
    assert mxfp8_storage(shapes) == (8673392640, 30 * 2048 * 16)
    assert mxfp8_storage({k: v for k, v in shapes.items() if not k.endswith("in_proj_ba")})[1] == 0
    with pytest.raises(ValueError, match="paired"):
        mxfp8_storage({"unsupported": [16, 96]})


def test_int8_layout_and_scheme_consistency():
    trace, control = pair()
    trace["scheme"] = "int8"
    with pytest.raises(ValueError, match="scheme"):
        compare(trace, control)
    control["scheme"] = "int8"
    with pytest.raises(ValueError, match="layout"):
        compare(trace, control)
    for report in (trace, control):
        for audit in report["audits"]:
            for item in audit["projections"].values():
                item["scale_shape"] = [item["weight_shape"][-1]]
    assert all(r["scheme"] == "int8" and r["passed"] for r in compare(trace, control))


@pytest.mark.parametrize(
    "world,ep,total", [(2, True, 16875216640), (2, False, 16917159680), (4, True, 8444172160), (4, False, 8507086720)]
)
def test_int8_layout_storage(world, ep, total):
    logical, padding = int8_storage(expected_shapes("moe", world, ep))
    assert padding == (30 * 2048 * 16 if world == 4 else 0)
    assert logical + padding == total


@pytest.mark.parametrize("world,expected", [(2, 22634240), (4, 11655040)])
@pytest.mark.parametrize("ep", [False, True])
def test_default_int8_derived_scales(world, ep, expected):
    shapes = expected_shapes("moe", world, ep)
    assert int8_derived_scales(shapes) == expected
    base = sum(int8_storage(shapes))
    record = dict(target_bytes=base, derived_scale_bytes=expected, total_target_bytes=base + expected)
    check_scale_summary(record, expected)
    for field in ("derived_scale_bytes", "total_target_bytes"):
        bad = record.copy()
        bad[field] += 1
        with pytest.raises(ValueError, match="derived"):
            check_scale_summary(bad, expected)
        del bad[field]
        with pytest.raises(ValueError, match="derived"):
            check_scale_summary(bad, expected)


def test_resident_scales_must_match_each_projection():
    from tools.profiling.compare_int8_startup import expected_layout
    from tools.profiling.verify_int8_scale_storage import compare_storage

    layout = expected_layout("tp2", "int8")
    sizes = {"torch.int8": 1, "torch.bfloat16": 2}
    measured = {}
    for name, (_, tensors) in layout.items():
        base = {key: math.prod(shape) * sizes[dtype] for key, (shape, dtype) in tensors.items()}
        extra = 0 if name.endswith(".w2_weight") else 2 * base[name.rsplit(".", 1)[1] + "_scale"]
        measured[name] = dict(base=base, derived=extra)
    audits = [dict(rank=r, device=r, layout=layout, measured=copy.deepcopy(measured)) for r in (0, 1)]
    data = dict(topology="tp2", cards="3,2", answers=["Paris", "42", "北京"], audits=audits)
    log = "\n".join(
        "OQ_SUMMARY "
        + json.dumps(
            dict(
                rank=r,
                status="ok",
                stats_errors=0,
                failed=0,
                phase="load",
                targets=230,
                converted=230,
                source_bytes=33621278720,
                target_bytes=16917159680,
                derived_scale_bytes=22634240,
                total_target_bytes=16939793920,
            )
        )
        for r in (1, 0)
    )
    rows = compare_storage(data, log)
    assert [(r["card"], r["w13_fp32_bytes"]) for r in rows] == [(3, 20971520), (2, 20971520)]
    # A matching grand total must not mask two incorrectly attributed scales.
    first, second, *_ = audits[0]["measured"].values()
    first["derived"] -= 4
    second["derived"] += 4
    with pytest.raises(ValueError, match="resident storage"):
        compare_storage(data, log)


@pytest.mark.parametrize("world,ep", [(2, False), (2, True), (4, False), (4, True)])
def test_rank_local_stack_requires_local_shape_and_no_expert_index(world, ep):
    shapes = expected_shapes("moe", world, ep)
    layer = "language_model.model.layers.0.mlp.experts"
    for suffix in ("w13_weight", "w2_weight"):
        key = layer + "." + suffix
        shape = shapes[key]
        record = unit(layer, shape, 0, 1)
        record["shards"][0][0] = "stacked_local"
        record["expert_ids"] = [None]
        load = dict(world=world, units={key: record}, trace_length=3, after={"peak_allocated": 2**31})
        experts = {layer + ".routed_experts": list(range(shape[0]))}
        assert check_lifetimes(load, {key: shape}, experts)["passed"]
        for bad in ([0], [], [None, None]):
            record["expert_ids"] = bad
            with pytest.raises(ValueError, match="rank-local"):
                check_lifetimes(load, {key: shape}, experts)
        record["expert_ids"] = [None]
        record["shards"][0][3] *= world
        with pytest.raises(ValueError, match="rank-local"):
            check_lifetimes(load, {key: shape}, experts)
