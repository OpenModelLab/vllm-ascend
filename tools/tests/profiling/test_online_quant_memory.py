"""Offline checks for the Qwen3-8B layerwise memory audit."""

import pytest

from tools.profiling.online_quant_memory import PROJECTIONS, expected_bf16, match_allocations, summarize, validate
from tools.profiling.verify_qwen35_mxfp8_moe import summarize_trace


def test_moe_load_counts_two_storages_as_one_layer():
    units = {}
    events = []
    for i in range(40):
        tag = f"layer.{i}"
        for addr, param in enumerate(("w13_weight", "w2_weight"), 1):
            units[f"{tag}.{param}"] = dict(
                layer=tag,
                address=addr,
                size=100,
                prior_read_done=True,
                shards=[[None, "cpu", "torch.bfloat16", 50]],
                conversion=100,
            )
            events.append(dict(action="alloc", addr=addr, size=128, stream=1, user_metadata=f"online:{tag}"))
        events.extend(dict(action="free_completed", addr=addr) for addr in (1, 2))
    match_allocations(units, events)
    result = summarize_trace({"units": units}, 0)
    assert result["peak_sources"] == 2 and result["peak_layers"] == 1
    units["layer.0.w2_weight"]["free"] = len(events)
    with pytest.raises(ValueError, match="Excess BF16"):
        summarize_trace({"units": units}, 0)


def test_pairs_completed_frees_across_address_reuse():
    units = {key: {"address": 42, "size": 100} for key in ("a", "b")}
    events = [
        dict(action="alloc", addr=42, size=128, stream=1, user_metadata="online:a"),
        dict(action="free_requested", addr=42),
        dict(action="free_completed", addr=42),
        dict(action="alloc", addr=42, size=128, stream=1, user_metadata="online:b"),
        dict(action="free_completed", addr=42),
    ]
    match_allocations(units, events)
    assert units["a"]["free"] == 2
    assert units["b"]["alloc"] == 3
    summary = summarize(units)
    assert summary["peak_sources"] == 1
    assert summary["peak_source_bytes"] == 100
    assert summary["peak_allocator_bytes"] == 128


def test_free_request_is_not_a_completed_free():
    units = {"a": {"address": 42, "size": 100}}
    match_allocations(
        units,
        [
            dict(action="alloc", addr=42, size=128, stream=1, user_metadata="online:a"),
            dict(action="free_requested", addr=42),
        ],
    )
    with pytest.raises(ValueError, match="allocation lifetime"):
        summarize(units)


@pytest.fixture
def trace():
    units = {}
    for i in range(36):
        for key, (k, rows) in PROJECTIONS.items():
            n = sum(rows.values())
            t = len(units) * 3
            units[f"model.layers.{i}.{key}"] = dict(
                size=n * k * 2,
                shape=[n, k],
                alloc=t,
                free=t + 1,
                block_bytes=n * k * 2,
                prior_read_done=True,
                conversion=1,
                shards=[[sid, "cpu", "torch.bfloat16", r * k] for sid, r in rows.items()],
            )
    return dict(control=False, bf16=expected_bf16(), converted=list(units), units=units)


def test_qwen_coverage(trace):
    validate(trace)
    assert trace["summary"]["source_shards"] == 252
    assert trace["summary"]["peak_source_bytes"] == 192 * 1024**2
    assert sum(trace["bf16"].values()) == 2489935872


def test_small_overlap_fails_even_below_largest_layer(trace):
    # QKV and O overlap (48 + 32 MiB), while gate_up alone is 192 MiB.
    trace["units"]["model.layers.0.self_attn.qkv_proj"]["free"] = 5
    with pytest.raises(ValueError, match="Overlapping sources"):
        validate(trace)
    assert trace["summary"]["peak_sources"] == 2
    assert trace["summary"]["peak_source_bytes"] == 192 * 1024**2


def test_pending_read_despite_released_storage(trace):
    trace["units"]["model.layers.1.mlp.down_proj"]["prior_read_done"] = False
    with pytest.raises(ValueError, match="still in flight"):
        validate(trace)


def test_duplicate_fragment_of_same_size(trace):
    trace["units"]["model.layers.0.mlp.gate_up_proj"]["shards"][0][0] = 1
    with pytest.raises(ValueError, match="invalid source fragments"):
        validate(trace)


def test_rejects_device_buffer(trace):
    trace["units"]["model.layers.0.self_attn.qkv_proj"]["shards"][0][1] = "npu:0"
    with pytest.raises(ValueError, match="device buffering"):
        validate(trace)


def test_control_still_checks_retained_parameters(trace):
    trace["control"] = True
    del trace["units"]
    validate(trace)
    trace["bf16"]["model.layers.0.mlp.down_proj.weight"] = 4096 * 12288 * 2
    with pytest.raises(ValueError, match="Retained BF16"):
        validate(trace)
