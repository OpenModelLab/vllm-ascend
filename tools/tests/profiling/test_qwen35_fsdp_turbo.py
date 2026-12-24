# SPDX-License-Identifier: Apache-2.0
import math

import pytest

from tools.profiling.eval_qwen35_mxfp8 import expected_shapes
from tools.profiling.qwen35_fsdp_turbo import (
    FULL_BYTES,
    TRAINERS,
    rows_on_rank,
    shard_bytes,
    valid_snapshot,
    validate_change,
)
from tools.profiling.verify_fsdp_turbo_reload import validate


def test_ragged_gate_shards():
    assert [rows_on_rank(1, i) for i in range(TRAINERS)] == [1, 0, 0, 0]
    assert [rows_on_rank(256, i) for i in range(TRAINERS)] == [64] * 4
    assert [rows_on_rank(10, i) for i in range(TRAINERS)] == [3, 3, 3, 1]
    assert sum(shard_bytes(i) for i in range(TRAINERS)) == FULL_BYTES
    assert shard_bytes(0) - shard_bytes(1) == 40 * 2048 * 2


def snapshot(tag, version):
    rows = {name + suffix: tag for name in expected_shapes() for suffix in ("", "_scale")}
    rows.update({f"unquantized.{i}": tag for i in range(333)})
    worker = dict(rank=0, rows=rows, generation=version, active=False, incomplete=False, graph_mode="NONE")
    outputs = [dict(ids=[1 if tag == "A" else 2] * 8, logits=[1.0] * 8) for _ in range(4)]
    return dict(
        tag=tag,
        outputs=outputs,
        ranks=[worker],
        replays=[{}],
        published=f"revision-{version}",
        metadata_count=1026 if version == 1 else 0,
        before=[12],
        memory=[dict(peak=45, after=12)],
    )


def test_all_owners_must_gather_full_shards():
    owners = []
    for rank in range(4):
        step = dict(
            rank=rank,
            params=1026,
            local_bytes=shard_bytes(rank),
            loss=0.2,
            norm=1.5,
            changed=70,
            experts_changed=32,
            empty=40 if rank else 0,
        )
        tx = [
            dict(rank=rank, version=v, tag=t, tensors=1026, nbytes=FULL_BYTES, seconds=2.8)
            for v, t in enumerate("BA", 1)
        ]
        owners.append(dict(training=step, transfers=tx))
    report = dict(
        qwen35_moe=True,
        trainers=owners,
        cards=["0", "1", "2", "4", "5"],
        tp=1,
        eager=True,
        cycles=1,
        cold=snapshot("B", 0),
        rounds=[snapshot(t, v) for v, t in enumerate("ABA")],
    )
    validate(report)
    owners[3]["training"]["empty"] = 0
    with pytest.raises(ValueError, match="shard"):
        validate(report)
    owners[3]["training"]["empty"] = 40
    owners[2]["transfers"][0]["tensors"] = 1025
    with pytest.raises(ValueError, match="gather"):
        validate(report)


@pytest.mark.parametrize("suffix", ["weight", "weight_scale"])
def test_dense_changes_do_not_mask_stale_experts(suffix):
    a = snapshot("A", 0)["ranks"][0]["rows"]
    b = snapshot("B", 0)["ranks"][0]["rows"]
    keys = [k for k in a if ".experts." in k and k.endswith(suffix)]
    assert len(keys) == 80
    for k in keys:
        b[k] = a[k]
    with pytest.raises(ValueError, match="expert"):
        validate_change(a, b)
    b["unexpected." + suffix] = b.pop(keys[0])
    assert not valid_snapshot(b)


def test_control_channel_is_scoped(monkeypatch):
    from multiprocessing import Pipe
    from types import SimpleNamespace

    from tools.profiling import verify_fsdp_turbo_reload as harness

    events = []
    core = SimpleNamespace(shutdown=lambda timeout: events.append(timeout))
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core), get_weight_version=lambda: "revision-1")
    monkeypatch.setattr(harness, "build_rollout", lambda args: llm)
    monkeypatch.setattr(harness, "capture", lambda obj, tag, tp, eager: (obj is llm, tag, tp, eager))
    client, server = Pipe()
    with client:
        client.send(("snapshot", ("B", 1), {"eager": True}))
        client.send(("get_weight_version", (), {}))
        client.send(("generate", (), {}))
        with pytest.raises(ValueError, match="generate"):
            harness.serve_rollout(None, server)
        assert client.recv() == (True, "B", 1, True)
        assert client.recv() == "revision-1"
    assert events == [30]
    assert server.closed


def test_control_channel_eof_stops_engine(monkeypatch):
    from multiprocessing import Pipe
    from unittest.mock import Mock

    from tools.profiling import verify_fsdp_turbo_reload as harness

    llm = Mock()
    monkeypatch.setattr(harness, "build_rollout", lambda args: llm)
    client, server = Pipe()
    client.close()
    harness.serve_rollout(None, server)
    llm.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=30)


def test_control_rejects_unknown_calls_and_times_out():
    from unittest.mock import Mock

    from tools.profiling.verify_fsdp_turbo_reload import RolloutControl

    remote = object.__new__(RolloutControl)
    remote.pipe = Mock()
    remote.pipe.poll.return_value = False
    with pytest.raises(AttributeError):
        remote.generate()
    remote.pipe.send.assert_not_called()
    with pytest.raises(TimeoutError, match="collective_rpc"):
        remote.collective_rpc("reset_update_peak")
    remote.pipe.recv.assert_not_called()


def test_reference_owns_trimmed_rows_after_staging_reuse():
    torch = pytest.importorskip("torch")
    from tools.profiling.verify_fsdp_turbo_reload import copy_reference

    data = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
    window = torch.empty(16, dtype=torch.bfloat16)
    first = copy_reference(data, 1, window)
    second = copy_reference(data + 16, 4, window)
    window.zero_()
    assert torch.equal(first, data[:1])
    assert torch.equal(second, data + 16)


def test_only_routed_experts_have_decay():
    from types import SimpleNamespace

    from tools.profiling.qwen35_fsdp_turbo import COUNT, optimizer_groups

    names = [f"layers.{i}.mlp.experts.gate_up_proj" for i in range(80)]
    names.extend(f"layers.{i}.mlp.shared_expert.weight" for i in range(COUNT - 80))
    module = SimpleNamespace(named_parameters=lambda: zip(names, range(COUNT), strict=True))
    routed, other = optimizer_groups(module)
    assert routed == {"params": list(range(80)), "weight_decay": 0.1}
    assert other == {"params": list(range(80, COUNT)), "weight_decay": 0.0}
    names[0] = "lm_head.weight"
    with pytest.raises(ValueError, match="routed"):
        optimizer_groups(module)


def parallel_workers(ep):
    n, k = (128, 512) if ep else (256, 256)
    out = []
    for rank in range(2):
        ids = list(range(n * rank, n * (rank + 1))) if ep else list(range(256))
        tensors = {
            "w13_weight": [n, 2048, 2 * k],
            "w2_weight": [n, k, 2048],
            "w13_weight_scale": [n, 32, 2 * k, 2],
            "w2_weight_scale": [n, k // 64, 2048, 2],
        }
        methods = {"AscendOnlineLinearMethod": 190, "AscendOnlineFusedMoEMethod": 40}
        rows = {}
        for i in range(40):
            attrs = {
                key: [shape[:], "torch.uint8" if key.endswith("_scale") else "torch.float8_e4m3fn", math.prod(shape)]
                for key, shape in tensors.items()
            }
            rows[f"language_model.model.layers.{i}.mlp.experts.routed_experts"] = dict(
                ids=ids[:],
                tp_rank=0 if ep else rank,
                ep_rank=rank if ep else 0,
                attrs=attrs,
                method="AscendOnlineFusedMoEMethod",
            )
        out.append(dict(rank=rank, device=rank, experts=dict(methods=methods, rows=rows)))
    return out


@pytest.mark.parametrize("ep", [True, False])
def test_parallel_expert_layout(ep):
    from tools.profiling.qwen35_fsdp_turbo import validate_parallel

    workers = parallel_workers(ep)
    validate_parallel(workers, ep)
    workers[1]["device"] = 0
    with pytest.raises(ValueError, match="two-rank"):
        validate_parallel(workers, ep)
    workers[1]["device"] = 1
    layer = workers[1]["experts"]["rows"]["language_model.model.layers.39.mlp.experts.routed_experts"]
    layer["attrs"]["w2_weight_scale"][0][1] += 1
    with pytest.raises(ValueError, match="w2_weight_scale"):
        validate_parallel(workers, ep)
    layer["attrs"]["w2_weight_scale"][0][1] -= 1
    layer["ids"][-1] = 0
    with pytest.raises(ValueError, match="expert"):
        validate_parallel(workers, ep)
    with pytest.raises(ValueError):
        validate_parallel(parallel_workers(ep), not ep)


@pytest.mark.parametrize("name", ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"])
def test_restore_projection_from_distinct_tp_and_ep_slices(name):
    torch = pytest.importorskip("torch")
    from tools.profiling.qwen35_fsdp_turbo import restore_projection

    shape = (4, 6, 8, 2) if name.endswith("_scale") else (4, 6, 8)
    x = torch.arange(math.prod(shape)).reshape(shape)
    if name.startswith("w13_"):
        shards = torch.cat([x[:, :, [0, 1, 4, 5]], x[:, :, [2, 3, 6, 7]]])
    else:
        shards = torch.cat([x[:, :3], x[:, 3:]])
    assert torch.equal(restore_projection(shards, name), x)
    ids = [2, 0, 3, 1]
    assert torch.equal(restore_projection(x[ids], name, ids), x)
    with pytest.raises(ValueError, match="ownership"):
        restore_projection(x, name, [0, 0, 2, 3])


def test_restored_digest_requires_both_projections_and_scales():
    from tools.profiling.qwen35_fsdp_turbo import validate_full_experts

    rows = {name: "a" * 64 for name in snapshot("A", 0)["ranks"][0]["rows"] if ".experts." in name}
    assert len(rows) == 160
    validate_full_experts(rows)
    rows.pop(next(k for k in rows if k.endswith("w2_weight_scale")))
    with pytest.raises(ValueError, match="incomplete"):
        validate_full_experts(rows)


def test_compare_single_rank_detects_wrong_gate_half_and_stale_scale():
    from tools.profiling.qwen35_fsdp_turbo import compare_single_rank

    def hashes(tag):
        return {k: tag * 64 for k in snapshot(tag, 0)["ranks"][0]["rows"] if ".experts." in k}

    single = dict(
        tp=1, eager=True, rounds=[dict(ranks=[dict(rows=hashes("a"))])], cold=dict(ranks=[dict(rows=hashes("b"))])
    )
    dual = dict(tp=2, eager=True, rounds=[dict(full_experts=hashes("a"))], cold=dict(full_experts=hashes("b")))
    compare_single_rank(single, dual)
    for version, record, suffix in [("A", dual["rounds"][0], "w13_weight"), ("B", dual["cold"], "w2_weight_scale")]:
        row = record["full_experts"]
        k = next(k for k in row if k.endswith(suffix))
        original = row[k]
        row[k] = "0" * 64
        with pytest.raises(ValueError, match=f"{version} differs"):
            compare_single_rank(single, dual)
        row[k] = original


def test_first_difference_stops_at_changed_prefix_and_preserves_missing_scores():
    from tools.profiling.qwen35_fsdp_turbo import first_differences

    top = [[1, 10], [2, 9], [3, 8], [4, 7], [5, 6]]
    other = [[6, 12], [1, 12], [2, 11], [3, 8], [4, 7]]
    left = dict(outputs=[dict(ids=[1, 1, 1], logits=[10, 10, 10])], candidates=[[top, top, top]])
    right = dict(outputs=[dict(ids=[1, 6, 6], logits=[10, 12, 12])], candidates=[[top, other, other]])
    assert first_differences(left, right) == [
        dict(prompt=1, position=2, left=1, right=6, left_scores=[10, None], right_scores=[12, 12])
    ]
    right["outputs"][0]["logits"][1] = 11
    with pytest.raises(ValueError, match="candidate"):
        first_differences(left, right)
