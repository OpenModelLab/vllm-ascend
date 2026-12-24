# SPDX-License-Identifier: Apache-2.0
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
