# SPDX-License-Identifier: Apache-2.0
"""Corrupt the coverage counters independently from model output checks."""

import json

import pytest

from tools.profiling.audit_online_report import SOURCE, TARGET, audit, audit_moe


def records():
    def snapshot(i, tag):
        ranks = [
            dict(
                rank=r, generation=i, scales=144, incomplete=False, active=False, rows={str(j): tag for j in range(435)}
            )
            for r in range(2)
        ]
        return dict(tag=tag, outputs=[tag], ranks=ranks, replays=[{"1": 28}] * 2)

    def summary(i, rank):
        bad = 0 < i < 4
        return dict(
            rank=rank,
            device=f"npu:{rank}",
            phase="load" if not i else "reload",
            targets=144,
            failed=0,
            converted=144,
            stats_errors=0,
            ignored=0,
            existing_repack=0,
            recipes=["mxfp8"],
            schemes={"AscendW8A8MXFP8DynamicLinearMethod": 144},
            sampled_peak_allocated_bytes=1,
            elapsed_ms=1,
            status="error" if bad else "ok",
            error_type="ValueError" if bad else None,
            source_bytes=SOURCE,
            target_bytes=TARGET,
        )

    faults = [
        dict(fault=f, errors=[dict(rank=r, generation=0, blocked=True) for r in range(2)])
        for f in ("missing", "duplicate", "shape")
    ]
    cold = dict(tp=2, cards=[0, 1], rounds=[snapshot(0, "B")])
    live = dict(tp=2, cards=[0, 1, 4], rounds=[snapshot(i, tag) for i, tag in enumerate("ABABA")], faults=faults)
    return cold, live, [summary(i, r) for i in range(8) for r in range(2)]


def log(seq):
    return "\n".join(f"INFO OQ_SUMMARY {json.dumps(r)}" for r in seq)


def test_valid_partial_reload():
    cold, live, seq = records()
    for key in ("converted", "source_bytes", "target_bytes"):
        seq[2][key] = 0
    seq[2]["schemes"] = {}
    rows = audit(cold, live, log(seq[:2]), log(seq))
    assert len(rows) == 18
    assert rows[3]["revision_or_fault"] == "missing" and rows[3]["converted"] == 0


@pytest.mark.parametrize(
    "fault", ["count", "alias", "rank", "status", "scheme", "transaction", "replay", "weight", "token", "extra"]
)
def test_reject_false_pass(fault):
    cold, live, seq = records()
    if fault == "count":
        seq[-1]["converted"] -= 1
    elif fault == "alias":
        seq[-1]["target_bytes"] *= 2
    elif fault == "rank":
        seq[-1]["rank"] = 0
    elif fault == "status":
        seq[3]["status"] = "ok"
    elif fault == "scheme":
        seq[9]["schemes"] = {"wrong": 144}
    elif fault == "transaction":
        live["faults"][1]["errors"][0]["blocked"] = False
    elif fault == "replay":
        live["rounds"][1]["replays"][1]["1"] = 27
    elif fault == "weight":
        live["rounds"][3]["ranks"][1]["rows"]["1"] = "X"
    elif fault == "token":
        live["rounds"][1]["outputs"] = ["A"]
    else:
        seq.append(seq[-1])
    with pytest.raises(ValueError):
        audit(cold, live, log(seq[:2]), log(seq))


def test_moe_header_and_storage():
    model = dict(tp=1, eager=True, rounds=[dict(ranks=[dict(rank=0, active=False, incomplete=False, scales=270)])])
    shapes = []
    for i, (n, count) in enumerate(
        [
            (32, 30),
            (32, 30),
            (8192, 30),
            (4096, 30),
            (4096, 30),
            (256 * 512, 40),
            (256 * 1024, 40),
            (512, 40),
            (512, 40),
            (512, 40),
            (512, 10),
            (4096, 10),
            (8192, 10),
            (512, 10),
        ]
    ):
        shapes.append(dict(name=str(i), shape=[n, 2048], count=count))
    row = records()[2][0]
    row.update(
        targets=230,
        converted=230,
        ignored=110,
        source_bytes=67242557440,
        target_bytes=34671943680,
        schemes={"AscendW8A8MXFP8DynamicFusedMoEMethod": 40, "AscendW8A8MXFP8DynamicLinearMethod": 190},
    )
    assert audit_moe(model, log([row]), shapes)["job"] == "moe"
    with pytest.raises(ValueError, match="projections"):
        audit_moe(model, log([row]), shapes[:-1])
    row["target_bytes"] *= 2
    with pytest.raises(ValueError, match="storage"):
        audit_moe(model, log([row]), shapes)
