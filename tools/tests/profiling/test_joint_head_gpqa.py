# SPDX-License-Identifier: Apache-2.0
"""Invariants for head isolation, paired choices and decode timing."""

import json
import math

import pytest

from tools.profiling.compare_joint_head_gpqa import PAIRS, aggregate, compare, validate_trial
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.eval_joint_head_gpqa import TRIALS, config
from tools.profiling.eval_qwen35_hif8 import DATASET


def fake(tag):
    joint = tag != "bf16" and not tag.endswith("-base")
    audit = None
    head = "UnquantizedEmbeddingMethod"
    load = None
    if tag != "bf16":
        scheme = tag.split("-")[0]
        storage, load = expected(scheme)
        if joint:
            head = "AscendOnlineInt8LMHeadMethod" if scheme == "int8" else "AscendOnlineMXFP8LMHeadMethod"
            audit = dict(
                rank=0,
                name="lm_head",
                scheme=scheme,
                span=[0, N],
                shape=[N, K],
                generation_rows=198,
                generation_calls=198,
                generation_logits=N * 198,
                offline_max_error=0,
                generation_bf16_top1=191,
                generation_bf16_top5=843,
            )
        else:
            load.update(converted=144, targets=144, schemes=dict.fromkeys(load["schemes"], 144))
            load["source_bytes"] -= N * K * 2
            load["target_bytes"] -= storage["weight"] + storage["weight_scale"] + storage.get("weight_offset", 0)
            load["derived_scale_bytes"] -= storage.get("weight_scale_fp32", 0)
            load["total_target_bytes"] = load["target_bytes"] + load["derived_scale_bytes"]
    gp = dict(
        dataset=DATASET,
        prompt_hash="d" * 64,
        labels=[32, 33, 34, 35],
        gold=[0] * 198,
        scores=[[-1.0, -2.0, -3.0, -4.0] for _ in range(198)],
    )
    worker = dict(
        backbone=0 if tag == "bf16" else 144,
        head=head,
        audit=audit,
        head_bytes=N * K * (1 if joint else 2),
        hidden="a" * 64,
        vocabulary="b" * 64,
        norm_quant=tag != "int8-split",
    )
    bench = [
        dict(
            batch=b,
            input_len=128,
            output_len=64,
            elapsed=[2.0] * 7,
            ttft_ms=[11.0] * 7 * b,
            tpot_ms=[1.0] * 7 * b,
            median_tps=32.0 * b,
        )
        for b in (1, 8)
    ]
    return dict(
        tag=tag,
        settings=config(tag),
        card="7",
        model="Qwen3-8B",
        worker=worker,
        replays={} if tag.endswith("eager") else {"1": 3, "8": 12},
        gpqa=gp,
        bench=bench,
    ), load


def fixtures():
    runs, loads = {}, {}
    for tag in TRIALS:
        runs[tag], loads[tag] = fake(tag)
    return runs, loads


def test_aggregate_private(tmp_path):
    runs, loads = fixtures()
    runs["int8-graph"]["gpqa"]["scores"][0] = [-2.0, -1.0, -3.0, -4.0]
    runs["int8-graph"]["gpqa"]["scores"][1] = [-1.0, -1.0, -3.0, -4.0]
    rows = compare(runs, loads)
    assert len(rows["pairs"]) == len(PAIRS)
    assert rows["pairs"][1]["lost"] == 1 and rows["pairs"][1]["equal_scores"] == 789
    assert rows["results"][2]["ties"] == 1
    for tag in TRIALS:
        (tmp_path / f"{tag}.json").write_text(json.dumps(runs[tag]))
        log = "OQ_SUMMARY " + json.dumps(loads[tag]) + "\n" if loads[tag] else ""
        (tmp_path / f"{tag}.log").write_text(log + "PASS " + tag + "\n")
    public = tmp_path / "public"
    aggregate(tmp_path, public)
    for p in public.iterdir():
        assert '"gold"' not in p.read_text() and '"gpqa"' not in p.read_text()
    with pytest.raises(FileExistsError):
        aggregate(tmp_path, public)
    (tmp_path / "int8-graph.log").write_text("")
    with pytest.raises(ValueError):
        aggregate(tmp_path, tmp_path / "bad")


@pytest.mark.parametrize(
    "case",
    [
        "model",
        "mode",
        "replay",
        "count",
        "shape",
        "head",
        "fusion",
        "hidden",
        "size",
        "time",
        "rate",
        "negative",
        "offline",
        "tokens",
        "dataset",
        "partial",
        "nonfinite",
    ],
)
def test_reject(case):
    tag = "int8-graph"
    d, load = fake(tag)
    w = d["worker"]
    gp = d["gpqa"]
    if case == "model":
        d["model"] = "Qwen3"
    if case == "mode":
        d["settings"] = config("int8-split")
    if case == "replay":
        del d["replays"]["8"]
    if case == "count":
        load["converted"] = 144
    if case == "shape":
        w["audit"]["shape"].reverse()
    if case == "head":
        w["head"] = "UnquantizedEmbeddingMethod"
    if case == "fusion":
        w["norm_quant"] = False
    if case == "hidden":
        w["hidden"] = "x"
    if case == "size":
        w["head_bytes"] += 1
    if case == "time":
        d["bench"][1]["tpot_ms"].pop()
    if case == "rate":
        d["bench"][0]["median_tps"] = 10.0
    if case == "negative":
        d["bench"][1]["ttft_ms"][0] = -1
    if case == "offline":
        w["audit"]["offline_max_error"] = 0.1
    if case == "tokens":
        gp["labels"].reverse()
    if case == "dataset":
        gp["dataset"] = "bad"
    if case == "partial":
        gp["scores"].pop()
    if case == "nonfinite":
        gp["scores"][1][2] = float("nan")
    with pytest.raises(ValueError):
        validate_trial(tag, d, load)


@pytest.mark.parametrize("case", ["hidden", "device", "prompt", "gold", "missing", "base", "eager"])
def test_mismatched_runs(case):
    runs, loads = fixtures()
    if case == "hidden":
        runs["mxfp8-base"]["worker"]["hidden"] = "f" * 64
    if case == "device":
        runs["int8-eager"]["card"] = "4"
    if case == "prompt":
        runs["int8-split"]["gpqa"]["prompt_hash"] = "c" * 64
    if case == "gold":
        runs["bf16"]["gpqa"]["gold"][0] = 1
    if case == "missing":
        del runs["int8-base"]
    if case == "base":
        loads["int8-base"]["derived_scale_bytes"] += 16
    if case == "eager":
        runs["int8-eager"]["replays"] = {"1": 4}
    with pytest.raises(ValueError):
        compare(runs, loads)


def test_conditional_nll_and_tie_weight():
    runs, loads = fixtures()
    for run in runs.values():
        gp = run["gpqa"]
        gp["scores"] = [[-9000.0] * 4 for _ in range(198)]
        gp["gold"] = [1] * 198
    data = compare(runs, loads)
    row = data["results"][0]
    assert row["correct"] == 0 and row["uniform_tie_correct"] == 49.5
    assert row["choice_nll_nats"] == pytest.approx(math.log(4.0))
    assert data["choices"][0]["contains_gold"] == 1
    for run in runs.values():
        run["gpqa"]["scores"] = [[-1.0, -10000.0, -1.0, -1.0] for _ in range(198)]
    row = compare(runs, loads)["results"][0]
    assert row["uniform_tie_correct"] == 0 and row["choice_nll_nats"] == pytest.approx(9999.0 + math.log(3.0))
