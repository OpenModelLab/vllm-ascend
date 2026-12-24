# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tools.profiling.compare_mxfp8_gpqa import aggregate, describe, paired
from tools.profiling.eval_qwen35_hif8 import DATASET


def make():
    return dict(
        dataset=DATASET,
        prompt_hash="1" * 64,
        labels=[32, 33, 34, 35],
        gold=[0] * 198,
        scores=[[1.0, 0.0, 0.0, 0.0] for _ in range(198)],
    )


def reports():
    return [
        dict(topology=t, precision=p, cards=["7"] if t == "tp1" else ["1", "5"], gpqa=make())
        for t in ("tp1", "tp2", "ep2")
        for p in ("bf16", "mxfp8")
    ]


def test_counts():
    a, b = make(), make()
    a["scores"][0] = [0.0, 1.0, 0.0, 0.0]
    b["scores"][0] = [0.0, 0.0, 1.0, 0.0]
    b["scores"][1] = [1.0, 1.0, 0.0, 0.0]
    b["scores"][2] = [0.0, 1.0, 1.0, 0.0]
    a["scores"][3] = [0.0, 1.0, 0.0, 0.0]
    a["scores"][4] = [1.0, 1.0, 0.0, 0.0]
    b["scores"][4] = [0.0, 1.0, 0.0, 0.0]
    d = paired(a, b)
    assert d["lost"] == 2 and d["gained"] == 1 and d["net_correct"] == -1
    assert d["wrong_to_wrong"] == 1 and d["flips"] == 4
    assert d["disjoint_top"] == 3 and d["either_tied"] == d["unique_flip"] == 2
    assert d["both_margins_gt_half"] == 2
    assert describe(b) == dict(correct=195, ties=2, unique_correct=194, gold_in_top=195)


def test_exact_two_sided():
    a, b = make(), make()
    assert paired(a, b)["paired_exact_p"] == 1.0
    b["scores"][:6] = [[0, 1, 0, 0]] * 6
    assert paired(a, b)["paired_exact_p"] == 0.03125


def test_aggregate_no_private_rows():
    r = reports()
    for run in r[-2:]:
        run["gpqa"]["scores"][0] = [0, 1, 0, 0]
    summary = aggregate(r)
    assert len(summary["comparisons"]) == 9 and summary["both_flip"] == 1
    assert len(aggregate(r[2:])["comparisons"]) == 4
    for key in ("scores", "gold", "labels", "cards", "predictions"):
        assert '"' + key + '":' not in json.dumps(summary)


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset", "x"),
        ("labels", [1, 1, 2, 3]),
        ("prompt_hash", "2" * 64),
        ("gold", [1] * 198),
        ("scores", [[0, 1, float("nan"), 0]] * 198),
    ],
)
def test_refuse_mismatched_questions(key, value):
    r = reports()
    r[0]["gpqa"][key] = value
    with pytest.raises(ValueError):
        aggregate(r)


def test_missing_or_duplicate():
    r = reports()
    for invalid in (r[:-1], r + [r[0]]):
        with pytest.raises(ValueError):
            aggregate(invalid)
    r[-1]["cards"] = ["2", "3"]
    with pytest.raises(ValueError):
        aggregate(r)


def test_reference_ties_and_repeated_scores():
    from tools.profiling.compare_mxfp8_gpqa import reference

    bf, m = reports()[-2:]
    m["gpqa"]["scores"][0] = [0.0, 1.0, 0.0, 0.0]
    off = dict(m, precision="offline_mxfp8")
    report = reference([bf, m, off, m])
    assert report["exact"] and report["lost_same_wrong"] == 1
    assert report["comparisons"]["online_repeat"]["equal_scores"] == 792
    off["gpqa"] = make()
    off["gpqa"]["scores"][0] = [0.0, 1.25, 0.0, 0.0]
    changed = reference([bf, m, off])
    assert not changed["exact"] and changed["comparisons"]["online_offline"]["flips"] == 0
    assert changed["comparisons"]["online_offline"]["equal_scores"] == 791
    with pytest.raises(ValueError):
        reference([bf, off, m])
    with pytest.raises(ValueError):
        reference([bf, m, dict(off, cards=["5", "1"])])


def test_source_modes():
    from tools.profiling.eval_mxfp8_parallel import precision

    cfg = {"quantization_config": {"quant_method": "mxfp8", "weight_block_size": [1, 32]}}
    assert precision(cfg, offline=True, bf16=False) == "offline_mxfp8"
    assert precision({}, offline=False, bf16=True) == "bf16"
    assert precision({}, offline=False, bf16=False) == "mxfp8"
    for config, offline, bf16 in (
        (cfg, False, False),
        ({}, True, False),
        (cfg, True, True),
        ({"text_config": cfg}, False, True),
    ):
        with pytest.raises(ValueError):
            precision(config, offline=offline, bf16=bf16)
