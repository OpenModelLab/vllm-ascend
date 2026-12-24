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
