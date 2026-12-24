# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from math import prod

import pytest

from tools.profiling.audit_hif8_tp4 import PROMPTS, compare, expected_layout, validate


def sample(model, ref=False):
    weights, routed = expected_layout(model, ref)
    ranks = []
    for i in range(4):
        rows = []
        for (name, key), (shape, scales) in weights.items():
            row = dict(name=name, key=key, shape=shape, scales=scales, bytes=prod(shape))
            if ref:
                row.update(dtype="torch.float8_e4m3fn", scale_dtype="torch.uint8")
            rows.append(row)
        experts = [dict(name=k, shape=v[0], dtype=v[1]) for k, v in routed.items()]
        ranks.append(dict(rank=i, ep_rank=i, allocated=1, peak=2, rows=rows, routed=experts))
    return deepcopy(
        dict(
            cards=list("0123"),
            reference=ref,
            ranks=ranks,
            ready_seconds=1.0,
            results=[dict(prompt=p, ids=list(range(12)), scores=[0.5] * 12) for p in PROMPTS],
        )
    )


@pytest.mark.parametrize(("model", "size"), [("glm", 174), ("deepseek", 86)])
def test_full_rank_layout(model, size):
    report = sample(model)
    validate(report, model)
    rows = report["ranks"][3]["rows"]
    assert len(rows) == size
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="duplicate"):
        validate(report, model)


@pytest.mark.parametrize("fault", ["scale", "shape", "ep", "missing", "fp4", "nan", "tokens", "prompt", "memory"])
def test_corrupt_rank_or_generation(fault):
    report = sample("deepseek")
    rank = report["ranks"][2]
    result = report["results"][1]
    if fault == "scale":
        rank["rows"][0]["scales"] -= 1
    elif fault == "shape":
        rank["rows"][1]["shape"].reverse()
    elif fault == "ep":
        rank["ep_rank"] = 3
    elif fault == "missing":
        rank["rows"].pop()
    elif fault == "fp4":
        rank["routed"].pop()
    elif fault == "nan":
        result["scores"][3] = float("nan")
    elif fault == "tokens":
        result["ids"].pop()
    elif fault == "memory":
        rank["peak"] = 0
    else:
        result["prompt"] = "wrong"
    with pytest.raises(ValueError):
        validate(report, "deepseek")


def test_common_context():
    report = sample("deepseek")
    baseline = sample("deepseek", True)
    baseline["results"][0]["ids"][1] = 77
    baseline["results"][0]["scores"][2] = 50.0
    rows = compare(report, baseline)
    assert rows[0]["common_prefix"] == 1 and rows[0]["max_shared_token_logit_delta"] == 0
    assert rows[1]["identical"]
    baseline["cards"].reverse()
    with pytest.raises(ValueError, match="same cards"):
        compare(report, baseline)


def test_default_layout_is_not_hif8():
    baseline = sample("deepseek", True)
    validate(baseline, "deepseek")
    baseline["ranks"][3]["rows"][0]["scale_dtype"] = "torch.float32"
    with pytest.raises(ValueError, match="reference storage"):
        validate(baseline, "deepseek")
    with pytest.raises(ValueError, match="expected HiF8"):
        compare(sample("deepseek"), sample("deepseek"))
