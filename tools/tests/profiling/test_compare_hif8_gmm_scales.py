# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for HiF8 grouped matmul scale experiments."""

from copy import deepcopy

import pytest

from tools.profiling.bench_hif8_gmm_scales import CASES, LAYERS, PAIRS, SHAPES
from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.compare_hif8_gmm_scales import check_gmm, compare_answers, step_stats, summarize_trials
from tools.profiling.compare_profile_hif8 import DURATION, FIELDS


def fixture():
    meta = {
        f"model.language_model.layers.{i}.mlp.experts.{name}": f"{i + 100 * j:064x}"
        for j, name in enumerate(SHAPES)
        for i in LAYERS
    }
    results = []
    for name, (_, n) in SHAPES.items():
        for rows, kind, padding in CASES:
            stats = [
                dict(
                    layer=i,
                    elements=(rows - padding) * n,
                    different=1,
                    max_abs=0.1,
                    max_ulp=1,
                    base_error=0.001,
                    split_error=0.002,
                )
                for i in LAYERS
            ]
            checks = [dict(activation_scale=v, active_experts=4, layers=stats) for v in (0.5, 0.6)]
            results.append(
                dict(
                    name=name,
                    rows=rows,
                    kind=kind,
                    padding=padding,
                    checks=checks,
                    repeat=5 if rows > 1024 else 50,
                    times=[dict(base=10, split=9) if i % 2 == 0 else dict(split=11, base=10) for i in range(PAIRS)],
                )
            )
    return dict(meta=meta, results=results)


def test_repeated_outputs_are_counted_once():
    rows = summarize_trials([fixture(), fixture()])
    assert len(rows) == 18
    assert rows[-1]["elements"] == 8 * 159 * 2048
    assert rows[-1]["different"] == 8
    assert rows[-1]["pairs"] == 24
    assert rows[0]["faster"] == 12
    assert rows[0]["base_first_us"] == 1
    assert rows[0]["split_first_us"] == -1
    assert rows[0]["saved_us"] == 0


@pytest.mark.parametrize(
    "fault",
    ["source", "steps", "order", "finite", "route", "scale", "valid", "layer", "error", "ulp", "repeat", "stale"],
)
def test_reject_corrupted_runs(fault):
    a = fixture()
    r = a["results"][-1]
    layer = r["checks"][0]["layers"][0]
    if fault == "source":
        a["meta"].popitem()
    elif fault == "steps":
        a["results"].pop()
    elif fault == "order":
        r["times"][0] = {"split": 10, "base": 11}
    elif fault == "finite":
        r["times"][0]["split"] = float("inf")
    elif fault == "route":
        r["checks"][1]["active_experts"] = 0
    elif fault == "scale":
        r["checks"][0]["activation_scale"] = 0.6
    elif fault == "valid":
        layer["elements"] = 256 * 2048
    elif fault == "layer":
        layer["layer"] = 4
    elif fault == "error":
        layer["base_error"] = float("nan")
    elif fault == "ulp":
        layer["max_ulp"] = 0
    elif fault == "repeat":
        r["repeat"] = 1
    elif fault == "stale":
        with pytest.raises(ValueError):
            summarize_trials([a])
        return
    with pytest.raises(ValueError):
        summarize_trials([a, deepcopy(a)])


def test_changed_outputs():
    a = fixture()
    b = deepcopy(a)
    b["results"][0]["checks"][1]["layers"][0]["different"] = 2
    with pytest.raises(ValueError, match="Changed outputs"):
        summarize_trials([a, b])


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("k,n", [(2048, 1024), (512, 2048)])
def test_actual_scale_footprint(split, k, n):
    extra = ";256" if split else ""
    r = {
        "Input Shapes": f'"256,{k};256,{k},{n};;256,{n};;;;256{extra}"',
        "Input Data Types": "DT_HIFLOAT8;DT_HIFLOAT8;FLOAT;FLOAT;FLOAT;FLOAT16;FLOAT16;INT64"
        + (";FLOAT" if split else ""),
        "Output Shapes": f'"256,{n}"',
        "Output Data Types": "DT_BF16",
    }
    assert check_gmm(r, 32, split) == n
    with pytest.raises(ValueError, match="scale"):
        check_gmm(r, 32, not split)
    r["Output Data Types"] = "DT_FLOAT16"
    with pytest.raises(ValueError, match="operands"):
        check_gmm(r, 32, split)


def test_short_answers_and_generation_prefixes():
    items = [
        dict(question=q, target=t, text=t or "paragraph", ids=[1, 2], logits=[-0.5, -0.25]) for q, t in questions()
    ]
    other = deepcopy(items)
    other[-1]["ids"][-1] = 4
    other[0]["text"] = "incorrect"
    result = compare_answers(items, other)
    assert sum(r["base_correct"] for r in result) == 48
    assert sum(r["split_correct"] for r in result) == 47
    assert sum(r["same_tokens"] for r in result) == 59
    assert result[-1]["prefix"] == 1
    with pytest.raises(ValueError):
        compare_answers(items, other[:-1])
    other[1]["question"] = "substituted"
    with pytest.raises(ValueError):
        compare_answers(items, other)


def model_step(split):
    def kernel(op, shape, dtype="DT_BF16", output="", out_type="DT_BF16"):
        data = dict.fromkeys(FIELDS, "ND")
        data.update(
            {
                "Type": op,
                "Input Shapes": shape,
                "Input Data Types": dtype,
                "Output Shapes": output,
                "Output Data Types": out_type,
                DURATION: "0.125",
            }
        )
        return data

    for _ in range(190):
        yield kernel("DynamicQuantV2", "1,2048")
        yield kernel("QuantBatchMatmulV3", "1,2048")
    for _ in range(40):
        for k, n in SHAPES.values():
            yield kernel("MatMulV3", "1,2048", output="1,256")
            yield kernel("DynamicQuantV2", f"8,{k}")
            if split:
                yield kernel("BroadcastTo", "1;1", "FLOAT;INT64", "8", "FLOAT")
            else:
                yield kernel("Mul", "1", "FLOAT;FLOAT", f"256,{n}", "FLOAT")
            extra = ";8" if split else ""
            yield kernel(
                "GroupedMatmul",
                f"8,{k};256,{k},{n};;256,{n};;;;256{extra}",
                "DT_HIFLOAT8;DT_HIFLOAT8;FLOAT;FLOAT;FLOAT;FLOAT16;FLOAT16;INT64" + (";FLOAT" if split else ""),
                f"8,{n}",
            )


def test_only_scale_operators_are_excluded_from_common_trace():
    current = list(model_step(False))
    trial = list(model_step(True))
    a = step_stats(current, 1, False)
    b = step_stats(trial, 1, True)
    assert a == b
    assert a["gmm_us"] == a["scale_us"] == 10
    trial[1]["Input Formats"] = "NZ"
    assert step_stats(trial, 1, True)["common"] != a["common"]
    with pytest.raises(ValueError, match="counts"):
        step_stats(current, 1, True)
    trial.pop(-2)
    with pytest.raises(ValueError, match="preparation"):
        step_stats(trial, 1, True)
