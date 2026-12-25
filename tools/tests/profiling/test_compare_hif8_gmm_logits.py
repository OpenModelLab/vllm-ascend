# SPDX-License-Identifier: Apache-2.0
"""Synthetic regression checks for paired HiF8 scores and prefix comparisons."""

from copy import deepcopy

import pytest

from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.compare_hif8_gmm_logits import (
    DATASET,
    PROMPT_HASH,
    check_prompts,
    fork_table,
    forks,
    gpqa_summary,
    logit_gap,
    margin_table,
    open_batches,
    sign_test,
    transitions,
    validate_margins,
    validate_totals,
)


def trial():
    return dict(
        dataset=DATASET,
        prompt_hash=PROMPT_HASH,
        gold=[0] * 198,
        labels=[1, 2, 3, 4],
        scores=[[1.0, 0.0, 0.0, 0.0] for _ in range(198)],
    )


def test_ties_and_paired_counts():
    a, b = trial(), trial()
    a["scores"][1] = [0.0, 1.0, 1.0, 0.0]
    b["scores"][0] = [0.0, 2.0, 1.0, 0.0]
    b["scores"][2] = [1.0, 1.0, 0.0, 0.0]
    b["scores"][3] = [0.0, 0.0, 1.0, 0.0]
    x, y = map(gpqa_summary, (a, b))
    assert (x["tied"], x["correct"], x["shared_credit"]) == (1, 197, 197)
    assert (y["tied"], y["correct"], y["shared_credit"]) == (1, 196, 195.5)
    changes = transitions(a, b)
    assert changes["tie_in_swaps"] == 1
    assert changes["gained"] == 1 and changes["lost"] == 2
    assert changes["changed_choice"] == 3
    validate_totals(x, y, changes)
    assert "gold" not in y and "scores" not in y


@pytest.mark.parametrize("a,b,value", [(0, 0, 1), (2, 2, 1), (0, 3, 0.25), (5, 1, 0.21875)])
def test_exact_paired_sign_test(a, b, value):
    assert sign_test(a, b) == sign_test(b, a) == value


@pytest.mark.parametrize("key", ["dataset", "prompt_hash", "labels", "gold"])
def test_unpaired_score_rejected(key):
    a, b = trial(), trial()
    b[key] = None
    with pytest.raises(ValueError):
        transitions(a, b)


@pytest.mark.parametrize(
    "key",
    ["gained", "lost", "both", "neither", "changed_choice", "tie_in_swaps", "max_delta", "changed_scores", "exact_p"],
)
def test_corrupted_totals(key):
    x = gpqa_summary(trial())
    delta = transitions(trial(), trial())
    delta[key] += 1
    with pytest.raises(ValueError):
        validate_totals(x, x, delta)


def generation():
    a = [dict(question=q, target=t, ids=[11, 12, 13], length=3) for q, t in questions()]
    b = deepcopy(a)
    b[48]["ids"] = [11, 9, 13]
    b[49]["ids"] = [11, 12, 7]
    runs = []
    for mode, rows in enumerate((a, b)):
        trace = deepcopy(rows)
        controls = []
        for p in forks(a, b):
            x, y = p["pair"]
            trace[p["index"]]["top"] = [[x, 3], [y, 2 + mode * 2]]
            controls.append(dict(index=p["index"], length=27, context="a" * 64, chosen=x, scores=[6, 4 + mode]))
        runs.append(
            dict(
                repeats=[
                    dict(records=trace, steps=[[3] * 8, [1] * 8, [1] * 8, [3] * 4, [1] * 4, [1] * 4], calls={"8": 1})
                ],
                fixed=[controls],
            )
        )
    return runs, (a, b)


def test_batch_companions_change_after_first_divergence():
    pair, refs = generation()
    first, second = fork_table(pair, refs)
    assert first["batch_shared"] and not second["batch_shared"]
    assert first["step"] == 2 and first["swing"] == 2
    assert first["fixed_same"] and not first["fixed_reproduces"]


@pytest.mark.parametrize("fault", ["order", "length", "missing", "picked", "fixed", "schedule", "changed", "invalid"])
def test_reject_invalid_contexts(fault):
    pair, refs = generation()
    item = pair[0]["repeats"][0]["records"][48]
    if fault == "order":
        refs[1][0]["question"] = "other"
    if fault == "length":
        refs[1][0]["ids"].pop()
    if fault == "missing":
        item["top"].pop()
    if fault == "picked":
        item["top"][0][1] = -1
    if fault == "fixed":
        pair[1]["fixed"][0][0]["context"] = "b" * 64
    if fault == "schedule":
        pair[0]["repeats"][0]["steps"] = []
    if fault == "changed":
        item["ids"][0] = 21
    if fault == "invalid":
        pair[1]["fixed"][0][0]["scores"][0] = float("nan")
    with pytest.raises(ValueError):
        fork_table(pair, refs)


def test_tied_logits_preserve_the_actual_sampler_choice():
    record = dict(ids=[10], top=[[9, 1.0], [10, 1.0]])
    assert logit_gap(record, dict(pair=[9, 10], position=0)) == 0


def test_margin_bands_and_uniform_logit_shift():
    a, b = trial(), trial()
    for i, gap in enumerate([0, 0.25, 0.5, 1, 1.25]):
        a["scores"][i] = [gap, 0, -2, -3]
        b["scores"][i] = [0, 1, -2, -3]
    b["scores"][-1] = [3, 2, 2, 2]
    rows = margin_table(a, b)
    assert [r["changed"] for r in rows] == [1] * 5
    assert sum(r["unchanged_gaps"] for r in rows) == 193
    t = transitions(a, b)
    validate_margins(rows, t)
    rows[1]["unchanged_gaps"] = 1
    with pytest.raises(ValueError, match="bucket"):
        validate_margins(rows, t)
    with pytest.raises(ValueError, match="totals"):
        validate_margins(rows[:-1], t)


def test_open_schedule_ignores_earlier_short_answers():
    pair, refs = generation()
    trace = pair[0]["repeats"][0]
    trace["steps"].insert(0, [6, 7])
    assert len(fork_table(pair, refs)) == 2
    trace["steps"][-3:-2] = [[3], [3] * 3]
    with pytest.raises(ValueError, match="Scheduling"):
        fork_table(pair, refs)


def test_prompt_and_context_verification():
    pair, refs = generation()
    row = pair[0]
    for rec in row["repeats"][0]["records"]:
        rec["prompt"] = "x"
    meta = dict(prompts=["x"] * 60, sizes=[3] * 60, contexts=["a" * 64] * 2)
    row["fixed"][0][0]["length"] = 4
    row["fixed"][0][1]["length"] = 5
    check_prompts({"base": row}, meta, forks(*refs))
    meta["contexts"][1] = "b" * 64
    with pytest.raises(ValueError, match="singleton"):
        check_prompts({"base": row}, meta, forks(*refs))


def test_partial_generation_rejected():
    pair, _ = generation()
    trace = pair[0]["repeats"][0]
    trace["steps"].pop()
    with pytest.raises(ValueError, match="batch"):
        open_batches(trace)
