# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the GLM arithmetic comparison."""

import math

import pytest

from tools.profiling.compare_glm5_arithmetic import compare, layout, leading_number
from tools.profiling.eval_glm5_arithmetic import ARITHMETIC, problems, prompt_ids


def example(online):
    ranks = []
    for i in range(8):
        rows = []
        for (name, key), (shape, scales) in layout(online).items():
            item = dict(name=name, key=key, shape=shape, bytes=math.prod(shape) * (1 if online else 2))
            if online:
                item["scales"] = scales
            rows.append(item)
        ranks.append(dict(rank=i, ep_rank=i, allocated=10, peak=15, rows=rows))
    raw = [
        dict(prompt=q, expected=y, ids=[19] * n, text=str(y), inputs=[i])
        for i, (q, y, n) in enumerate([("2 + 2 =", 4, 12), *((q, y, 6) for q, y in ARITHMETIC)])
    ]
    answers = [
        dict(
            question=q,
            expected=y,
            inputs=[i, 154828, 154841, 154842],
            scores=[int(j == y) for j in range(10)],
            token=15 + y,
        )
        for i, (q, y) in enumerate(problems())
    ]
    hashes = {
        name: "d" * 64
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
        )
    }
    return dict(
        source="online" if online else "bf16",
        cards=list("01234567"),
        hashes=hashes,
        ready=1,
        ranks=ranks,
        labels=list(range(15, 25)),
        answers=answers,
        raw=raw,
    )


def test_free_text_and_digit_scores_are_different_metrics():
    a, b = example(False), example(True)
    assert len(b["ranks"][0]["rows"]) == 174
    assert len(b["answers"]) == 110
    assert sum(x["expected"] == 0 for x in b["answers"]) == 11
    b["answers"][0]["token"] = 315
    b["answers"][1]["scores"][2] = 1
    b["raw"][0].update(text="5", ids=[20] * 12)
    r = compare(a, b)
    assert len(r) == 119
    assert r[0]["same_output"] == r[0]["online_correct"] == 0
    assert r[9]["online_correct"] == 0 and r[9]["online_winners"] == "0"
    assert r[10]["online_winners"] == "0/2" and r[10]["online_margin"] == 0
    assert r[10]["max_abs_logit_diff"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "cards",
        "source",
        "metadata",
        "rank",
        "scale",
        "projection",
        "shape",
        "bytes",
        "answers",
        "inputs",
        "prefix",
        "digits",
        "logits",
        "token",
        "raw",
        "continuation",
    ],
)
def test_reject_mismatched_runs(fault):
    a, b = example(False), example(True)
    row = b["ranks"][2]["rows"][-1]
    answer = b["answers"][0]
    if fault == "cards":
        b["cards"].reverse()
    elif fault == "source":
        b["source"] = "bf16"
    elif fault == "metadata":
        b["hashes"]["config.json"] = "1" * 64
    elif fault == "rank":
        b["ranks"][0]["ep_rank"] = 1
    elif fault == "scale":
        row["scales"] += 1
    elif fault == "projection":
        b["ranks"][2]["rows"].pop()
    elif fault == "shape":
        row["shape"][0] = 72
    elif fault == "bytes":
        a["ranks"][5]["rows"][1]["bytes"] += 1
    elif fault == "answers":
        b["answers"].pop()
    elif fault == "inputs":
        answer["inputs"][0] = 700
    elif fault == "prefix":
        answer["inputs"].pop()
    elif fault == "digits":
        b["labels"].reverse()
    elif fault == "logits":
        answer["scores"][2] = math.nan
    elif fault == "token":
        answer["token"] = 17
    elif fault == "raw":
        b["raw"].reverse()
    else:
        b["raw"][0]["ids"].pop()
    with pytest.raises(ValueError):
        compare(a, b)


def test_template_and_raw_control():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "<|assistant|><think>"

        def encode(self, s, add_special_tokens):
            assert not add_special_tokens
            return s

    assert prompt_ids(Tokenizer(), "2 + 2 =") == "<|assistant|><think></think>"
    assert leading_number(" 4.5") is None
    assert leading_number(" 4.") == 4
