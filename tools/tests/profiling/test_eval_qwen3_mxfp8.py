"""Offline checks for long-context and GPQA Diamond evaluation."""

import json
import sys
from types import SimpleNamespace

import pytest

from tools.profiling.bench_qwen3_mxfp8 import run_batch, workload
from tools.profiling.eval_qwen3_mxfp8 import CASES, SIZES, compare, correct, questions, validate
from tools.tests.profiling.test_qwen3_mxfp8 import report


def sample(key="one"):
    return {
        "Record ID": key,
        "Question": "Choose a color.",
        "Correct Answer": "blue",
        "Incorrect Answer 1": "cat",
        "Incorrect Answer 2": "dog",
        "Incorrect Answer 3": "cat",
        "Explanation": "hidden",
    }


def test_questions_shuffle_without_label_leakage():
    data = "\n".join(json.dumps(sample(str(i))) for i in range(32)).encode()
    pairs = list(questions(data))
    assert pairs == list(questions(data))
    assert {target for _, target in pairs} == set(range(4))
    for prompt, target in pairs:
        assert "hidden" not in prompt
        assert prompt.splitlines()[-4:][target].endswith(". blue")


def test_bad_question_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        list(questions((json.dumps(sample()) + "\n") * 2))
    bad = sample()
    bad["Incorrect Answer 2"] = "blue "
    with pytest.raises(ValueError, match="ambiguous"):
        list(questions(json.dumps(bad)))


def extended(source):
    r = report(source)
    r.update(version=1, affinity=[1, 2], replays={str(n): 2 for n in SIZES})
    r["audit"]["captured"] = list(SIZES)
    r["gpqa"] = dict(
        dataset="same",
        prompt_hash="hash",
        labels=[1, 2, 3, 4],
        gold=[1] * 198,
        scores=[[0.0, 1.0, 0.0, 0.0] for _ in range(198)],
    )
    r["bench"] = [
        dict(
            batch=b,
            input_len=n,
            output_len=64,
            token_digest="same",
            elapsed=[1.0],
            ttft_ms=[3.0] * b,
            tpot_ms=[1.0] * b,
        )
        for b, n in CASES
    ]
    return r


def test_compare_detects_nonwinning_logit_and_token_drift():
    a, b = extended("offline"), extended("online")
    b["gpqa"]["scores"][0][0] = 0.25
    b["bench"][0]["token_digest"] = "different"
    result = compare(a, b)
    assert result["matched"] == 198 and result["max_delta"] == 0.25
    assert result["correct"] == [198, 198] and result["changed_layers"] == []
    assert not result["performance"][0]["same_ids"]
    b["gpqa"]["scores"][0][0] = 2.0
    assert sum(correct(b["gpqa"])) == 197
    assert compare(a, b)["lost"] == 1 and compare(b, a)["gained"] == 1
    b["gpqa"]["prompt_hash"] = "different"
    with pytest.raises(ValueError, match="evaluation inputs"):
        compare(a, b)


def test_require_all_replays_and_samples():
    r = extended("online")
    r["replays"]["32"] = 0
    with pytest.raises(ValueError, match="replay"):
        validate(r)
    r["replays"]["32"] = 1
    r["bench"][0]["ttft_ms"].pop()
    with pytest.raises(ValueError, match="ttft_ms"):
        validate(r)


def test_invalid_scores():
    r = extended("online")
    r["gpqa"]["scores"][-1][3] = float("nan")
    with pytest.raises(ValueError, match="scores"):
        validate(r)
    r["gpqa"]["scores"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        validate(r)


def test_long_inputs_and_nonrepeatable_output(monkeypatch):
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2, 3])
    assert all(len(x["prompt_token_ids"]) == 8192 for x in workload(tokenizer, 32, 8192))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kwargs: None))
    ids = iter([[1, 2], [1, 3]])

    def generate(*args, **kwargs):
        return [SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=[SimpleNamespace(token_ids=next(ids))])]

    engine = SimpleNamespace(get_tokenizer=lambda: tokenizer, generate=generate)
    with pytest.raises(RuntimeError, match="Non-repeatable"):
        run_batch(engine, 1, 3, 2, 1, check_tokens=True)
