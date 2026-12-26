# SPDX-License-Identifier: Apache-2.0
"""Check that GPQA generation never scores reasoning text or unfinished answers."""

import pytest

from tools.profiling.audit_gpqa_direct import last_choice
from tools.profiling.audit_gpqa_generation import assess, parse_final, summarize


@pytest.mark.parametrize("text", ["C", " C.\n", "**C**", r"\boxed{C}", "The answer is C.", "Answer: C"])
def test_answer_only(text):
    assert parse_final(text) == "C"


@pytest.mark.parametrize("text", ["", "AC", "A or C", "C is my guess", "<think>C</think>", "Answer: E", "ABC\nD"])
def test_ambiguous(text):
    assert parse_final(text) is None


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join("ABCD!"[i] for i in ids)


def test_thinking():
    def check(seq, stop="stop", think=True):
        return assess(seq, 2, stop, Tokenizer(), 4, think, 100)

    assert check([0, 4, 2])["correct"]
    assert not check([2, 4, 0])["correct"]
    assert not check([2, 4])["valid"]
    assert not check([2])["valid"]
    assert not check([4, 4, 2])["valid"]
    assert not check([4, 2], "length")["valid"]
    assert check([2], think=False)["correct"]
    assert not check([4, 2], think=False)["valid"]


def test_denominator():
    row = assess([4, 2], 2, "stop", Tokenizer(), 4, True, 300)
    rows = [row] * 197 + [dict(row, valid=False, literal=False, correct=False, finish="length", output=8192)]
    summary = summarize(rows)
    assert summary["correct"] == summary["literal_correct"] == 197
    assert summary["n"] == 198
    assert summary["length"] == summary["no_answer"] == 1
    assert summary["beyond_old_context"] == 1
    assert summary["over_8192"] == 0
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    with pytest.raises(ValueError):
        summarize([dict(row, finish="abort")] * 198)


@pytest.mark.parametrize("text", ["A or B?\nAnswer: D", "**Final answer: D**", "A\nD.", "We choose D.\n\nD"])
def test_final_line(text):
    assert last_choice(text) == "D"


@pytest.mark.parametrize("text", ["Answer: D\nI am not sure.", "A or D", "", "D. Other choice"])
def test_reject_incomplete_final_line(text):
    assert last_choice(text) is None
