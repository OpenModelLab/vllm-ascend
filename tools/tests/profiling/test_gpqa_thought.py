# SPDX-License-Identifier: Apache-2.0
"""Validate thought boundaries, option scoring and partition integrity."""

import math
from types import SimpleNamespace

import pytest

from tools.profiling.audit_gpqa_thought import record
from tools.profiling.compare_gpqa_thought import decision, summarize, validate_shards


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [{"<think>": 1, "</think>": 2}[text]]

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join({3: "A", 4: "B", 5: "D"}[x] for x in tokens)


def example(tokens, finish="stop"):
    row = dict(prompt=[99], gold=1, direct_scores=[1, 0, 0, 0], direct_natural=False)
    out = SimpleNamespace(token_ids=tokens, finish_reason=finish)
    response = SimpleNamespace(prompt_token_ids=[99], outputs=[out])
    return record(Tokenizer(), row, response)


def test_no_final_answer_in_prefix():
    r = example([1, 5, 2, 4])
    assert r["prefix"] == [1, 5, 2]
    assert r["final"] == "B"
    assert r["meta"]["thought"] == 3
    r.update(after_scores=[1, 2, 2, 1], after_natural=True, cue_scores=[0, 0, 0, 4], cue_natural=False)
    result = summarize([r])
    assert result["counts"]["after"]["wins"] == result["counts"]["after"]["ties"] == 1
    assert result["counts"]["cue"]["correct"] == 0
    assert result["counts"]["last"]["correct"] == 1


@pytest.mark.parametrize("seq,stop", [([1, 3], "stop"), ([1, 2, 2, 3], "stop"), ([1, 3, 2, 4], "length")])
def test_incomplete(seq, stop):
    r = example(seq, stop)
    assert not r["prefix"] and not r["final"]
    counts = summarize([r])["counts"]
    assert counts["direct"]["scored"] == 1
    assert counts["after"]["scored"] == counts["strict"]["scored"] == 0
    with pytest.raises(ValueError, match="incomplete prefix"):
        summarize([dict(r, after_scores=[0, 1, 2, 3])])


@pytest.mark.parametrize("scores", [[], [1, 2], [math.inf, 0, 0, 0], [0, math.nan, 0, 0]])
def test_bad_scores(scores):
    with pytest.raises(ValueError, match="option scores"):
        decision(scores)


@pytest.mark.parametrize("shards", [[], [{"part": 1}], [{"part": 0}, {"part": 0}]])
def test_incomplete_partition(shards):
    with pytest.raises(ValueError, match="duplicate shard"):
        validate_shards(shards)
