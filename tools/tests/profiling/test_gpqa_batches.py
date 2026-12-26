# SPDX-License-Identifier: Apache-2.0
"""Coverage and score comparisons for identical thought prefixes."""

import pytest

from tools.profiling import audit_gpqa_batches as audit
from tools.profiling.compare_gpqa_batches import compare


def test_choice_flip_and_score_only_change():
    a = [[1, 0, 0, 0], [2, 0, 0, 0], None]
    b = [[0, 1, 0, 0], [1, -1, -1, -1], None]
    out = compare(a, b, [1, 0, 3])
    assert out["n"] == out["rows_changed"] == 2
    assert out["choices_changed"] == out["gained"] == 1
    assert out["max_relative"] == 2 and out["max_absolute"] == 1
    assert out["left_correct"] == 1 and out["right_correct"] == 2


def test_comparison_requires_same_coverage():
    with pytest.raises(ValueError, match="unmatched"):
        compare([None], [[0, 1, 2, 3]], [2])


def test_each_pass_clears_previous_scores(monkeypatch):
    seen = []

    def score(_engine, batch, key):
        seen.append(len(batch))
        for row in batch:
            assert key + "_scores" not in row
            if row["complete"]:
                row[key + "_scores"] = [0, 3, 0, 1]

    monkeypatch.setattr(audit, "score_prefix", score)
    rows = [dict(complete=True), dict(complete=False)]
    assert audit.run_pass(None, rows, "cue", 2) == audit.run_pass(None, rows, "cue", 1)
    assert seen == [2, 1, 1]
