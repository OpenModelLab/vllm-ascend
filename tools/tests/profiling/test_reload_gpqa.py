# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling import reload_gpqa as audit


def data():
    sample = dict(
        dataset=audit.DATASET,
        prompt_hash="a" * 64,
        labels=[32, 33, 34, 35],
        gold=[0] * 198,
        scores=[[1.0, 0.0, 0.0, 0.0] for _ in range(198)],
    )
    trained = deepcopy(sample)
    trained["scores"][0] = [1.0, 2.0, 0.0, 0.0]
    return sample, trained


def experiment(monkeypatch):
    a, b = data()
    seq = iter([a, b, a, b, a, b])
    monkeypatch.setattr(audit, "read_questions", lambda path: b"")
    monkeypatch.setattr(audit, "score", lambda llm, raw, batch_size: next(seq))
    scorer = audit.RevisionScores(None)
    snapshots = []
    for tag in "ABABA":
        snap = {"tag": tag}
        scorer.collect(None, snap)
        snapshots.append(snap)
    cold = {"tag": "B"}
    audit.RevisionScores(None).collect(None, cold)
    return dict(gpqa=True, qwen35_moe=True, cold=cold, rounds=snapshots)


def test_score_check(monkeypatch):
    report = experiment(monkeypatch)
    audit.validate_scores(report)
    assert report["rounds"][1]["gpqa_vs_a"]["lost"] == 1
    assert report["rounds"][0]["gpqa"]["correct"] == 198
    assert report["cold"]["gpqa"]["correct"] == 197
    for key in ("gold", "labels", "scores"):
        assert f"'{key}':" not in str(report)
    audit.validate_scores(dict(rounds=[], cold={}))


@pytest.mark.parametrize("key", ["logits", "ordering", "dataset", "prompts", "count", "ties"])
def test_cold_mismatch(monkeypatch, key):
    report = experiment(monkeypatch)
    report["cold"]["gpqa"][key] = -1 if key in ("count", "ties") else "2" * 64
    with pytest.raises(ValueError):
        audit.validate_scores(report)


def test_unchanged_answer_is_insufficient(monkeypatch):
    a, b = data()
    changed = deepcopy(b)
    changed["scores"][1][3] = -1.0
    seq = iter([a, b, changed])
    monkeypatch.setattr(audit, "read_questions", lambda path: b"")
    monkeypatch.setattr(audit, "score", lambda llm, raw, batch_size: next(seq))
    scorer = audit.RevisionScores(None)
    scorer.collect(None, {"tag": "A"})
    scorer.collect(None, {"tag": "B"})
    with pytest.raises(ValueError, match="repeated B"):
        scorer.collect(None, {"tag": "B"})


def test_invalid_rounds(monkeypatch):
    report = experiment(monkeypatch)
    with pytest.raises(ValueError, match="unmarked"):
        audit.validate_scores(dict(report, gpqa=False))
    report["rounds"][3]["gpqa_vs_a"]["lost"] = 2
    with pytest.raises(ValueError):
        audit.validate_scores(report)
    report = experiment(monkeypatch)
    report["rounds"][2]["gpqa"]["logits"] = "b" * 64
    with pytest.raises(ValueError):
        audit.validate_scores(report)


def test_wrong_file(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{}")
    with pytest.raises(ValueError, match="input"):
        audit.read_questions(path)
