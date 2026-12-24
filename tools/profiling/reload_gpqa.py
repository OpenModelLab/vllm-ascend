# SPDX-License-Identifier: Apache-2.0
"""Audit GPQA on live and cold rollout revisions without exporting per-item data."""

import hashlib
import json
import re

from tools.profiling.compare_mxfp8_gpqa import describe, paired
from tools.profiling.eval_qwen3_mxfp8 import score
from tools.profiling.eval_qwen35_hif8 import DATASET


def read_questions(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET:
        raise ValueError("unexpected GPQA input")
    return raw


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def describe_scores(data):
    result = describe(data)
    return dict(
        dataset=data["dataset"],
        prompts=data["prompt_hash"],
        ordering=digest([data["labels"], data["gold"]]),
        logits=digest(data["scores"]),
        count=len(data["scores"]),
        **result,
    )


class RevisionScores:
    """Keep A only in the rollout process. Cold B starts without a baseline."""

    def __init__(self, path):
        self.data = read_questions(path)
        self.original = None
        self.first_b = None

    def collect(self, llm, snapshot):
        result = score(llm, self.data, batch_size=1)
        summary = describe_scores(result)
        tag = snapshot["tag"]
        if self.original is None and tag == "A":
            self.original = result
        elif self.original is not None:
            delta = paired(self.original, result)
            if tag == "A" and result != self.original:
                raise ValueError("restored A changed GPQA results")
            if tag == "B":
                if self.first_b is not None and self.first_b != result:
                    raise ValueError("repeated B changed GPQA results")
                self.first_b = result
                snapshot["gpqa_vs_a"] = delta
        snapshot["gpqa"] = summary
        print("REVISION_SCORE", tag, summary["correct"], summary["logits"], flush=True)


def validate_scores(report):
    snapshots = report["rounds"]
    cold = report["cold"]
    enabled = report.get("gpqa", False)
    if not enabled:
        if any("gpqa" in row or "gpqa_vs_a" in row for row in [cold, *snapshots]):
            raise ValueError("unmarked GPQA data")
        return
    if not report["qwen35_moe"]:
        raise ValueError("expected Qwen3.5 rollout")
    a, b = snapshots[0]["gpqa"], cold["gpqa"]
    if a["logits"] == b["logits"] or any(a[key] != b[key] for key in ("dataset", "prompts", "ordering")):
        raise ValueError("missing revision change or mismatched GPQA input")
    for row in (a, b):
        if (
            row["dataset"] != DATASET
            or row["count"] != 198
            or any(not re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("prompts", "ordering", "logits"))
            or not 0 <= row["unique_correct"] <= row["correct"] <= row["gold_in_top"] <= 198
            or not row["gold_in_top"] - row["unique_correct"] <= row["ties"] <= 198
        ):
            raise ValueError("invalid GPQA summary")
    diff = snapshots[1]["gpqa_vs_a"]
    if (
        not 0 <= diff["equal_scores"] < 792
        or diff["max_abs"] <= 0
        or diff["net_correct"] != b["correct"] - a["correct"]
        or diff["net_correct"] != diff["gained"] - diff["lost"]
        or diff["flips"] != diff["lost"] + diff["gained"] + diff["wrong_to_wrong"]
        or diff["flips"] != diff["unique_flip"] + diff["either_tied"]
        or diff["flips"] + diff["same_answer"] != 198
    ):
        raise ValueError("inconsistent GPQA comparison")
    for index, row in enumerate(snapshots):
        if row["gpqa"] != (b if index % 2 else a) or row.get("gpqa_vs_a") != (diff if index % 2 else None):
            raise ValueError(f"GPQA differs from the cold reference at revision {index}")
