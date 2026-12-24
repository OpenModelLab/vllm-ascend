# SPDX-License-Identifier: Apache-2.0
"""Replay tiny BF16 encoding probes and matched TP1 inference trials without torch."""

import argparse
import bisect
import csv
import hashlib
import json
import math
import struct
import sys
from pathlib import Path


def e4(i):
    return i / 512 if i < 8 else (8 + i % 8) * 2.0 ** ((i >> 3) - 10)


VALUES = tuple(e4(i) for i in range(127))


def encode(bits, scale):
    """Scale finite BF16 by 2**(127-scale), then saturate and round ties to even."""
    mag = bits & 32767
    sign = (bits >> 8) & 128
    exp = mag >> 7
    x = math.ldexp((128 if exp else 0) + (mag & 127), max(exp, 1) - 7 - scale)
    j = bisect.bisect_left(VALUES, x)
    if j >= 127:
        j = 126
    elif j:
        lo = x - VALUES[j - 1]
        hi = VALUES[j] - x
        if lo < hi or (lo == hi and j % 2):
            j -= 1
    return j | sign


def codes(i):
    for lane in range(16):
        if lane == 0:
            b = i
        elif lane == 14:
            b = i // 2
        elif lane == 15 or (i >> 7) <= lane:
            b = 0
        else:
            b = i - 128 * lane
        yield b
        yield b + 32768


DATASET = "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
# Full TP1 projection maps from the paired Qwen3.5 runs in the capacity audit.
MAPS = {
    "native": "e5062665ae8676038606bf8caa91e67fed585b1de151aacc81366f93d3fb003d",
    "reference": "fd3ccc3b064d8eab3ba6ea57d4150e390a96a4241f175f9e436593d3655d78be",
}


# Pin dataset, prompt tokens, label IDs and shuffled answer order as a unit.
PROMPTS = "ed142b583087ce45f5bd9916dce9272fa47d812ba59d706a5116eb52343b7914"


def prompt_digest(gpqa):
    metadata = {k: v for k, v in gpqa.items() if k != "scores"}
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def expected():
    source = bytearray()
    reference = bytearray()
    flushed = bytearray()
    scales = bytearray()
    for i in range(2048):
        scale = max(0, (i >> 7) - 8)
        scales.append(scale)
        for bits in codes(i):
            source.extend(struct.pack("<H", bits))
            q = encode(bits, scale)
            reference.append(q)
            flushed.append(q if scale else q & 128)
    return hashlib.sha256(source).hexdigest(), scales, flushed, reference


def check_grid(first, second):
    source, scales, flushed, reference = expected()
    cases = [(shape, r) for shape in ([32, 2048], [4, 8, 2048]) for r in range(2)]
    for report, values in ((first, flushed), (second, reference)):
        if report["source"] != source or [(c["shape"], c["repeat"]) for c in report["cases"]] != cases:
            raise ValueError("Missing or mismatched BF16 probe")
        for c in report["cases"]:
            if c["scales"] != scales.hex() or c["weights"] != values.hex():
                raise ValueError("Unexpected MXFP8 encoding")
    rows = []
    for s in range(8):
        groups = [i for i, v in enumerate(scales) if v == s]
        changes = [sum(flushed[j] != reference[j] for j in range(i * 32, i * 32 + 32)) for i in groups]
        rows.append(
            dict(
                scale=s,
                first_bits=min(groups),
                last_bits=max(groups),
                groups=len(groups),
                changed_groups=sum(x > 0 for x in changes),
                changed_bytes=sum(changes),
            )
        )
    return rows


def check_weights(record, mode):
    audit = record["audit"]
    actual = hashlib.sha256(json.dumps(audit["projections"], sort_keys=True).encode()).hexdigest()
    if audit["rank"] != 0 or actual != MAPS[mode]:
        raise ValueError(f"Unexpected {mode} TP1 weights or scales")
    groups, changed = (0, 0) if mode == "native" else (7590177, 242885664)
    if record["change"] != dict(mode=mode, groups=groups, changed=changed):
        raise ValueError("Unexpected weight intervention")


def valid_scores(scores, size):
    return len(scores) == size and all(type(v) in (int, float) and math.isfinite(v) for v in scores)


def check_answers(record):
    from tools.profiling.bench_qwen3_mxfp8 import questions

    gpqa = record["gpqa"]
    if (
        prompt_digest(gpqa) != PROMPTS
        or gpqa["dataset"] != DATASET
        or len(gpqa["gold"]) != 198
        or len(gpqa["scores"]) != 198
        or len(gpqa["labels"]) != 4
        or len(set(gpqa["labels"])) != 4
        or len(gpqa["prompt_hash"]) != 64
        or not all(type(i) is int and 0 <= i < 4 for i in gpqa["gold"])
        or not all(valid_scores(row, 4) for row in gpqa["scores"])
    ):
        raise ValueError("Unexpected GPQA data")
    answers = record["answers"]
    if [(r["question"], r["target"]) for r in answers] != questions():
        raise ValueError("Missing or reordered answers")
    for r in answers:
        if (
            not 1 <= len(r["ids"]) <= 48
            or not all(type(t) is int and t >= 0 for t in r["ids"])
            or not valid_scores(r["logits"], len(r["ids"]))
        ):
            raise ValueError("Invalid generated tokens")
    if record["audit"]["captured"] != [1, 2, 4, 8] or record["config"].get("enforce_eager") is not False:
        raise ValueError("Unexpected capture sizes or engine mode")
    calls = record["calls"]
    if not calls or any(k not in {"1", "2", "4", "8"} or type(v) is not int or v <= 0 for k, v in calls.items()):
        raise ValueError("Missing decode graph replays")
    return record["config"]


def answer_metrics(base, trial):
    ga, gb = base["gpqa"], trial["gpqa"]
    pred = [row.index(max(row)) for row in gb["scores"]]
    orig = [row.index(max(row)) for row in ga["scores"]]
    pairs = list(zip(base["answers"], trial["answers"], strict=True))
    same = [(a, b) for a, b in pairs if a["ids"] == b["ids"]]
    scores = [abs(x - y) for p, q in zip(ga["scores"], gb["scores"], strict=True) for x, y in zip(p, q, strict=True)]
    logits = [abs(x - y) for a, b in same for x, y in zip(a["logits"], b["logits"], strict=True)]
    return dict(
        correct48=sum(b["text"] == b["target"] for _, b in pairs if b["target"] is not None),
        equal_sequences=len(same),
        equal_text=sum(a["text"] == b["text"] for a, b in pairs),
        compared_tokens=len(logits),
        changed_logits=sum(x > 0 for x in logits),
        max_logit_delta=max(logits, default=None),
        correct198=sum(x == y for x, y in zip(pred, gb["gold"], strict=True)),
        changed_choices=sum(x != y for x, y in zip(orig, pred, strict=True)),
        changed_scores=sum(x > 0 for x in scores),
        max_score_delta=max(scores),
    )


def summarize(base, trial):
    return dict(
        mode=trial["change"]["mode"],
        projections=len(trial["audit"]["projections"]),
        recoded_bytes=trial["change"]["changed"],
        replays=sum(trial["calls"].values()),
        **answer_metrics(base, trial),
    )


def compare(records):
    for r, mode in zip(records, ("native", "reference", "native"), strict=True):
        check_weights(r, mode)
        if check_answers(r) != records[0]["config"]:
            raise ValueError("Mismatched service configuration")
    return [summarize(records[0], r) for r in records]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", action="store_true", help="Compare two grid captures instead of three trials")
    p.add_argument("records", type=Path, nargs="+")
    args = p.parse_args()
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.records]
    rows = check_grid(*results) if args.grid else compare(results)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
