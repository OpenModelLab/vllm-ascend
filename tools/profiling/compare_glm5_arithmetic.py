# SPDX-License-Identifier: Apache-2.0
"""Audit paired TP8/EP8 GLM arithmetic runs without access to NPU hardware."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from tools.profiling.eval_glm5_arithmetic import ARITHMETIC, problems


def layout(online, world=8):
    if world not in (4, 8):
        raise ValueError("Expected TP4/EP4 or TP8/EP8")
    experts = 288 // world
    result = {}
    for i in range(45):
        prefix = f"language_model.model.layers.{i}.mlp."
        dense = i < 3
        stem = prefix + ("" if dense else "shared_experts.")
        width = (12288 if dense else 2048) // world
        for name, shape in (("gate_up_proj", [4096, width * 2]), ("down_proj", [width, 4096])):
            result[stem + name, "weight"] = (shape if online else shape[::-1], shape[-1] if online else None)
        if not dense:
            name = prefix + "experts.routed_experts"
            for key, shape in (("w13_weight", [experts, 4096, 4096]), ("w2_weight", [experts, 2048, 4096])):
                result[name, key] = (shape, experts * 4096 if online else None)
    return result


def validate_weights(data, source, world=8):
    online = source in ("online", "offline")
    if (
        data["source"] != source
        or len(set(data["cards"])) != world
        or len(data["cards"]) != world
        or not set(data["cards"]) <= set("01234567")
        or (world != 8 and source == "bf16")
        or not 0 < data["ready"] < math.inf
    ):
        raise ValueError("Unexpected source, cards or initialization")
    hashes = data["hashes"]
    if set(hashes) != {
        "config.json",
        "model.safetensors.index.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    } or not all(re.fullmatch("[a-f0-9]{64}", v) for v in hashes.values()):
        raise ValueError("Missing checkpoint metadata")
    if [(r["rank"], r["ep_rank"]) for r in data["ranks"]] != [(i, i) for i in range(world)]:
        raise ValueError("Missing or duplicate TP/EP rank")
    for rank in data["ranks"]:
        pending = layout(online, world)
        for r in rank["rows"]:
            if pending.pop((r["name"], r["key"]), None) != (r["shape"], r.get("scales")) or r["bytes"] != math.prod(
                r["shape"]
            ) * (1 if online else 2):
                raise ValueError(f"Unexpected projection on rank {rank['rank']}: {r['name']} {r['shape']}")
        if pending or not 0 < rank["allocated"] <= rank["peak"]:
            raise ValueError("Incomplete projection set or invalid memory counters")


def validate(data, source):
    validate_weights(data, source)
    validate_answers(data)


def validate_answers(data):
    expected = [("2 + 2 =", 4), *ARITHMETIC]
    if [(r["prompt"], r["expected"]) for r in data["raw"]] != expected:
        raise ValueError("Invalid raw prompt set")
    for i, r in enumerate(data["raw"]):
        if not ((len(r["ids"]) == 12 if i == 0 else 1 <= len(r["ids"]) <= 6) and r["inputs"]):
            raise ValueError("Incomplete continuation")
    if data["labels"] != list(range(15, 25)):
        raise ValueError("Unexpected digit tokens for GLM")
    answers = data["answers"]
    if [(r["question"], r["expected"]) for r in answers] != list(problems()):
        raise ValueError("Missing or swapped problems")
    if len({tuple(r["inputs"]) for r in answers}) != 110:
        raise ValueError("Repeated inputs")
    for r in answers:
        if r["inputs"][-3:] != [154828, 154841, 154842]:
            raise ValueError("Invalid GLM prefix")
        scores = r["scores"]
        if len(scores) != 10 or not all(map(math.isfinite, scores)):
            raise ValueError("Missing or invalid logits")
        if r["token"] in data["labels"] and scores[data["labels"].index(r["token"])] != max(scores):
            raise ValueError("Inconsistent greedy token")


def digit_stats(r, labels):
    scores = r["scores"]
    expected = r["expected"]
    winners = [str(i) for i, s in enumerate(scores) if s == max(scores)]
    return dict(
        token=r["token"],
        correct=int(r["token"] == labels[expected]),
        winners="/".join(winners),
        margin=scores[expected] - max(s for i, s in enumerate(scores) if i != expected),
    )


def leading_number(text):
    match = re.match(r"\s*([0-9]+)(?![0-9.]*[0-9])", text)
    return int(match[1]) if match else None


def compare(bf16, online):
    validate(bf16, "bf16")
    validate(online, "online")
    if any(bf16[k] != online[k] for k in ("hashes", "cards", "labels")):
        raise ValueError("Different metadata or card order")
    rows = []
    for name in ("raw", "answers"):
        for x, y in zip(bf16[name], online[name], strict=True):
            if x["inputs"] != y["inputs"]:
                raise ValueError("Different tokenized inputs")
            question = x["prompt"] if name == "raw" else x["question"]
            row = dict(kind=name, question=question.replace("\n", " / "), target=x["expected"])
            for source, r in (("bf16", x), ("online", y)):
                if name == "raw":
                    stats = dict(
                        token=r["ids"][0],
                        correct=int(leading_number(r["text"]) == r["expected"]),
                        winners="",
                        margin="",
                    )
                else:
                    stats = digit_stats(r, bf16["labels"])
                row.update({source + "_" + k: v for k, v in stats.items()})
            row["same_output"] = int(x["ids"] == y["ids"] if name == "raw" else x["token"] == y["token"])
            row["max_abs_logit_diff"] = (
                "" if name == "raw" else max(abs(u - v) for u, v in zip(x["scores"], y["scores"], strict=True))
            )
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("online", type=Path)
    args = parser.parse_args()
    rows = compare(
        json.loads(args.bf16.read_text(encoding="utf-8")), json.loads(args.online.read_text(encoding="utf-8"))
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
