# SPDX-License-Identifier: Apache-2.0
"""Check full-model TP4/EP4 reports on CPU, including every rank and projection."""

import argparse
import json
import math
from pathlib import Path

PROMPTS = ("The capital of France is", "中国的首都是", "2 + 2 =", "1, 2, 3, 4, 5,")


def expected_layout(model, ref):
    """Layer names and post-pack shapes for the two supported checkpoint revisions."""
    ds = model == "deepseek"
    weights, routed = {}, {}
    for i in range(43 if ds else 45):
        prefix = ("model" if ds else "language_model.model") + f".layers.{i}.mlp."
        dense = not ds and i < 3
        stem = prefix + ("" if dense else "shared_experts.")
        width = 3072 if dense else 512
        for key, shape in (("gate_up_proj", [4096, 2 * width]), ("down_proj", [width, 4096])):
            weights[stem + key, "weight"] = (shape, math.prod(shape) // 32 if ref else shape[-1])
        experts = prefix + "experts.routed_experts"
        if ds:
            routed[experts] = ([64, 2048, 4096], "torch.uint8")
        elif not dense:
            weights[experts, "w13_weight"] = ([72, 4096, 4096], 72 * 4096)
            weights[experts, "w2_weight"] = ([72, 2048, 4096], 72 * 4096)
    return weights, routed


def validate(report, model):
    ds = model == "deepseek"
    ref = report.get("reference", False)
    if model not in ("deepseek", "glm") or (ref and not ds):
        raise ValueError("unsupported recipe")
    ranks = report["ranks"]
    if (
        len(report["cards"]) != 4
        or len(set(report["cards"])) != 4
        or sorted((r["rank"], r["ep_rank"]) for r in ranks) != [(i, i) for i in range(4)]
    ):
        raise ValueError("expected four different TP/EP ranks")
    if not 0 < report["ready_seconds"] < math.inf:
        raise ValueError("invalid readiness time")
    if tuple(o["prompt"] for o in report["results"]) != PROMPTS:
        raise ValueError("wrong prompt set")
    for result in report["results"]:
        if (
            len(result["ids"]) != 12
            or len(result["scores"]) != 12
            or not all(isinstance(t, int) and t >= 0 for t in result["ids"])
            or not all(map(math.isfinite, result["scores"]))
        ):
            raise ValueError("expected twelve token IDs with finite raw logits")
    weights, routed = expected_layout(model, ref)
    for rank in ranks:
        if not 0 < rank["allocated"] <= rank["peak"]:
            raise ValueError("invalid NPU memory counters")
        pending = weights.copy()
        for row in rank["rows"]:
            key = (row["name"], row["key"])
            if pending.pop(key, None) != (row["shape"], row["scales"]) or row["bytes"] != math.prod(row["shape"]):
                raise ValueError(f"unexpected or duplicate projection {key} on rank {rank['rank']}")
            if ref and (row["dtype"], row["scale_dtype"]) != ("torch.float8_e4m3fn", "torch.uint8"):
                raise ValueError("unexpected DS reference storage")
        if pending:
            raise ValueError(f"missing {next(iter(pending))}")
        remaining = routed.copy()
        for row in rank.get("routed", []):
            if remaining.pop(row["name"], None) != (row["shape"], row["dtype"]):
                raise ValueError(f"unexpected routed expert {row['name']}")
        if remaining:
            raise ValueError("missing routed experts")


def compare(online, reference):
    for report in (online, reference):
        validate(report, "deepseek")
    if online.get("reference") or not reference.get("reference") or online["cards"] != reference["cards"]:
        raise ValueError("expected HiF8 and default MXFP8 on the same cards")
    rows = []
    for a, b in zip(online["results"], reference["results"], strict=True):
        # Only the common prefix and the first differing step share context.
        prefix = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)) if x != y), len(a["ids"]))
        rows.append(
            dict(
                prompt=a["prompt"],
                common_prefix=prefix,
                identical=a["ids"] == b["ids"],
                max_shared_token_logit_delta=max(
                    (abs(a["scores"][i] - b["scores"][i]) for i in range(prefix)), default=None
                ),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["deepseek", "glm"])
    p.add_argument("report", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    validate(report, args.model)
    if args.reference:
        print(json.dumps(compare(report, json.loads(args.reference.read_text(encoding="utf-8"))), ensure_ascii=False))
    print("PASS", args.report)
