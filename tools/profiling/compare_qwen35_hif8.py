# SPDX-License-Identifier: Apache-2.0
"""Compare fixed GPQA and decode schedules without publishing questions or answers."""

import argparse
import json
import math
import re
from pathlib import Path

from tools.profiling.compare_hif8_graph import check_parameters
from tools.profiling.eval_qwen3_mxfp8 import SIZES, correct, predictions
from tools.profiling.eval_qwen35_hif8 import CASES, DATASET, digest
from tools.profiling.eval_qwen35_mxfp8 import check_model


def validate(r):
    a = r["audit"]
    bf = r["source"] == "bf16"
    model = "Qwen3.5-35B-A3B"
    if (
        r["source"] not in ("offline", "online", "bf16")
        or r["offline"] is not (r["source"] == "offline")
        or r["model"] not in (model, model + "-FP8")
        or (bf and r["model"] != model)
    ):
        raise ValueError("source mismatch")
    if a["graph_mode"] != "FULL_DECODE_ONLY" or set(a["captured"]) != set(SIZES):
        raise ValueError("graph capture mismatch")
    if not bf:
        if a["total"] != 35894659456 or r["stable"] != 270:
            raise ValueError("unexpected parameter size or unstable addresses")
        check_parameters(r)
    g = r["gpqa"]
    if (
        g["dataset"] != DATASET
        or not re.fullmatch("[a-f0-9]{64}", g["prompt_hash"])
        or len(g["labels"]) != 4
        or len(set(g["labels"])) != 4
        or len(r["prefills"]) != 198
        or any(len(step) != 1 or not 1 < step[0] <= 8192 for step in r["prefills"])
    ):
        raise ValueError("unexpected GPQA data or batching")
    predictions(g)
    if [(t["batch"], t["length"]) for t in r["bench"]] != [case for case in CASES for _ in range(2)]:
        raise ValueError("incomplete context coverage")
    for t in r["bench"]:
        b, n = t["batch"], t["length"]
        if t["calls"] != {str(b): 63} or t["steps"] != [[n] * b] + [[1] * b] * 63:
            raise ValueError("unexpected decode schedule or replay")
        if (
            len(t["tokens"]) != b
            or any(len(x) != 64 or not all(type(i) is int and i >= 0 for i in x) for x in t["tokens"])
            or not math.isfinite(t["seconds"])
            or t["seconds"] <= 0
            or not re.fullmatch("[a-f0-9]{64}", t["inputs"])
        ):
            raise ValueError("malformed decode sample")
    if bf:
        check_model(
            dict(r, mode="graph", replays={str(t["batch"]): sum(t["calls"].values()) for t in r["bench"]}), SIZES
        )


def aggregate(g):
    """Count top ties separately from the deterministic A-to-D decision."""
    hits = correct(g)
    tied = 0
    tied_correct = 0
    shared = 0.0
    for row, gold, hit in zip(g["scores"], g["gold"], hits, strict=True):
        best = max(row)
        size = row.count(best)
        if size > 1:
            tied += 1
            tied_correct += int(hit)
        if row[gold] == best:
            shared += 1 / size
    return dict(total=len(hits), correct=sum(hits), tied=tied, tied_correct=tied_correct, shared_credit=shared)


def public_record(report):
    validate(report)
    g = report["gpqa"]
    # Never export question text, answer keys, individual responses or logits.
    return dict(
        report,
        gpqa=dict(
            dataset=g["dataset"],
            prompt_hash=g["prompt_hash"],
            **aggregate(g),
            scores_sha256=digest(g["scores"]),
        ),
    )


def compare(ref, on, *, source_pair=False):
    for r in ref, on:
        validate(r)
    if source_pair:
        if (ref["source"], on["source"]) != ("online", "online") or on["model"] != ref["model"] + "-FP8":
            raise ValueError("expected online BF16 source followed by online block FP8 source")
    elif ref["source"] not in ("bf16", "offline") or on["source"] != "online":
        raise ValueError("compare offline or BF16 with online")
    if ref["offline"] and ref["model"] != on["model"]:
        raise ValueError("different source checkpoints")
    if (
        any(ref[k] != on[k] for k in ("affinity", "card", "prefills"))
        or ref["audit"]["device"] != on["audit"]["device"]
    ):
        raise ValueError("different environments or GPQA schedules")
    a, b = ref["gpqa"], on["gpqa"]
    if any(a[k] != b[k] for k in ("dataset", "prompt_hash", "labels", "gold")):
        raise ValueError("different GPQA inputs")
    if ref["offline"] and check_parameters(ref) != check_parameters(on):
        raise ValueError("weight or scale mismatch")
    hits, trial = correct(a), correct(b)
    deltas = [abs(x - y) for u, v in zip(a["scores"], b["scores"], strict=True) for x, y in zip(u, v, strict=True)]
    rows = []
    for i, (x, y) in enumerate(zip(ref["bench"], on["bench"], strict=True)):
        first = i - i % 2
        if len({x["inputs"], y["inputs"], ref["bench"][first]["inputs"], on["bench"][first]["inputs"]}) != 1:
            raise ValueError("different long inputs")
        rows.append(
            dict(
                batch=x["batch"],
                length=x["length"],
                repeat=i % 2 + 1,
                total=x["batch"] * 64,
                matched=sum(
                    left == right
                    for p, q in zip(x["tokens"], y["tokens"], strict=True)
                    for left, right in zip(p, q, strict=True)
                ),
                stable_ref=x["tokens"] == ref["bench"][first]["tokens"],
                stable_online=y["tokens"] == on["bench"][first]["tokens"],
            )
        )
    result = dict(
        reference="source-pair" if source_pair else ref["source"],
        model=on["model"],
        correct=[sum(hits), sum(trial)],
        matched=sum(x == y for x, y in zip(predictions(a), predictions(b), strict=True)),
        lost=sum(x and not y for x, y in zip(hits, trial, strict=True)),
        gained=sum(y and not x for x, y in zip(hits, trial, strict=True)),
        changed_with_tie=sum(
            i != j and (u.count(max(u)) > 1 or v.count(max(v)) > 1)
            for i, j, u, v in zip(predictions(a), predictions(b), a["scores"], b["scores"], strict=True)
        ),
        identical_scores=deltas.count(0),
        max_delta=max(deltas),
        contexts=rows,
    )
    if source_pair:
        before, after = check_parameters(ref), check_parameters(on)
        result.update(
            reference_model=ref["model"],
            changed_weights=sum(pair[0] != after[k][0] for k, pair in before.items()),
            changed_scales=sum(pair[1] != after[k][1] for k, pair in before.items()),
            unchanged_pairs=[k for k in sorted(before) if before[k] == after[k]],
        )
    return result


def parity(result):
    return (
        result["reference"] == "offline"
        and result["identical_scores"] == 792
        and all(x["matched"] == x["total"] and x["stable_ref"] and x["stable_online"] for x in result["contexts"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("online", type=Path)
    p.add_argument("--source-pair", action="store_true", help="Compare online BF16 and block FP8 sources in that order")
    p.add_argument("--public", type=Path, help="Directory for reports with only aggregate GPQA metrics")
    args = p.parse_args()
    paths = [args.reference, args.online]
    reports = [json.loads(f.read_text()) for f in paths]
    result = compare(*reports, source_pair=args.source_pair)
    print(json.dumps(result, indent=2))
    if args.public:
        args.public.mkdir(exist_ok=True, parents=True)
        for path, r in zip(paths, reports, strict=True):
            dst = args.public / path.name
            if dst.resolve() in {f.resolve() for f in paths}:
                raise ValueError("choose a separate output directory")
            dst.write_text(json.dumps(public_record(r), allow_nan=False))
        (args.public / (result["reference"] + "-comparison.json")).write_text(json.dumps(result, indent=2))
    if result["reference"] == "offline" and not parity(result):
        raise SystemExit("HiFloat8 parity failed")
