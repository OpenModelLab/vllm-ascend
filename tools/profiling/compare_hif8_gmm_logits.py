# SPDX-License-Identifier: Apache-2.0
"""Review paired expert scale trials. Keep private GPQA records on the evaluation host."""

import argparse
import json
import math
import re
from pathlib import Path

from tools.profiling.compare_load_hif8 import check_meta, expected_layout
from tools.profiling.compare_qwen35_hif8 import aggregate
from tools.profiling.eval_hif8_gmm_logits import DATASET, MODES, PROMPT_HASH, engine_config, forks
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions
from tools.profiling.eval_qwen35_hif8 import digest


def gpqa_summary(g):
    if (
        g["dataset"] != DATASET
        or g["prompt_hash"] != PROMPT_HASH
        or len(g["labels"]) != 4
        or len(set(g["labels"])) != 4
    ):
        raise ValueError("Mismatched dataset, tokenizer or label IDs")
    return dict(dataset=DATASET, prompt_hash=PROMPT_HASH, **aggregate(g), scores_sha256=digest(g["scores"]))


def sign_test(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def transitions(a, b):
    if any(a[k] != b[k] for k in ("gold", "labels", "dataset", "prompt_hash")):
        raise ValueError("Different targets or ordering")
    old, new = predictions(a), predictions(b)
    gains = losses = swaps = tied = both = 0
    for i, (x, y) in enumerate(zip(correct(a), correct(b), strict=True)):
        both += x and y
        gains += y and not x
        losses += x and not y
        if old[i] != new[i]:
            swaps += 1
            tied += any(s.count(max(s)) > 1 for s in (a["scores"][i], b["scores"][i]))
    deltas = [
        abs(x - y)
        for left, right in zip(a["scores"], b["scores"], strict=True)
        for x, y in zip(left, right, strict=True)
    ]
    return dict(
        changed_scores=sum(d > 0 for d in deltas),
        max_delta=max(deltas),
        changed_choice=swaps,
        tie_in_swaps=tied,
        gained=gains,
        lost=losses,
        both=both,
        neither=len(old) - both - gains - losses,
        exact_p=sign_test(gains, losses),
    )


BOUNDS = (0.0, 0.25, 0.5, 1.0, math.inf)


def margin_table(a, b):
    """Group by the original top-two raw-logit margin, before seeing the new prediction."""
    old, new = predictions(a), predictions(b)
    rows = [
        dict(upper=str(bound), count=0, changed=0, gained=0, lost=0, unchanged_gaps=0, base_ties=0, new_ties=0)
        for bound in BOUNDS
    ]
    for i, (left, right) in enumerate(zip(a["scores"], b["scores"], strict=True)):
        best, second = sorted(left, reverse=True)[:2]
        row = next(r for r in rows if best - second <= float(r["upper"]))
        row["count"] += 1
        # A common shift of all four logits does not change any pairwise comparison.
        row["unchanged_gaps"] += len({x - y for x, y in zip(left, right, strict=True)}) == 1
        if old[i] != new[i]:
            row["changed"] += 1
            row["base_ties"] += best == second
            row["new_ties"] += right.count(max(right)) > 1
            row["gained"] += new[i] == a["gold"][i]
            row["lost"] += old[i] == a["gold"][i]
    return rows


def validate_margins(rows, t):
    if (
        [r["upper"] for r in rows] != [str(b) for b in BOUNDS]
        or sum(r["count"] for r in rows) != 198
        or sum(r["changed"] for r in rows) != t["changed_choice"]
        or any(sum(r[k] for r in rows) != t[k] for k in ("gained", "lost"))
    ):
        raise ValueError("Changed margin totals")
    for r in rows:
        if (
            not 0 <= r["gained"] + r["lost"] <= r["changed"] <= r["count"] <= 198
            or not 0 <= r["unchanged_gaps"] <= r["count"] - r["changed"]
            or min(r["gained"], r["lost"]) < 0
            or not 0 <= r["new_ties"] <= r["changed"]
            or r["base_ties"] != (r["changed"] if r["upper"] == "0.0" else 0)
        ):
            raise ValueError("Inconsistent margin bucket")


def sanitize(runs):
    """Return only aggregate scores and anonymous choice transitions for GPQA."""
    output = {}
    for mode in MODES:
        record = runs[mode]
        output[mode] = {k: record[k] for k in ("meta", "mode", "report", "steps", "card", "config", "repeats", "fixed")}
        output[mode]["margins"] = margin_table(runs["base"]["gpqa"], record["gpqa"])
        output[mode]["summary"] = gpqa_summary(record["gpqa"])
        output[mode]["vs_base"] = transitions(runs["base"]["gpqa"], record["gpqa"])
    return output


def check_run(record, mode):
    report = record["report"]
    source = "online" if mode in ("base", "split") else mode
    if (
        record["config"] != engine_config(mode)
        or record["mode"] != mode
        or not record["card"].isdecimal()
        or report.get("split_gmm", 0) != (40 if mode == "split" else 0)
        or report["loader"] != ("AscendOnlineLoader" if source == "online" else "DefaultModelLoader")
        or not report["resident"] == report["pages"] > 0
        or report["checkpoint_bytes"] != sum(v[0] for v in record["meta"]["files"].values())
        or report["layout"] != expected_layout(True, source)
    ):
        raise ValueError("Invalid measurement configuration or layout")
    if len(record["steps"]) != 198 or any(len(step) != 1 or not 0 < step[0] <= 4096 for step in record["steps"]):
        raise ValueError("GPQA requires single unchunked prompts")
    if len(record["fixed"]) != 2 or record["fixed"][0] != record["fixed"][1] or len(record["repeats"]) != 2:
        raise ValueError(f"Missing generation or inconsistent singleton controls in {mode}")
    for trace in record["repeats"]:
        if (
            len(trace["records"]) != 60
            or any(not 1 <= len(r["ids"]) <= 48 for r in trace["records"])
            or any(not re.fullmatch("[0-9a-f]{64}", r["prompt"]) for r in trace["records"])
            or not trace["calls"]
            or not trace["steps"]
        ):
            raise ValueError("Missing generation or ACL graph activity")


def validate_totals(a, b, t):
    for r in (a, b):
        if (
            r["total"] != 198
            or r["dataset"] != DATASET
            or r["prompt_hash"] != PROMPT_HASH
            or not re.fullmatch("[0-9a-f]{64}", r["scores_sha256"])
            or not 0 <= r["tied_correct"] <= r["tied"] <= 198
            or not 0 <= r["correct"] - r["tied_correct"] <= 198 - r["tied"]
            or not 0 <= r["shared_credit"] - r["correct"] + r["tied_correct"] <= r["tied"] / 2 + 1e-10
        ):
            raise ValueError("Invalid aggregate score")
    if (
        t["both"] + t["lost"] != a["correct"]
        or t["both"] + t["gained"] != b["correct"]
        or sum(t[k] for k in ("both", "neither", "gained", "lost")) != 198
        or min(t[k] for k in ("both", "neither", "gained", "lost", "tie_in_swaps")) < 0
        or not t["gained"] + t["lost"] <= t["changed_choice"] <= 198 - t["both"]
        or not t["tie_in_swaps"] <= min(t["changed_choice"], a["tied"] + b["tied"])
        or not t["changed_choice"] <= t["changed_scores"] <= 792
        or not 0 <= t["max_delta"] < math.inf
        or (t["max_delta"] == 0) != (t["changed_scores"] == 0)
        or (a["scores_sha256"] == b["scores_sha256"]) != (t["changed_scores"] == 0)
        or t["exact_p"] != sign_test(t["gained"], t["lost"])
    ):
        raise ValueError("Inconsistent paired GPQA counts")


def open_batches(trace):
    """Reconstruct the two final llm.generate calls from the scheduled token counts."""
    pending = list(trace["steps"])
    batches = {}
    for start in (56, 48):
        group = trace["records"][start : start + 8]
        budget = sum(r["length"] + len(r["ids"]) - 1 for r in group)
        parts = []
        while budget > 0 and pending:
            step = pending.pop()
            if not step or min(step) <= 0 or len(step) > len(group):
                raise ValueError("Invalid open batch")
            budget -= sum(step)
            parts.append(step)
        if budget or not parts:
            raise ValueError("Incomplete open batch")
        batches[start] = list(reversed(parts))
    return batches


def check_prompts(runs, metadata, points):
    if len(metadata["sizes"]) != 60 or min(metadata["sizes"]) < 1:
        raise ValueError("Invalid tokenizer metadata")
    for row in runs.values():
        for trace in row["repeats"]:
            if [item["prompt"] for item in trace["records"]] != metadata["prompts"]:
                raise ValueError("Unexpected prompt hash")
            for rec, length in zip(trace["records"], metadata["sizes"], strict=True):
                rec["length"] = length
            open_batches(trace)
        for control in row["fixed"]:
            if [item["context"] for item in control] != metadata["contexts"] or [
                item["length"] for item in control
            ] != [metadata["sizes"][p["index"]] + p["position"] for p in points]:
                raise ValueError("Mismatched singleton prefix")


def tokenizer_metadata(model, points):
    from transformers import AutoTokenizer

    from tools.profiling.bench_qwen3_mxfp8 import questions
    from tools.profiling.bench_stream_mxfp8 import digest as hash_tokens

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = []
    for q, _ in questions():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids.append(tokenizer.encode(text, add_special_tokens=False))
    return dict(
        prompts=[hash_tokens(t) for t in ids],
        sizes=[len(t) for t in ids],
        contexts=[hash_tokens(ids[p["index"]] + p["prefix"]) for p in points],
    )


def logit_gap(record, point):
    a, b = point["pair"]
    top = dict(record["top"])
    winner = record["ids"][point["position"]]
    if (
        len(top) != len(record["top"])
        or not all(math.isfinite(x) for x in top.values())
        or winner not in top
        or top[winner] != max(top.values())
        or a not in top
        or b not in top
    ):
        raise ValueError("Missing candidate logits or invalid greedy selection")
    return top[a] - top[b]


def fork_table(pair, refs):
    points = forks(*refs)
    first = [r["repeats"][0] for r in pair]
    outputs = [trace["records"] for trace in first]
    for trace, ref in zip(outputs, refs, strict=True):
        if [r["ids"] for r in trace] != [r["ids"] for r in ref]:
            raise ValueError("Changed reference generation")
    if open_batches(first[0]) != open_batches(first[1]):
        raise ValueError("Scheduling changed between scale paths")
    controls = [r["fixed"][0] for r in pair]
    rows = []
    for point, left, right in zip(points, *controls, strict=True):
        index = point["index"]
        pos = point["position"]
        x, y = point["pair"]
        if (
            left["context"] != right["context"]
            or left["length"] != right["length"]
            or not re.fullmatch("[0-9a-f]{64}", left["context"])
            or left["length"] <= pos
            or any(
                c["index"] != index or len(c["scores"]) != 2 or not all(math.isfinite(v) for v in c["scores"])
                for c in (left, right)
            )
        ):
            raise ValueError("Non-identical fixed context or invalid score")
        lo, hi = (index // 8) * 8, min((index // 8 + 1) * 8, len(outputs[0]))
        shared = all(outputs[0][j]["ids"][:pos] == outputs[1][j]["ids"][:pos] for j in range(lo, hi))
        old, new = (logit_gap(t[index], point) for t in outputs)
        if old < 0 or new > 0:
            raise ValueError("Invalid sign of first divergence")
        rows.append(
            dict(
                index=index,
                step=pos + 1,
                base_id=x,
                split_id=y,
                batch_shared=shared,
                base_gap=old,
                split_gap=new,
                swing=old - new,
                fixed_base_gap=left["scores"][0] - left["scores"][1],
                fixed_split_gap=right["scores"][0] - right["scores"][1],
                fixed_base=left["chosen"],
                fixed_split=right["chosen"],
                fixed_same=left["chosen"] == right["chosen"],
                fixed_reproduces=left["chosen"] == x and right["chosen"] == y,
            )
        )
    return rows


def compare(public, refs, metadata):
    check_prompts(public, metadata, forks(*refs))
    base = public["base"]
    reference = base["repeats"][0]["records"]
    check_meta(dict(source=base["meta"], offline=public["offline"]["meta"]), True)
    summary = []
    for mode in MODES:
        row = public[mode]
        check_run(row, mode)
        validate_margins(row["margins"], row["vs_base"])
        validate_totals(base["summary"], row["summary"], row["vs_base"])
        if (
            row["card"] != base["card"]
            or row["steps"] != base["steps"]
            or (mode != "offline" and row["meta"] != base["meta"])
        ):
            raise ValueError("Mismatched device, prompts or original weights")
        if mode in ("base", "split"):
            if row["repeats"][0]["records"] != row["repeats"][1]["records"] or open_batches(
                row["repeats"][0]
            ) != open_batches(row["repeats"][1]):
                raise ValueError("Non-reproducible generation or open-batch schedule")
        trace = row["repeats"][0]
        records = trace["records"]
        if [r["prompt"] for r in records] != [r["prompt"] for r in reference]:
            raise ValueError("Generation prompts changed")
        if mode == "offline" and (row["vs_base"]["changed_scores"] or row["fixed"] != base["fixed"]):
            raise ValueError("Original online and offline HiF8 differ")
        summary.append(
            dict(
                mode=mode,
                **row["summary"],
                **row["vs_base"],
                same_tokens=sum(r["ids"] == s["ids"] for r, s in zip(records, reference, strict=True)),
                replays=sum(trace["calls"].values()),
                repeat_replays=sum(row["repeats"][1]["calls"].values()),
                same_repeat=sum(
                    x["ids"] == y["ids"] for x, y in zip(records, row["repeats"][1]["records"], strict=True)
                ),
                repeat_scores_exact=records == row["repeats"][1]["records"],
                open_schedule_equal=open_batches(trace) == open_batches(row["repeats"][1]),
                full_schedule_equal=trace["steps"] == row["repeats"][1]["steps"],
            )
        )
    return dict(
        summary=summary,
        margins=[dict(mode=m, **r) for m in MODES for r in public[m]["margins"]],
        forks=fork_table((base, public["split"]), refs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        p.add_argument(mode, type=Path)
    p.add_argument(
        "--anchors", type=Path, required=True, help="Directory with base/answers.json and split/answers.json"
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    public = sanitize({m: json.loads(getattr(args, m).read_bytes()) for m in MODES})
    refs = [json.loads((args.anchors / m / "answers.json").read_bytes()) for m in ("base", "split")]
    metadata = tokenizer_metadata(args.model, forks(*refs))
    metrics = compare(public, refs, metadata)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(public=public, metadata=metadata, metrics=metrics), f, allow_nan=False)
