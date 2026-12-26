# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3-8B GPQA trials. Keep item-level answers and scores private."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_mxfp8_gpqa import describe, paired, top
from tools.profiling.eval_joint_head_gpqa import BATCHES, TRIALS, config, signature
from tools.profiling.eval_qwen3_mxfp8 import predictions

PAIRS = (
    ("bf16", "int8-base"),
    ("bf16", "int8-graph"),
    ("bf16", "int8-split"),
    ("bf16", "int8-eager"),
    ("bf16", "mxfp8-base"),
    ("bf16", "mxfp8-graph"),
    ("int8-base", "int8-graph"),
    ("int8-graph", "int8-split"),
    ("int8-eager", "int8-split"),
    ("int8-eager", "int8-graph"),
    ("mxfp8-base", "mxfp8-graph"),
)


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate_load(tag, load):
    if tag == "bf16":
        if load is not None:
            raise ValueError("unexpected online conversion in BF16 baseline")
        return
    scheme = tag.split("-")[0]
    storage, ref = expected(scheme)
    if tag.endswith("-base"):
        ref.update(converted=144, targets=144)
        ref["source_bytes"] -= N * K * 2
        ref["total_target_bytes"] -= sum(storage.values())
        ref["derived_scale_bytes"] -= storage.get("weight_scale_fp32", 0)
        ref["target_bytes"] = ref["total_target_bytes"] - ref["derived_scale_bytes"]
        ref["schemes"] = dict.fromkeys(ref["schemes"], 144)
    for key, value in ref.items():
        if load.get(key) != value:
            raise ValueError(f"{tag}: wrong load field {key}")


def validate_trial(tag, trial, load):
    if (
        trial["tag"] != tag
        or trial["model"] != "Qwen3-8B"
        or not trial["card"].isdecimal()
        or trial["settings"] != config(tag)
    ):
        raise ValueError("wrong model, device or settings")
    validate_load(tag, load)
    replay = trial["replays"]
    if tag.endswith("-eager"):
        if replay:
            raise ValueError("unexpected eager replay")
    elif (
        not set(replay).issubset({"1", "2", "4", "8"})
        or not {"1", "8"}.issubset(replay)
        or any(type(n) is not int or n <= 0 for n in replay.values())
    ):
        raise ValueError("missing graph evidence")
    w = trial["worker"]
    joint = tag != "bf16" and not tag.endswith("-base")
    if (
        not is_hash(w["hidden"])
        or not is_hash(w["vocabulary"])
        or w["backbone"] != (0 if tag == "bf16" else 144)
        or w["norm_quant"] is not (tag != "int8-split")
        or w["head_bytes"] != N * K * (1 if joint else 2)
    ):
        raise ValueError("invalid backbone, projection digest, storage or fusion")
    audit = w["audit"]
    if joint:
        scheme = tag.split("-")[0]
        method = {"int8": "AscendOnlineInt8LMHeadMethod", "mxfp8": "AscendOnlineMXFP8LMHeadMethod"}[scheme]
        if (
            w["head"] != method
            or audit["scheme"] != scheme
            or audit["shape"] != [N, K]
            or audit["rank"] != 0
            or audit["name"] != "lm_head"
            or audit["span"] != [0, N]
            or audit["generation_rows"] != 198
            or audit["generation_calls"] != 198
            or audit["generation_logits"] != 198 * N
            or audit["offline_max_error"] != 0
            or not 0 <= audit["generation_bf16_top1"] <= 198
            or not 0 <= audit["generation_bf16_top5"] <= 990
        ):
            raise ValueError("incomplete head audit")
    elif audit is not None or w["head"] not in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
        raise ValueError("wrong BF16 head")
    if [b["batch"] for b in trial["bench"]] != list(BATCHES):
        raise ValueError("missing benchmark")
    for b in trial["bench"]:
        if b["input_len"] != 128 or b["output_len"] != 64:
            raise ValueError("different benchmark length")
        for field in ("elapsed", "ttft_ms", "tpot_ms"):
            x = b[field]
            if len(x) != 7 * (1 if field == "elapsed" else b["batch"]) or not all(
                math.isfinite(t) and t > 0 for t in x
            ):
                raise ValueError(f"incomplete measurements: {field}")
        if not math.isclose(b["median_tps"], b["batch"] * 64 / median(b["elapsed"])):
            raise ValueError("inconsistent throughput")
    gp = trial["gpqa"]
    summary = describe(gp)
    if gp["labels"] != [32, 33, 34, 35] or any(s > 1e-5 for r in gp["scores"] for s in r):
        raise ValueError("expected Qwen A-D tokens and log probabilities")
    return dict(
        tag=tag,
        card=trial["card"],
        head=w["head"],
        hidden=w["hidden"],
        vocabulary=w["vocabulary"],
        answers=signature(predictions(gp)),
        scores=signature(gp["scores"]),
        order=signature([gp["labels"], gp["gold"]]),
        prompt=gp["prompt_hash"],
        dataset=gp["dataset"],
        **summary,
    )


def outcomes(a, b):
    groups = Counter()
    for x, y, i, j, g in zip(a["scores"], b["scores"], predictions(a), predictions(b), a["gold"], strict=True):
        groups[
            (
                int(i == g),
                int(j == g),
                int(i != j),
                int(len(top(x)) == len(top(y)) == 1),
                int(top(x).isdisjoint(top(y))),
            )
        ] += 1
    fields = ("left_correct", "right_correct", "flip", "both_unique", "disjoint")
    return [dict(zip(fields, key, strict=True), count=count) for key, count in sorted(groups.items())]


def choice_groups(data):
    """Group by tie size and hit status. NLL is conditional on the four labels."""
    groups = {}
    for row, gold in zip(data["scores"], data["gold"], strict=True):
        tied = top(row)
        key = (len(tied), int(gold in tied), int(gold == min(tied)))
        best = max(row)
        loss = (best - row[gold]) + math.log(math.fsum(math.exp(v - best) for v in row))
        if not math.isfinite(loss):
            raise ValueError("invalid conditional loss")
        groups.setdefault(key, []).append(loss)
    return [
        dict(top_size=size, contains_gold=hit, chosen_gold=first, count=len(values), sum_nll=math.fsum(values))
        for (size, hit, first), values in sorted(groups.items())
    ]


def compare(records, loads):
    if set(records) != set(TRIALS) or set(loads) != set(TRIALS):
        raise ValueError("incomplete trials")
    summaries = {t: validate_trial(t, records[t], loads[t]) for t in TRIALS}
    if len({s["card"] for s in summaries.values()}) != 1:
        raise ValueError("different physical devices")
    results = []
    transitions = []
    hist = []
    bench = []
    choices = []
    for tag, item in summaries.items():
        groups = choice_groups(records[tag]["gpqa"])
        choices.extend(dict(trial=tag, **g) for g in groups)
        results.append(
            dict(
                trial=tag,
                correct=item["correct"],
                accuracy=item["correct"] / 198,
                ties=item["ties"],
                unique_correct=item["unique_correct"],
                gold_in_top=item["gold_in_top"],
                uniform_tie_correct=math.fsum(g["count"] * g["contains_gold"] / g["top_size"] for g in groups),
                choice_nll_nats=math.fsum(g["sum_nll"] for g in groups) / 198,
                replays=sum(records[tag]["replays"].values()),
            )
        )
        for b in records[tag]["bench"]:
            bench.append(
                dict(
                    trial=tag,
                    batch=b["batch"],
                    tps=b["median_tps"],
                    ttft_ms=median(b["ttft_ms"]),
                    tpot_ms=median(b["tpot_ms"]),
                    min_s=min(b["elapsed"]),
                    max_s=max(b["elapsed"]),
                )
            )
    for a, b in PAIRS:
        x, y = records[a]["gpqa"], records[b]["gpqa"]
        delta = paired(x, y)
        left, right = summaries[a], summaries[b]
        same = left["hidden"] == right["hidden"]
        if a.endswith("-base") and not same:
            raise ValueError("cannot attribute a difference to the head with unequal inputs")
        transitions.append(
            dict(left=a, right=b, same_hidden=same, same_vocabulary=left["vocabulary"] == right["vocabulary"], **delta)
        )
        hist.extend(dict(left=a, right=b, **row) for row in outcomes(x, y))
    return dict(
        results=results, pairs=transitions, counts=hist, choices=choices, bench=bench, summary=list(summaries.values())
    )


def aggregate(root, out):
    records = {}
    loads = {}
    public = {}
    for tag in TRIALS:
        records[tag] = json.loads((root / f"{tag}.json").read_bytes())
        lines = (root / f"{tag}.log").read_text(encoding="utf8").splitlines()
        reports = [json.loads(s.split("OQ_SUMMARY ", 1)[1]) for s in lines if "OQ_SUMMARY " in s]
        if len(reports) != int(tag != "bf16") or lines.count("PASS " + tag) != 1:
            raise ValueError(f"incomplete run: {tag}")
        loads[tag] = reports[0] if reports else None
        public[tag] = {k: v for k, v in records[tag].items() if k != "gpqa"}
    tables = compare(records, loads)
    out.mkdir(exist_ok=False)
    for key, table in tables.items():
        write(out / (key + ".csv"), table)
    (out / "observations.json").write_text(
        json.dumps(dict(trials=public, loads=loads), allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    aggregate(args.root, args.out)
