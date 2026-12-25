# SPDX-License-Identifier: Apache-2.0
"""CPU review of isolated and model-level HiF8 GMM scale trials."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from tools.profiling.bench_hif8_gmm_scales import CASES as GMM_CASES
from tools.profiling.bench_hif8_gmm_scales import LAYERS, PAIRS, SHAPES
from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.bench_stream_mxfp8 import digest
from tools.profiling.compare_profile_hif8 import (
    CASES,
    DURATION,
    FIELDS,
    activation_costs,
    backbones,
    category,
    phase_times,
    time_us,
    verify_probe,
)


def projection_checks(record):
    n = SHAPES[record["name"]][1]
    live = record["rows"] - record["padding"]
    checks = record["checks"]
    if len(checks) != 2 or checks[0]["activation_scale"] == checks[1]["activation_scale"]:
        raise ValueError("Missing change of activation scale")
    layers = []
    for check in checks:
        if not (0 < check["activation_scale"] < math.inf and 1 <= check["active_experts"] <= min(120, live)):
            raise ValueError("Invalid activation or routing coverage")
        if [c["layer"] for c in check["layers"]] != list(LAYERS):
            raise ValueError("Missing expert weights")
        for r in check["layers"]:
            different = r["different"]
            if (
                r["elements"] != live * n
                or not 0 <= different <= live * n
                or not 0 <= r["max_abs"] < math.inf
                or r["max_ulp"] < 0
                or (r["max_ulp"] > 0) != (different > 0)
                or (r["max_abs"] > 0) != (different > 0)
                or not all(0 <= r[k] < math.inf for k in ("base_error", "split_error"))
            ):
                raise ValueError("Inconsistent live output or reference errors")
            layers.append(r)
    return dict(
        elements=sum(c["elements"] for c in layers),
        different=sum(c["different"] for c in layers),
        **{k: max(c[k] for c in layers) for k in ("max_abs", "max_ulp", "base_error", "split_error")},
    )


def summarize_trials(trials):
    keys = {f"model.language_model.layers.{i}.mlp.experts.{name}" for i in LAYERS for name in SHAPES}
    expected = [(name, *case) for name in SHAPES for case in GMM_CASES]
    for trial in trials:
        meta = trial["meta"]
        if (
            set(meta) != keys
            or meta != trials[0]["meta"]
            or len(set(meta.values())) != len(keys)
            or not all(re.fullmatch("[0-9a-f]{64}", v) for v in meta.values())
        ):
            raise ValueError("Changed or missing source weights")
        if [(r["name"], r["rows"], r["kind"], r["padding"]) for r in trial["results"]] != expected:
            raise ValueError("Missing or reordered GMM cases")
    if len(trials) < 2:
        raise ValueError("Repeat the isolated graph trial in another process")
    result = []
    for records in zip(*(t["results"] for t in trials), strict=True):
        first = records[0]
        stats = projection_checks(first)
        pairs = []
        for r in records:
            if (
                r["checks"] != first["checks"]
                or r["repeat"] != (5 if r["rows"] > 1024 else 50)
                or len(r["times"]) != PAIRS
                or any(
                    list(pair) != (["split", "base"] if i % 2 else ["base", "split"])
                    or not all(0 < v < math.inf for v in pair.values())
                    for i, pair in enumerate(r["times"])
                )
            ):
                raise ValueError("Changed outputs, repetitions or timing order")
            pairs.extend(r["times"])
        savings = [p["base"] - p["split"] for p in pairs]
        result.append(
            dict(
                name=first["name"],
                rows=first["rows"],
                kind=first["kind"],
                padding=first["padding"],
                **stats,
                pairs=len(pairs),
                faster=sum(v > 0 for v in savings),
                base_us=median(p["base"] for p in pairs),
                split_us=median(p["split"] for p in pairs),
                saved_us=median(savings),
                base_first_us=median(savings[::2]),
                split_first_us=median(savings[1::2]),
            )
        )
    return result


def compare_answers(base, split):
    rows = []
    for i, ((q, target), a, b) in enumerate(zip(questions(), base, split, strict=True)):
        for item in (a, b):
            if (
                item["question"] != q
                or item["target"] != target
                or not 1 <= len(item["ids"]) <= 48
                or len(item["logits"]) != len(item["ids"])
                or not all(math.isfinite(x) for x in item["logits"])
            ):
                raise ValueError("Unexpected generation or prompt")
        common = 0
        for x, y in zip(a["ids"], b["ids"], strict=False):
            if x != y:
                break
            common += 1
        rows.append(
            dict(
                index=i,
                closed=target is not None,
                base_correct=a["text"] == target,
                split_correct=b["text"] == target,
                same_tokens=a["ids"] == b["ids"],
                same_text=a["text"] == b["text"],
                prefix=common,
                base_length=len(a["ids"]),
                split_length=len(b["ids"]),
            )
        )
    return rows


def check_gmm(row, tokens, split):
    shape = row["Input Shapes"].strip('"').split(";")
    # CANN reports the optional per-token scale after group_list.
    types = row["Input Data Types"].split(";")
    if (
        len(shape) != (9 if split else 8)
        or shape[4:7] != ["", "", ""]
        or len(types) != len(shape)
        or (split and (shape[8] != str(tokens * 8) or types[8] != "FLOAT"))
    ):
        raise ValueError("Unexpected GMM row scale")
    k, n = map(int, (shape[0].split(",")[1], row["Output Shapes"].strip('"').split(",")[1]))
    if (
        (k, n) not in SHAPES.values()
        or shape[0] != f"{tokens * 8},{k}"
        or shape[1] != f"256,{k},{n}"
        or shape[3] != f"256,{n}"
        or shape[7] != "256"
        or row["Output Shapes"].strip('"') != f"{tokens * 8},{n}"
        or row["Input Data Types"].split(";")[:2] != ["DT_HIFLOAT8"] * 2
        or row["Output Data Types"] != "DT_BF16"
    ):
        raise ValueError("Unexpected GMM operands")
    return n


def step_stats(part, tokens, split):
    categories = [category(r, tokens) for r in part]
    counts = Counter(categories)
    expected = dict(
        linear=190, gmm=80, gate=80, broadcast=190 if tokens > 1 else 0, dynamic=270, rescale=0 if split else 80
    )
    if any(counts[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected backbone counts")
    activation_costs(part, categories)
    sums = Counter()
    signature = []
    widths = Counter()
    broadcasts = 0
    for r, key in zip(part, categories, strict=True):
        if key == "gmm":
            widths[check_gmm(r, tokens, split)] += 1
        elif category(r, tokens * 8) == "broadcast":
            broadcasts += 1
            key = "row_scale"
        elif key != "rescale":
            signature.append([r[f].strip('"') for f in FIELDS])
        sums[key] += time_us(r, DURATION)
    if widths != {1024: 40, 2048: 40} or broadcasts != (80 if split else 0):
        raise ValueError("Unexpected scale preparation or matrix widths")
    return dict(
        common=digest(signature),
        scale_us=float(sums["row_scale"] + sums["rescale"]),
        gmm_us=float(sums["gmm"]),
        busy_us=float(sum(sums.values())),
    )


def read_profile(root, split):
    probe = json.loads((root / "probe.json").read_bytes())
    cfg = probe["config"]
    if split:
        if (
            probe["interval"].get("split_gmm") != 40
            or cfg["worker_cls"] != "tools.profiling.hif8_gmm_worker.SplitScaleWorker"
        ):
            raise ValueError("Missing split scale worker")
        cfg = dict(cfg, worker_cls="tools.profiling.load_interval_worker.WarmHiF8Worker")
    verify_probe(dict(probe, config=cfg), "online")
    details = []
    for row in probe["rows"]:
        case = row["case"]
        batch, length = CASES[case]
        timing = phase_times(row["timings"], batch)
        with gzip.open(root / (case + ".csv.gz"), "rt", encoding="utf-8-sig", newline="") as f:
            steps = [
                step_stats(part, batch if step else batch * length, split)
                for step, part in backbones(list(csv.DictReader(f)), probe["card"])
            ]
        if len({s["common"] for s in steps[1:]}) != 1:
            raise ValueError("Backbone changed between replays")
        for phase, selected, metric in (("prefill", steps[:1], "prefill_ms"), ("decode", steps[1:], "tpot_ms")):
            details.append(
                dict(
                    case=case,
                    phase=phase,
                    common=selected[0]["common"],
                    engine_ms=timing[metric],
                    traced=row["digest"],
                    timed=row["timings"][0]["digest"],
                    **{k: mean(s[k] for s in selected) for k in ("scale_us", "gmm_us", "busy_us")},
                )
            )
    return probe, details


def compare(base, split):
    a, left = read_profile(base, False)
    b, right = read_profile(split, True)
    if a["meta"] != b["meta"] or a["card"] != b["card"]:
        raise ValueError("Changed checkpoint or physical device")
    rows = []
    for x, y in zip(left, right, strict=True):
        if x["common"] != y["common"]:
            raise ValueError("Additional operator signature differences")
        row = dict(
            case=x["case"], phase=x["phase"], same_9=x["traced"] == y["traced"], same_33=x["timed"] == y["timed"]
        )
        for key in ("scale_us", "gmm_us", "busy_us", "engine_ms"):
            row["base_" + key] = x[key]
            row["split_" + key] = y[key]
        rows.append(row)
    answers = compare_answers(*(json.loads((p / "answers.json").read_bytes()) for p in (base, split)))
    return dict(profile=rows, answers=answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = compare(args.base, args.split)
    data["isolated"] = summarize_trials([json.loads(p.read_bytes()) for p in args.trials])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
