# SPDX-License-Identifier: Apache-2.0
"""Validate the three accuracy runs and pool squared reconstruction errors across ranks."""

import argparse
import json
import math
from pathlib import Path

from tools.profiling.compare_int8_benchmark import valid_hash
from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes
from tools.profiling.eval_int8_accuracy import DATASET, MODES, PROMPT_HASH, VOCAB, N, engine_config


def pool(rows):
    """Cosine via the law of cosines. Count each local element once."""
    n = sum(r["elements"] for r in rows)
    x, y, d = [math.fsum(r[k] for r in rows) for k in ("norm", "decoded", "error")]
    if n <= 0 or x <= 0 or y <= 0 or d < 0:
        raise ValueError("invalid energy")
    cosine = (x + y - d) / (2 * math.sqrt(x * y))
    if not -1.0000001 <= cosine <= 1.0000001:
        raise ValueError("inconsistent energy")
    return dict(
        elements=n,
        rmse=math.sqrt(d / n),
        relative_l2=math.sqrt(d / x),
        cosine=cosine,
        max_abs=max(r["peak"] for r in rows),
    )


def validate_run(item, topo, mode, cards):
    if (
        item["mode"] != mode
        or item["topology"] != topo
        or item["cards"] != cards
        or item["config"] != engine_config(topo, mode)
    ):
        raise ValueError("unmatched engine settings")
    gp = item["gpqa"]
    if (
        gp["dataset"] != DATASET
        or gp["prompt_hash"] != PROMPT_HASH
        or not 0 <= gp["correct"] <= N
        or not all(valid_hash(gp[k]) for k in ("choices", "scores"))
    ):
        raise ValueError("unexpected GPQA sample")
    if len(item["answers"]) != 3 or any(
        q not in a for q, a in zip(("Paris", "42", "北京"), item["answers"], strict=True)
    ):
        raise ValueError("failed short answer")
    ep = topo == "ep2"
    shapes = expected_shapes("moe", 2, ep)
    quant = mode != "bf16"
    if item["stable"] != ([270, 270] if quant else []) or len(item["audits"]) != (2 if quant else 0):
        raise ValueError("changed storage")
    if [x["rank"] for x in item["weights"]] != [0, 1]:
        raise ValueError("missing worker")
    for rank, w in enumerate(item["weights"]):
        count = 128 if ep else 256
        start = count * rank if ep else 0
        owners = {
            f"language_model.model.layers.{i}.mlp.experts.routed_experts": list(range(start, start + count))
            for i in range(40)
        }
        if w["experts"] != owners or w["units"].keys() != shapes.keys():
            raise ValueError("incorrect shard mapping")
        if quant:
            audit = item["audits"][rank]
            if audit["rank"] != rank or audit["captured"] != [1, 2, 3, 4] or audit["experts"] != owners:
                raise ValueError("bad graph or expert assignment")
            check_projections(audit, shapes, "int8")
        for key, r in w["units"].items():
            if not valid_hash(r["source"]):
                raise ValueError("bad BF16 digest")
            if quant:
                if r["elements"] != math.prod(shapes[key]) or not all(
                    0 <= r[k] < math.inf for k in ("norm", "decoded", "error", "peak")
                ):
                    raise ValueError("invalid weight statistics")


def compare_logits(items, comparison):
    meta = comparison["meta"]
    for mode in MODES:
        if not valid_hash(meta[mode]["logits"]) or not 0 <= meta[mode]["logprob_error"] <= 1e-3:
            raise ValueError("invalid raw logits or choice alignment")
    expected = [("bf16", "online"), ("bf16", "offline"), ("offline", "online")]
    rows = comparison["comparisons"]
    if [(r["left"], r["right"]) for r in rows] != expected:
        raise ValueError("missing comparison")
    for r in rows:
        left, right = r["left"], r["right"]
        a, b = items[left]["gpqa"], items[right]["gpqa"]
        if (
            r["rows"] != N
            or r["vocab"] != VOCAB
            or not 0 <= r["different"] <= N * VOCAB
            or not 0 <= r["top1"] <= N
            or not 0 <= r["top5_shared"] <= 5 * N
            or not 0 <= r["mae"] <= r["rmse"] + 1e-10
            or not r["rmse"] <= r["maximum"] + 1e-10 < math.inf
            or not -1.0000001 <= r["cosine"] <= 1.0000001
            or not -1e-10 <= r["kl"] < math.inf
        ):
            raise ValueError("invalid vocabulary comparison")
        if (
            not 0 <= r["lost"] <= a["correct"]
            or not 0 <= r["gained"] <= N - a["correct"]
            or not r["lost"] + r["gained"] <= r["changed"] <= N
            or a["correct"] - r["lost"] + r["gained"] != b["correct"]
            or (r["changed"] == 0) != (a["choices"] == b["choices"])
        ):
            raise ValueError("invalid choice transitions")
        if (r["different"] == 0) != (meta[left]["logits"] == meta[right]["logits"]):
            raise ValueError("logit digest mismatch")
        if r["different"] == 0 and (r["maximum"] != 0 or r["top1"] != N or r["top5_shared"] != 5 * N):
            raise ValueError("inconsistent identical logits")
    return rows


def compare(items, comparison):
    topo = items["bf16"]["topology"]
    cards = items["bf16"]["cards"]
    if (
        topo not in ("tp2", "ep2")
        or len(cards) != 2
        or len(set(cards)) != 2
        or any(type(c) is not int or c < 0 for c in cards)
    ):
        raise ValueError("invalid card map")
    for m in MODES:
        validate_run(items[m], topo, m, cards)
    if items["online"]["audits"] != items["offline"]["audits"]:
        raise ValueError("different online and offline device weights or scales")
    buckets = {}
    for rank in (0, 1):
        base, offline, online = [items[m]["weights"][rank]["units"] for m in MODES]
        for name, source in base.items():
            r = online[name]
            if r["source"] != source["source"] or r != offline[name]:
                raise ValueError(f"wrong BF16 reference or reconstruction at {name}")
            buckets.setdefault(name, []).append(r)
    layers = [dict(topology=topo, projection=name, **pool(rows)) for name, rows in sorted(buckets.items())]
    overall = pool([r for rows in buckets.values() for r in rows])
    # Matching hashes above establish identical decoded parameters for the two INT8 engines.
    identical = dict(elements=overall["elements"], rmse=0.0, relative_l2=0.0, cosine=1.0, max_abs=0.0)
    report = []
    for r in compare_logits(items, comparison):
        lhs, rhs = (items[r[k]]["gpqa"] for k in ("left", "right"))
        report.append(
            dict(
                topology=topo,
                **r,
                correct_left=lhs["correct"],
                correct_right=rhs["correct"],
                delta_pp=100 * (rhs["correct"] - lhs["correct"]) / N,
                **{"weight_" + k: v for k, v in (overall if r["left"] == "bf16" else identical).items()},
            )
        )
    return report, layers


def read(folder):
    def load(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    return compare({mode: load(mode) for mode in MODES}, load("comparison"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows, layers = read(folder)
    write(folder / "results.csv", rows)
    write(folder / "projections.csv", layers)
