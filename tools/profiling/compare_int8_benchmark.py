# SPDX-License-Identifier: Apache-2.0
"""Check paired online/offline A5 INT8 reports. Keep differences visible in the output."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def validate(run):
    mode = run["topology"]
    if mode not in ("tp2", "ep2", "tp4", "ep4"):
        raise ValueError("unknown topology")
    size = int(mode[-1])
    ep = mode.startswith("ep")
    if len(run["cards"]) != size or len(set(run["cards"])) != size or len(run["audits"]) != size:
        raise ValueError("wrong rank count")
    if run["stable"] != [270] * size:
        raise ValueError("changed storage")
    if len(run["answers"]) != 3 or not all(x in y for x, y in zip(["Paris", "42", "北京"], run["answers"])):
        raise ValueError("short answers")
    shapes = expected_shapes("moe", size, ep)
    for rank, audit in enumerate(run["audits"]):
        if audit["rank"] != rank or audit["captured"] != [1, 2, 3, 4]:
            raise ValueError("missing worker or capture")
        check_projections(audit, shapes, "int8")
        n = 256 // size if ep else 256
        ids = list(range(n * rank, n * (rank + 1))) if ep else list(range(n))
        expected = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": ids for i in range(40)}
        if audit["experts"] != expected:
            raise ValueError("wrong expert layout")
    gp = run["gpqa"]
    if (
        gp["dataset"] != "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
        or not all(valid_hash(gp[k]) for k in ["choices", "scores", "prompt_hash"])
        or not 0 <= gp["correct"] <= 198
    ):
        raise ValueError("bad GPQA summary")
    if len(run["probes"]) != 4:
        raise ValueError("missing decode probe")
    for probe in run["probes"]:
        if len(probe["ids"]) != 32 or len(probe["scores"]) != 32:
            raise ValueError("incomplete candidate trace")
        for token, choices in zip(probe["ids"], probe["scores"], strict=True):
            if (
                len(choices) < 5
                or len(set(pair[0] for pair in choices)) != len(choices)
                or token not in [pair[0] for pair in choices]
                or not all(math.isfinite(pair[1]) for pair in choices)
            ):
                raise ValueError("bad candidate list")
    if [r["size"] for r in run["measures"]] != [b for i in range(7) for b in ([1, 2, 4] if i % 2 == 0 else [4, 2, 1])]:
        raise ValueError("missing repetitions")
    for row in run["measures"]:
        if (
            row["calls"] != [{str(row["size"]): 127}] * size
            or not 0 < row["seconds"] < math.inf
            or not valid_hash(row["tokens"])
        ):
            raise ValueError("incomplete replay or invalid timing")


def compare(online, offline):
    validate(online)
    validate(offline)
    if online["offline"] is not False or offline["offline"] is not True:
        raise ValueError("expected online and offline")
    for key in ("cards", "topology", "audits"):
        if online[key] != offline[key]:
            raise ValueError("incomparable " + key)
    if online["gpqa"]["prompt_hash"] != offline["gpqa"]["prompt_hash"]:
        raise ValueError("prompt hash mismatch")
    rows = []
    for size in (1, 2, 4):
        a, b = ([r for r in run["measures"] if r["size"] == size] for run in (online, offline))
        tps = [[size * 128 / r["seconds"] for r in records] for records in (a, b)]
        x, y = map(median, tps)
        rows.append(
            dict(
                topology=online["topology"],
                batch=size,
                online_tps=x,
                offline_tps=y,
                ratio=x / y,
                online_min=min(tps[0]),
                online_max=max(tps[0]),
                offline_min=min(tps[1]),
                offline_max=max(tps[1]),
                tokens_equal=all(r["tokens"] == a[0]["tokens"] for r in a + b),
                probes_equal=online["probes"] == offline["probes"],
                answers_equal=online["answers"] == offline["answers"],
                gpqa_choices_equal=online["gpqa"]["choices"] == offline["gpqa"]["choices"],
                gpqa_scores_equal=online["gpqa"]["scores"] == offline["gpqa"]["scores"],
                online_correct=online["gpqa"]["correct"],
                offline_correct=offline["gpqa"]["correct"],
            )
        )
    return rows


def divergence(a, b):
    """Compare next-token margins only while the prefixes still match."""
    validate(a)
    validate(b)
    result = []
    for i, (p, q) in enumerate(zip(a["probes"], b["probes"], strict=True)):
        for j, (x, y) in enumerate(zip(p["ids"], q["ids"], strict=True)):
            if x == y:
                continue
            s, t = dict(p["scores"][j]), dict(q["scores"][j])
            result.append(
                dict(
                    prompt=i + 1,
                    position=j + 1,
                    first_id=x,
                    second_id=y,
                    first_margin=s[x] - s[y] if y in s else None,
                    second_margin=t[y] - t[x] if x in t else None,
                )
            )
            break
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("online", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = compare(json.loads(args.online.read_bytes()), json.loads(args.offline.read_bytes()))
    with args.output.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
