# SPDX-License-Identifier: Apache-2.0
"""Check batch schedules and actual graph replays before comparing throughput."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median


def check_parameters(run):
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    shapes = expected_shapes()
    rows = run["audit"]["rows"]
    if set(rows) != set(shapes) or type(run["offline"]) is not bool:
        raise ValueError("incomplete HiFloat8 parameter inventory")
    for key, shape in shapes.items():
        row = rows[key]
        linear = key.endswith(".weight")
        method = (
            ("AscendLinearMethod" if linear else "AscendFusedMoEMethod")
            if run["offline"]
            else ("AscendOnlineHiF8LinearMethod" if linear else "AscendOnlineHiF8MoEMethod")
        )
        if (
            row["method"] != method
            or row["dtype"] != "torch.uint8"
            or row["shape"] != shape
            or row["scale_dtype"] != "torch.float32"
            or row["scale_shape"] != shape[:-2] + shape[-1:]
            or not all(re.fullmatch("[0-9a-f]{64}", row[field] or "") for field in ("weight", "scale"))
        ):
            raise ValueError(f"invalid HiFloat8 parameter {key}")
    return {k: (r["weight"], r["scale"]) for k, r in rows.items()}


def validate(run):
    mode = run["mode"]
    sizes = {"sparse": [1, 2, 4], "exact": [1, 2, 3, 4], "eager": []}[mode]
    audit = run["audit"]
    if run["sizes"] != sizes or audit["graph_mode"] != ("FULL_DECODE_ONLY" if sizes else "NONE"):
        raise ValueError("unexpected graph configuration")
    if audit["linear"] != 190 or audit["total"] != 35894659456:
        raise ValueError("unexpected model layout")
    if "offline" in run:
        check_parameters(run)
    elif len(audit["rows"]) != 80 or not isinstance(audit["rows"], list):
        raise ValueError("unexpected legacy expert inventory")
    if run["text"] != ["Paris", "42", "北京"]:
        raise ValueError("short generation changed")
    groups = {}
    for b in (3, 4):
        rows = [x for x in run["trials"] if x["size"] == b]
        if len(rows) != 10 or len(run["trials"]) != 20:
            raise ValueError("expected two warmups and eight timed runs for each batch")
        for i, t in enumerate(rows):
            if t["round"] != i or t["warmup"] != (i < 2):
                raise ValueError("round or warmup metadata changed")
            if t["calls"] != ({str(b): 63} if b in sizes else {}):
                raise ValueError("graph replay count mismatch")
            s = t["steps"]
            if len(s) != 64 or len(s[0]) != b or min(s[0]) <= 1 or s[1:] != [[1] * b] * 63 or s != rows[0]["steps"]:
                raise ValueError("batch schedule changed")
            if len(t["tokens"]) != b or not all(len(x) == 64 for x in t["tokens"]):
                raise ValueError("unexpected generation length")
            if (
                not math.isfinite(t["seconds"])
                or t["seconds"] <= 0
                or not math.isclose(t["tps"], 64 * b / t["seconds"])
            ):
                raise ValueError("invalid throughput")
        groups[b] = rows
    return groups


def compare(runs):
    results = [validate(run) for run in runs]
    if not runs or len({r["card"] for r in runs}) != 1 or len({r["model"] for r in runs}) != 1:
        raise ValueError("expected the same physical device and model")
    if any("offline" in r for r in runs):
        if not all("offline" in r for r in runs):
            raise ValueError("do not mix inventory-only and full hash reports")
        baseline = check_parameters(runs[0])
        for r in runs[1:]:
            for name, pair in check_parameters(r).items():
                if baseline[name] != pair:
                    raise ValueError(f"weight or scale mismatch: {name}")
    summary = []
    for b in (3, 4):
        first = results[0][b][0]
        for experiment, groups in zip(runs, results, strict=True):
            rows = groups[b]
            if rows[0]["steps"] != first["steps"]:
                raise ValueError("different prefill across launches")
            speeds = [t["tps"] for t in rows[2:]]
            same = sum(
                a == v
                for t in rows
                for ref, seq in zip(first["tokens"], t["tokens"], strict=True)
                for a, v in zip(ref, seq, strict=True)
            )
            stable = sum(x["tokens"] == rows[0]["tokens"] for x in rows)
            summary.append(
                dict(
                    size=b,
                    mode=experiment["mode"],
                    offline=experiment.get("offline", False),
                    median_tps=median(speeds),
                    min_tps=min(speeds),
                    max_tps=max(speeds),
                    matched_tokens=same,
                    total_tokens=10 * 64 * b,
                    stable_rounds=stable,
                    replays=sum(sum(t["calls"].values()) for t in rows[2:]),
                )
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(compare([json.loads(f.read_text()) for f in args.runs]), indent=2))
