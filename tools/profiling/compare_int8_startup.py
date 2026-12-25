# SPDX-License-Identifier: Apache-2.0
"""Check matched warm or cold trials and compute global multi-rank startup intervals."""

import argparse
import csv
import json
import math
import re
from itertools import combinations
from pathlib import Path
from statistics import median

from tools.profiling.bench_int8_startup import config
from tools.profiling.compare_parallel_load_memory import expected_shapes


def expected_layout(topology, mode):
    layout = {}
    shapes = expected_shapes("moe", int(topology[-1]), topology.startswith("ep"))
    for name, shape in shapes.items():
        *extra, n, k = shape
        if extra:
            attr = name.rsplit(".", 1)[-1]
            name = name.replace(".experts.", ".experts.routed_experts.")
        else:
            attr = "weight"
            name += ".weight"
        if mode == "bf16":
            method = "AscendUnquantizedFusedMoEMethod" if extra else "AscendUnquantizedLinearMethod"
            data = {attr: [[*extra, k, n] if extra else shape, "torch.bfloat16"]}
        else:
            method = "AscendOnlineInt8MoEMethod" if extra else "AscendOnlineInt8LinearMethod"
            data = {
                attr: [[*extra, k, n], "torch.int8"],
                attr + "_scale": [[*extra, n], "torch.bfloat16"],
                attr + "_offset": [[*extra, n], "torch.bfloat16"],
            }
        layout[name] = [method, data]
    return layout


def check_cache(status, cold):
    pages, resident = status["pages"], status["resident"]
    if type(pages) is not int or type(resident) is not int or pages <= 0 or resident < 0:
        raise ValueError("invalid page counts")
    if cold:
        if resident * 100 > pages:
            raise ValueError("cold source has more than 1% resident pages")
    elif resident != pages:
        raise ValueError("sealed source pages evicted")


def interval(row, meta):
    topology, mode = row["topology"], row["mode"]
    cold = meta.get("cache", "warm") == "cold"
    if row["config"] != config(topology, mode, cold=cold):
        raise ValueError("unmatched launch settings")
    size = int(topology[-1])
    ep = topology.startswith("ep")
    cards = row["cards"]
    if len(cards) != size or len(set(cards)) != size or any(type(c) is not int or c < 0 for c in cards):
        raise ValueError("invalid card list")
    if row["hashes"] != [meta["config"], meta["index"]]:
        raise ValueError("different model metadata")
    if [s.strip() for s in row["answers"]] != ["Paris", "42", "北京"]:
        raise ValueError("wrong short answers")
    loads = row["loads"]
    if [x["rank"] for x in loads] != list(range(size)):
        raise ValueError("missing ranks")
    expected = expected_layout(topology, mode)
    for rank, r in enumerate(loads):
        if r["device"] != rank or r["loader"] != ("DefaultModelLoader" if mode == "bf16" else "AscendOnlineLoader"):
            raise ValueError("wrong loader or rank mapping")
        check_cache(r, cold)
        if any(r[k] != meta["status"][k] for k in ["identity", "pages", "checkpoint_bytes"]):
            raise ValueError("checkpoint changed or pages evicted")
        if not (
            0 < row["start"] <= r["start_s"] < r["end_s"] <= row["ready"] < math.inf
            and 0 < r["load_return_s"] <= r["seconds"]
            and math.isclose(r["end_s"] - r["start_s"], r["seconds"], abs_tol=1e-7)
        ):
            raise ValueError("inconsistent monotonic interval")
        if not 0 < r["allocated"] <= r["peak"] or not 0 <= r["before"] <= r["peak"]:
            raise ValueError("bad device memory counters")
        count = 256 // size if ep else 256
        first = rank * count if ep else 0
        ids = list(range(first, first + count))
        owners = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": ids for i in range(40)}
        if r["ownership"] != owners:
            raise ValueError("incorrect expert assignment")
        if r["layout"] != expected:
            names = sorted(set(r["layout"]) | set(expected))
            key = next(k for k in names if r["layout"].get(k) != expected.get(k))
            raise ValueError(f"{topology}/{mode}: unexpected {key}: {r['layout'].get(key)}")
    first = min(r["start_s"] for r in loads)
    last = max(r["end_s"] for r in loads)
    return dict(
        topology=topology,
        pair=row["pair"],
        mode=mode,
        cards=" ".join(map(str, cards)),
        engine_s=row["ready"] - row["start"],
        load_s=last - first,
        slowest_s=max(r["seconds"] for r in loads),
        start_skew_s=max(r["start_s"] for r in loads) - first,
        peak_bytes=max(r["peak"] for r in loads),
        after_bytes=max(r["allocated"] for r in loads),
    )


def summarize(trials, meta):
    cache = meta.get("cache", "warm")
    if cache not in ("cold", "warm"):
        raise ValueError("unknown cache policy")
    status = meta["status"]
    check_cache(status, cache == "cold")
    if (
        len(meta["files"]) != 14
        or any(t[0] <= 0 for t in meta["files"].values())
        or sum(t[0] for t in meta["files"].values()) != status["checkpoint_bytes"]
        or any(
            not re.fullmatch("[0-9a-f]{64}", s)
            for s in [meta["index"], meta["config"], status["identity"], *(t[1] for t in meta["files"].values())]
        )
    ):
        raise ValueError("invalid sealed or cold source")
    if len({r["pid"] for r in trials}) != len(trials) or not trials:
        raise ValueError("expected fresh engines")
    result = []
    detail = []
    for topo in sorted({r["topology"] for r in trials}):
        group = sorted([r for r in trials if r["topology"] == topo], key=lambda t: t["start"])
        pairs = len(group) // 2
        if pairs < 5 or len(group) != pairs * 2 or any(a["ready"] >= b["start"] for a, b in zip(group, group[1:])):
            raise ValueError("expected at least five nonoverlapping startup pairs")
        if any(r["cards"] != group[0]["cards"] for r in group):
            raise ValueError("different card assignment")
        if [r["pair"] for r in group] != [i // 2 for i in range(len(group))]:
            raise ValueError("invalid pairing")
        for idx in range(pairs):
            modes = ["bf16", "int8"]
            if (idx + topo.startswith("ep")) % 2:
                modes.reverse()
            if [r["mode"] for r in group[2 * idx : 2 * idx + 2]] != modes:
                raise ValueError("expected alternating order")
        rows = [interval(r, meta) for r in group]
        detail.extend(rows)
        for key in ("load_s", "engine_s"):
            a, b = ([r[key] for r in rows if r["mode"] == mode] for mode in ("bf16", "int8"))
            change = median(b) / median(a) - 1
            result.append(
                dict(
                    topology=topo,
                    metric=key,
                    pairs=pairs,
                    bf16_s=median(a),
                    int8_s=median(b),
                    change_pct=100 * change,
                    paired_change_pct=100 * median(y / x - 1 for x, y in zip(a, b, strict=True)),
                    bf16_min=min(a),
                    bf16_max=max(a),
                    int8_min=min(b),
                    int8_max=max(b),
                    pairs_over_20pct=sum(y > 1.2 * x for x, y in zip(a, b, strict=True)),
                )
            )
    for a, b in combinations(trials, 2):
        if (
            a["topology"] != b["topology"]
            and set(a["cards"]) & set(b["cards"])
            and max(a["start"], b["start"]) < min(a["ready"], b["ready"])
        ):
            raise ValueError("overlapping card use")
    if cache == "cold":
        for item in detail + result:
            item["cache"] = cache
    return detail, result


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    data = [json.loads(x.read_bytes()) for x in args.root.glob("*p[24]-*-*.json")]
    detail, results = summarize(data, json.loads((args.root / "source.json").read_bytes()))
    write(args.root / "trials.csv", detail)
    write(args.root / "results.csv", results)
