# SPDX-License-Identifier: Apache-2.0
"""Validate matched Qwen3-8B TP1 head and backbone trials, including physical bytes."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_parallel_load_memory import (
    expected_shapes,
    int8_derived_scales,
    int8_storage,
    mxfp8_storage,
)
from tools.profiling.verify_online_lm_head import head_recipe, validate_backbone

N = 151936
K = 4096


def expected(scheme, world=1, rank=0):
    if world not in (1, 2) or rank not in range(world):
        raise ValueError("expected TP1 or TP2")
    width = N // world
    shapes = expected_shapes("dense", world, False)
    shapes["lm_head"] = [width, K]
    source = sum(2 * n * k for n, k in shapes.values())
    storage = dict(weight=width * K)
    if scheme == "int8":
        storage.update(weight_scale=2 * width, weight_offset=2 * width, weight_scale_fp32=4 * width)
        base, pad = int8_storage(shapes)
        extra = int8_derived_scales(shapes)
        method = "AscendW8A8DynamicLinearMethod"
    elif scheme == "mxfp8":
        storage.update(weight_scale=width * K // 32)
        base, pad = mxfp8_storage(shapes)
        extra = 0
        method = "AscendW8A8MXFP8DynamicLinearMethod"
    else:
        raise ValueError("unknown format")
    summary = dict(
        rank=rank,
        phase="load",
        status="ok",
        failed=0,
        stats_errors=0,
        targets=145,
        converted=145,
        existing_repack=0,
        device=f"npu:{rank}",
        recipes=['{"weight":"int8_per_channel_static","activation":"int8_per_token_dynamic"}']
        if scheme == "int8"
        else ["mxfp8"],
        source_bytes=source,
        target_bytes=base + pad,
        derived_scale_bytes=extra,
        total_target_bytes=base + pad + extra,
        schemes={method: 145},
    )
    return storage, summary


def validate(trial, load, scheme, graph, *, world=1, rank=0, serial=False):
    storage, summary = expected(scheme, world, rank)
    width = N // world
    for key, value in summary.items():
        if load.get(key) != value:
            raise ValueError(f"load mismatch: {key}")
    validate_backbone(trial["backbone"], scheme)
    if (
        trial["graph"] is not graph
        or trial["scheme"] != scheme
        or trial["recipe"] != head_recipe(scheme, True)
        or trial["model"] != "Qwen3-8B"
        or trial["name"] != "lm_head"
        or trial["serial"] is not serial
        or trial["rank"] != rank
        or len(trial["cards"]) != world
        or not all(card.isdecimal() for card in trial["cards"])
        or len(set(map(int, trial["cards"]))) != world
        or trial["vocab"] != N
        or trial["partition"] != width
        or trial["shape"] != [width, K]
        or trial["span"] != [rank * width, (rank + 1) * width]
    ):
        raise ValueError("wrong recipe or vocabulary")
    if (
        trial["storage"] != storage
        or trial["bf16_bytes"] != width * K * 2
        or trial["scale_shape"] != ([width] if scheme == "int8" else [64, width, 2])
    ):
        raise ValueError("invalid head storage")
    calls = trial["generation_calls"]
    rows = trial["generation_rows"]
    hashes = trial["generation_hashes"]
    if (
        calls <= 0
        or rows < calls
        or len(hashes) != calls
        or any(len(pair) != 2 or not all(re.fullmatch("[a-f0-9]{64}", h) for h in pair) for pair in hashes)
        or trial["generation_logits"] != width * rows
        or trial["logits"] != width * 16
        or trial["offline_max_error"] != 0
    ):
        raise ValueError("incomplete projections")
    if (
        not 0 <= trial["generation_bf16_top1"] <= rows
        or not 0 <= trial["generation_bf16_top5"] <= 5 * rows
        or not -1.00001 <= trial["generation_bf16_cosine"] <= 1.00001
    ):
        raise ValueError("invalid BF16 comparison")
    if len(trial["text"]) != 3 or any(
        k not in text for k, text in zip(["Paris", "42", "北京"], trial["text"], strict=True)
    ):
        raise ValueError("generation mismatch")
    replays = trial["replays"]
    if graph:
        if (
            not replays
            or set(replays) - {"1", "2", "4"}
            or any(type(c) is not int or c < 0 for c in replays.values())
            or sum(replays.values()) <= 0
        ):
            raise ValueError("missing graph replay")
    elif replays:
        raise ValueError("unexpected graph")
    pairs = trial["timing_ms"]
    if len(pairs) != 12 or any(
        set(p) != {"bf16", "online"} or not all(math.isfinite(t) and t > 0 for t in p.values()) for p in pairs
    ):
        raise ValueError("invalid projection timing")
    return dict(
        scheme=scheme,
        graph=graph,
        card=trial["cards"][rank],
        targets=load["converted"],
        replays=sum(replays.values()),
        rows=rows,
        checked=rows * width,
        probe_offline_max_error=trial["offline_max_error"],
        bf16_top1=trial["generation_bf16_top1"],
        bf16_top5=trial["generation_bf16_top5"],
        bf16_cosine=trial["generation_bf16_cosine"],
        bf16_bytes=2 * width * K,
        head_bytes=sum(storage.values()),
        target_bytes=load["total_target_bytes"],
        bf16_us=median(p["bf16"] for p in pairs) * 1000,
        online_us=median(p["online"] for p in pairs) * 1000,
        paired_ratio=median(p["online"] / p["bf16"] for p in pairs),
    )


def extract_loads(root):
    """Require one load report per new engine and a completed head audit."""
    engines = {}
    for scheme in ("int8", "mxfp8"):
        for execution in ("eager", "graph"):
            tag = f"{scheme}-{execution}"
            lines = (root / (tag + ".log")).read_text(encoding="utf8").splitlines()
            summaries = [entry for entry in lines if "OQ_SUMMARY " in entry]
            if len(summaries) != 1 or sum(entry.startswith("PASS ") for entry in lines) != 1:
                raise ValueError(f"incomplete trial {tag}")
            line = summaries[0]
            match = re.search(r"EngineCore pid=(\d+)", line)
            if not match or int(match[1]) in engines.values():
                raise ValueError(f"no fresh engine for {tag}")
            engines[tag] = int(match[1])
            data = json.loads(line.split("OQ_SUMMARY ", 1)[1])
            (root / (tag + "-load.json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    return engines


def compare(root):
    results = []
    details = []
    for scheme in ("int8", "mxfp8"):
        eager = None
        for graph in (False, True):
            tag = f"{scheme}-{'graph' if graph else 'eager'}"
            trial = json.loads((root / (tag + ".json")).read_bytes())
            load = json.loads((root / (tag + "-load.json")).read_bytes())
            row = validate(trial, load, scheme, graph)
            if eager is None:
                eager = trial
            row["same_calls_as_eager"] = trial["generation_hashes"] == eager["generation_hashes"]
            row["same_text_as_eager"] = trial["text"] == eager["text"]
            results.append(row)
            for i, pair in enumerate(trial["timing_ms"]):
                details.append(
                    dict(
                        trial=tag,
                        pair=i,
                        first="bf16" if i % 2 == 0 else "online",
                        bf16_ms=pair["bf16"],
                        online_ms=pair["online"],
                        ratio=pair["online"] / pair["bf16"],
                    )
                )
    if len({r["card"] for r in results}) != 1:
        raise ValueError("expected the same device")
    return results, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--from-logs", action="store_true", help="Extract OQ_SUMMARY from four separate engine logs")
    args = parser.parse_args()
    root = args.root
    if args.from_logs:
        extract_loads(root)
    trials, timings = compare(root)
    write(root / "results.csv", trials)
    write(root / "timings.csv", timings)
