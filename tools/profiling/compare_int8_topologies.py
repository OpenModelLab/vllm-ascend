# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3.5 INT8 TP2/4 and EP2/4 load traces, including replicated scales."""

import argparse
import csv
import json
from pathlib import Path

from tools.profiling.compare_parallel_load_memory import compare, cross_check, expected_shapes


def check_partitions(tp, ep):
    """Compare tensors with identical layouts, across ranks or across runs."""
    size = len(tp["cards"])
    if size not in (2, 4) or len(ep["cards"]) != size or tp["ep"] or not ep["ep"] or tp["hashes"] != ep["hashes"]:
        raise ValueError("expected one TP and EP pair from the same checkpoint")
    linear = {k for k, v in expected_shapes("moe", size, False).items() if len(v) == 2}
    down = [f"language_model.model.layers.{i}.mlp.experts.routed_experts.w2_weight" for i in range(40)]
    split = [k for k in linear if k.endswith((".down_proj", ".out_proj", ".o_proj"))]
    if len(tp["audits"]) != size or len(ep["audits"]) != size:
        raise ValueError("incomplete world")
    for rank, (a, b) in enumerate(zip(tp["audits"], ep["audits"], strict=True)):
        if (a["rank"], b["rank"]) != (rank, rank):
            raise ValueError("wrong rank")
        for key in linear:
            if a["projections"][key] != b["projections"][key]:
                raise ValueError(f"TP/EP Linear mismatch at rank {rank}: {key}")
        # Each EP worker owns different experts. Only TP's W2 is K-sharded.
        for key in split + down:
            if a["projections"][key]["scale"] != tp["audits"][0]["projections"][key]["scale"]:
                raise ValueError(f"rank {rank}: inconsistent full-K scale for {key}")
    return len(linear), len(split), len(down)


def inspect(root):
    runs = {}
    result = []
    for mode in ("tp2", "ep2", "tp4", "ep4"):
        paths = [root / (mode + tag) for tag in ("trace", "control")]
        trace, control = [json.loads(path.with_suffix(".json").read_bytes()) for path in paths]
        if (trace["model"], trace["scheme"], trace["ep"], len(trace["cards"])) != (
            "moe",
            "int8",
            mode.startswith("ep"),
            int(mode[-1]),
        ):
            raise ValueError(f"{mode}: wrong configuration")
        if runs and trace["hashes"] != runs["tp2"]["hashes"]:
            raise ValueError("checkpoint metadata mismatch")
        rows = compare(trace, control)
        cross_check(rows, *[path.with_name(path.name + "-load.log").read_text(encoding="utf-8") for path in paths])
        for row, load in zip(rows, trace["loads"], strict=True):
            if not row["passed"] or row["modules"] != 230 or row["tensors"] != 270:
                raise ValueError(f"{mode}: missing or overlapping layers")
            # The fused expert module has 256 gated MLPs. Each local
            # partition contains 1/world of 3 * 512 * 2048 BF16 values per expert on average.
            limit = 256 * 3 * 512 * 2048 * 2 // len(rows)
            if row["local_limit_bytes"] != limit or row["peak_source_bytes"] != limit:
                raise ValueError(f"{mode}: unexpected BF16 source peak")
            result.append(dict(topology=mode, trace_length=load["trace_length"], **row))
        runs[mode] = trace
    for size in (2, 4):
        check_partitions(runs[f"tp{size}"], runs[f"ep{size}"])
    # The gated query rows are sharded. Two KV heads are replicated on
    # four ranks in ten attention layers. No other BF16 source grows.
    for mode in ("tp", "ep"):
        totals = {size: sum(r["source_bytes"] for r in result if r["topology"] == mode + str(size)) for size in (2, 4)}
        if totals[4] - totals[2] != 10 * 2 * 512 * 2048 * 2:
            raise ValueError("incorrect KV replication accounting")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = inspect(args.root)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
