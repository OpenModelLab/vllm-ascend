# SPDX-License-Identifier: Apache-2.0
"""Audit paired GLM-5.3-Flash TP4/EP4 HiF8 loads, with and without allocator history."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from tools.profiling.compare_glm5_arithmetic import layout, validate_weights
from tools.profiling.compare_glm5_graph import check_replays
from tools.profiling.compare_glm5_hif8_pair import rank_digests
from tools.profiling.compare_parallel_load_memory import check_lifetimes
from tools.profiling.probe_glm5_hif8 import settings


def source_shapes():
    """Undo the target transpose and the RoutedExperts wrapper."""
    result = {}
    for (name, key), (shape, _) in layout(True, 4).items():
        unit = name if key == "weight" else name.removesuffix(".routed_experts") + "." + key
        result[unit] = [*shape[:-2], shape[-1], shape[-2]]
    return result


def check_glm_fragments(key, shape, layer, unit, experts, world):
    shards = unit["shards"]
    if len(shape) == 2:
        parts = [0, 1] if key.endswith("gate_up_proj") else [None]
        if Counter(s[0] for s in shards) != Counter(parts) or any(
            s[3] * len(parts) != math.prod(shape) * world for s in shards
        ):
            raise ValueError(f"Incomplete TP input at {key}")
        return
    ids = experts[layer + ".routed_experts"]
    labels = ["w1", "w3"] if key.endswith("w13_weight") else ["w2"]
    observed = Counter((idx, s[0]) for idx, s in zip(unit["expert_ids"], shards, strict=True))
    # The strict loader walks gate, up and down for each expert in order.
    # It materializes once the last local expert is complete.
    expected = Counter((idx, label) for idx in range(max(ids) + 1) for label in labels)
    if observed != expected or any(s[3] != 4096 * 2048 for s in shards):
        raise ValueError(f"Missing or duplicate expert fragments at {key}")


def check_load(load, rank, linear, targets, capacity):
    if (load["rank"], load["device"], load["world"], load["loader"]) != (rank, rank, 4, "AscendOnlineLoader"):
        raise ValueError("Unexpected device or loader")
    if set(load["hif8"]) != linear or len(load["hif8"]) != len(linear) or load["converted"] != load["hif8"]:
        raise ValueError("Incomplete HiF8 linear coverage")
    # Non-RL sparse attention disposes kv_b_proj after deriving W_UV and W_UK_T.
    disposed = {f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight" for i in range(3, 45, 4)}
    if (
        not load["bf16"]
        or targets.intersection(load["bf16"])
        or any(n < 0 or (n == 0 and key not in disposed) for key, n in load["bf16"].items())
    ):
        raise ValueError("Missing retained parameters or retained BF16 target")
    before, after = load["before"], load["after"]
    if not (
        0 < load["load_seconds"] < math.inf
        and 0 <= before["allocated"] == before["peak_allocated"] < after["allocated"]
        and after["allocated"] <= after["peak_allocated"] <= after["peak_reserved"] <= capacity
        and after["allocated"] <= after["reserved"] <= after["peak_reserved"]
    ):
        raise ValueError("Inconsistent loader counters")


def compare(trace, control):
    for trial, mode in ((trace, "trace"), (control, "control")):
        if trial["load_audit"] != mode or trial["config"] != settings("online", 4) or len(trial["loads"]) != 4:
            raise ValueError("Expected matched TP4 online audits")
        validate_weights(trial, "online", 4)
        check_replays(trial, True, parameters=348)
    if any(trace[k] != control[k] for k in ("cards", "hashes", "trials")):
        raise ValueError("Mismatched device order, checkpoint or graph output")
    shapes = source_shapes()
    linear = {k for k, v in shapes.items() if len(v) == 2}
    targets = {name + "." + key for name, key in layout(True, 4)}
    offsets = {name + "." + key + "_offset": n * 2 for (name, key), (_, n) in layout(True, 4).items()}
    expert_layers = {name for name, key in layout(True, 4) if key == "w13_weight"}
    rows = []
    for i, (a, b, load, base) in enumerate(
        zip(trace["ranks"], control["ranks"], trace["loads"], control["loads"], strict=True)
    ):
        if rank_digests(a, "online", 4) != rank_digests(b, "online", 4):
            raise ValueError("HiF8 weights or scales changed")
        if a["placement"] != b["placement"] or a["placement"].keys() != expert_layers:
            raise ValueError("Unexpected expert placement")
        for name, ids in a["placement"].items():
            if ids != list(range(i * 72, (i + 1) * 72)):
                raise ValueError(f"Expected contiguous EP4 ownership at {name}")
        if (
            "units" in base
            or "trace_length" in base
            or load["bf16"] != base["bf16"]
            or a["capacity_bytes"] != b["capacity_bytes"]
        ):
            raise ValueError("Unexpected control trace, capacity or retained BF16 parameters")
        for item in (load, base):
            check_load(item, i, linear, targets, a["capacity_bytes"])
        if load["history_limit"] != 2_000_000:
            raise ValueError("Unexpected GLM history capacity")
        spans = check_lifetimes(
            load, shapes, a["placement"], check_fragments=check_glm_fragments, history_limit=load["history_limit"]
        )
        # Check both allocations for every routed layer, even if another
        # module already reached the expected byte limit.
        for name in expert_layers:
            prefix = name.removesuffix(".routed_experts")
            gate = load["units"][prefix + ".w13_weight"]
            down = load["units"][prefix + ".w2_weight"]
            if max(gate["alloc"], down["alloc"]) >= min(gate["free"], down["free"]):
                raise ValueError(f"Incomplete expert module lifetime at {name}")
        left, right = load["after"], base["after"]
        # The scheme also retains a zero BF16 offset for each FP32 scale.
        # The BF16 parameter list already includes those offsets.
        if {k: n for k, n in load["bf16"].items() if k.endswith("_offset")} != offsets:
            raise ValueError("Incorrect BF16 offset storage")
        retained = sum(load["bf16"].values())
        codes = sum(r["bytes"] for r in a["rows"])
        scales = 4 * sum(r["scales"] for r in a["rows"])
        if min(left["allocated"], right["allocated"]) < retained + codes + scales:
            raise ValueError("Reported residency cannot fit the loaded model")
        rows.append(
            dict(
                rank=i,
                card=trace["cards"][i],
                events=load["trace_length"],
                **spans,
                trace_seconds=load["load_seconds"],
                control_seconds=base["load_seconds"],
                trace_end_bytes=left["allocated"],
                control_end_bytes=right["allocated"],
                trace_peak_bytes=left["peak_allocated"],
                control_peak_bytes=right["peak_allocated"],
                peak_delta_bytes=left["peak_allocated"] - right["peak_allocated"],
                trace_reserved_peak_bytes=left["peak_reserved"],
                control_reserved_peak_bytes=right["peak_reserved"],
                retained_bf16_bytes=retained,
                code_bytes=codes,
                scale_bytes=scales,
                offset_bytes=sum(offsets.values()),
                target_bytes=codes + scales + sum(offsets.values()),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("control", type=Path)
    args = p.parse_args()
    rows = compare(json.loads(args.trace.read_bytes()), json.loads(args.control.read_bytes()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if not all(r["passed"] for r in rows):
        raise SystemExit("Overlapping source modules or unfinished reads")
