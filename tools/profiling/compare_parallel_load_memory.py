# SPDX-License-Identifier: Apache-2.0
"""Compare two independent ordered TP/EP loads, with and without allocator history."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from tools.profiling.online_quant_memory import PROJECTIONS, summarize


def expected_shapes(kind, world, ep):
    """Return local source shapes in [N,K] or [E,N,K] layout before conversion."""
    shapes = {}
    if world not in (1, 2, 4) or kind not in ("dense", "moe") or (kind == "dense" and ep):
        raise ValueError("Unexpected topology")
    if kind == "dense":
        for i in range(36):
            for key, (k, rows) in PROJECTIONS.items():
                n = sum(rows.values())
                if key.endswith(("o_proj", "down_proj")):
                    k //= world
                else:
                    n //= world
                shapes[f"model.layers.{i}.{key}"] = [n, k]
        return shapes
    experts = 256 // world if ep else 256
    intermediate = 512 if ep else 512 // world
    for i in range(40):
        p = f"language_model.model.layers.{i}."
        if (i + 1) % 4:
            shapes[p + "linear_attn.in_proj_qkvz"] = [12288 // world, 2048]
            shapes[p + "linear_attn.in_proj_ba"] = [64 // world, 2048]
            shapes[p + "linear_attn.out_proj"] = [2048, 4096 // world]
        else:
            # Two 256-wide KV heads: with TP4, each pair of ranks shares
            # one head. Only the gated query projection still scales as 1/TP.
            shapes[p + "self_attn.qkv_proj"] = [8192 // world + 2 * max(256, 512 // world), 2048]
            shapes[p + "self_attn.o_proj"] = [2048, 4096 // world]
        shapes[p + "mlp.shared_expert.gate_up_proj"] = [1024 // world, 2048]
        shapes[p + "mlp.shared_expert.down_proj"] = [2048, 512 // world]
        shapes[p + "mlp.experts.w13_weight"] = [experts, 2 * intermediate, 2048]
        shapes[p + "mlp.experts.w2_weight"] = [experts, 2048, intermediate]
    return shapes


def check_qwen_fragments(key, shape, layer, unit, experts, world):
    shards = unit["shards"]
    if len(shape) == 3:
        if len(shards) == 1 and shards[0][0] == "stacked_local":
            if (
                unit.get("expert_ids") != [None]
                or shards[0][3] != math.prod(shape)
                or len(experts[layer + ".routed_experts"]) != shape[0]
            ):
                raise ValueError(f"Invalid rank-local expert stack at {key}")
            return
        # The stacked Gate/Up checkpoint comes before Down. Materialization
        # starts as soon as the last locally owned Down expert arrives.
        ids = experts[layer + ".routed_experts"]
        expected = {"w1": 256, "w3": 256} if key.endswith("w13_weight") else {"w2": max(ids) + 1}
        if (
            len(shards) != sum(expected.values())
            or any(s[3] != 2048 * 512 for s in shards)
            or any(sum(s[0] == label for s in shards) != count for label, count in expected.items())
        ):
            raise ValueError(f"Missing expert fragments at {key}")
    elif key.startswith("language_model.") and key.endswith(".self_attn.qkv_proj"):
        if len(shards) != 3 or {s[0]: s[3] for s in shards} != {"q": 8192 * 2048, "k": 512 * 2048, "v": 512 * 2048}:
            raise ValueError(f"Incorrect gated QKV fragments at {key}")
    elif sum(s[3] for s in shards) != math.prod(shape) * world:
        raise ValueError(f"Incomplete source fragments at {key}")


def check_lifetimes(load, shapes, experts, *, check_fragments=check_qwen_fragments, history_limit=500000):
    units = load["units"]
    if units.keys() != shapes.keys() or not 0 < load["trace_length"] < history_limit:
        raise ValueError("Incomplete allocation history")
    spans = {}
    for key, shape in shapes.items():
        unit = units[key]
        layer = key.rsplit(".", 1)[0] if len(shape) == 3 else key
        if (
            unit["layer"] != layer
            or unit["shape"] != shape
            or unit["size"] != 2 * math.prod(shape)
            or unit["block_bytes"] < unit["size"]
            or not 0 <= unit["alloc"] < unit["free"] < load["trace_length"]
            or not 0 < unit["conversion"] <= load["after"]["peak_allocated"]
        ):
            raise ValueError(f"Bad local source or lifetime at {key}")
        if not unit["shards"] or any(s[1:3] != ["cpu", "torch.bfloat16"] or s[3] <= 0 for s in unit["shards"]):
            raise ValueError(f"Invalid CPU source fragments at {key}")
        check_fragments(key, shape, layer, unit, experts, load["world"])
        span = spans.setdefault(layer, dict(alloc=unit["alloc"], free=unit["free"], size=0, block_bytes=0))
        span["alloc"] = min(span["alloc"], unit["alloc"])
        span["free"] = max(span["free"], unit["free"])
        span["size"] += unit["size"]
        span["block_bytes"] += unit["block_bytes"]
    summary = summarize(units)
    layers = summarize(spans)
    limit = max(span["size"] for span in spans.values())
    pending = {u["layer"] for u in units.values() if not u["prior_read_done"]}
    return dict(
        modules=len(spans),
        tensors=len(units),
        source_bytes=sum(u["size"] for u in units.values()),
        local_limit_bytes=limit,
        peak_source_bytes=summary["peak_source_bytes"],
        peak_block_bytes=summary["peak_allocator_bytes"],
        peak_tensors=summary["peak_sources"],
        peak_layers=layers["peak_sources"],
        pending_reads=len(pending),
        overlap=layers["first_overlap"],
        first_pending=min(pending, key=lambda k: spans[k]["alloc"]) if pending else None,
        passed=layers["peak_sources"] == 1 and summary["peak_source_bytes"] <= limit and not pending,
    )


def check_projections(audit, shapes, scheme="mxfp8"):
    rows = {name.replace(".experts.routed_experts.", ".experts."): v for name, v in audit["projections"].items()}
    if len(rows) != len(audit["projections"]) or rows.keys() != shapes.keys():
        raise ValueError("Missing or extra online targets")
    for key, shape in shapes.items():
        *group, n, k = shape
        row = rows[key]
        scale_shape = [*group, n] if scheme == "int8" else [*group, k // 64, n, 2]
        if row["weight_shape"] != [*group, k, n] or row["scale_shape"] != scale_shape:
            raise ValueError(f"Bad kernel layout at {key}")
        if any(len(row[t]) != 64 or set(row[t]) - set("0123456789abcdef") for t in ("weight", "scale")):
            raise ValueError("Invalid digest")


def compare(trace, control):
    scheme = trace.get("scheme", "mxfp8")
    if scheme not in ("mxfp8", "int8") or scheme != control.get("scheme", "mxfp8"):
        raise ValueError("Unknown or inconsistent quantization scheme")
    for key in ("model", "cards", "ep", "hashes", "audits", "outputs"):
        if trace[key] != control[key]:
            raise ValueError(f"Trace/control mismatch in {key}")
    if trace["control"] or not control["control"]:
        raise ValueError("Expected a trace and an uninstrumented control")
    # Match complete output IDs above. Report punctuation differences from
    # the answer key separately; a terminal full stop can depend on TP size.
    answers = [row["text"] for row in trace["outputs"]]
    expected = ["Paris", "42", "北京"]
    if len(answers) != 3 or any(not row["inputs"] or not row["tokens"] for row in trace["outputs"]):
        raise ValueError("Missing short answers")
    strict = sum(x == y for x, y in zip(answers, expected, strict=True))
    normalized = sum(x in (y, y + ".", y + "。") for x, y in zip(answers, expected, strict=True))
    if normalized != 3:
        raise ValueError("Unexpected short answers")
    hashes = trace["hashes"]
    if set(hashes) != {"config.json", "model.safetensors.index.json", "tokenizer.json"} or any(
        len(x) != 64 or set(x) - set("0123456789abcdef") for x in hashes.values()
    ):
        raise ValueError("Missing source metadata")
    cards = trace["cards"]
    world = len(cards)
    model, ep = trace["model"], trace["ep"]
    shapes = expected_shapes(model, world, ep)
    if (
        world not in (2, 4)
        or len(set(cards)) != world
        or any(len(seq) != world for seq in (trace["loads"], control["loads"], trace["audits"]))
    ):
        raise ValueError("Incomplete worker group")
    linear = {k for k, s in shapes.items() if len(s) == 2}
    expert_names = {k.rsplit(".", 1)[0] + ".routed_experts" for k, s in shapes.items() if len(s) == 3}
    output = []
    for rank, (load, baseline, audit) in enumerate(zip(trace["loads"], control["loads"], trace["audits"], strict=True)):
        if audit["rank"] != rank or audit["experts"].keys() != expert_names:
            raise ValueError("Missing rank or expert layer")
        check_projections(audit, shapes, scheme)
        for item in (load, baseline):
            if (item["rank"], item["world"], item["device"], item["loader"]) != (
                rank,
                world,
                rank,
                "AscendOnlineLoader",
            ):
                raise ValueError("Unexpected worker, device or loader")
            if set(item["converted"]) != linear or len(item["converted"]) != len(linear) or item["hif8"]:
                raise ValueError(f"Incomplete {scheme} linear conversion")
            if not 0 < item["load_seconds"] < math.inf:
                raise ValueError("Invalid elapsed time")
            before, after = item["before"], item["after"]
            if not (
                0 <= before["allocated"] < after["allocated"] <= after["peak_allocated"] <= after["peak_reserved"]
                and after["allocated"] <= after["reserved"] <= after["peak_reserved"]
                and before["peak_allocated"] == before["allocated"]
            ):
                raise ValueError("Inconsistent allocator counters")
        if "units" in baseline or "trace_length" in baseline or load["bf16"] != baseline["bf16"]:
            raise ValueError("Unexpected control trace or different retained BF16 parameters")
        targets = {k + ".weight" for k in linear} | {
            k + "." + suffix for k in expert_names for suffix in ("w13_weight", "w2_weight")
        }
        if targets.intersection(load["bf16"]):
            raise ValueError("Retained BF16 target")
        a, b = load["after"], baseline["after"]
        output.append(
            dict(
                model=model,
                scheme=scheme,
                world=world,
                ep=ep,
                card=cards[rank],
                rank=rank,
                exact_answers=strict,
                normalized_answers=normalized,
                trace_seconds=load["load_seconds"],
                control_seconds=baseline["load_seconds"],
                trace_peak_bytes=a["peak_allocated"],
                control_peak_bytes=b["peak_allocated"],
                peak_delta_bytes=a["peak_allocated"] - b["peak_allocated"],
                trace_final_bytes=a["allocated"],
                control_final_bytes=b["allocated"],
                trace_reserved_peak_bytes=a["peak_reserved"],
                control_reserved_peak_bytes=b["peak_reserved"],
                **check_lifetimes(load, shapes, audit["experts"]),
            )
        )
    for name in expert_names:
        ids = [rank["experts"][name] for rank in trace["audits"]]
        if ep:
            if any(len(row) != 256 // world for row in ids) or sorted(sum(ids, [])) != list(range(256)):
                raise ValueError("Missing or duplicated EP shard")
        elif any(row != list(range(256)) for row in ids):
            raise ValueError("Incomplete TP experts")
    return output


def mxfp8_storage(shapes):
    """Account for A5 NZ C0=32 weights and unpadded E8M0 scales on these models."""
    logical = padding = 0
    for shape in shapes.values():
        *group, n, k = shape
        if k % 64:
            raise ValueError("Expected paired MXFP8 groups")
        columns = math.prod(group) * k
        logical += columns * n * 33 // 32
        padding += columns * (-n % 32)
    return logical, padding


def int8_storage(shapes):
    """Match OQ_SUMMARY: INT8 codes and per-row BF16 scale and offset."""
    logical = padding = 0
    for shape in shapes.values():
        *group, n, k = shape
        logical += math.prod(group) * n * (k + 4)
        padding += math.prod(group) * k * (-n % 32)
    return logical, padding


def int8_derived_scales(shapes):
    """Default W8A8_DYNAMIC keeps FP32 scales for Linear and W13, not W2."""
    return sum(4 * math.prod(shape[:-1]) for name, shape in shapes.items() if not name.endswith(".w2_weight"))


def check_scale_summary(record, expected):
    """Require both new fields and verify against independent shape arithmetic."""
    if (
        record.get("derived_scale_bytes") != expected
        or record.get("total_target_bytes") != record["target_bytes"] + expected
    ):
        raise ValueError("Inconsistent derived scale storage")


def cross_check(rows, trace_log, control_log):
    """Reconcile production summaries with the independent allocator and shape records."""
    extended = None
    for mode, log in (("trace", trace_log), ("control", control_log)):
        reports = [json.loads(x.split("OQ_SUMMARY ", 1)[1]) for x in log.splitlines() if "OQ_SUMMARY " in x]
        reports.sort(key=lambda r: r["rank"])
        for row, record in zip(rows, reports, strict=True):
            storage = int8_storage if row.get("scheme") == "int8" else mxfp8_storage
            shapes = expected_shapes(row["model"], row["world"], row["ep"])
            logical, padding = storage(shapes)
            if (
                record["rank"] != row["rank"]
                or record["phase"] != "load"
                or record["status"] != "ok"
                or record["failed"]
                or record["stats_errors"]
                or record["converted"] != row["modules"]
                or record["targets"] != row["modules"]
                or record["source_bytes"] != row["source_bytes"]
                or record["target_bytes"] != logical + padding
            ):
                raise ValueError("Summary disagrees with source or target storage")
            # Archived reports predate the split. Do not backfill unmeasured bytes.
            present = "derived_scale_bytes" in record or "total_target_bytes" in record
            if extended is not None and extended != present:
                raise ValueError("Mixed summary versions")
            extended = present
            if extended:
                check_scale_summary(record, int8_derived_scales(shapes) if row.get("scheme") == "int8" else 0)
                row["derived_scale_bytes"] = record["derived_scale_bytes"]
                row["total_target_bytes"] = record["total_target_bytes"]
            row["logical_target_bytes"] = logical
            row["nz_padding_bytes"] = padding
            row["target_bytes"] = record["target_bytes"]
            row[mode + "_sampled_bytes"] = record["sampled_peak_allocated_bytes"]
            row[mode + "_sample_gap_bytes"] = row[mode + "_peak_bytes"] - row[mode + "_sampled_bytes"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--logs", nargs=2, type=Path, metavar=("TRACE_LOG", "CONTROL_LOG"))
    args = parser.parse_args()
    result = compare(json.loads(args.trace.read_text()), json.loads(args.control.read_text()))
    if args.logs:
        cross_check(result, *(path.read_text(encoding="utf-8") for path in args.logs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    if not all(row["passed"] for row in result):
        raise SystemExit("BF16 source overlap or pending conversion read")
