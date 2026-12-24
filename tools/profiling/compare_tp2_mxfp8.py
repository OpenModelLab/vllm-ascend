# SPDX-License-Identifier: Apache-2.0
"""Compare paired Ascend 950 Qwen3-8B TP2 Level1 traces exported in text mode."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from tools.profiling.compare_qwen3_mxfp8 import validate_model
from tools.profiling.profile_tp2_mxfp8 import STEPS, check_batch

OUTSIDE = "4294967295"
START = "Start Time(us)"
DURATION = "Duration(us)"
FIELDS = (
    "Type",
    "Accelerator Core",
    "Input Shapes",
    "Input Data Types",
    "Input Formats",
    "Output Shapes",
    "Output Data Types",
    "Output Formats",
)


def time_us(row, key):
    # Float timestamps lose sub-microsecond precision at epoch scale.
    n = Decimal(row[key].strip())
    if not n.is_finite() or n < 0:
        raise ValueError("Invalid kernel time")
    return n


def deduplicate(rows, communication):
    """Require one logical HCCL record per event and match any AIV task exactly."""
    step = communication["step"]
    if step["p2p"]:
        raise ValueError("Unexpected point-to-point transfers")
    ops = {}
    for name, item in step["collective"].items():
        if name == "Total Op Info":
            continue
        name = name.split("@")[0]
        if name in ops:
            raise ValueError("Duplicate collective")
        ops[name] = item["Communication Time Info"]
    logical, physical = Counter(), Counter()
    result = []
    for r in rows:
        if r["Accelerator Core"] == "COMMUNICATION":
            key = (r["Model ID"], r["Type"], time_us(r, START), time_us(r, DURATION))
            if r["Name"] == "AivKernel":
                physical[key] += 1
                continue
            op = ops.pop(r["Name"], None)
            if not op or not r["Name"].startswith("hcom_"):
                raise ValueError("Unmatched collective")
            # CANN serializes the HCCL start as a float, kernel times as decimal strings.
            start = Decimal(str(op["Start Timestamp(us)"]))
            elapsed = Decimal(str(op["Elapse Time(ms)"])) * 1000
            if (
                not start.is_finite()
                or not elapsed.is_finite()
                or abs(start - key[2]) > 1
                or abs(elapsed - key[3]) > Decimal("0.001")
            ):
                raise ValueError("Inconsistent collective time")
            if r["Type"].endswith("_"):
                logical[key] += 1
        result.append(r)
    if ops or logical != physical:
        raise ValueError("Incomplete HCCL or AIV records")
    return result


def signature(rows):
    return Counter(tuple(r[k].strip().strip('"') for k in FIELDS) for r in rows)


def analyze(rows, comm, card, batch):
    if {r["Device_id"] for r in rows} != {card}:
        raise ValueError("Wrong device")
    rows = deduplicate(rows, comm)
    starts = [time_us(r, START) for r in rows]
    if starts != sorted(starts) or len({r["Model ID"] for r in rows} - {OUTSIDE}) != 1:
        raise ValueError("Expected one chronologically ordered graph")
    boundaries = [i for i, r in enumerate(rows) if r["Model ID"] != OUTSIDE and r["Type"] == "GreaterEqual"]
    if len(boundaries) != STEPS or any(r["Model ID"] != OUTSIDE for r in rows[: boundaries[0]]):
        raise ValueError("Incomplete graph boundaries")
    stats = []
    first = None
    for i, (left, right) in enumerate(zip(boundaries, boundaries[1:] + [len(rows)], strict=True)):
        window = rows[left:right]
        graph = [r for r in window if r["Model ID"] != OUTSIDE]
        counts = Counter(r["Type"] for r in graph)
        if (
            counts["QuantBatchMatmulV3"] != 144
            or counts["DynamicMxQuant"] != 143
            or counts["RmsNormDynamicMxQuant"] != 1
            or counts["FusedInferAttentionScore"] != 36
            or graph[-1]["Type"] != "AddRmsNormBias"
        ):
            raise ValueError("Incomplete Qwen3 graph")
        if any(
            not r["Input Shapes"].lstrip('"').startswith(f"{batch},") or "DT_FLOAT8_E4M3FN" not in r["Input Data Types"]
            for r in graph
            if r["Type"] == "QuantBatchMatmulV3"
        ):
            raise ValueError("Unexpected MXFP8 shape or dtype")
        current = signature(graph)
        if first is not None and current != first:
            raise ValueError("Graph signature changed across replays")
        first = current
        hccl = [r for r in window if r["Accelerator Core"] == "COMMUNICATION"]
        reduce = [r for r in hccl if r["Type"] == "hcom_allReduce_" and r["Model ID"] != OUTSIDE]
        gather = [r for r in hccl if r["Type"].startswith("hcom_allGather_") and r["Model ID"] == OUTSIDE]
        if len(hccl) != 74 or len(reduce) != 73 or len(gather) != 1:
            raise ValueError("Expected 73 AllReduce and one AllGather per decode")

        def total(part):
            return float(sum(time_us(r, DURATION) for r in part))

        def types(*names, graph=graph):
            return total(r for r in graph if r["Type"] in names)

        end = max(time_us(r, START) + time_us(r, DURATION) for r in graph)
        if time_us(gather[0], START) < end or (right < len(rows) and end > starts[right]):
            raise ValueError("Ambiguous graph or logits boundary")
        stats.append(
            dict(
                step=i + 1,
                span_us=float(end - starts[left]),
                next_start_us=float(starts[right] - starts[left]) if right < len(rows) else None,
                graph_kernels=len(graph),
                allreduce_us=total(reduce),
                first_allreduce_us=total(reduce[:1]),
                remaining_allreduce_us=total(reduce[1:]),
                allgather_us=total(gather),
                allgather_type=gather[0]["Type"],
                mx_matmul_us=types("QuantBatchMatmulV3"),
                activation_us=types("DynamicMxQuant", "RmsNormDynamicMxQuant"),
                attention_us=types("FusedInferAttentionScore"),
                slice_us=types("Slice"),
            )
        )
    return stats, first, signature([r for r in rows if r["Model ID"] == OUTSIDE])


def read(root):
    p = json.loads((root / "probe.json").read_text())
    cards = p["card"].split(",")
    if len(cards) != 2 or int(cards[0]) >= int(cards[1]) or [x["rank"] for x in p["audits"]] != [0, 1]:
        raise ValueError("Wrong TP2 ranks")
    check_batch(p["batch"], p["steps"], p["replays"])
    result = []
    for rank, (audit, count, calls) in enumerate(zip(p["audits"], p["stable"], p["replays"], strict=True)):
        validate_model(
            dict(source=p["source"], mode="graph", audit=audit, stable=count, replays=calls), sizes={p["batch"]}, tp=2
        )
        folders = list(root.glob(f"*_rank{rank}_*/ASCEND_PROFILER_OUTPUT"))
        if len(folders) != 1:
            raise ValueError("Expected one export per rank")
        folder = folders[0]
        with (folder / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        comm = json.loads((folder / "communication.json").read_text())
        result.append(analyze(rows, comm, cards[rank], p["batch"]))
    return p, result


def compare(offline, online):
    ref, base = read(offline)
    run, trial = read(online)
    if (ref["source"], run["source"]) != ("offline", "online") or any(
        ref[k] != run[k] for k in ("batch", "digest", "card", "cpus")
    ):
        raise ValueError("Unmatched runs or generated tokens")
    output = []
    for rank, (left, right) in enumerate(zip(base, trial, strict=True)):
        for field in ("weight", "scale", "shape", "scale_shape", "dtype", "scale_dtype"):
            if any(
                row[field] != run["audits"][rank]["rows"][name][field]
                for name, row in ref["audits"][rank]["rows"].items()
            ):
                raise ValueError("Unequal model shards")
        for label, x, y in zip(("graph", "outside"), left[1:], right[1:], strict=True):
            if x != y:
                raise ValueError(
                    f"Rank {rank} {label} kernel mismatch: extra {list((y - x).items())[:2]}, "
                    f"missing {list((x - y).items())[:2]}"
                )
        output.append(dict(rank=rank, offline=left[0], online=right[0]))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("offline", type=Path)
    p.add_argument("online", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.offline, args.online), indent=2))
