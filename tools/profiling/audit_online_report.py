# SPDX-License-Identifier: Apache-2.0
"""Verify Qwen3-8B TP2 conversion summaries against independent cold and HCCL runs."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

# Per rank: QKV, output, gate/up and down projections. All K are multiples of 64.
ELEMENTS = 36 * 4096 * (3072 + 2048 + 12288 + 6144)
SOURCE = 2 * ELEMENTS
TARGET = ELEMENTS + ELEMENTS // 32


def events(log):
    return [json.loads(line.split("OQ_SUMMARY ", 1)[1]) for line in log.splitlines() if "OQ_SUMMARY " in line]


def check_round(actual, reference, generation):
    if actual["outputs"] != reference["outputs"] or actual["tag"] != reference["tag"]:
        raise ValueError("Hot outputs differ from cold run")
    if actual["replays"] != [{"1": 28}] * 2:
        raise ValueError("Incomplete graph replays")
    for i, (rank, ref) in enumerate(zip(actual["ranks"], reference["ranks"], strict=True)):
        if (
            rank["rank"] != i
            or rank["generation"] != generation
            or rank["scales"] != 144
            or rank["incomplete"]
            or rank["active"]
            or len(rank["rows"]) != 435
            or rank["rows"] != ref["rows"]
        ):
            raise ValueError("Wrong rank, state or weights")
    if len(actual["ranks"]) != 2:
        raise ValueError("Missing rank")


def audit(cold, live, cold_log, live_log):
    if (
        cold["tp"] != 2
        or live["tp"] != 2
        or cold["cards"] != live["cards"][:2]
        or len(cold["rounds"]) != 1
        or len(live["rounds"]) != 5
        or cold.get("eager")
        or live.get("eager")
    ):
        raise ValueError("Expected cold B and two A-B-A cycles on the same pair")
    b = cold["rounds"][0]
    a = live["rounds"][0]
    if (a["tag"], b["tag"]) != ("A", "B") or a["outputs"] == b["outputs"]:
        raise ValueError("Need two different revisions")
    check_round(b, b, 0)
    for i, r in enumerate(live["rounds"]):
        check_round(r, b if i % 2 else a, i)
    faults = ["missing", "duplicate", "shape"]
    if [r["fault"] for r in live["faults"]] != faults:
        raise ValueError("Wrong failure sequence")
    for r in live["faults"]:
        if [(e["rank"], e["generation"], e["blocked"]) for e in r["errors"]] != [(0, 0, True), (1, 0, True)]:
            raise ValueError("Bad update was not quarantined")
    rows = []
    for job, trace, labels in (("cold", cold_log, ["B"]), ("live", live_log, ["A", *faults, "B", "A", "B", "A"])):
        records = events(trace)
        if {x["rank"] for x in records} != {0, 1}:
            raise ValueError("Unexpected rank set")
        for rank in range(2):
            seq = [r for r in records if r["rank"] == rank]
            if len(seq) != len(labels):
                raise ValueError("Lost or duplicated summary")
            for index, (label, row) in enumerate(zip(labels, seq, strict=True)):
                error = label in faults
                if (
                    row["phase"] != ("reload" if index else "load")
                    or row["status"] != ("error" if error else "ok")
                    or bool(row["error_type"]) != error
                    or row["stats_errors"]
                    or row["targets"] != 144
                    or row["ignored"]
                    or row["existing_repack"]
                    or row["failed"]
                    or row["elapsed_ms"] <= 0
                    or row["sampled_peak_allocated_bytes"] <= 0
                    or row["recipes"] != ["mxfp8"]
                    or row["device"] != f"npu:{rank}"
                    or not 0 <= row["converted"] <= 144
                    or sum(row["schemes"].values()) != row["converted"]
                ):
                    raise ValueError("Inconsistent conversion summary")
                if not error and row["schemes"] != {"AscendW8A8MXFP8DynamicLinearMethod": 144}:
                    raise ValueError("Wrong execution scheme")
                if not error and (row["converted"], row["source_bytes"], row["target_bytes"]) != (144, SOURCE, TARGET):
                    raise ValueError("Unexpected TP2 storage or coverage")
                if error and not (0 <= row["source_bytes"] <= SOURCE and 0 <= row["target_bytes"] <= TARGET):
                    raise ValueError("Invalid partial conversion sizes")
                rows.append(dict(job=job, attempt=index, revision_or_fault=label, **row))
    return rows


def audit_moe(model, log, shapes):
    """Reconstruct the byte budget from the independent Qwen3.5 BF16 shard headers."""
    rows = events(log)
    if len(rows) != 1 or model["tp"] != 1 or not model["eager"] or len(model["rounds"]) != 1:
        raise ValueError("Expected one eager MoE load")
    row = rows[0]
    ranks = model["rounds"][0]["ranks"]
    if (
        len(ranks) != 1
        or ranks[0]["rank"] != 0
        or ranks[0]["scales"] != 270
        or ranks[0]["active"]
        or ranks[0]["incomplete"]
    ):
        raise ValueError("Missing MoE parameters")
    elements = sum(math.prod(part["shape"]) * part["count"] for part in shapes)
    if (
        len({part["name"] for part in shapes}) != 14
        or len(shapes) != 14
        or elements != 33621278720
        or any(part["shape"][-1] % 64 for part in shapes)
    ):
        raise ValueError("Unexpected BF16 projections")
    if (
        row["rank"] != 0
        or row["phase"] != "load"
        or row["status"] != "ok"
        or row["failed"]
        or row["stats_errors"]
        or row["targets"] != 230
        or row["converted"] != 230
        or row["existing_repack"]
        or row["ignored"] != 110
        or row["schemes"] != {"AscendW8A8MXFP8DynamicFusedMoEMethod": 40, "AscendW8A8MXFP8DynamicLinearMethod": 190}
        or row["source_bytes"] != 2 * elements
        or row["target_bytes"] != elements + elements // 32
    ):
        raise ValueError("Unexpected MoE coverage or storage")
    return dict(job="moe", attempt=0, revision_or_fault="cold", **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory containing cold/live and optional moe JSON and summary logs"
    )
    root = parser.parse_args().directory
    data = audit(
        *(json.loads((root / f"{name}.json").read_text()) for name in ("cold", "live")),
        *((root / f"{name}.log").read_text() for name in ("cold", "live")),
    )
    if any((root / f).exists() for f in ("moe.json", "moe.log", "shapes.json")):
        data.append(
            audit_moe(
                json.loads((root / "moe.json").read_text()),
                (root / "moe.log").read_text(),
                json.loads((root / "shapes.json").read_text()),
            )
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow(
            {k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v for k, v in row.items()}
        )
