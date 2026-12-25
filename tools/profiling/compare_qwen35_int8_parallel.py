# SPDX-License-Identifier: Apache-2.0
"""Validate Qwen3.5 INT8 rank data without torch, a checkpoint, or NPUs."""

import argparse
import csv
import json
import re
from pathlib import Path


def validate(refs, run):
    mode = run["topology"]
    if mode not in ("ep2", "tp2", "ep4", "tp4"):
        raise ValueError("unknown topology")
    size = int(mode[-1])
    ep = mode.startswith("ep")
    if len(run["cards"]) != size or len(set(map(int, run["cards"]))) != size:
        raise ValueError("wrong card mapping")
    if len(refs[mode]) != size or sorted(r["rank"] for r in run["audits"]) != list(range(size)):
        raise ValueError("incomplete rank set")
    if run["calls"] != [{"1": 248}] * size or run["stable"] != [270] * size:
        raise ValueError("missing graph replays or storage changed")
    if len(run["text"]) != 3 or not all(word in t for word, t in zip(["Paris", "42", "北京"], run["text"])):
        raise ValueError("wrong short answers")
    left, right = run["tokens"]
    if (
        left != right
        or len(left) != 4
        or any(len(ids) != 32 or any(type(i) is not int or i < 0 for i in ids) for ids in left)
    ):
        raise ValueError("incomplete or unstable generation")
    n, k = (256 // size, 512) if ep else (256, 512 // size)
    shapes = {
        "gate_up_proj": [n, 2 * k, 2048],
        "down_proj": [n, 2048, k],
        "shared_gate_up_proj": [1024 // size, 2048],
        "shared_down_proj": [2048, 512 // size],
    }
    rows = []
    for audit in sorted(run["audits"], key=lambda r: r["rank"]):
        rank = audit["rank"]
        expected = refs[mode][rank]
        if audit["linear"] != 190 or sorted(audit["captured"]) != [1, 2, 3, 4] or audit["total"] <= 0:
            raise ValueError(f"bad coverage on rank {rank}")
        if len(expected) != 40 or len(audit["rows"]) != 40:
            raise ValueError("incomplete layers")
        for i, row in enumerate(audit["rows"]):
            if (
                row["layer"] != i
                or row["use_ep"] != ep
                or (row["tp"], row["ep"], row["tp_size"], row["ep_size"])
                != ((0, rank, 1, size) if ep else (rank, 0, size, 1))
            ):
                raise ValueError(f"wrong layout at rank {rank}, layer {i}")
            ids = list(range(rank * n, (rank + 1) * n)) if ep else list(range(256))
            if row["ids"] != ids:
                raise ValueError(f"unexpected ownership at rank {rank}, layer {i}")
            if set(row["values"]) != set(shapes) or set(expected[i]) != set(shapes):
                raise ValueError("incomplete projections")
            for proj, shape in shapes.items():
                part = row["values"][proj]
                if part["shape"] != shape or any(
                    not re.fullmatch("[0-9a-f]{64}", part[x]) for x in ("weight", "scale")
                ):
                    raise ValueError(f"bad shape or digest {mode}/{rank}/{i}/{proj}")
                if part != expected[i][proj]:
                    keys = [key for key in part if part[key] != expected[i][proj].get(key)]
                    raise ValueError(f"CPU mismatch {mode}/{rank}/{i}/{proj}: {keys}")
                if not ep and proj.endswith("down_proj") and part["scale"] != refs[mode][0][i][proj]["scale"]:
                    raise ValueError("split-K scale differs across ranks")
                rows.append(
                    dict(
                        mode=mode,
                        rank=rank,
                        layer=i,
                        projection=proj,
                        shape="x".join(map(str, shape)),
                        weight_sha256=part["weight"],
                        scale_sha256=part["scale"],
                        cpu_match=True,
                    )
                )
    return rows


def compare(refs, runs):
    modes = [run["topology"] for run in runs]
    if len(modes) != len(set(modes)) or not modes:
        raise ValueError("missing runs or duplicate topology")
    return [row for run in runs for row in validate(refs, run)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    results = compare(json.loads(args.reference.read_bytes()), [json.loads(f.read_bytes()) for f in args.runs])
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Verified", len(results), "projection records")
