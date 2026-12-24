# SPDX-License-Identifier: Apache-2.0
"""Compare two Qwen3.5 TP1 MXFP8 runs against independent weight/scale probes."""

import argparse
import csv
import json
import math
import re
import struct
import sys
from pathlib import Path

from tools.profiling.compare_mxfp8_capacity import validate


def digest(s):
    return bool(re.fullmatch("[0-9a-f]{64}", s))


def source_manifest(text):
    items = {}
    for line in text.splitlines():
        h, k = line.split()
        if not digest(h) or k in items:
            raise ValueError("Duplicate or invalid source digest")
        items[k] = h
    if set(items) != {f"model.safetensors-{i:05d}-of-00014.safetensors" for i in range(1, 15)}:
        raise ValueError("Incomplete Qwen3.5 source manifest")
    return items


def bind(record, probes):
    validate(record)
    if record["kind"] != "moe" or len(record["cards"]) != 1 or record["status"] != "ready":
        raise ValueError("Expected a successful TP1 Qwen3.5 reference")
    projections = record["output"]["audits"][0]["projections"]
    targets = {n for n in projections if n.endswith((".in_proj_qkvz", ".w13_weight"))}
    rows = {row["name"]: row for row in probes}
    if len(probes) != len(rows) or len(rows) != 70 or set(rows) != targets:
        raise ValueError("Incomplete or duplicated probe")
    for k, r in rows.items():
        ref = projections[k]
        if any(r[key] != ref[key] for key in ("weight", "scale")):
            raise ValueError("Probe did not reproduce the loaded projection")
        if not digest(r["unmasked_values"]) or not digest(r["zero_mask"]):
            raise ValueError("Missing masked digest")
        if r["numel"] != math.prod(ref["weight_shape"]) or not 0 <= 32 * r["zero_groups"] <= r["numel"]:
            raise ValueError("Wrong group count")
        check_codes(r)
    return rows


def check_codes(row):
    count = 32 * row["zero_groups"]
    hist = row["codes"]
    if (
        any(
            not k.isdigit() or not 0 <= int(k) < 256 or str(int(k)) != k or type(v) is not int or v <= 0
            for k, v in hist.items()
        )
        or sum(hist.values()) != count
        or not 0 <= row["src_zero"] <= count
    ):
        raise ValueError("Invalid FP8 histogram")
    lo, hi = row["src_min_abs_bits"], row["src_max_abs_bits"]
    if (count and not 0 <= lo <= hi < 0x7F80) or (not count and (lo is not None or hi != 0)):
        raise ValueError("Invalid BF16 magnitude bounds")
    return hist.get("0", 0) + hist.get("128", 0)


def compare_codes(first, second):
    rows = []
    for k, x in first.items():
        y = second[k]
        if any(
            x[f] != y[f]
            for f in ("scale", "numel", "src_zero", "src_min_abs_bits", "src_max_abs_bits", "zero_mask", "zero_groups")
        ):
            raise ValueError(f"Source or scale mismatch: {k}")
        if x["unmasked_values"] != y["unmasked_values"]:
            raise ValueError(f"Weight differences outside scale-code-zero groups: {k}")
        hi = struct.unpack(">f", struct.pack(">I", x["src_max_abs_bits"] << 16))[0]
        rows.append(
            dict(
                projection=k,
                different=x["weight"] != y["weight"],
                elements=x["numel"],
                zero_code_groups=x["zero_groups"],
                source_zero=x["src_zero"],
                max_source_abs=hi,
                first_signed_zeros=check_codes(x),
                second_signed_zeros=check_codes(y),
            )
        )
    return rows


def read(root):
    return bind(json.loads(root[0].read_text()), [json.loads(line) for line in root[1].read_text().splitlines()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for side in ("first", "second"):
        p.add_argument("--" + side, nargs=3, metavar=("TRIAL", "PROBE", "SHA256SUMS"), type=Path, required=True)
    args = p.parse_args()
    if source_manifest(args.first[2].read_text()) != source_manifest(args.second[2].read_text()):
        raise ValueError("Different original BF16 checkpoints")
    rows = compare_codes(read(args.first), read(args.second))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
