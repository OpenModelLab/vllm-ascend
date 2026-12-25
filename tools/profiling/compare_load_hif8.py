# SPDX-License-Identifier: Apache-2.0
"""Review balanced, independent BF16 and HiF8 startup measurements offline."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.bench_load_hif8 import METHODS, MODES, ORDER, config, shapes


def expected_layout(moe, mode):
    result = {}
    for name, shape in shapes(moe).items():
        expert = len(shape) == 3
        attr = name.rsplit(".", 1)[-1]
        if mode == "bf16":
            tensors = {attr: [shape if expert else shape[::-1], "torch.bfloat16"]}
        else:
            scale = shape[:-2] + shape[-1:]
            tensors = {
                attr: [shape, "torch.uint8"],
                attr + "_scale": [scale, "torch.float32"],
                attr + "_offset": [scale, "torch.bfloat16"],
            }
        result[name] = [METHODS[mode][int(expert)], tensors]
    return result


def check_meta(meta, moe):
    if set(meta) != {"source", "offline"}:
        raise ValueError("Missing checkpoint")
    totals = {}
    for name, item in meta.items():
        files = item["files"]
        count = (14 if name == "source" else 41) if moe else 5
        if len(files) != count or any(
            Path(k).name != k or not k.endswith(".safetensors") or n <= 0 for k, (n, _) in files.items()
        ):
            raise ValueError("Unexpected shard inventory")
        for s in [item["index"], item["config"], *(h for _, h in files.values())]:
            if not re.fullmatch("[0-9a-f]{64}", s):
                raise ValueError("Invalid checkpoint hash")
        totals[name] = sum(n for n, _ in files.values())
    if not 0 < totals["offline"] < totals["source"]:
        raise ValueError("Expected smaller serialized HiF8 weights")
    return totals


def compare(trial):
    rows = trial["rows"]
    if [(r["round"], r["mode"]) for r in rows] != [(i, m) for i, order in enumerate(ORDER, 1) for m in order]:
        raise ValueError("Unexpected startup order")
    moe = rows[0]["moe"]
    if type(moe) is not bool or len({r["card"] for r in rows}) != 1 or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("Require fresh processes on one card")
    totals = check_meta(trial["meta"], moe)
    # mincore counts whole pages per file. The analysis host may have
    # a different page size from the A5 server.
    page_sizes = {4096, 16384, 65536}
    identities = {}
    for row in rows:
        mode = row["mode"]
        key = "offline" if mode == "offline" else "source"
        files = trial["meta"][key]["files"]
        page_sizes = {p for p in page_sizes if sum((size + p - 1) // p for size, _ in files.values()) == row["pages"]}
        if row["moe"] != moe or row["config"] != config(mode, moe):
            raise ValueError("Inconsistent launch settings")
        if row["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader"):
            raise ValueError("Unexpected loader")
        if row["layout"] != expected_layout(moe, mode):
            raise ValueError(f"Unexpected {mode} dispatch or weight, scale or offset layout")
        if (
            not page_sizes
            or row["checkpoint_bytes"] != totals[key]
            or not row["resident"] == row["pages"] > 0
            or not re.fullmatch("[0-9a-f]{64}", row["identity"])
            or identities.setdefault(key, (row["identity"], row["pages"])) != (row["identity"], row["pages"])
        ):
            raise ValueError("Changed checkpoint or missing file pages")
        if not (
            0 < row["load_return_s"] <= row["seconds"] <= row["init_s"] < math.inf
            and 0 <= row["cache_check_s"] < row["init_s"]
            and 0 <= row["before"] <= row["peak"]
            and 0 < row["allocated"] <= row["peak"]
            and len(row["tokens"]) == 8
            and all(type(t) is int and t >= 0 for t in row["tokens"])
        ):
            raise ValueError("Missing or invalid measurement")
    if identities["offline"][0] == identities["source"][0]:
        raise ValueError("Unexpected file alias")
    if len({tuple(r["tokens"]) for r in rows if r["mode"] != "bf16"}) != 1:
        raise ValueError("HiF8 generation mismatch")
    times = {m: [r["seconds"] for r in rows if r["mode"] == m] for m in MODES}
    mid = {k: median(v) for k, v in times.items()}
    pairs = [t / b - 1 for t, b in zip(times["online"], times["bf16"], strict=True)]
    return dict(
        medians=mid,
        vs_bf16=mid["online"] / mid["bf16"] - 1,
        vs_offline=mid["online"] / mid["offline"] - 1,
        within_20pct=mid["online"] <= 1.2 * mid["bf16"],
        paired_vs_bf16=pairs,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(json.loads(args.record.read_bytes())), indent=2, allow_nan=False))
