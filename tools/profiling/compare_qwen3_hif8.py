# SPDX-License-Identifier: Apache-2.0
"""Check two fixed-batch Qwen3-8B HiFloat8 runs. No device or model required."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling.online_quant_memory import PROJECTIONS


def check_run(run, online):
    audit = run["audit"]
    if run["online"] != online or not run["fixed"] or run["stable"] != 144:
        raise ValueError("Expected fixed batches and 144 stable weight/scale pairs")
    if run["graph"]:
        if (
            audit["graph_mode"] != "FULL_DECODE_ONLY"
            or set(audit["captured"]) != {1, 2, 4}
            or int(run["calls"].get("4", 0)) < 6 * 63
        ):
            raise ValueError("Missing graph captures or four-request replays")
    elif run["calls"] or audit["captured"]:
        raise ValueError("Unexpected graph activity during eager inference")
    steps = run["steps"]
    if len(steps) != 384 or any(
        len(step) != 4 or (min(step) <= 1 if i % 64 == 0 else step != [1] * 4) for i, step in enumerate(steps)
    ):
        raise ValueError("Unexpected scheduled batch")
    if any(steps[i] != steps[0] for i in range(0, len(steps), 64)):
        raise ValueError("Prefill changed across rounds")
    if len(run["tps"]) != 5 or not all(math.isfinite(t) and t > 0 for t in run["tps"]):
        raise ValueError("Expected five positive speeds")
    rows = audit["rows"]
    expected = {
        f"model.layers.{i}.{suffix}": (k, sum(parts.values()))
        for i in range(36)
        for suffix, (k, parts) in PROJECTIONS.items()
    }
    excluded = {"lm_head", "model.embed_tokens"}
    if set(rows) != set(expected) | excluded:
        raise ValueError("Incomplete or unexpected layer coverage")
    for name, (k, n) in expected.items():
        r = rows[name]
        method = "AscendOnlineHiF8LinearMethod" if online else "AscendLinearMethod"
        if (
            r["method"] != method
            or r["shape"] != [k, n]
            or r["dtype"] != "torch.uint8"
            or r["scale_shape"] != [n]
            or r["scale_dtype"] != "torch.float32"
            or not r["scale"]
            or not r["weight"]
            or r["offset_dtype"] != "torch.bfloat16"
            or r["offset_size"] != n
            or r["offset_nonzero"] != 0
        ):
            raise ValueError(f"Invalid HiFloat8 parameters for {name}")
    for name in excluded:
        if rows[name]["dtype"] != "torch.bfloat16" or rows[name]["scale"] is not None:
            raise ValueError(f"Unexpectedly quantized {name}")
    if (
        len(run["tokens"]) != 4
        or any(len(x) != 64 for x in run["tokens"])
        or len(run["repeats"]) != 5
        or len(run["single"]) != 4
        or any(len(pair) != 2 or any(len(s) != 16 for s in pair) for pair in run["single"])
    ):
        raise ValueError("Incomplete requests")
    if any(batch != run["tokens"] for batch in run["repeats"]) or any(left != right for left, right in run["single"]):
        raise ValueError("Repeated generation differs")
    return {name: {k: v for k, v in row.items() if k != "method"} for name, row in rows.items()}


def compare(on, off):
    x, y = check_run(on, True), check_run(off, False)
    for key in ("graph", "steps", "text", "tokens", "single"):
        if on[key] != off[key]:
            raise ValueError(f"Online/offline mismatch in {key}")
    for key in ("device", "total", "graph_mode"):
        if on["audit"][key] != off["audit"][key]:
            raise ValueError(f"Incompatible {key}")
    for name in x:
        if x[name] != y[name]:
            raise ValueError(f"Parameter mismatch in {name}")
    a, b = median(on["tps"]), median(off["tps"])
    return dict(
        graph=on["graph"],
        online_median=a,
        offline_median=b,
        throughput_ratio=a / b,
        at_least_98pct=a / b >= 0.98,
        matched_linears=144,
        matched_batch_sequences=24,
        matched_single_sequences=8,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("online", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.online.read_text()), json.loads(args.offline.read_text()))
    args.output.write_text(json.dumps(result))
    print("PASS comparison", result)
