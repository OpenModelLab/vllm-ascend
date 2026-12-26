# SPDX-License-Identifier: Apache-2.0
"""Check matched execution, then compare BF16 states and full scores across modes."""

import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_joint_lm_head import expected
from tools.profiling.probe_joint_int8_fusion import MODES, settings
from tools.profiling.verify_qwen3_int8 import PACKED


def is_digest(x):
    return bool(re.fullmatch(r"[a-f0-9]{64}", x))


def bf16_digest(values):
    if values.dtype != np.float32 or not np.isfinite(values).all() or np.any(values.view(np.uint32) & 0xFFFF):
        raise ValueError("expected losslessly widened BF16")
    return hashlib.sha256((values.view(np.uint32) >> 16).astype("<u2").tobytes()).hexdigest()


def row_metrics(a, b):
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError("invalid shapes")
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    delta = x - y
    norm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    if not np.all(norm > 0) or not np.isfinite(delta).all():
        raise ValueError("invalid observations")
    return dict(
        elements=x.size,
        different=int(np.count_nonzero(delta)),
        unequal_rows=int((delta != 0).any(axis=1).sum()),
        max_abs=float(np.abs(delta).max()),
        rmse=float(np.sqrt(np.mean(delta**2))),
        min_cosine=float(np.min(np.sum(x * y, axis=1) / norm)),
    )


def matches_settings(config, mode):
    requested = settings(mode)
    if config == requested:
        return True
    if mode != "split":
        return False
    # The Ascend config parser can materialize these defaults in the
    # caller's nested dict. Reject all other switches or values.
    requested["additional_config"]["ascend_compilation_config"].update(
        enable_npugraph_ex=True,
        enable_static_kernel=False,
        enable_super_kernel=False,
        fuse_qknorm_rope=True,
        fuse_muls_add=True,
    )
    return config == requested


def validate_record(record, mode):
    if (
        record["mode"] != mode
        or not matches_settings(record["config"], mode)
        or record["enabled"] is not (mode != "split")
        or not record["card"].isdecimal()
    ):
        raise ValueError("wrong engine or effective override")
    weights = record["weights"]
    names = {f"model.layers.{i}.{p}" for i in range(36) for p in PACKED} | {"lm_head"}
    if set(weights) != names or not all(len(pair) == 4 and all(map(is_digest, pair)) for pair in weights.values()):
        raise ValueError("incomplete weight evidence")
    batches = record["batches"]
    if [len(b) for b in batches] != [3, 1, 1, 1]:
        raise ValueError("missing batched or serial inputs")
    if [t["prompt"] for t in batches[0]] != [b[0]["prompt"] for b in batches[1:]] or len(
        {t["prompt"] for t in batches[0]}
    ) != 3:
        raise ValueError("different serial prompts")
    for item in itertools.chain.from_iterable(batches):
        if (
            not is_digest(item["prompt"])
            or not 1 <= len(item["tokens"]) <= 24
            or any(type(t) is not int or not 0 <= t < 151936 for t in item["tokens"])
        ):
            raise ValueError("invalid generation record")
    if len(record["text"]) != 2 or any(
        len(t) != 3 or any(k not in s for k, s in zip(["Paris", "42", "北京"], t, strict=True)) for t in record["text"]
    ):
        raise ValueError("wrong completion")
    local = record["local"]
    if mode == "eager":
        if set(local) != {"residual", "codes", "scale", "gate", "codes_only", "scale_only"}:
            raise ValueError("missing first layer")
        for key, row in local.items():
            shape = {"scale": [24], "codes": [24, 4096], "residual": [24, 4096]}.get(key, [24, 24576])
            dtype = {"scale": "torch.float32", "codes": "torch.int8"}.get(key, "torch.bfloat16")
            if row["shape"] != shape or row["dtype"] != dtype or (row["different"] and row["left"] == row["right"]):
                raise ValueError("wrong local sample")
            if key in ("codes_only", "scale_only") and row["left"] != local["gate"]["left"]:
                raise ValueError("different projection baseline")
            if (
                math.prod(row["shape"]) != row["count"]
                or not 0 <= row["different"] <= row["count"]
                or not 0 <= row["rmse"] <= row["max_abs"] < math.inf
                or not all(is_digest(row[k]) for k in ("left", "right"))
                or (row["different"] == 0) != (row["max_abs"] == 0)
            ):
                raise ValueError("invalid first layer results")
    elif local:
        raise ValueError("unexpected eager probe")
    check_schedule(record, mode)


def check_schedule(r, mode):
    schedule = [[24], [1, 22, 22], [1, 1, 1], [1, 1], [1], [24], [1], [1], [22], [1], [1], [1], [22], [1], [1]]
    if r["steps"] != schedule or r["rows"] != list(map(len, schedule)):
        raise ValueError("unexpected mixed or serial schedule")
    hashes = r["hashes"]
    if len(hashes) != len(schedule) or any(len(h) != 2 or not all(map(is_digest, h)) for h in hashes):
        raise ValueError("incomplete tensor hashes")
    if mode == "eager":
        if r["calls"]:
            raise ValueError("unexpected graph replay")
    elif r["calls"] != {"4": 1, "2": 1, "1": 8}:
        raise ValueError("wrong replay histogram")


def extract_loads(root):
    for mode in MODES:
        lines = (root / f"{mode}.log").read_text(encoding="utf8").splitlines()
        loads = [line for line in lines if "OQ_SUMMARY " in line]
        if len(loads) != 1 or sum(line.startswith(f"CHECKED {mode} ") for line in lines) != 1:
            raise ValueError("missing or repeated probe log")
        pid = re.search(r"EngineCore pid=(\d+)", loads[0])
        if not pid or int(pid[1]) != json.loads((root / f"{mode}.json").read_bytes())["pid"]:
            raise ValueError("worker log mismatch")
        data = json.loads(loads[0].split("OQ_SUMMARY ", 1)[1])
        (root / f"{mode}-load.json").write_text(json.dumps(data, allow_nan=False))


def graph_inventory(data):
    """Read generated Python as syntax only, without importing the program."""
    import ast

    names = {
        "torch.ops.npu.npu_quant_matmul.default": "matmul",
        "torch.ops.npu.npu_dynamic_quant.default": "dynamic",
        "torch.ops.npu.npu_add_rms_norm_dynamic_quant.default": "fused",
        "torch.ops._C_ascend.npu_add_rms_norm_bias.default": "add_norm",
    }
    tree = ast.parse(data)
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = ast.unparse(node.func)
            if target in names:
                rows.append(dict(line=node.lineno, op=names[target]))
    return dict(sha256=hashlib.sha256(data).hexdigest(), sites=sorted(rows, key=lambda x: x["line"]))


def verify_inventory(inv, mode):
    expected_counts = (
        {"matmul": 144, "dynamic": 73, "add_norm": 1, "fused": 71}
        if mode == "graph"
        else {"matmul": 144, "dynamic": 144, "add_norm": 72, "fused": 0}
    )
    sites = inv["sites"]
    if not is_digest(inv["sha256"]) or not sites or mode not in ("graph", "split"):
        raise ValueError("invalid compile record")
    lines = [x["line"] for x in sites]
    if lines != sorted(set(lines)) or lines[0] < 1 or any(x["op"] not in expected_counts for x in sites):
        raise ValueError("invalid operator sites")
    for key, n in expected_counts.items():
        if sum(x["op"] == key for x in sites) != n:
            raise ValueError(f"unexpected {key} count")


def inspect_graphs(root):
    for mode in ("graph", "split"):
        cache = root / ("cache-" + mode) / "torch_compile_cache"
        files = list(cache.glob("*/rank_0_0/backbone/artifact_compile_range_1_2048_subgraph_0"))
        if len(files) != 1:
            raise ValueError("need a fresh, isolated A5 compile cache")
        data = graph_inventory(files[0].read_bytes())
        verify_inventory(data, mode)
        (root / f"{mode}-ops.json").write_text(json.dumps(data))


def records(root):
    result = {}
    for mode in MODES:
        record = json.loads((root / f"{mode}.json").read_bytes())
        validate_record(record, mode)
        if mode != "eager":
            verify_inventory(json.loads((root / f"{mode}-ops.json").read_bytes()), mode)
        load = json.loads((root / f"{mode}-load.json").read_bytes())
        if any(load.get(k) != v for k, v in expected("int8")[1].items()):
            raise ValueError("different load")
        if result:
            for k in ["weights", "batches", "card", "steps", "rows"]:
                if record[k] != result["eager"][k]:
                    raise ValueError(f"unmatched {k}")
        result[mode] = record
    if len({r["pid"] for r in result.values()}) != len(MODES) or result["graph"]["calls"] != result["split"]["calls"]:
        raise ValueError("engines or replays do not match")
    return result


def compare(root):
    runs = records(root)
    values = {}
    for mode, record in runs.items():
        with np.load(root / f"{mode}.npz", allow_pickle=False) as src:
            for j, (key, width) in enumerate((("hidden", 4096), ("scores", 151936))):
                matrix = src[key]
                if matrix.shape != (sum(record["rows"]), width):
                    raise ValueError("unexpected capture shape")
                batches = np.split(matrix, np.cumsum(record["rows"])[:-1])
                if [bf16_digest(b) for b in batches] != [h[j] for h in record["hashes"]]:
                    raise ValueError("score or hidden capture changed")
                values[mode, key] = batches
    results = []
    for a, b in itertools.combinations(MODES, 2):
        for key in ["hidden", "scores"]:
            x, y = values[a, key], values[b, key]
            for i, (left, right) in enumerate(zip(x, y, strict=True)):
                metrics = row_metrics(left, right)
                results.append(
                    dict(
                        left=a,
                        right=b,
                        kind=key,
                        call=i + 1,
                        rows=len(left),
                        argmax_equal=int(np.sum(left.argmax(1) == right.argmax(1))) if key == "scores" else None,
                        **metrics,
                    )
                )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--from-logs", action="store_true", help="Read a separate log per mode")
    args = p.parse_args()
    root = args.root
    if args.from_logs:
        extract_loads(root)
        inspect_graphs(root)
    write(root / "differences.csv", compare(root))
