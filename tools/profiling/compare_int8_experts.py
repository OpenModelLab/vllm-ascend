# SPDX-License-Identifier: Apache-2.0
"""Align EP2 routed rows by token and expert, then compare exact eager boundaries."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from tools.profiling.compare_int8_routes import validate_batch
from tools.profiling.compare_int8_startup import check_manifest, manifest_id
from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes
from tools.profiling.probe_int8_experts import SELECTED, VARIANTS, settings
from tools.profiling.run_int8_startup import check_cards

EXPERT_KEYS = ("x", "scale", "act", "act_scale", "down")


def bf16(x):
    """Round finite float32 values to BF16 nearest-even, represented as float32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def diff(x, y):
    if x.shape != y.shape or not x.size:
        raise ValueError("incompatible shapes")
    delta = x.astype(np.float64) - y
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite difference")
    return dict(
        count=x.size,
        different=int(np.count_nonzero(delta)),
        max_abs=float(abs(delta).max()),
        rmse=float(np.sqrt(np.mean(delta**2))),
    )


def align(hidden, ids, parts, group_type, experts=128):
    """Identify each dispatched row without using its downstream activations.

    Allow 0.0001 quantization steps for float32 scale arithmetic. Reject
    ambiguous or non-bijective matches before testing exact equality.
    """
    if (
        ids.ndim != 2
        or len(ids) != len(hidden)
        or ids.dtype.kind not in "iu"
        or len(parts) != 2
        or group_type not in (0, 1)
    ):
        raise ValueError("invalid dimensions or group type")
    if ids.min() < 0 or ids.max() >= 2 * experts or any(len(set(row)) != len(row) for row in ids):
        raise ValueError("invalid expert ids")
    ordered = {}
    seen = np.zeros(ids.shape, dtype=bool)
    stats = []
    for rank, part in enumerate(parts):
        groups = part["groups"].reshape(-1)
        if groups.size != experts or groups.dtype.kind not in "iu":
            raise ValueError("invalid expert groups")
        counts = np.diff(groups.astype(np.int64), prepend=0) if group_type == 0 else groups
        expected = np.bincount(ids.flatten().astype(np.int64), minlength=2 * experts).reshape(2, -1)[rank]
        if not np.array_equal(counts, expected):
            raise ValueError("expert counts mismatch")
        size = int(sum(map(int, expected)))
        rows = {}
        for k in EXPERT_KEYS:
            x = part[k]
            if k in ("scale", "act_scale"):
                x = x.reshape(-1)
            if len(x) < size or not np.isfinite(x[:size]).all():
                raise ValueError("missing or nonfinite active row")
            rows[k] = x[:size]
            if not rank:
                ordered[k] = np.empty((*ids.shape, *x.shape[1:]), dtype=x.dtype)
            elif x.shape[1:] != ordered[k].shape[2:] or x.dtype != ordered[k].dtype:
                raise ValueError("inconsistent routed tensors")
        if rows["x"].shape != (size, hidden.shape[1]) or (rows["scale"] <= 0).any():
            raise ValueError("bad dispatch input or scale")
        restored = rows["x"].astype(np.float64) * rows["scale"][:, None]
        start = 0
        worst = 0.0
        worst_units = 0.0
        for expert, count in enumerate(expected):
            if not count:
                continue
            tokens, slots = np.where(ids == rank * experts + expert)
            block = slice(start, start + count)
            candidates = hidden[tokens].astype(np.float64)
            norm = np.linalg.norm(candidates, axis=1)
            if not np.all(norm > 0):
                raise ValueError("invalid input norm")
            # A valid token must round to this row in every channel.
            residual = np.max(
                np.abs(candidates[None, :, :] / rows["scale"][block, None, None] - rows["x"][block, None, :]), axis=2
            )
            valid = residual <= 0.5001
            if not np.all(valid.sum(1) == 1) or not np.all(valid.sum(0) == 1):
                raise ValueError("ambiguous routed rows")
            best = valid.argmax(axis=1)
            worst_units = max(worst_units, float(residual.min(axis=1).max()))
            err = np.linalg.norm(restored[block] - candidates[best], axis=1) / norm[best]
            worst = max(worst, float(err.max()))
            indices = (tokens[best], slots[best])
            seen[indices] = True
            for key in rows:
                ordered[key][indices] = rows[key][block]
            start += count
        stats.append(dict(active=size, padding=len(part["x"]) - size, max_relative_l2=worst, max_steps=worst_units))
    if not seen.all():
        raise ValueError("missing routed slot")
    return ordered, stats


def records(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    check_manifest(manifest["online"], 14)
    check_manifest(manifest["offline"], 41)
    if (
        manifest["topologies"] != ["ep2"]
        or manifest["offline"]["source"] != manifest_id(manifest["online"])
        or not re.fullmatch("[a-f0-9]{64}", manifest["offline"]["description"])
    ):
        raise ValueError("invalid source pairing")
    cards = check_cards("ep2", ",".join(manifest["cards"]))
    layout = None
    workers = set()
    data = {}
    for mode in ("online", "offline"):
        run = json.loads((root / mode / "probe.json").read_bytes())
        config = settings(mode, "eager")
        config["worker_extension_cls"] = "tools.profiling.probe_int8_experts.ExpertAudit"
        if (
            run["mode"] != mode
            or run["cards"] != cards
            or run["config"] != config
            or run["stable"] != [270, 270]
            or len(run["audits"]) != 2
        ):
            raise ValueError("invalid EP2 engine")
        for rank, audit in enumerate(run["audits"]):
            owners = {
                f"language_model.model.layers.{i}.mlp.experts.routed_experts": list(range(128 * rank, 128 * (rank + 1)))
                for i in range(40)
            }
            if audit["rank"] != rank or audit["experts"] != owners or audit["captured"]:
                raise ValueError("unexpected workers or graph")
            check_projections(audit, expected_shapes("moe", 2, True), "int8")
        weights = [r["projections"] for r in run["audits"]]
        if layout is not None and layout != weights:
            raise ValueError("weights or scales changed")
        layout = weights
        if [(tuple(r["target"]), r["variant"]) for r in run["rows"]] != [(t, v) for t in SELECTED for v in VARIANTS]:
            raise ValueError("missing expert trials")
        pairs = set()
        for row in run["rows"]:
            validate_batch(row, "eager")
            pairs.add(tuple(x["pid"] for x in row["traces"]))
            v = row["variant"]
            if row["case"] != ("full_ag" if v == "full_ag" else "full") or len(row["snapshots"]) != 2:
                raise ValueError("wrong expert trial")
            for rank, m in enumerate(row["snapshots"]):
                ag = v == "full_ag"
                if (
                    m["route"] != ("AllGatherCommImpl" if ag else "MC2CommImpl")
                    or m["scheme"] != "AscendW8A8DynamicFusedMoEMethod"
                    or m["layer"] != "language_model.model.layers.0.mlp.experts.routed_experts"
                    or m["dtypes"]["used"] != ("torch.bfloat16" if ag else "torch.float32")
                    or m["dtypes"]["weights"] != "torch.float32"
                ):
                    raise ValueError("unexpected layer, route or dtype")
                if m["rank"] != rank or m["rounded"] != (v == "rounded") or m["group_type"] != int(v == "full_ag"):
                    raise ValueError("unexpected dispatch metadata")
            data[mode, row["target"][2], v] = row
        pids = {run["pid"], *next(iter(pairs))}
        if len(pairs) != 1 or len(pids) != 3 or workers & pids:
            raise ValueError("workers changed or reused")
        workers.update(pids)
    return data


def replicated(parts, key):
    x, y = [p[key] for p in parts]
    if x.dtype != y.dtype or not np.array_equal(x, y):
        raise ValueError(f"not replicated: {key}")
    return x


def digest(x):
    return dict(shape=list(x.shape), dtype=str(x.dtype), sha256=hashlib.sha256(x.tobytes()).hexdigest())


def canonical(parts, variant):
    ag = variant == "full_ag"

    def join(k):
        return np.concatenate([p[k] for p in parts])

    def gate(k):
        return replicated(parts, k) if ag else join(k)

    hidden = replicated(parts, "input")
    if hidden.shape != (32, 2048) or not np.array_equal(hidden, gate("local_x")):
        raise ValueError("unexpected TP split")
    ids, weights = gate("ids"), gate("weights")
    if ids.shape != (32, 8) or weights.shape != ids.shape or not np.isfinite(weights).all():
        raise ValueError("unexpected gate")
    x = dict(input=hidden, logits=replicated(parts, "logits"), ids=ids, weights=weights)
    expert, stats = align(hidden, ids, parts, int(ag))
    x.update(expert)
    if ag:
        for rank, p in enumerate(parts):
            if not np.array_equal(p["used"], bf16(weights) * (ids // 128 == rank)):
                raise ValueError("incorrect local weight mask")
        x["used"] = parts[0]["used"] + parts[1]["used"]
    else:
        x["used"] = join("used")
        if not np.array_equal(x["used"], bf16(weights) if variant == "rounded" else weights):
            raise ValueError("incorrect MC2 combine weights")

    def oracle(coeff):
        return bf16(np.sum(x["down"] * coeff[:, :, None], axis=1, dtype=np.float32))

    # Arithmetic probes, not assertions about the device implementation.
    peak = np.max(np.abs(hidden), axis=1, keepdims=True)
    direct = np.broadcast_to(peak / np.float32(127), ids.shape)
    reciprocal = np.broadcast_to(np.float32(1) / (np.float32(127) / peak), ids.shape)
    refs = dict(
        scale_direct=diff(x["scale"], direct),
        scale_reciprocal=diff(x["scale"], reciprocal),
        scale_direct_ulp=diff(x["scale"].view(np.int32), direct.view(np.int32)),
        same_token=diff(x["scale"], np.broadcast_to(x["scale"][:, :1], ids.shape)),
    )
    if ag:
        for rank, p in enumerate(parts):
            refs[f"partial{rank}"] = diff(p["combined"], oracle(p["used"]))
        total = bf16(parts[0]["combined"] + parts[1]["combined"])
    else:
        total = join("combined")
    x["combined_global"] = total
    x["ref_global_fp32"] = oracle(weights)
    x["ref_global_bf16"] = oracle(bf16(weights))
    refs["gate_only"] = diff(x["ref_global_fp32"], x["ref_global_bf16"])
    refs["gate_fp32"] = diff(total, x["ref_global_fp32"])
    refs["gate_bf16"] = diff(total, x["ref_global_bf16"])
    refs["gate_used"] = diff(total, oracle(x["used"]))
    # AG branches are partial until shared+routed is reduced. Keep
    # reconstructed branch sums distinct from actual model output.
    for k in ("finalized", "routed", "shared", "sum"):
        x[k + "_global"] = bf16(parts[0][k] + parts[1][k]) if ag else replicated(parts, k)
    for k in ("output", "next_input"):
        x[k] = replicated(parts, k)
    for rank, p in enumerate(parts):
        refs[f"local_add{rank}"] = diff(p["sum"], bf16(p["shared"] + p["routed"]))
        refs[f"local_routed{rank}"] = diff(p["routed"], p["finalized"])
    refs["sum_to_output"] = diff(x["sum_global"], x["output"])
    refs["branch_first"] = diff(bf16(x["routed_global"] + x["shared_global"]), x["output"])
    refs["combine_to_routed"] = diff(total, x["routed_global"])
    return x, stats, refs


def capture(root, key, row):
    mode, idx, variant = key
    parts = []
    for rank, meta in enumerate(row["snapshots"]):
        with np.load(root / mode / f"{idx}-{variant}-{rank}.npz", allow_pickle=False) as src:
            part = {k: src[k] for k in src.files}
        if {k: list(x.shape) for k, x in part.items()} != meta["shapes"] or set(part) != set(meta["dtypes"]):
            raise ValueError("snapshot metadata mismatch")
        for k, x in part.items():
            dtype = meta["dtypes"][k].removeprefix("torch.")
            if str(x.dtype) != ("float32" if dtype == "bfloat16" else dtype):
                raise ValueError("wrong snapshot dtype")
        parts.append(part)
    return canonical(parts, variant)


def measure(root):
    data = records(root)
    samples = {}
    comparisons = []
    for target in SELECTED:
        i = target[2]
        values = {}
        for mode in ("online", "offline"):
            for v in VARIANTS:
                key = mode, i, v
                x, stats, refs = capture(root, key, data[key])
                samples[f"{mode}-{i}-{v}"] = dict(
                    alignment=stats, digests={k: digest(t) for k, t in x.items()}, checks=refs
                )
                values[mode, v] = x

        def compare(left, right, values=values, i=i):
            a, b = values[left], values[right]
            if a.keys() != b.keys():
                raise ValueError("different capture boundaries")
            comparisons.append(
                dict(index=i, left="-".join(left), right="-".join(right), metrics={k: diff(a[k], b[k]) for k in a})
            )

        for mode in ("online", "offline"):
            for left, right in [("full", "full_ag"), ("full", "rounded"), ("rounded", "full_ag")]:
                compare((mode, left), (mode, right))
        for v in VARIANTS:
            compare(("online", v), ("offline", v))
    return dict(samples=samples, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root
    result = measure(folder)
    with (folder / "metrics.json").open("x") as dest:
        json.dump(result, dest, allow_nan=False)
