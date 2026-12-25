# SPDX-License-Identifier: Apache-2.0
"""Compare loaded GLM HiF8 weights, paired inference and optional BF16 reconstruction."""

import argparse
import json
from pathlib import Path

from tools.profiling.compare_glm5_arithmetic import layout
from tools.profiling.compare_glm5_drift import check_hash, scores
from tools.profiling.compare_glm5_hif8 import benchmark_rows, check_reference, check_runs
from tools.profiling.export_glm5_hif8 import INDEX, TARGETS, TOTAL


def check_inventory(metadata, hashes):
    if (
        metadata["shards"] != 120
        or metadata["total"] != TOTAL
        or metadata["projections"] != TARGETS
        or not TOTAL < metadata["file_bytes"] < TOTAL + 128 * 1024**2
        or metadata["config.json"] != hashes["config.json"]
        or metadata[INDEX] == hashes[INDEX]
    ):
        raise ValueError("Unexpected GLM offline inventory")
    for key in ("config.json", INDEX, "quant_model_description.json"):
        check_hash(metadata[key])


def rank_digests(rank, source, world=8):
    if rank["source"] != source:
        raise ValueError("Wrong GLM source")
    expected = layout(True, world)
    digests = {}
    for row in rank["rows"]:
        name, key = row["name"], row["key"]
        expert = key != "weight"
        if source == "offline":
            adapter = "AscendFusedMoEMethod" if expert else "AscendLinearMethod"
        else:
            adapter = "AscendOnlineHiF8MoEMethod" if expert else "AscendOnlineHiF8LinearMethod"
        scheme = "AscendW8A8HIF8FusedMoEMethod" if expert else "AscendW8A8HIF8LinearMethod"
        if (
            row["adapter"] != adapter
            or row["scheme"] != scheme
            or row["activation"] != "dynamic_pertensor"
            or row["maximum"] != 16.0
            or expected.pop((name, key), None) is None
        ):
            raise ValueError(f"Unexpected HiF8 dispatch at {name}.{key}")
        check_hash(row["digest"])
        digests[name + "." + key] = row["digest"]
    if expected:
        raise ValueError("Missing HiF8 projections")
    return digests


def compare_weights(offline, online, anchor=None, world=8):
    if world not in (4, 8) or (anchor is not None and world != 8):
        raise ValueError("Reference reconstruction requires eight ranks")
    if offline["cards"] != online["cards"]:
        raise ValueError("Different card order")
    if offline["hashes"] != online["hashes"] or "checkpoint" in online:
        raise ValueError("Different source metadata or unexpected online checkpoint")
    check_inventory(offline["checkpoint"], offline["hashes"])
    if anchor is not None:
        if (
            anchor["hashes"] != online["hashes"]
            or anchor["source"] != "online"
            or any(check_reference(anchor["checks"]).values())
        ):
            raise ValueError("Invalid BF16 reconstruction")
    layers = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": str(i) for i in range(3, 45)}
    owners = {k: [] for k in layers}
    mismatches = []
    reconstructed = []
    count = 0
    for i, (a, b) in enumerate(zip(offline["ranks"], online["ranks"], strict=True)):
        if i >= world or a["rank"] != i or b["rank"] != i:
            raise ValueError("Misaligned GLM ranks")
        if a["placement"] != b["placement"] or set(a["placement"]) != set(layers):
            raise ValueError("Different GLM expert placement")
        for name, ids in a["placement"].items():
            if len(ids) != 288 // world or (
                anchor is not None and anchor["checks"][i]["placement"][layers[name]] != ids
            ):
                raise ValueError("Mismatched local experts")
            owners[name].extend(ids)
        left = rank_digests(a, "offline", world)
        right = rank_digests(b, "online", world)
        for name in sorted(left):
            if left[name] != right[name]:
                mismatches.append([i, name])
            if anchor is not None and right[name] != anchor["checks"][i]["checks"][name]["reference"]:
                reconstructed.append([i, name])
            count += 1
    if count != 174 * world or any(sorted(ids) != list(range(288)) for ids in owners.values()):
        raise ValueError("Incomplete TP or EP coverage")
    return dict(
        projections=count, different=mismatches, reference_differences=reconstructed if anchor is not None else None
    )


def public_pair(offline, online, anchor=None):
    world = len(offline["cards"])
    for src, run in (("offline", offline), ("online", online)):
        check_runs(run, src, world)
    return dict(
        weights=compare_weights(offline, online, anchor, world),
        benchmark=benchmark_rows(offline, online, "offline"),
    )


def analyze(offline, online, anchor=None):
    result = public_pair(offline, online, anchor)
    a, b = [r["gpqa"] for r in offline["runs"]]
    c, d = [r["gpqa"] for r in online["runs"]]
    result["gpqa"] = dict(primary=scores(a, c), repeat=scores(b, d), offline=scores(a, b), online=scores(c, d))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("offline", type=Path)
    p.add_argument("online", type=Path)
    p.add_argument("--anchor", type=Path, help="Online --reference run from the same BF16 checkpoint")
    args = p.parse_args()
    report = analyze(
        json.loads(args.offline.read_bytes()),
        json.loads(args.online.read_bytes()),
        json.loads(args.anchor.read_bytes()) if args.anchor else None,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["weights"]["different"] or report["weights"]["reference_differences"]:
        raise SystemExit("HiF8 projection mismatch")
