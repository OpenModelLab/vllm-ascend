# SPDX-License-Identifier: Apache-2.0
"""Check GLM-5.3-Flash TP4/EP4 block FP8 trials against a separate reconstruction."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from tools.profiling.compare_glm5_arithmetic import validate_answers


def layout():
    shapes = {}
    for i in range(45):
        prefix = f"language_model.model.layers.{i}."
        if i % 4 == 3:
            attn = prefix + "self_attn."
            shapes[attn + "fused_qkv_a_proj.weight"] = [4096, 2048]
            shapes[attn + "q_b_proj.weight"] = [1536, 4096]
            shapes[attn + "o_proj.weight"] = [4096, 4096]
        width = 3072 if i < 3 else 512
        mlp = prefix + ("mlp." if i < 3 else "mlp.shared_experts.")
        shapes[mlp + "gate_up_proj.weight"] = [4096, 2 * width]
        shapes[mlp + "down_proj.weight"] = [width, 4096]
        if i >= 3:
            name = prefix + "mlp.experts.routed_experts."
            shapes[name + "w13_weight"] = [72, 4096, 4096]
            shapes[name + "w2_weight"] = [72, 2048, 4096]
    return shapes


def expected():
    inventory = {}
    layers = {}
    for key, shape in layout().items():
        *axes, k, n = shape
        inventory[key] = ["torch.float8_e4m3fn", shape]
        inventory[key + "_scale"] = ["torch.uint8", [*axes, k // 64, n, 2]]
        name = key.rsplit(".", 1)[0]
        if axes:
            inventory[key + "_scale_inv"] = ["torch.float32", [*axes, n // 128, k // 128]]
            name = name.removesuffix(".routed_experts")
        row = layers.setdefault(
            name, dict(kind="moe" if axes else "linear", source=0, converted=0, native=False, mx=True)
        )
        row["source"] += math.prod(shape)
        row["converted"] += math.prod(shape)
    return inventory, layers


def check_rank(r, rank, ordered):
    if (r["rank"], r["tp_rank"], r["ep_rank"], r["tp_size"], r["ep_size"]) != (rank, rank, rank, 4, 4):
        raise ValueError("Unexpected TP4/EP4 rank")
    inventory, layers = expected()
    if r["rows"] != layers or r["online"] or not 0 < r["peak"] < 96 * 2**30:
        raise ValueError("Missing or repeated conversion, extra online layers or invalid peak")
    counts = (76108, 37338) if ordered else (0, 0)
    if (r["ordered_keys"], r["ordered_pairs"]) != counts:
        raise ValueError("Inconsistent GLM block pair count")
    targets = {key: ["existing_repack", "mxfp8", None] for key in layers if ".mlp." in key}
    if r["targets"] != (targets if ordered else {}):
        raise ValueError("Unexpected online recipe targets")
    if r["digests"].keys() != inventory.keys():
        raise ValueError("Incomplete parameter set")
    for key, (dtype, shape, digest) in r["digests"].items():
        if [dtype, shape] != inventory[key] or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Bad layout or digest for {key}")


def validate_metadata(record, mode, *, benchmark=None, gpqa=False):
    ordered = mode == "ordered"
    cards = record["cards"]
    if (
        record["mode"] != mode
        or len(cards) != 4
        or cards != sorted(set(cards))
        or any(type(i) is not int or i < 0 for i in cards)
        or len(record["ranks"]) != 4
    ):
        raise ValueError("Invalid trial metadata")
    config = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        logprobs_mode="raw_logits",
        safetensors_load_strategy="lazy",
    )
    if ordered:
        config.update(
            load_format="ascend_online",
            quantization_config=dict(linear="mxfp8", moe="mxfp8", ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
        )
    if benchmark is not None:
        if benchmark not in ("eager", "graph"):
            raise ValueError("Invalid benchmark execution mode")
        config.update(enforce_eager=benchmark == "eager", max_num_seqs=8, disable_log_stats=False)
        if benchmark == "graph":
            config["compilation_config"] = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8])
    if gpqa:
        config.update(max_model_len=4096, max_num_batched_tokens=4096)
    if record["config"] != config:
        raise ValueError("Service configuration mismatch")
    if set(record["hashes"]) != {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "chat_template.jinja",
        "tokenizer_config.json",
    } or not all(re.fullmatch("[a-f0-9]{64}", h) for h in record["hashes"].values()):
        raise ValueError("Missing checkpoint hashes")
    for i, r in enumerate(record["ranks"]):
        check_rank(r, i, ordered)


def validate(record, mode, *, benchmark=None, gpqa=False):
    validate_metadata(record, mode, benchmark=benchmark, gpqa=gpqa)
    if not 0 < record["ready"] < math.inf:
        raise ValueError("Invalid trial metadata")
    if not gpqa:
        validate_answers(record)


def compare(default, ordered, reference, *, benchmark=None):
    validate(default, "default", benchmark=benchmark)
    validate(ordered, "ordered", benchmark=benchmark)
    if default["hashes"] != ordered["hashes"] or reference["pairs"] != 36467 or len(reference["ranks"]) != 4:
        raise ValueError("Missing reference or mismatched checkpoints")
    for name in ("config.json", "model.safetensors.index.json"):
        if reference["hashes"][name] != ordered["hashes"][name]:
            raise ValueError("Different reference metadata")
    raw = list(zip(default["raw"], ordered["raw"], strict=True))
    answers = list(zip(default["answers"], ordered["answers"], strict=True))
    if not all(a["inputs"] == b["inputs"] for a, b in raw + answers):
        raise ValueError("Different inputs")
    deltas = [abs(x - y) for a, b in answers for x, y in zip(a["scores"], b["scores"], strict=True)]
    stats = dict(
        same_continuations=sum(a["ids"] == b["ids"] for a, b in raw),
        same_digits=sum(a["token"] == b["token"] for a, b in answers),
        changed_logits=sum(x != 0 for x in deltas),
        max_abs_delta=max(deltas),
    )
    rows = []
    for rank, (a, b, ref) in enumerate(zip(default["ranks"], ordered["ranks"], reference["ranks"], strict=True)):
        if a["digests"] != b["digests"]:
            raise ValueError(f"Rank {rank} changed weights or scales")
        observed = {k: v[2] for k, v in b["digests"].items()}
        if observed != ref:
            bad = sorted(k for k in observed.keys() | ref.keys() if observed.get(k) != ref.get(k))
            raise ValueError(f"Rank {rank} differs from reference on {len(bad)} tensors: {bad[:2]}")
        for trial, r in ((default, a), (ordered, b)):
            rows.append(
                dict(
                    mode=trial["mode"],
                    rank=rank,
                    card=trial["cards"][rank],
                    modules=len(r["rows"]),
                    parameters=len(observed),
                    targets=len(r["targets"]),
                    ordered_pairs=r["ordered_pairs"],
                    converted=sum(row["converted"] for row in r["rows"].values()),
                    load_peak_gib=round(r["peak"] / 2**30, 4),
                    ready_seconds=round(trial["ready"], 3),
                    correct110=sum(row["token"] == trial["labels"][row["expected"]] for row in trial["answers"]),
                    **stats,
                )
            )
    return rows


def timing(log, ordered):
    """Rank-local model load excludes KV allocation and generation."""
    pattern = r"Worker_TP(\d+)_EP(\d+).*?Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds"
    events = re.findall(pattern, log)
    if sorted((int(tp), int(ep)) for tp, ep, _, _ in events) != [(i, i) for i in range(4)]:
        raise ValueError("Missing or repeated timing rank")
    times = [float(seconds) for _, _, _, seconds in sorted(events)]
    if not all(0 < t < math.inf for t in times) or not all(0 < float(size) < 96 for _, _, size, _ in events):
        raise ValueError("Invalid model load measurements")
    summaries = [json.loads(line.split("OQ_SUMMARY ", 1)[1]) for line in log.splitlines() if "OQ_SUMMARY " in line]
    if sorted(row["rank"] for row in summaries) != (list(range(4)) if ordered else []):
        raise ValueError("Missing or extra online summaries")
    for row in summaries:
        if (
            row["status"] != "ok"
            or row["phase"] != "load"
            or row["existing_repack"] != 132
            or row["targets"] != 132
            or row["converted"]
            or row["failed"]
            or row["stats_errors"]
        ):
            raise ValueError("Unexpected online conversion summary")
    return times


def cache(text):
    rows = [tuple(map(int, row.split())) for row in text.splitlines()]
    if len(rows) != 62 or not all(0 <= res <= size + 4095 and size > 0 for res, size in rows):
        raise ValueError("Invalid resident byte counters")
    return sum(res for res, _ in rows) / sum(size for _, size in rows)


def startup(prefix, default, ordered):
    rows = []
    for trial in (default, ordered):
        mode = trial["mode"]
        stem = prefix.parent / (prefix.name + "-" + mode)
        run = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        if (
            any(run[k] != trial[k] for k in ("mode", "config", "hashes"))
            or not 0 < run["ready"] < math.inf
            or run["ids"] != trial["raw"][0]["ids"]
            or len(set(run["cards"])) != 4
            or len(run["cards"]) != 4
        ):
            raise ValueError("Startup trial does not match the audited configuration")
        times = timing(stem.with_suffix(".log").read_text(encoding="utf-8"), mode == "ordered")
        fraction = cache(stem.with_name(stem.name + "-cache.log").read_text(encoding="utf-8"))
        rows.append(
            dict(
                mode=mode,
                cards="+".join(map(str, run["cards"])),
                resident_pct=round(100 * fraction, 4),
                **{f"rank{i}": s for i, s in enumerate(times)},
                slowest_s=max(times),
                ready_s=round(run["ready"], 3),
            )
        )
    if rows[0]["cards"] != rows[1]["cards"]:
        raise ValueError("Different startup devices")
    for r in rows:
        r["load_delta_pct"] = round(100 * (r["slowest_s"] / rows[0]["slowest_s"] - 1), 3)
    return rows


def arrival_rows(default, ordered, fixed):
    """Classify score vectors by replaying the same prompts singly and in pairs."""
    if fixed[0]["cards"] != fixed[1]["cards"] or len(set(fixed[0]["cards"])) != 4 or len(fixed[0]["cards"]) != 4:
        raise ValueError("Unmatched batch audit devices")
    for original, trial in zip((default, ordered), fixed, strict=True):
        if any(original[k] != trial[k] for k in ("mode", "config", "hashes")) or set(trial["runs"]) != {
            "single",
            "paired",
            "repeat",
        }:
            raise ValueError("Mismatched arrival trial")
        for data in trial["runs"].values():
            validate_answers(data)
            for part in ("raw", "answers"):
                if any(a["inputs"] != b["inputs"] for a, b in zip(original[part], data[part], strict=True)):
                    raise ValueError("Batch audit inputs changed")

    def classify(x, one, two):
        if x == one == two:
            return "both"
        if x == one:
            return "single"
        return "paired" if x == two else "neither"

    rows = []
    for i, (x, y) in enumerate(zip(default["answers"], ordered["answers"], strict=True)):
        row = dict(
            index=i + 1,
            group=i // 2 + 1,
            question=x["question"],
            target=x["expected"],
            free_changed=x["scores"] != y["scores"],
        )
        for original, trial in zip((x, y), fixed, strict=True):
            mode = trial["mode"]
            a, b, c = [trial["runs"][key]["answers"][i] for key in ("single", "paired", "repeat")]
            row[mode + "_match"] = classify(original["scores"], a["scores"], b["scores"])
            row[mode + "_repeat_changed"] = b != c
            row[mode + "_batch_changed"] = a["scores"] != b["scores"]
        for key in ("single", "paired", "repeat"):
            a, b = [r["runs"][key]["answers"][i] for r in fixed]
            row[key + "_changed"] = a["scores"] != b["scores"]
            row[key + "_max_delta"] = max(abs(u - v) for u, v in zip(a["scores"], b["scores"], strict=True))
            row[key + "_both_correct"] = a["token"] == b["token"] == default["labels"][x["expected"]]
        rows.append(row)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("default", "ordered", "reference"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--arrivals", type=Path, nargs=2, metavar=("DEFAULT", "ORDERED"))
    group.add_argument(
        "--startup-prefix", type=Path, help="Report production worker timings after validating both full captures"
    )
    args = p.parse_args()
    trials = [json.loads(f.read_text(encoding="utf-8")) for f in (args.default, args.ordered, args.reference)]
    rows = compare(*trials)
    if args.startup_prefix:
        rows = startup(args.startup_prefix, *trials[:2])
    if args.arrivals:
        rows = arrival_rows(*trials[:2], [json.loads(path.read_text(encoding="utf-8")) for path in args.arrivals])
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
