# SPDX-License-Identifier: Apache-2.0
"""Compare matched TP2 or EP2 Qwen3.5 block FP8 graph trials offline."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

from tools.profiling.compare_mxfp8_tiny import answer_metrics, check_answers
from tools.profiling.probe_mxfp8_capacity import service

# Qwen3.5-35B-A3B-FP8 language model header inventory, also used in the TP1 audit.
INVENTORY = "db8a9439e54d19323116d48c0f38e2ff0b39eeda6d85ca694d737d3da418bb98"


def expected_shapes(name, ep):
    """Return local (expert axes, K, N) after the MXFP8 transpose."""
    if name.endswith(".experts"):
        count, intermediate = (128, 512) if ep else (256, 256)
        return {
            name + ".routed_experts.w13_weight": [count, 2048, intermediate * 2],
            name + ".routed_experts.w2_weight": [count, intermediate, 2048],
        }
    shape = {
        "in_proj_qkvz": [2048, 6144],
        "out_proj": [2048, 2048],
        "qkv_proj": [2048, 4608],
        "o_proj": [2048, 2048],
        "gate_up_proj": [2048, 512],
        "down_proj": [256, 2048],
    }[name.split(".")[-1]]
    return {name + ".weight": shape}


def validate_rank(r, rank, ep, explicit, inventory):
    if (r["rank"], r["tp_rank"], r["tp_size"], r["ep_rank"], r["ep_size"]) != (
        rank,
        rank,
        2,
        rank if ep else 0,
        2 if ep else 1,
    ):
        raise ValueError("Unexpected distributed topology")
    if r["online"] or r["captured"] != [1, 2, 4, 8] or r["peak"] <= 0:
        raise ValueError("Unexpected floating layer, capture sizes or peak")
    if (r["ordered_keys"], r["ordered_pairs"]) != ((64196, 31745) if explicit else (0, 0)):
        raise ValueError("Unexpected strict loader counts")
    targets = {name: ["existing_repack", "mxfp8", None] for name in inventory} if explicit else {}
    if r["targets"] != targets or r["rows"].keys() != inventory.keys():
        raise ValueError("Wrong layer coverage")
    expected = {}
    for name, size in inventory.items():
        kind = "moe" if name.endswith(".experts") else "linear"
        shapes = expected_shapes(name, ep)
        local = sum(math.prod(shape) for shape in shapes.values())
        if local * 2 != size or r["rows"][name] != dict(
            kind=kind, source=local, converted=local, native=False, mx=True
        ):
            raise ValueError(f"Unexpected conversion count for {name}")
        for k, shape in shapes.items():
            *axes, width, n = shape
            expected[k] = ["torch.float8_e4m3fn", shape]
            expected[k + "_scale"] = ["torch.uint8", [*axes, width // 64, n, 2]]
            if axes:
                # Retired FP32 source scales remain registered for reload.
                expected[k + "_scale_inv"] = ["torch.float32", [*axes, n // 128, width // 128]]
    if r["digests"].keys() != expected.keys():
        raise ValueError("Missing or extra FP8 parameter")
    for k, (dtype, shape, sha) in r["digests"].items():
        if [dtype, shape] != expected[k] or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"Unexpected layout or digest for {k}")


def validate(record, mode):
    cfg = record["config"]
    ep = cfg["enable_expert_parallel"]
    explicit = mode == "explicit"
    expected = service("moe", "regular", graph=True)
    expected.update(
        max_model_len=8192,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        tensor_parallel_size=2,
        enable_expert_parallel=ep,
        logprobs_mode="raw_logits",
    )
    expected["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8]
    if explicit:
        expected["load_format"] = "ascend_online"
        expected["quantization_config"] = dict(
            linear="mxfp8",
            moe="mxfp8",
            ignore=[
                "visual.*",
                "*.gate",
                "*.shared_expert_gate",
                "*.conv1d",
                "*.in_proj_ba",
                "*.in_proj_a",
                "*.in_proj_b",
            ],
        )
    if type(ep) is not bool or cfg != expected or record["mode"] != mode:
        raise ValueError("Wrong service or mode")
    cards = record["cards"]
    if len(cards) != 2 or any(type(i) is not int or i < 0 for i in cards) or cards[0] >= cards[1]:
        raise ValueError("Expected two distinct cards")
    if hashlib.sha256(json.dumps(record["inventory"], sort_keys=True).encode()).hexdigest() != INVENTORY:
        raise ValueError("Unexpected checkpoint inventory")
    if len(record["ranks"]) != 2 or len(record["calls"]) != 2 or record["calls"][0] != record["calls"][1]:
        raise ValueError("Incomplete ranks or inconsistent replay counts")
    for i, r in enumerate(record["ranks"]):
        validate_rank(r, i, ep, explicit, record["inventory"]["elements"])
    check_answers(dict(record, audit=record["ranks"][0], calls=record["calls"][0]))
    if set(record["bench"]) != {"1", "8"}:
        raise ValueError("Missing benchmark")
    for samples in record["bench"].values():
        if len(samples) != 9 or not all(
            type(s["seconds"]) in (float, int)
            and math.isfinite(s["seconds"])
            and s["seconds"] > 0
            and re.fullmatch("[0-9a-f]{64}", s["tokens"])
            for s in samples
        ):
            raise ValueError("Invalid timing samples")


def verify_reference(record, reference):
    """Bind both rank maps to quantize-first, shard-second results."""
    layout = "ep" if record["config"]["enable_expert_parallel"] else "tp"
    if set(reference) != {"tp", "ep"} or len(reference[layout]) != 2:
        raise ValueError("Incomplete independent reference")
    for rank, expected in zip(record["ranks"], reference[layout], strict=True):
        actual = {name: digest for name, (_, _, digest) in rank["digests"].items()}
        if expected != actual:
            names = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
            raise ValueError(
                f"Independent {layout} mismatch on rank {rank['rank']} for {len(names)} tensors: {names[:2]}"
            )


def compare(default, explicit, reference=None):

    validate(default, "default")
    validate(explicit, "explicit")
    ep = default["config"]["enable_expert_parallel"]
    if default["cards"] != explicit["cards"] or ep != explicit["config"]["enable_expert_parallel"]:
        raise ValueError("Unmatched devices or EP configuration")
    for i, (a, b) in enumerate(zip(default["ranks"], explicit["ranks"], strict=True)):
        if a["digests"] != b["digests"]:
            raise ValueError(f"Rank {i} parameters changed")
    if reference is not None:
        verify_reference(default, reference)
    result = []
    for r in (default, explicit):
        stats = answer_metrics(default, r)
        for batch in ("1", "8"):
            samples = r["bench"][batch]
            control = default["bench"][batch]
            times = [s["seconds"] for s in samples[2:]]
            t = median(times)
            baseline = median(s["seconds"] for s in control[2:])
            digests = {s["tokens"] for s in samples + control}
            result.append(
                dict(
                    topology="EP2" if ep else "TP2",
                    mode=r["mode"],
                    cards="+".join(map(str, r["cards"])),
                    batch=int(batch),
                    pairs_per_rank=r["ranks"][0]["ordered_pairs"],
                    converted=sum(row["converted"] for rank in r["ranks"] for row in rank["rows"].values()),
                    independent=reference is not None,
                    parameters=sum(len(rank["digests"]) for rank in r["ranks"]),
                    peak_gib_max=round(max(rank["peak"] for rank in r["ranks"]) / 2**30, 4),
                    replays_per_rank=sum(r["calls"][0].values()),
                    **stats,
                    benchmark_digests=len(digests),
                    median_tps=round(int(batch) * 128 / t, 3),
                    ratio_pct=round(100 * baseline / t, 3),
                    mad_pct=round(100 * median(abs(x - t) for x in times) / t, 3),
                )
            )
    return result


def compare_choices(tp, ep):
    """Explain equal totals by retaining changed answers and tied top scores."""
    for record, use_ep in ((tp, False), (ep, True)):
        validate(record, "explicit")
        if record["config"]["enable_expert_parallel"] != use_ep or record["cards"] != tp["cards"]:
            raise ValueError("Expected matched explicit TP2 then EP2")
    rows = []
    for index, (a, b, gold) in enumerate(
        zip(tp["gpqa"]["scores"], ep["gpqa"]["scores"], tp["gpqa"]["gold"], strict=True), 1
    ):
        x, y = a.index(max(a)), b.index(max(b))
        rows.append(
            dict(
                question=index,
                gold=gold,
                tp=x,
                ep=y,
                tp_tied=a.count(max(a)) > 1,
                ep_tied=b.count(max(b)) > 1,
                changed=x != y,
                correct_delta=int(y == gold) - int(x == gold),
                changed_scores=sum(i != j for i, j in zip(a, b, strict=True)),
                max_delta=max(abs(i - j) for i, j in zip(a, b, strict=True)),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", nargs="+", type=Path, help="Default, explicit. One pair per topology.")
    p.add_argument("--reference", type=Path)
    p.add_argument("--choices", type=Path, help="Write cross-topology choice details for TP2 then EP2 pairs")
    args = p.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    if len(args.pairs) % 2:
        p.error("Supply both members of each pair")
    records = [json.loads(f.read_text(encoding="utf-8")) for f in args.pairs]
    rows = []
    for i in range(0, len(records), 2):
        rows.extend(compare(records[i], records[i + 1], reference=reference))
    if args.choices:
        if len(records) != 4:
            p.error("--choices requires a TP2 pair followed by an EP2 pair")
        choices = compare_choices(records[1], records[3])
        with args.choices.open("x", encoding="utf-8", newline="") as f:
            details = csv.DictWriter(f, fieldnames=list(choices[0]), lineterminator="\n")
            details.writeheader()
            details.writerows(choices)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
