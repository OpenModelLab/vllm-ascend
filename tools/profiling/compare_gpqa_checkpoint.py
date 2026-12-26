# SPDX-License-Identifier: Apache-2.0
"""Compare full GPQA shards from two Qwen3-8B loading paths. No raw examples in the output."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling.compare_gpqa_quantized import HEADS, lengths, paired
from tools.profiling.compare_gpqa_thought import VARIANTS, decision, summarize, validate_shards
from tools.profiling.compare_joint_head_gpqa import is_hash
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_gpqa_checkpoint import OPTIONS, config_for
from tools.profiling.eval_joint_head_gpqa import signature


def weights(audit, scheme, mode):
    shapes = expected_shapes("dense", 1, False)
    shapes["lm_head"] = [N, K]
    rows = audit["rows"]
    if set(rows) != set(shapes) | {"model.embed_tokens"} or audit["rank"] != 0:
        raise ValueError("wrong target coverage")
    embed = rows["model.embed_tokens"]
    if (
        embed["dtype"] != "torch.bfloat16"
        or embed["scale"] is not None
        or not is_hash(embed["weight"])
        or embed["shape"] != [N, K]
    ):
        raise ValueError("invalid input embedding")
    linear = "AscendOnlineInt8LinearMethod" if scheme == "int8" else "AscendOnlineLinearMethod"
    head = HEADS[scheme]
    if mode == "offline":
        linear = "AscendLinearMethod"
        head = "AscendEmbeddingMethod" if scheme == "int8" else linear
    inner = next(iter(expected(scheme)[1]["schemes"]))
    digests = {}
    for name, (n, k) in shapes.items():
        row = rows[name]
        if row["inner"] != inner or row["method"] != (head if name == "lm_head" else linear):
            raise ValueError(f"unexpected scheme for {name}")
        dims = row["shape"]
        if dims != [k, n] or math.prod(row["scale_shape"]) != (n if scheme == "int8" else n * k // 32):
            raise ValueError(f"unexpected layout for {name}")
        dtypes = ("torch.int8", "torch.bfloat16") if scheme == "int8" else ("torch.float8_e4m3fn", "torch.uint8")
        if (row["dtype"], row["scale_dtype"]) != dtypes:
            raise ValueError(f"unexpected dtype for {name}")
        values = dict(weight=row["weight"], weight_scale=row["scale"])
        if scheme == "int8":
            values.update(weight_offset=row["weight_offset"], weight_scale_fp32=row["weight_scale_fp32"])
        if not all(is_hash(v) for v in values.values()):
            raise ValueError("invalid tensor digest")
        digests[name] = values
    return dict(
        embedding=embed["weight"],
        layers=digests,
        layout=signature({name: {k: v for k, v in rows[name].items() if k != "method"} for name in shapes}),
    )


def perf_summary(samples):
    if [s["batch"] for s in samples] != [1, 8]:
        raise ValueError("unexpected batches")
    for s in samples:
        times = s["elapsed"]
        if (
            len(times) != 7
            or any(not math.isfinite(t) or t <= 0 for t in times)
            or (s["input_len"], s["output_len"]) != (128, 64)
            or not is_hash(s["token_digest"])
            or not math.isclose(s["median_tps"], s["batch"] * 64 / median(times))
        ):
            raise ValueError("invalid performance sample")
    return [{key: s[key] for key in ("batch", "elapsed", "token_digest", "median_tps")} for s in samples]


def budget_counts(rows):
    """Retrospective budget check. Do not estimate accuracy for a shorter rerun."""
    result = {}
    for context, limit in ((8448, 8192), (12288, 8192), (40960, 8192), (40960, 16384), (40960, 32768)):
        counts = dict(
            context=context, output=limit, over_context=0, over_output=0, over_either=0, late_boundary=0, late_correct=0
        )
        for r in rows:
            m = r["meta"]
            room = context - len(r["prompt"])
            counts["over_context"] += m["size"] > room
            counts["over_output"] += m["size"] > limit
            counts["over_either"] += m["size"] > min(room, limit)
            if "cue_scores" in r and m["thought"] > min(room, limit):
                counts["late_boundary"] += 1
                counts["late_correct"] += decision(r["cue_scores"])[0] == r["gold"]
        result[f"{context}/{limit}"] = counts
    return result


def collect(shards, scheme, mode):
    rows = validate_shards(shards)
    if len(shards) != 2:
        raise ValueError("expected two shards")
    runs = []
    tensors = []
    for s in sorted(shards, key=lambda x: x["part"]):
        if (
            s["scheme"] != scheme
            or s["mode"] != mode
            or s["options"] != OPTIONS
            or s["config"] != config_for(scheme, mode)
        ):
            raise ValueError("unexpected evaluation settings")
        if not s["card"].isdecimal() or s["stable"] != 145 or not math.isfinite(s["seconds"]) or s["seconds"] <= 0:
            raise ValueError("invalid worker state")
        sizes = set(s["config"]["compilation_config"]["cudagraph_capture_sizes"])
        if not s["replay"] or any(int(b) not in sizes or n < 1 for b, n in s["replay"].items()):
            raise ValueError("missing or invalid graph replay")
        audit = s["audit"]
        tensors.append(weights(audit, scheme, mode))
        runs.append(
            dict(
                part=s["part"],
                card=s["card"],
                device=audit["device"],
                seconds=s["seconds"],
                stable=s["stable"],
                replay=s["replay"],
                captured=audit["captured"],
                head=audit["rows"]["lm_head"]["method"],
                total=audit["total"],
                tokens=lengths(s["rows"])["tokens"],
                perf=perf_summary(s["perf"]),
            )
        )
    if tensors[0] != tensors[1]:
        raise ValueError("non-repeatable parameter bytes")
    for r in rows:
        m = r["meta"]
        good = m["finish"] == "stop" and m["closed"]
        if (
            not is_hash(r["output_hash"])
            or signature(r["prefix"]) != r["prefix_hash"]
            or len(r["prefix"]) != (m["thought"] if good else 0)
            or m["finish"] == "length"
            and m["size"] != 32768
        ):
            raise ValueError("invalid generation record")
    summary = summarize(rows)
    del summary["sizes"]
    return rows, dict(
        summary=summary,
        budgets=budget_counts(rows),
        lengths=lengths(rows),
        runs=runs,
        weights=tensors[0],
        config=shards[0]["config"],
    )


def compare_rows(online, offline):
    pairs = list(zip(online, offline, strict=True))
    results = {}
    for key in VARIANTS:
        stats = paired(online, offline, key, fixed=False)
        same = [
            (a[key + "_scores"], b[key + "_scores"])
            for a, b in pairs
            if key == "direct" or a["prefix"] and a["prefix"] == b["prefix"]
        ]
        stats.update(
            matched=len(same),
            exact=sum(x == y for x, y in same),
            disagreement=sum(decision(x)[0] != decision(y)[0] for x, y in same),
            max_delta=max((abs(x - y) for p, q in same for x, y in zip(p, q, strict=True)), default=None),
        )
        results[key] = stats
    return dict(
        identical=sum(a["output_hash"] == b["output_hash"] for a, b in pairs),
        same_finish=sum(a["meta"]["finish"] == b["meta"]["finish"] for a, b in pairs),
        scores=results,
    )


def compare(scheme, online, offline):
    x, a = collect(online, scheme, "online")
    y, b = collect(offline, scheme, "offline")
    if a["weights"] != b["weights"]:
        raise ValueError("online/offline tensor or layout mismatch")
    check = a.pop("weights")
    b.pop("weights")
    perf = []
    for i, batch in enumerate((1, 8)):
        rates = {}
        for mode, d in (("online", a), ("offline", b)):
            rates[mode] = median([r["perf"][i]["median_tps"] for r in d["runs"]])
        same = len({r["perf"][i]["token_digest"] for d in (a, b) for r in d["runs"]}) == 1
        perf.append(dict(batch=batch, **rates, ratio=rates["online"] / rates["offline"], same_tokens=same))
    return dict(scheme=scheme, options=OPTIONS, online=a, offline=b, weights=check, pair=compare_rows(x, y), perf=perf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    p.add_argument("output", type=Path)
    for flag in ("online", "offline"):
        p.add_argument("--" + flag, nargs=2, type=Path, required=True)
    args = p.parse_args()
    result = compare(
        args.scheme, *[[json.loads(f.read_bytes()) for f in paths] for paths in (args.online, args.offline)]
    )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False)
