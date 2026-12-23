"""Check two bench_qwen3_mxfp8 reports. Ratios are candidate / reference."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

METHODS = {"online": "AscendOnlineLinearMethod", "offline": "AscendLinearMethod"}
SIZES = {1, 2, 4, 8}
# Fused weight shape (K, N) after Ascend postprocessing at TP=1.
SHAPES = {
    f"model.layers.{i}.{suffix}": (k, n)
    for i in range(36)
    for suffix, k, n in (
        ("self_attn.qkv_proj", 4096, 6144),
        ("self_attn.o_proj", 4096, 4096),
        ("mlp.gate_up_proj", 4096, 24576),
        ("mlp.down_proj", 12288, 4096),
    )
}


def validate_model(run, sizes=SIZES):
    audit = run["audit"]
    rows = audit["rows"]
    graph = run["mode"] == "graph"
    if run["mode"] not in ("graph", "eager"):
        raise ValueError("Unsupported run")
    if audit["graph_mode"] != ("FULL_DECODE_ONLY" if graph else "NONE"):
        raise ValueError("Unexpected graph mode")
    if graph and (not set(sizes).issubset(audit["captured"]) or any(run["replays"].get(str(b), 0) < 1 for b in sizes)):
        raise ValueError("Missing capture or replay")
    if run["source"] not in (*METHODS, "bf16"):
        raise ValueError("Unknown checkpoint type")
    quant = run["source"] != "bf16"
    expected = 144 if quant else 0
    if rows.keys() != SHAPES.keys() | {"model.embed_tokens", "lm_head"} or run["stable"] != expected:
        raise ValueError("Missing layers or unstable storage")
    for name, row in rows.items():
        mx = quant and name not in ("model.embed_tokens", "lm_head")
        if mx:
            k, n = SHAPES[name]
            if (
                row["shape"] != [k, n]
                or row["scale_shape"] != [k // 64, n, 2]
                or row["method"] != METHODS[run["source"]]
                or row["dtype"] != "torch.float8_e4m3fn"
                or row["scale_dtype"] != "torch.uint8"
                or not row["scale"]
            ):
                raise ValueError(f"Wrong MXFP8 path for {name}")
        elif row["scale"] is not None or row["dtype"] != "torch.bfloat16":
            raise ValueError(f"Expected BF16 for {name}")


def validate(run):
    if run["benchmark_version"] != 2:
        raise ValueError("Unsupported run")
    validate_model(run)
    if len(run["answers"]) != 60 or sum(a["target"] is not None for a in run["answers"]) != 48:
        raise ValueError("Incomplete accuracy suite")
    for a in run["answers"]:
        if not a["ids"] or len(a["ids"]) != len(a["logits"]) or not all(map(math.isfinite, a["logits"])):
            raise ValueError("Invalid sampled logits")
    if [x["batch"] for x in run["bench"]] != [1, 8]:
        raise ValueError("Missing benchmarks")
    for x in run["bench"]:
        if (
            (x["input_len"], x["output_len"]) != (128, 64)
            or not x["elapsed"]
            or any(t <= 0 or not math.isfinite(t) for t in x["elapsed"])
        ):
            raise ValueError("Invalid workload")


def compare_answers(reference, candidate):
    equal = positions = length = prefix = 0
    deviation = 0.0
    for r, c in zip(reference, candidate, strict=True):
        if (r["question"], r["target"]) != (c["question"], c["target"]):
            raise ValueError("Different prompts or targets")
        equal += r["ids"] == c["ids"]
        length += max(len(r["ids"]), len(c["ids"]))
        positions += sum(x == y for x, y in zip(r["ids"], c["ids"]))
        # Only compare logits while both the context and sampled token match.
        for i, (x, y) in enumerate(zip(r["ids"], c["ids"])):
            if x != y:
                break
            prefix += 1
            deviation = max(deviation, abs(r["logits"][i] - c["logits"][i]))
    return dict(
        equal_sequences=equal,
        matching_positions=positions,
        positions=length,
        shared_prefix_tokens=prefix,
        max_logit_delta=deviation if prefix else None,
    )


def summarize(run):
    perf = {}
    for x in run["bench"]:
        t = sorted(x["elapsed"])
        perf[x["batch"]] = dict(
            samples=len(t),
            tps=x["batch"] * x["output_len"] / median(t),
            p95_batch_ms=1000 * t[math.ceil(0.95 * len(t)) - 1],
            ttft_ms=median(x["ttft_ms"]) if x["ttft_ms"] else None,
            tpot_ms=median(x["tpot_ms"]) if x["tpot_ms"] else None,
        )
    return dict(
        source=run["source"],
        mode=run["mode"],
        correct=sum(a["text"] == a["target"] for a in run["answers"] if a["target"] is not None),
        tokens=sum(len(a["ids"]) for a in run["answers"]),
        perf=perf,
    )


def compare(reference, candidate):
    for run in (reference, candidate):
        validate(run)
    if reference["device"] != candidate["device"] or reference["audit"]["device"] != candidate["audit"]["device"]:
        raise ValueError("Different devices")
    a, b = reference["audit"]["rows"], candidate["audit"]["rows"]
    if a.keys() != b.keys():
        raise ValueError("Different layers")
    fields = ("weight", "scale", "dtype", "shape", "scale_dtype", "scale_shape")
    mismatches = [name for name in a if any(a[name][k] != b[name][k] for k in fields)]
    r, c = summarize(reference), summarize(candidate)
    ratios = {batch: c["perf"][batch]["tps"] / v["tps"] for batch, v in r["perf"].items()}
    return dict(
        reference=r,
        candidate=c,
        ratios=ratios,
        different_layers=mismatches,
        **compare_answers(reference["answers"], candidate["answers"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.reference, args.candidate)))
    print(json.dumps(result, indent=2))
    if all(result[k]["source"] != "bf16" for k in ("reference", "candidate")):
        if result["different_layers"] or result["equal_sequences"] != 60 or result["max_logit_delta"] != 0:
            raise SystemExit("MXFP8 parity check failed")
