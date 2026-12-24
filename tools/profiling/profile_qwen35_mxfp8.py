"""Collect a separate, warmed ACL Graph trace for Qwen3.5-35B-A3B parity checks."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import workload


def profile(args):
    from vllm import LLM, SamplingParams

    args.output.mkdir(parents=True, exist_ok=False)
    kwargs = {}
    if args.source == "online":
        kwargs["quantization_config"] = {"moe": "mxfp8", "linear": "mxfp8", "ignore": ["visual.*"]}
    llm = LLM(
        model=args.model,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]},
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.92,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(args.output.resolve()),
            "torch_profiler_with_stack": False,
        },
        **kwargs,
    )
    prompts = workload(llm.get_tokenizer(), 8, 128)
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=4, seed=42)

    def generate():
        outputs = llm.generate(prompts, params, use_tqdm=False)
        tokens = [list(out.outputs[0].token_ids) for out in outputs]
        if len(tokens) != 8 or any(len(row) != 4 for row in tokens):
            raise ValueError("Incomplete batch")
        return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()

    warm = generate()
    llm.collective_rpc("mx_trace_start")
    try:
        llm.start_profile(profile_prefix=args.source, profiler_kwargs={"with_stack": False})
        try:
            digest = generate()
        finally:
            llm.stop_profile()
    finally:
        replays = llm.collective_rpc("mx_trace_stop")[0]
    print("REPLAY", replays)
    if digest != warm or replays.get(8, replays.get("8", 0)) != 3:
        raise ValueError("Expected identical output and three batch-8 replays")
    result = dict(source=args.source, digest=digest, replays=replays)
    (args.output / "probe.json").write_text(json.dumps(result))
    print("PASS", args.output, digest)


def read_profile(root):
    probe = json.loads((root / "probe.json").read_text())
    files = list(root.rglob("kernel_details.csv"))
    if len(files) != 1 or probe["replays"] != {"8": 3} or not probe["digest"]:
        raise ValueError("Expected a single trace with three batch-8 decode replays")
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        kernels = Counter()
        model_ids = set()
        for row in csv.DictReader(f):
            # CANN marks operations outside an ACL model with UINT32_MAX.
            graph = row["Model ID"].strip() != "4294967295"
            if graph:
                model_ids.add(row["Model ID"])
            fields = (
                "Type",
                "Accelerator Core",
                "Input Shapes",
                "Input Data Types",
                "Input Formats",
                "Output Shapes",
                "Output Data Types",
                "Output Formats",
            )
            signature = tuple(row[f].strip().strip('"') for f in fields)
            kernels[("graph" if graph else "outside", *signature)] += 1
    counts = Counter()
    for key, count in kernels.items():
        if key[0] == "graph":
            counts[key[1]] += count
    if (
        len(model_ids) != 1
        or counts["QuantBatchMatmulV3"] != 570
        or counts["GroupedMatmul"] != 120
        or counts["GroupedMatmulSwigluQuantV2"] != 120
    ):
        raise ValueError("Incomplete model trace for batch-8 decode")
    return probe, kernels


def compare_profiles(offline, online):
    a, base = read_profile(offline)
    b, trial = read_profile(online)
    if (a["source"], b["source"]) != ("offline", "online") or a["digest"] != b["digest"]:
        raise ValueError("Trace sources or generated tokens differ")
    result = {"digest": a["digest"]}

    def subset(counter, region):
        return Counter({k: v for k, v in counter.items() if k[0] == region})

    for region in ("graph", "outside"):
        x, y = subset(base, region), subset(trial, region)
        counts = Counter()
        for k, v in y.items():
            counts[k[1]] += v
        result[region] = dict(
            offline=x.total(),
            online=y.total(),
            online_types=counts,
            extra_online=[[*k[1:], v] for k, v in (y - x).items()],
            extra_offline=[[*k[1:], v] for k, v in (x - y).items()],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("model")
    run.add_argument("--source", choices=("online", "offline"), required=True)
    run.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("compare")
    check.add_argument("offline", type=Path)
    check.add_argument("online", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        profile(args)
    else:
        result = compare_profiles(args.offline, args.online)
        print(json.dumps(result, indent=2))
        if result["graph"]["extra_online"] or result["graph"]["extra_offline"]:
            raise SystemExit("ACL graph kernel signatures differ")
