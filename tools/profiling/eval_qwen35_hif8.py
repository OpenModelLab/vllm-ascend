# SPDX-License-Identifier: Apache-2.0
"""Check Qwen3.5 HiFloat8 against a serialized reference and a BF16 baseline."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.compare_hif8_graph import check_parameters
from tools.profiling.eval_qwen3_mxfp8 import SIZES, score
from tools.profiling.verify_qwen3_hif8 import SPEC

DATASET = "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
CASES = [(32, 128), (16, 512), (8, 1024), (4, 2048), (2, 4096), (1, 8192)]


def digest(items):
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def decode(llm, b, n):
    from vllm import SamplingParams

    prompts = workload(llm.get_tokenizer(), b, n)
    # Keep each row identifiable even when the repeated text cycles.
    for i, prompt in enumerate(prompts):
        prompt["prompt_token_ids"][0] = 1000 + i
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, seed=42)
    core = llm.llm_engine.engine_core
    llm.collective_rpc("mx_trace_start")
    llm.collective_rpc("start_batch_trace")
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        start = time.perf_counter()
        core.call_utility("resume_scheduler")
    out = llm.wait_for_completion(use_tqdm=False)
    elapsed = time.perf_counter() - start
    steps = llm.collective_rpc("finish_batch_trace")[0]
    calls = llm.collective_rpc("mx_trace_stop")[0]
    ordered = sorted(out, key=lambda row: row.prompt_token_ids[0])
    inputs = [list(row.prompt_token_ids) for row in ordered]
    if inputs != [p["prompt_token_ids"] for p in prompts]:
        raise ValueError("changed inputs")
    ids = [list(row.outputs[0].token_ids) for row in ordered]
    print("DECODE", b, n, len(steps), calls, round(elapsed, 3), flush=True)
    return dict(
        batch=b,
        length=n,
        steps=steps,
        calls={str(k): v for k, v in calls.items()},
        seconds=elapsed,
        inputs=digest(inputs),
        tokens=ids,
    )


def run(args, root, data):
    from vllm import LLM

    kwargs = {}
    if args.source == "online":
        kwargs = dict(quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["visual.*"]), load_format="ascend_online")
    elif args.source == "offline":
        kwargs = dict(quantization="ascend")
    llm = LLM(
        model=str(root),
        language_model_only=True,
        **kwargs,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": list(SIZES)},
        max_model_len=8448,
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=6 * 1024**3,
        gpu_memory_utilization=0.92,
        logprobs_mode="raw_logits",
        worker_extension_cls="tools.profiling.eval_qwen35_mxfp8.MoeAudit",
    )
    try:
        report = dict(
            source=args.source,
            offline=args.source == "offline",
            model=args.model.name,
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            affinity=sorted(os.sched_getaffinity(0)),
            audit=json.loads(llm.collective_rpc("mx_inspect")[0]),
        )
        print(
            "AUDIT",
            args.source,
            len(report["audit"]["rows"]),
            report["audit"]["total"],
            report["audit"]["captured"],
            flush=True,
        )
        if args.source != "bf16":
            check_parameters(report)
        llm.collective_rpc("start_batch_trace")
        report["gpqa"] = score(llm, data, batch_size=1)
        report["prefills"] = llm.collective_rpc("finish_batch_trace")[0]
        report["bench"] = [decode(llm, b, n) for b, n in CASES for _ in range(2)]
        report["stable"] = llm.collective_rpc("mx_check_stability")[0]
        return report
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("source", choices=("online", "offline", "bf16"))
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("unexpected GPQA Diamond data")
    if args.source == "offline":
        from tools.profiling.export_qwen35_hif8 import reference

        with reference(args.model) as root:
            result = run(args, root, data)
    else:
        result = run(args, args.model, data)
    args.output.write_text(json.dumps(result, allow_nan=False))
    print("PASS", args.output)
