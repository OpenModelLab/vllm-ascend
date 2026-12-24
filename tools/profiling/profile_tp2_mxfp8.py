# SPDX-License-Identifier: Apache-2.0
"""Collect warmed Qwen3-8B TP2 graph replays on both ranks, outside throughput runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.compare_qwen3_mxfp8 import validate_model
from tools.profiling.diagnose_mxfp8_schedule import generate

STEPS = 16


def check_batch(batch, steps, replays):
    if batch not in (1, 8) or steps != [[[128] * batch] + [[1] * batch] * STEPS] * 2:
        raise ValueError("Expected a single prefill and sixteen full decode steps per rank")
    if [{int(k): v for k, v in calls.items()} for calls in replays] != [{batch: STEPS}] * 2:
        raise ValueError("Expected sixteen graph replays per rank")


def collect(llm, args):
    from vllm import SamplingParams

    audits = [json.loads(x) for x in llm.collective_rpc("mx_inspect", args=(2,))]
    if [a["rank"] for a in audits] != [0, 1]:
        raise ValueError("Incomplete TP group")
    prompts = workload(llm.get_tokenizer(), args.batch, 128)
    params = SamplingParams(temperature=0, max_tokens=STEPS + 1, seed=42, ignore_eos=True)

    def emit():
        outputs = generate(llm, prompts, params, True)
        by_prompt = {tuple(o.prompt_token_ids): list(o.outputs[0].token_ids) for o in outputs}
        if (
            len(by_prompt) != args.batch
            or len(outputs) != args.batch
            or any(len(v) != STEPS + 1 for v in by_prompt.values())
        ):
            raise ValueError("Incomplete generation")
        tokens = [by_prompt[tuple(p["prompt_token_ids"])] for p in prompts]
        return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()

    warm = emit()
    if warm != emit():
        raise ValueError("Warmup token mismatch")
    llm.collective_rpc("start_batch_trace")
    try:
        llm.collective_rpc("mx_trace_start")
        try:
            llm.start_profile(profile_prefix=args.source, profiler_kwargs={"with_stack": False})
            try:
                digest = emit()
            finally:
                llm.stop_profile()
        finally:
            replays = llm.collective_rpc("mx_trace_stop")
    finally:
        steps = llm.collective_rpc("finish_batch_trace")
    print("REPLAY", replays, flush=True)
    check_batch(args.batch, steps, replays)
    if digest != warm:
        raise ValueError("Profiled generation differs from warmup")
    stable = llm.collective_rpc("mx_check_stability")
    calls = [{str(k): v for k, v in c.items()} for c in replays]
    for a, count, c in zip(audits, stable, calls, strict=True):
        validate_model(
            dict(source=args.source, mode="graph", audit=a, stable=count, replays=c), sizes={args.batch}, tp=2
        )
    return dict(
        card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        source=args.source,
        batch=args.batch,
        cpus=sorted(os.sched_getaffinity(0)),
        steps=steps,
        replays=calls,
        digest=digest,
        stable=stable,
        audits=audits,
    )


def run(args):
    from vllm import LLM

    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    kwargs = {"quantization_config": {"linear": "mxfp8"}} if args.source == "online" else {}
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enforce_eager=False,
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.35,
        seed=42,
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]},
        profiler_config={"profiler": "torch", "torch_profiler_dir": str(root), "torch_profiler_with_stack": False},
        **kwargs,
    )
    try:
        result = collect(llm, args)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    (root / "probe.json").write_text(json.dumps(result), encoding="utf-8")
    print("PASS", args.output.name, result["digest"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("source", choices=("online", "offline"))
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, choices=(1, 8), default=8)
    run(p.parse_args())
