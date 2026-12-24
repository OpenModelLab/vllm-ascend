# SPDX-License-Identifier: Apache-2.0
"""Measure the effect of missing HiFloat8 graph sizes with fixed decode batches."""

import argparse
import json
import os
import time
from pathlib import Path

from tools.profiling.verify_qwen3_hif8 import SPEC
from tools.profiling.verify_qwen3_int8 import check_generation

PROMPTS = [
    "Explain why ice floats on water.",
    "请列举三个常见的编程语言。",
    "What is the derivative of x squared?",
    "Write Python code to reverse a list.",
]


def measure(llm, size, mode):
    from vllm import SamplingParams

    prompts = PROMPTS[:size]
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=64)
    core = llm.llm_engine.engine_core
    if mode != "eager":
        llm.collective_rpc("mx_trace_start")
    llm.collective_rpc("start_batch_trace")
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        start = time.perf_counter()
        core.call_utility("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=False)
    seconds = time.perf_counter() - start
    steps = llm.collective_rpc("finish_batch_trace")[0]
    calls = llm.collective_rpc("mx_trace_stop")[0] if mode != "eager" else {}
    calls = {int(k): v for k, v in calls.items()}
    assert len(steps) == 64 and len(steps[0]) == size and min(steps[0]) > 1, steps[:4]
    assert steps[1:] == [[1] * size] * 63
    assert calls == ({size: 63} if mode == "exact" or mode == "sparse" and size == 4 else {}), calls
    ids = {o.prompt: list(o.outputs[0].token_ids) for o in outputs}
    assert len(ids) == len(outputs) == size and all(len(v) == 64 for v in ids.values())
    return dict(
        size=size, seconds=seconds, tps=size * 64 / seconds, calls=calls, steps=steps, tokens=[ids[p] for p in prompts]
    )


def run(args):
    from vllm import LLM

    sizes = {"sparse": [1, 2, 4], "exact": [1, 2, 3, 4], "eager": []}[args.mode]
    llm = LLM(
        model=str(args.root),
        language_model_only=True,
        quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["visual.*"]),
        load_format="ascend_online",
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        enforce_eager=not sizes,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": sizes} if sizes else {},
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        worker_extension_cls="tools.profiling.verify_qwen35_hif8_moe.ExpertAudit",
    )
    try:
        text = check_generation(llm)
        print("GENERATED", text, flush=True)
        audit = json.loads(llm.collective_rpc("inspect_hif8", args=(str(args.root), False))[0])
        assert audit["linear"] == 190 and len(audit["rows"]) == 80 and audit["total"] == 35894659456
        assert audit["graph_mode"] == ("FULL_DECODE_ONLY" if sizes else "NONE")
        trials = []
        for i in range(10):
            for size in (3, 4) if i % 2 == 0 else (4, 3):
                trial = measure(llm, size, args.mode)
                trial.update(round=i, warmup=i < 2)
                trials.append(trial)
                print("AUDIT", args.mode, i, size, trial["calls"], round(trial["tps"], 3), flush=True)
        assert llm.collective_rpc("check_expert_pointers") == [80]
        return dict(
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            model=args.root.name,
            mode=args.mode,
            sizes=sizes,
            text=text,
            trials=trials,
            audit=audit,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("sparse", "exact", "eager"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    print("PASS", args.output, args.mode)
