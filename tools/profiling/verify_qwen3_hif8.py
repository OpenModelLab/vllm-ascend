# SPDX-License-Identifier: Apache-2.0
"""Run Qwen3-8B HiFloat8 with per-layer digests, generation and graph checks."""

import argparse
import json
import statistics
import time
from pathlib import Path

from tools.profiling.verify_qwen3_int8 import check_generation

SPEC = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")


def run(args):
    from vllm import LLM, SamplingParams

    kwargs = (
        dict(quantization_config={"linear": SPEC}, load_format="ascend_online")
        if args.online
        else dict(quantization="ascend")
    )
    t0 = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        kv_cache_memory_bytes=2 * 1024**3,
        seed=42,
        enable_prefix_caching=False,
        enforce_eager=not args.graph,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
        if args.graph
        else {},
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        **kwargs,
    )
    try:
        start = time.perf_counter() - t0
        audit = json.loads(llm.collective_rpc("mx_inspect")[0])
        rows = audit["rows"]
        assert len(rows) == 146
        for name, r in rows.items():
            if name in ("model.embed_tokens", "lm_head"):
                assert r["dtype"] == "torch.bfloat16" and r["scale"] is None
            else:
                assert r["method"] == ("AscendOnlineHiF8LinearMethod" if args.online else "AscendLinearMethod"), (
                    name,
                    r,
                )
                assert r["dtype"] == "torch.uint8" and r["scale_dtype"] == "torch.float32"
                assert r["scale_shape"] == [r["shape"][1]]
                assert (
                    r["offset_dtype"] == "torch.bfloat16"
                    and r["offset_size"] == r["shape"][1]
                    and r["offset_nonzero"] == 0
                )
        if args.graph:
            assert audit["graph_mode"] == "FULL_DECODE_ONLY"
            llm.collective_rpc("mx_trace_start")
        text = check_generation(llm)
        prompts = [
            "Explain why ice floats on water.",
            "请列举三个常见的编程语言。",
            "What is the derivative of x squared?",
            "Write Python code to reverse a list.",
        ]

        if args.fixed:
            llm.collective_rpc("start_batch_trace")

        def generate():
            params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=64)
            if not args.fixed:
                return llm.generate(prompts, params, use_tqdm=False)
            # Hold this isolated test engine while all requests are enqueued.
            core = llm.llm_engine.engine_core
            core.call_utility("pause_scheduler", "keep", False)
            try:
                llm.enqueue(prompts, params, use_tqdm=False)
            finally:
                core.call_utility("resume_scheduler")
            # enqueue returns internal IDs while RequestOutput exposes external ones.
            outputs = {o.prompt: o for o in llm.wait_for_completion(use_tqdm=False)}
            assert len(outputs) == len(prompts)
            return [outputs[key] for key in prompts]

        tokens = [list(o.outputs[0].token_ids) for o in generate()]
        assert all(len(row) == 64 for row in tokens)
        speeds = []
        repeats = []
        first_diffs = []
        for _ in range(5):
            before = time.perf_counter()
            batch = generate()
            speeds.append(256 / (time.perf_counter() - before))
            current = [list(o.outputs[0].token_ids) for o in batch]
            assert len(current) == 4 and all(len(row) == 64 for row in current)
            repeats.append(current)
            first_diffs.append(
                [
                    next((i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b), 64)
                    for left, right in zip(tokens, current, strict=True)
                ]
            )
        steps = llm.collective_rpc("finish_batch_trace")[0] if args.fixed else []
        if args.fixed:
            assert len(steps) == 6 * 64, (len(steps), [(i, s) for i, s in enumerate(steps) if s != [1] * 4][:24])
            for start_step in range(0, len(steps), 64):
                assert len(steps[start_step]) == 4 and min(steps[start_step]) > 1
                assert steps[start_step + 1 : start_step + 64] == [[1] * 4] * 63
        # Isolate individual requests from dynamic per-tensor batch scaling.
        single = []
        for prompt in prompts:
            pair = [
                llm.generate([prompt], SamplingParams(temperature=0, ignore_eos=True, max_tokens=16), use_tqdm=False)[0]
                for _ in range(2)
            ]
            single.append([list(x.outputs[0].token_ids) for x in pair])
        assert all(len(y) == 16 for pair in single for y in pair)
        calls = llm.collective_rpc("mx_trace_stop")[0] if args.graph else {}
        assert not args.graph or sum(calls.values()) > 0
        stable = llm.collective_rpc("mx_check_stability")[0]
        assert stable == 144
        result = dict(
            online=args.online,
            graph=args.graph,
            fixed=args.fixed,
            steps=steps,
            init_s=start,
            median_tps=statistics.median(speeds),
            tps=speeds,
            stable=stable,
            calls=calls,
            text=text,
            tokens=tokens,
            repeats=repeats,
            first_diffs=first_diffs,
            single=single,
            audit=audit,
        )
        print(
            "AUDIT",
            json.dumps({k: v for k, v in result.items() if k not in ("tokens", "repeats", "single", "audit", "steps")}),
            flush=True,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    print("GENERATED", args.output, text, "identical repeats", sum(t == tokens for t in repeats), "/ 5")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--online", action="store_true")
    p.add_argument("--fixed", action="store_true", help="Enqueue 4 requests before the first scheduler step")
    p.add_argument("--graph", action="store_true")
    run(p.parse_args())
