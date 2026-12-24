"""Compare Qwen3-8B eager or ACL Graph runs on one or two Ascend 950 NPUs.

Run once per (checkpoint, mode). Use the same physical devices, process
settings, workload and warmup. No graph instrumentation during timing.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

BATCHES = (1, 8)
GRAPH_SIZES = [1, 2, 4, 8]


def questions():
    # Fixed exact-match probes, plus longer continuations for token parity.
    items = []
    for i in range(12):
        x, y = 17 + 7 * i, 25 + 3 * i
        items += [
            (f"Calculate {x} + {y}. Answer with only the integer.", str(x + y)),
            (f"请计算 {x + 80} - {y}，只输出整数结果。", str(x + 80 - y)),
            (
                f"Reply with the exact value of key B, no quotes. A=maple{i}, B=jade{91 - i}, C=oak{i + 2}.",
                f"jade{91 - i}",
            ),
        ]
    for country, city in [
        ("France", "Paris"),
        ("Japan", "Tokyo"),
        ("Italy", "Rome"),
        ("Canada", "Ottawa"),
        ("Germany", "Berlin"),
        ("Spain", "Madrid"),
    ]:
        items.append((f"What is the capital of {country}? Respond with just the city name.", city))
    for country, city in [
        ("中国", "北京"),
        ("日本", "东京"),
        ("英国", "伦敦"),
        ("德国", "柏林"),
        ("法国", "巴黎"),
        ("意大利", "罗马"),
    ]:
        items.append((f"{country}的首都是哪里？请只回答城市名。", city))
    for subject in [
        "gravity",
        "a binary tree",
        "the Pacific Ocean",
        "dynamic quantization",
        "the water cycle",
        "a prime number",
        "the Roman Empire",
        "a solar eclipse",
        "the game of chess",
        "attention in transformers",
        "a rain forest",
        "a hash table",
    ]:
        items.append((f"Write a paragraph for a beginner explaining {subject}.", None))
    return items


def accuracy(llm):
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    items = questions()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q, _ in items
    ]
    params = SamplingParams(temperature=0, max_tokens=48, logprobs=1, seed=42)
    answers = []
    for i in range(0, len(items), 8):
        results = llm.generate(prompts[i : i + 8], params, use_tqdm=False)
        for item in results:
            q, target = items[len(answers)]
            out = item.outputs[0]
            ids = list(out.token_ids)
            if not ids or not out.logprobs:
                raise RuntimeError("Missing generated tokens or log probabilities")
            lp = [row[t].logprob for t, row in zip(ids, out.logprobs, strict=True)]
            answers.append(dict(question=q, target=target, text=out.text.strip(), ids=ids, logits=lp))
    if len(answers) != len(items):
        raise RuntimeError("Short generation batch")
    print(
        "ACCURACY", sum(x["target"] == x["text"] for x in answers), "/", sum(x["target"] is not None for x in answers)
    )
    return answers


def workload(tokenizer, batch, n):
    ids = tokenizer.encode(" A quick brown fox jumps over the lazy dog in the garden." * 50, add_special_tokens=False)
    if len(ids) < n + batch - 1:
        ids *= (n + batch - 2) // len(ids) + 1
    return [{"prompt_token_ids": ids[i : i + n]} for i in range(batch)]


def run_batch(llm, batch, n, tokens, repeats, *, check_tokens=False):
    from vllm import SamplingParams

    prompts = workload(llm.get_tokenizer(), batch, n)
    params = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True, seed=42)
    samples = []
    ttft = []
    tpot = []
    digest = None
    for step in range(repeats + 2):
        start = perf_counter()
        out = llm.generate(prompts, params, use_tqdm=False)
        dt = perf_counter() - start
        if len(out) != batch or any(len(r.outputs[0].token_ids) != tokens or len(r.prompt_token_ids) != n for r in out):
            raise RuntimeError("Unexpected batch or sequence length")
        if check_tokens:
            ids = [list(r.outputs[0].token_ids) for r in out]
            current = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            if digest is not None and current != digest:
                raise RuntimeError(f"Non-repeatable output for batch={batch}, input={n}")
            digest = current
        if step >= 2:
            samples.append(dt)
            for r in out:
                if r.metrics is not None and r.metrics.last_token_ts > r.metrics.first_token_ts:
                    ttft.append(r.metrics.first_token_latency * 1000)
                    tpot.append(1000 * (r.metrics.last_token_ts - r.metrics.first_token_ts) / (tokens - 1))
    rate = batch * tokens / median(samples)
    print("BENCH", batch, n, tokens, "output_tok_s", round(rate, 3), "repeats", repeats)
    return dict(
        batch=batch,
        input_len=n,
        output_len=tokens,
        elapsed=samples,
        median_tps=rate,
        ttft_ms=ttft,
        tpot_ms=tpot,
        **({"token_digest": digest} if check_tokens else {}),
    )


def run(args):
    from vllm import LLM

    tp = args.tp
    graph = args.mode == "graph"
    if getattr(args, "diagnose_schedule", False) and (
        tp != 2 or not graph or args.source == "bf16" or args.repeats < 2
    ):
        raise ValueError("Schedule diagnostics require TP2, MXFP8, graph mode and at least two repeats")
    kwargs = {}
    if graph:
        kwargs["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": GRAPH_SIZES}
    if args.source == "online":
        kwargs["quantization_config"] = {"linear": "mxfp8"}
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        enforce_eager=not graph,
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        disable_log_stats=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.35,
        seed=42,
        **kwargs,
    )
    try:
        measure(llm, args)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def measure(llm, args):
    tp = args.tp
    graph = args.mode == "graph"
    audits = [json.loads(raw) for raw in llm.collective_rpc("mx_inspect", args=(tp,))]
    if [x["rank"] for x in audits] != list(range(tp)) or any(len(x["rows"]) != 146 for x in audits):
        raise RuntimeError("Incomplete Qwen3 audit")
    report = dict(
        benchmark_version=2 if tp == 1 else 3,
        source=args.source,
        mode=args.mode,
        device=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    )
    for audit in audits:
        print("AUDIT", audit["rank"], len(audit["rows"]), audit["total"], audit["captured"], audit["graph_mode"])
    calls = [{} for _ in audits]
    if graph:
        llm.collective_rpc("mx_trace_start")
    try:
        report["answers"] = accuracy(llm)
        if graph:
            for batch in GRAPH_SIZES:
                run_batch(llm, batch, 128, 8, 1)
    finally:
        if graph:
            calls = llm.collective_rpc("mx_trace_stop")
            print("REPLAY", calls)
            if any(not counts.get(i, counts.get(str(i), 0)) for counts in calls for i in GRAPH_SIZES):
                raise RuntimeError("Graph replay missing at a tested batch size")
    report["bench"] = [run_batch(llm, batch, 128, 64, args.repeats, check_tokens=tp > 1) for batch in BATCHES]
    if args.diagnose_schedule:
        from tools.profiling.diagnose_mxfp8_schedule import measure_schedule

        report["schedule"] = measure_schedule(
            llm, workload(llm.get_tokenizer(), 8, 128), args.repeats, report["bench"][1]["token_digest"]
        )
    stable = llm.collective_rpc("mx_check_stability")
    workers = [
        dict(audit=audit, replays={str(k): v for k, v in counts.items()}, stable=count)
        for audit, counts, count in zip(audits, calls, stable, strict=True)
    ]
    if tp == 1:
        report.update(workers[0])
    else:
        report.update(tp=tp, workers=workers)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--source", choices=["online", "offline", "bf16"], required=True)
    parser.add_argument("--mode", choices=["eager", "graph"], required=True)
    parser.add_argument(
        "--diagnose-schedule",
        action="store_true",
        help="Compare TP2 default and fixed admission with separate worker traces",
    )
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
