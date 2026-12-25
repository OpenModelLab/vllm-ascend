# SPDX-License-Identifier: Apache-2.0
"""Reproduce five streaming INT8 prompts with fixed peers and controlled batch changes."""

import argparse
import json
import os
from pathlib import Path

from tools.profiling.bench_stream_hif8 import SIZES
from tools.profiling.bench_stream_mxfp8 import digest, make_body
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.eval_int8_accuracy import engine_config
from tools.profiling.run_int8_startup import check_cards

# Arrival case, repetition, zero-based request. All repeated recipe splits from report 103.
TARGETS = (("burst", 3, 12), ("pressure", 1, 62), ("pressure", 2, 25), ("pressure", 2, 30), ("pressure", 2, 89))
CASES = ("single", "eight", "pad17", "full", "retire", "replace", "mixed")
OUTPUT = 64


def plan(case):
    """Max tokens in enqueue order. The first request is always the target."""
    if case in ("single", "eight", "pad17", "full"):
        return [OUTPUT] * dict(single=1, eight=8, pad17=17, full=32)[case]
    if case == "retire":
        return [OUTPUT] + list(range(1, 32))
    if case == "replace":
        return [OUTPUT] + [1] * 31 + [OUTPUT - 1] * 31
    if case == "mixed":
        # Retire one peer per step. Queued prompts allow prefill and decode to coexist.
        return [OUTPUT] + list(range(1, 32)) + [min(31, OUTPUT - j) for j in range(1, OUTPUT)]
    raise ValueError("unknown schedule")


def prompts(target, case):
    _, rep, index = target
    return [make_body(rep * 1000 + index + i, 128, OUTPUT)["prompt"] for i in range(len(plan(case)))]


def config(topology, mode):
    cfg = engine_config(topology, mode)
    cfg.update(
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=32,
        kv_cache_memory_bytes=8 * 1024**3,
        gpu_memory_utilization=0.65,
        safetensors_load_strategy="lazy",
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES),
        worker_extension_cls="tools.profiling.bench_int8_parallel.Audit",
    )
    return cfg


def probe(llm, target, case):
    from vllm import SamplingParams

    lengths = plan(case)
    ids = prompts(target, case)
    params = [
        SamplingParams(temperature=0, ignore_eos=True, max_tokens=n, logprobs=5 if i == 0 else None)
        for i, n in enumerate(lengths)
    ]
    llm.collective_rpc("start_batch_trace")
    try:
        llm.collective_rpc("mx_trace_start", args=(True,))
        try:
            outputs = generate(llm, [dict(prompt_token_ids=p) for p in ids], params, True)
        finally:
            events = llm.collective_rpc("mx_trace_stop")
    finally:
        steps = llm.collective_rpc("finish_batch_trace")
    records = {tuple(r.prompt_token_ids): r.outputs[0] for r in outputs}
    if len(records) != len(ids) or len(outputs) != len(ids):
        raise ValueError("incomplete prompt set")
    ordered = [records[tuple(p)] for p in ids]
    if any(len(r.token_ids) != n or r.finish_reason != "length" for r, n in zip(ordered, lengths, strict=True)):
        raise ValueError("unexpected completion")
    out = ordered[0]
    scores = [sorted([(k, v.logprob) for k, v in row.items()], key=lambda p: (-p[1], p[0])) for row in out.logprobs]
    return dict(
        target=target,
        case=case,
        prompts=digest(ids),
        lengths=lengths,
        steps=steps,
        events=events,
        tokens=list(out.token_ids),
        scores=scores,
        peers=digest([list(r.token_ids) for r in ordered[1:]]),
    )


def run(args):
    from vllm import LLM

    cards = check_cards(args.topology, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    cfg = config(args.topology, args.mode)
    llm = LLM(model=str(args.model), **cfg)
    try:
        audits = sorted(
            map(json.loads, llm.collective_rpc("int8_audit", args=(args.mode == "offline",))), key=lambda r: r["rank"]
        )
        print("AUDITED", args.mode, len(audits), flush=True)
        rows = []
        for loop in (1, 2):
            for target in TARGETS:
                for case in CASES if loop == 1 else reversed(CASES):
                    r = probe(llm, target, case)
                    rows.append(dict(loop=loop, **r))
                    print(
                        "PROBED",
                        args.mode,
                        loop,
                        target,
                        case,
                        len(r["steps"][0]),
                        len(r["events"][0]),
                        digest(r["tokens"])[:8],
                        flush=True,
                    )
        stable = llm.collective_rpc("stable_int8")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    with args.output.open("x") as f:
        json.dump(
            dict(
                cards=cards,
                topology=args.topology,
                mode=args.mode,
                pid=os.getpid(),
                config=cfg,
                audits=audits,
                stable=stable,
                rows=rows,
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("topology", choices=("tp2", "ep2"))
    p.add_argument("mode", choices=("online", "offline"))
    p.add_argument("output", type=Path)
    run(p.parse_args())
