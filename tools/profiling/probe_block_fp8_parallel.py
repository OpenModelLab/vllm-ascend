# SPDX-License-Identifier: Apache-2.0
"""Run a Qwen3.5-35B-A3B-FP8 TP2 or EP2 graph trial on two Ascend 950s."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_qwen3_mxfp8 import accuracy, workload
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.eval_mxfp8_tiny import FixedBatch
from tools.profiling.eval_qwen3_mxfp8 import score
from tools.profiling.probe_mxfp8_capacity import service
from tools.profiling.verify_block_fp8_repack import source_inventory


def benchmark(llm, batch):
    from vllm import SamplingParams

    prompts = workload(llm.get_tokenizer(), batch, 128)
    params = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True, seed=42)
    samples = []
    for step in range(9):
        started = perf_counter()
        results = generate(llm, prompts, params, True)
        elapsed = perf_counter() - started
        ordered = sorted(results, key=lambda r: int(r.request_id))
        if [list(r.prompt_token_ids) for r in ordered] != [p["prompt_token_ids"] for p in prompts]:
            raise ValueError("Mismatched benchmark requests")
        ids = [list(r.outputs[0].token_ids) for r in ordered]
        if not all(len(row) == 128 for row in ids):
            raise ValueError("Short completion")
        samples.append(dict(seconds=elapsed, tokens=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    print("BATCH", batch, [round(s["seconds"], 4) for s in samples], flush=True)
    return samples


def run(args):
    from vllm import LLM

    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    if len(cards) != 2 or cards[0] < 0 or cards[0] >= cards[1]:
        raise ValueError("Expose two distinct NPUs in ascending order")
    inventory = source_inventory(args.model)
    config = service("moe", "regular", graph=True)
    config.update(
        max_model_len=8192,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        tensor_parallel_size=2,
        enable_expert_parallel=args.ep,
        logprobs_mode="raw_logits",
    )
    config["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8]
    if args.mode == "explicit":
        config["load_format"] = "ascend_online"
        config["quantization_config"] = dict(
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
    llm = LLM(
        model=str(args.model),
        worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker",
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        **config,
    )
    try:
        ranks = sorted((json.loads(s) for s in llm.collective_rpc("parallel_block_audit")), key=lambda r: r["rank"])
        print("AUDIT", [(r["rank"], len(r["rows"]), len(r["digests"]), r["ordered_pairs"]) for r in ranks], flush=True)
        result = dict(config=config, mode=args.mode, cards=cards, inventory=inventory, ranks=ranks)
        engine = FixedBatch(llm)
        llm.collective_rpc("mx_trace_start")
        try:
            result["answers"] = accuracy(engine)
        finally:
            result["calls"] = llm.collective_rpc("mx_trace_stop")
        result["gpqa"] = score(engine, args.data.read_bytes(), batch_size=8)
        result["bench"] = {str(b): benchmark(llm, b) for b in (1, 8)}
        return result
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("mode", choices=["default", "explicit"])
    p.add_argument("output", type=Path)
    p.add_argument("--ep", action="store_true")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(run(args), f, allow_nan=False)
