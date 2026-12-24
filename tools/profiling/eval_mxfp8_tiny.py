# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen3.5-35B-A3B TP1 in separate native/reference/native processes."""

import argparse
import json
import os
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import accuracy
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.eval_qwen3_mxfp8 import score
from tools.profiling.probe_mxfp8_capacity import service


class FixedBatch:
    def __init__(self, llm):
        self.llm = llm

    def get_tokenizer(self):
        return self.llm.get_tokenizer()

    def generate(self, prompts, params, *, use_tqdm=False):
        rows = generate(self.llm, prompts, params, True)
        rows = sorted(rows, key=lambda r: int(r.request_id))
        if [r.prompt for r in rows] != prompts:
            raise ValueError("Batch order changed")
        return rows


def trial(model, data, mode):
    from vllm import LLM

    os.environ["OQ_TINY_MODE"] = mode
    config = service("moe", "regular", graph=True)
    config.update(max_model_len=8192, max_num_seqs=8, max_num_batched_tokens=4096, gpu_memory_utilization=0.65)
    config["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8]
    llm = LLM(
        model=str(model),
        tensor_parallel_size=1,
        logprobs_mode="raw_logits",
        quantization_config={"linear": "mxfp8", "moe": "mxfp8", "ignore": ["visual.*"]},
        load_format="ascend_online",
        worker_cls="tools.profiling.tiny_mxfp8_worker.TinyWorker",
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        **config,
    )
    try:
        [raw] = llm.collective_rpc("tiny_audit")
        change = json.loads(raw)
        print("RECODE", change, flush=True)
        [raw] = llm.collective_rpc("capacity_projections")
        audit = json.loads(raw)
        engine = FixedBatch(llm)
        llm.collective_rpc("mx_trace_start")
        try:
            answers = accuracy(engine)
        finally:
            [calls] = llm.collective_rpc("mx_trace_stop")
        gpqa = score(engine, data, batch_size=8)
        return dict(config=config, change=change, audit=audit, answers=answers, calls=calls, gpqa=gpqa)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("mode", choices=["native", "reference"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(trial(args.model, args.data.read_bytes(), args.mode), f, allow_nan=False)
