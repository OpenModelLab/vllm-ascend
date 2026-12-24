# SPDX-License-Identifier: Apache-2.0
"""Compare GLM-5.3-Flash FP8 loaders in ACL Graph or Eager mode on four A5 cards."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.eval_glm5_arithmetic import evaluate
from tools.profiling.mxfp8_audit import MxAudit
from tools.profiling.probe_glm5_block_fp8 import FixedArrival, GlmBlockAudit, setup
from tools.profiling.probe_mxfp8_capacity import graph_trial

BATCHES = (1, 2, 4, 8)


class GlmGraphAudit(MxAudit, GlmBlockAudit):
    def glm_addresses(self, names=None):
        import torch

        torch.npu.synchronize()
        params = dict(self.model_runner.model.named_parameters())
        if names is not None:
            self.glm_pointers = {k: params[k].data_ptr() for k in names}
        else:
            for k, address in self.glm_pointers.items():
                if params[k].data_ptr() != address:
                    raise RuntimeError(f"GLM parameter moved: {k}")
        return dict(rank=self.rank, count=len(self.glm_pointers), peak=torch.npu.max_memory_allocated())


def benchmark(llm, batch, params):
    prompts = workload(llm.get_tokenizer(), batch, 128)
    inputs = [p["prompt_token_ids"] for p in prompts]
    samples = []
    for _ in range(9):
        start = time.perf_counter()
        results = generate(llm, prompts, params, True)
        elapsed = time.perf_counter() - start
        ordered = sorted(results, key=lambda r: int(r.request_id))
        if [list(r.prompt_token_ids) for r in ordered] != inputs:
            raise ValueError("Unexpected GLM benchmark prompts")
        ids = [list(r.outputs[0].token_ids) for r in ordered]
        if any(len(row) != 128 for row in ids):
            raise ValueError("Short completion")
        ttft, tpot = [], []
        for out in ordered:
            m = out.metrics
            if m is not None and m.last_token_ts > m.first_token_ts:
                ttft.append(m.first_token_latency * 1000)
                tpot.append((m.last_token_ts - m.first_token_ts) * 1000 / 127)
        samples.append(
            dict(seconds=elapsed, ttft=ttft, tpot=tpot, digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        )
    print("BATCH", batch, [round(r["seconds"], 4) for r in samples], flush=True)
    return dict(inputs=inputs, samples=samples)


def run(model, mode, eager):
    from vllm import LLM, SamplingParams

    cards, hashes, config = setup(model, mode)
    config.update(enforce_eager=eager, max_num_seqs=8, disable_log_stats=False)
    if not eager:
        config["compilation_config"] = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(BATCHES))
    started = time.perf_counter()
    llm = LLM(
        model=str(model),
        worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker",
        worker_extension_cls="tools.profiling.probe_glm5_graph.GlmGraphAudit",
        **config,
    )
    try:
        ready = time.perf_counter() - started
        print("READY", ready, flush=True)
        method = "glm_block_audit" if eager else "parallel_block_audit"
        ranks = sorted(map(json.loads, llm.collective_rpc(method)), key=lambda r: r["rank"])
        print("AUDIT", [(r["rank"], len(r["digests"]), r.get("captured", [])) for r in ranks], flush=True)
        before = llm.collective_rpc("glm_addresses", args=(list(ranks[0]["digests"]),))
        trials = []
        if not eager:
            params = SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=16)
            for batch in BATCHES:
                trial = graph_trial(llm, params, batch, 128, fixed=True)
                trials.append(trial)
                print("REPLAY", batch, trial["replays"], flush=True)
        answers = evaluate(FixedArrival(llm, 2))
        print("SCORED", len(answers["answers"]), flush=True)
        params = SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=128)
        bench = {str(b): benchmark(llm, b, params) for b in BATCHES}
        after = llm.collective_rpc("glm_addresses")
        return dict(
            mode=mode,
            cards=cards,
            hashes=hashes,
            config=config,
            ready=ready,
            ranks=ranks,
            before=before,
            after=after,
            trials=trials,
            bench=bench,
            **answers,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=["default", "ordered"])
    p.add_argument("output", type=Path)
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(run(args.model, args.mode, args.eager), f, allow_nan=False)
