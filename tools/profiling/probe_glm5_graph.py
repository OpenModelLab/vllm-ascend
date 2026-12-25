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
    def glm_offline_audit(self):
        import torch
        from vllm.distributed import get_ep_group, get_tp_group

        from tools.profiling.block_fp8_worker import _digest
        from tools.profiling.compare_glm5_block_fp8 import expected

        params = dict(self.model_runner.model.named_parameters())
        keys = [k for k in expected()[0] if not k.endswith("_scale_inv")]
        missing = [k for k in keys if k not in params]
        if missing:
            raise ValueError(f"Missing ModelSlim parameter {missing[0]}")
        tp, ep = get_tp_group(), get_ep_group()
        return json.dumps(
            dict(
                rank=self.rank,
                tp_rank=tp.rank_in_group,
                tp_size=tp.world_size,
                ep_rank=ep.rank_in_group,
                ep_size=ep.world_size,
                peak=torch.npu.max_memory_allocated(),
                captured=sorted(self.model_runner.cudagraph_manager.captured_token_counts()),
                digests={k: _digest(params[k]) for k in keys},
            )
        )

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


def measure(llm, prompts, params, steps, *, timing=False):
    start = time.perf_counter()
    results = generate(llm, prompts, params, True)
    elapsed = time.perf_counter() - start
    ordered = sorted(results, key=lambda r: int(r.request_id))
    if [list(r.prompt_token_ids) for r in ordered] != [p["prompt_token_ids"] for p in prompts]:
        raise ValueError("Unexpected GLM benchmark prompts")
    ids = [list(r.outputs[0].token_ids) for r in ordered]
    if any(len(row) != steps for row in ids):
        raise ValueError("Short completion")
    sample = dict(seconds=elapsed, ttft=[], tpot=[], digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    if timing:
        sample.update(queued=[], prefill=[])
    for out in ordered:
        m = out.metrics
        if timing:
            if m is None or m.num_preemptions or not 0 < m.queued_ts <= m.scheduled_ts <= m.first_token_ts:
                raise ValueError("Missing or preempted GLM request")
            sample["queued"].append((m.scheduled_ts - m.queued_ts) * 1000)
            sample["prefill"].append((m.first_token_ts - m.scheduled_ts) * 1000)
        if m is not None:
            sample["ttft"].append(m.first_token_latency * 1000)
            if steps > 1 and m.last_token_ts > m.first_token_ts:
                sample["tpot"].append((m.last_token_ts - m.first_token_ts) * 1000 / (steps - 1))
    return sample


def benchmark(llm, batch, params, *, timing=False):
    prompts = workload(llm.get_tokenizer(), batch, 128)
    inputs = [p["prompt_token_ids"] for p in prompts]
    samples = [measure(llm, prompts, params, 128, timing=timing) for _ in range(9)]
    print("BATCH", batch, [round(r["seconds"], 4) for r in samples], flush=True)
    return dict(inputs=inputs, samples=samples)


def short_plan():
    """Two warmup cycles, then each (batch, length) in each position once."""
    cases = [(b, n) for n in (1, 16) for b in BATCHES]
    for cycle in range(10):
        shift = (cycle - 2) % len(cases)
        for b, n in cases[shift:] + cases[:shift]:
            yield cycle, b, n


def short_trials(llm):
    from vllm import SamplingParams

    prompts = {b: workload(llm.get_tokenizer(), b, 128) for b in BATCHES}
    params = {n: SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=n) for n in (1, 16)}
    samples = []
    for cycle, b, n in short_plan():
        sample = measure(llm, prompts[b], params[n], n, timing=True)
        samples.append(dict(cycle=cycle, batch=b, steps=n, **sample))
    print("ROTATED", len(samples), flush=True)
    return dict(inputs={str(b): [p["prompt_token_ids"] for p in rows] for b, rows in prompts.items()}, samples=samples)


def run(model, mode, eager, *, gpqa=None, offline=None):
    from vllm import LLM, SamplingParams

    cards, hashes, config = setup(model, mode)
    config.update(enforce_eager=eager, max_num_seqs=8, disable_log_stats=False)
    if gpqa is not None:
        config.update(max_model_len=4096, max_num_batched_tokens=4096)
    if not eager:
        config["compilation_config"] = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(BATCHES))
    workers = dict(worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker")
    if offline is not None:
        if mode != "offline" or gpqa is None or eager:
            raise ValueError("Expected a dedicated offline comparison")
        workers = dict(tokenizer=str(model))
        config["quantization"] = "ascend"
        model = offline
        hashes["offline"] = {
            k: hashlib.sha256((model / k).read_bytes()).hexdigest()
            for k in (
                "config.json",
                "quant_model_weights.safetensors.index.json",
                "quant_model_description.json",
                "chat_template.jinja",
            )
        }
    started = time.perf_counter()
    llm = LLM(
        model=str(model),
        **workers,
        worker_extension_cls="tools.profiling.probe_glm5_graph.GlmGraphAudit",
        **config,
    )
    try:
        ready = time.perf_counter() - started
        print("READY", ready, flush=True)
        method = "glm_block_audit" if eager else "parallel_block_audit"
        if offline is not None:
            method = "glm_offline_audit"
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
        if gpqa is None:
            answers = evaluate(FixedArrival(llm, 2))
            print("SCORED", len(answers["answers"]), flush=True)
        else:
            answers = gpqa(FixedArrival(llm, 4))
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
