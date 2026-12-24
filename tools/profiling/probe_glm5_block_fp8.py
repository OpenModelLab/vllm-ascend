# SPDX-License-Identifier: Apache-2.0
"""Run GLM-5.3-Flash FP8 with automatic or strict MXFP8 loading on four Ascend 950s."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tools.profiling.eval_glm5_arithmetic import evaluate


class FixedArrival:
    """Submit one or two pending requests together to a dedicated engine."""

    def __init__(self, llm, size):
        self.llm = llm
        self.size = size

    def get_tokenizer(self):
        return self.llm.get_tokenizer()

    def generate(self, prompts, params, *, use_tqdm=False):
        from tools.profiling.diagnose_mxfp8_schedule import generate

        results = []
        for i in range(0, len(prompts), self.size):
            batch = prompts[i : i + self.size]
            rows = generate(self.llm, batch, params, True)
            if len(rows) != len(batch):
                raise ValueError("Incomplete fixed batch")
            results.extend(sorted(rows, key=lambda r: int(r.request_id)))
        return results


class GlmBlockAudit:
    def glm_block_audit(self):
        from vllm.distributed import get_ep_group, get_tp_group

        report = json.loads(self.block_audit())
        report.update(
            rank=self.rank,
            ep_rank=get_ep_group().rank_in_group,
            tp_rank=get_tp_group().rank_in_group,
            ep_size=get_ep_group().world_size,
            tp_size=get_tp_group().world_size,
        )
        return json.dumps(report)


def setup(model, mode):
    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    if len(cards) != 4 or cards != sorted(set(cards)) or cards[0] < 0:
        raise ValueError("Expected four distinct Ascend devices")
    hashes = {
        f: hashlib.sha256((model / f).read_bytes()).hexdigest()
        for f in (
            "config.json",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }
    options = {}
    if mode == "ordered":
        options.update(
            load_format="ascend_online",
            quantization_config=dict(linear="mxfp8", moe="mxfp8", ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
        )
    config = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        logprobs_mode="raw_logits",
        safetensors_load_strategy="lazy",
        **options,
    )
    return cards, hashes, config


def run(model, mode, *, startup=False, batch_audit=False):
    from vllm import LLM

    cards, hashes, config = setup(model, mode)
    workers = (
        {}
        if startup or batch_audit
        else dict(
            worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker",
            worker_extension_cls="tools.profiling.probe_glm5_block_fp8.GlmBlockAudit",
        )
    )
    start = time.perf_counter()
    llm = LLM(model=str(model), **workers, **config)
    try:
        ready = time.perf_counter() - start
        print("READY", ready, flush=True)
        if batch_audit:
            results = {}
            for name, size in [("single", 1), ("paired", 2), ("repeat", 2)]:
                results[name] = evaluate(FixedArrival(llm, size))
                print("ARRIVAL", name, flush=True)
            return dict(mode=mode, cards=cards, hashes=hashes, config=config, ready=ready, runs=results)
        if startup:
            from vllm import SamplingParams

            [out] = llm.generate(
                ["2 + 2 ="], SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=12), use_tqdm=False
            )
            return dict(
                mode=mode, cards=cards, hashes=hashes, config=config, ready=ready, ids=list(out.outputs[0].token_ids)
            )
        ranks = sorted(map(json.loads, llm.collective_rpc("glm_block_audit")), key=lambda r: r["rank"])
        print("AUDIT", [(r["rank"], len(r["rows"]), len(r["digests"]), r["ordered_pairs"]) for r in ranks], flush=True)
        return dict(mode=mode, cards=cards, hashes=hashes, config=config, ranks=ranks, ready=ready, **evaluate(llm))
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=["ordered", "default"])
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--batch-audit", action="store_true", help="Fix request arrival and repeat paired requests")
    group.add_argument("--startup", action="store_true", help="Use the production worker and a single smoke test")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(run(args.model, args.mode, startup=args.startup, batch_audit=args.batch_audit), f, allow_nan=False)
