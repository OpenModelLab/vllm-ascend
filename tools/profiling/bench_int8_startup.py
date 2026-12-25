# SPDX-License-Identifier: Apache-2.0
"""Time a fresh, single-node Qwen3.5-35B-A3B BF16, offline or online INT8 engine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from tools.profiling.verify_qwen3_int8 import RECIPE, check_generation


def config(topology, mode, *, cold=False):
    if topology not in ("tp2", "ep2", "tp4", "ep4") or mode not in ("bf16", "int8", "offline"):
        raise ValueError("unsupported comparison")
    opts = dict(
        tensor_parallel_size=int(topology[-1]),
        enable_expert_parallel=topology.startswith("ep"),
        language_model_only=True,
        dtype="bfloat16",
        seed=42,
        enforce_eager=True,
        load_format="auto",
        safetensors_load_strategy="lazy",
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.65,
        worker_cls="tools.profiling.load_interval_worker.ParallelStartupWorker",
    )
    if cold:
        opts["worker_cls"] = "tools.profiling.load_interval_worker.ColdParallelStartupWorker"
    if mode == "int8":
        opts.update(
            load_format="ascend_online", quantization_config=dict(RECIPE, moe=RECIPE["linear"], ignore=["visual.*"])
        )
    elif mode == "offline":
        opts["quantization"] = "ascend"
    return opts


def trial(root, topology, mode, pair, *, cold=False):
    from vllm import LLM

    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    opts = config(topology, mode, cold=cold)
    if len(cards) != opts["tensor_parallel_size"] or len(set(cards)) != len(cards):
        raise ValueError("wrong card map")
    names = ["config.json", "model.safetensors.index.json"]
    if mode == "offline":
        names.append("quant_model_description.json")
    hashes = [hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names]
    start = perf_counter()
    llm = LLM(model=str(root), **opts)
    ready = perf_counter()
    try:
        loads = sorted(map(json.loads, llm.collective_rpc("load_interval_report")), key=lambda r: r["rank"])
        answers = check_generation(llm)
        print("LOADED", topology, mode, pair, [r["seconds"] for r in loads], ready - start, answers, flush=True)
        return dict(
            pid=os.getpid(),
            topology=topology,
            mode=mode,
            pair=pair,
            cards=cards,
            hashes=hashes,
            config=opts,
            start=start,
            ready=ready,
            loads=loads,
            answers=answers,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("topology")
    p.add_argument("mode", choices=["bf16", "int8", "offline"])
    p.add_argument("pair", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--cold", action="store_true", help="require a private disk copy with <=1% pages resident")
    args = p.parse_args()
    if args.output.exists() or args.pair < 0:
        p.error("expected a fresh output and non-negative pair index")
    data = trial(args.root, args.topology, args.mode, args.pair, cold=args.cold)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
