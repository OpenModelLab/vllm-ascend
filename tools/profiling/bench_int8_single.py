# SPDX-License-Identifier: Apache-2.0
"""Compare single-request INT8 generation against two independent offline engines."""

import argparse
import json
import os
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path

from tools.profiling.bench_checkpoint_pair import measure, settings
from tools.profiling.bench_joint_head import rpc
from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.eval_joint_head_gpqa import signature

SLOTS = ("offline_a", "online", "offline_b")
ROUNDS = 12
STEPS = 16


def schedule(block):
    """Each slot occupies each position twice. Vary which triples straddle blocks."""
    orders = list(permutations(SLOTS))
    if block % 2:
        orders.reverse()
    k = (block // 2) % len(orders)
    return orders[k:] + orders[:k]


def launch_order(position):
    if position not in (0, 1, 2):
        raise ValueError("invalid launch position")
    order = ["offline_a", "offline_b"]
    order.insert(position, "online")
    return order


def start(stack, args, slot):
    from vllm import LLM

    mode = "online" if slot == "online" else "offline"
    model = args.model if mode == "online" else args.offline
    cfg = settings("int8", mode)
    root = args.directory.resolve()
    os.environ["VLLM_CACHE_ROOT"] = str(root / ("cache-" + slot))
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(root / ("inductor-" + slot))
    profiler = dict(profiler="torch", torch_profiler_dir=str(root / slot), torch_profiler_with_stack=False)
    engine = LLM(model=str(model.resolve()), profiler_config=profiler, **cfg)
    stack.callback(engine.llm_engine.engine_core.shutdown, timeout=30)
    audit = json.loads(rpc(engine, "joint_snapshot", "int8", mode))
    return engine, dict(config=cfg, audit=audit), weights(audit, "int8", mode)


def profile(engine, prompts, slot):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=STEPS + 1, seed=42)
    warm = measure(engine, prompts, params)
    rpc(engine, "joint_trace")
    try:
        engine.start_profile(profile_prefix=slot, profiler_kwargs={"with_stack": False})
        try:
            row = measure(engine, prompts, params)
        finally:
            engine.stop_profile()
    finally:
        replay = json.loads(rpc(engine, "joint_finish"))
    if warm["output"] != row["output"] or replay != {"1": STEPS} or rpc(engine, "joint_stable") != 145:
        raise ValueError("inconsistent trace")
    return dict(output=row["output"], replay=replay)


def run(args):
    from vllm import SamplingParams

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or args.model.name != "Qwen3-8B" or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise ValueError("expected Qwen3-8B, one card and spawn")
    root = args.directory
    root.mkdir(mode=0o700)
    engines = {}
    meta = {}
    times = []
    order = launch_order(args.position)
    reference = None
    with ExitStack() as stack:
        for slot in order:
            engines[slot], meta[slot], current = start(stack, args, slot)
            if reference is not None and current != reference:
                raise ValueError("unequal parameter or layout digests")
            reference = current
            print("LOADED", slot, signature(current), flush=True)
        prompts = workload(engines["online"].get_tokenizer(), 1, 128)
        params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, seed=42)
        warm = []
        for slot in order:
            engine = engines[slot]
            rpc(engine, "joint_trace")
            try:
                warm.append(measure(engine, prompts, params)["output"])
            finally:
                meta[slot]["replay"] = json.loads(rpc(engine, "joint_finish"))
        for triple in schedule(0):
            for slot in triple:
                warm.append(measure(engines[slot], prompts, params)["output"])
        for block in range(ROUNDS):
            for group, triple in enumerate(schedule(block)):
                for pos, slot in enumerate(triple):
                    row = measure(engines[slot], prompts, params)
                    times.append(dict(block=block, group=group, pos=pos, slot=slot, **row))
            print("TIMED", block + 1, len(times), flush=True)
        for slot, engine in engines.items():
            meta[slot]["stable"] = rpc(engine, "joint_stable")
        trial = dict(card=card, order=order, meta=meta, warm=warm, rows=times, prompt=signature(prompts))
        (root / "timing.json").write_text(json.dumps(trial, allow_nan=False))
        results = {}
        for slot in reversed(order):
            results[slot] = profile(engines[slot], prompts, slot)
            print("PROFILED", slot, flush=True)
    (root / "profile.json").write_text(json.dumps(results))
    print("PASS", args.position, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("position", type=int, choices=(0, 1, 2))
    p.add_argument("directory", type=Path)
    os.umask(0o077)
    run(p.parse_args())
