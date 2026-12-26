# SPDX-License-Identifier: Apache-2.0
"""Interleave two Qwen3-8B loaders on one A5. Profile after the last timed request."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_joint_head import rpc
from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.compare_gpqa_checkpoint import weights
from tools.profiling.eval_gpqa_checkpoint import config_for
from tools.profiling.eval_joint_head_gpqa import signature

MODES = ("online", "offline")
CASES = {
    "single": (1, 128, 64),
    "batch": (8, 128, 64),
    "wide": (64, 128, 64),
    "prefill": (2, 4096, 64),
    "decode": (8, 128, 256),
}
BLOCKS = 12


def schedule(first, block):
    if first not in MODES or block < 0:
        raise ValueError("invalid launch or block")
    a, b = MODES if (MODES.index(first) + block) % 2 == 0 else MODES[::-1]
    return (a, b, b, a)


def settings(scheme, mode):
    cfg = config_for(scheme, mode)
    cfg.update(kv_cache_memory_bytes=8 * 1024**3, gpu_memory_utilization=0.35, disable_log_stats=False)
    return cfg


def measure(engine, prompts, params):
    start = perf_counter()
    answers = engine.generate(prompts, params, use_tqdm=False)
    elapsed = perf_counter() - start
    ttft, tpot, ids = [], [], []
    for prompt, answer in zip(prompts, answers, strict=True):
        (out,) = answer.outputs
        if list(answer.prompt_token_ids) != prompt["prompt_token_ids"] or len(out.token_ids) != params.max_tokens:
            raise ValueError("wrong input or generation length")
        ids.append(list(out.token_ids))
        metrics = answer.metrics
        ttft.append(1000 * metrics.first_token_latency)
        tpot.append(1000 * (metrics.last_token_ts - metrics.first_token_ts) / (params.max_tokens - 1))
    return dict(elapsed=elapsed, ttft=ttft, tpot=tpot, output=signature(ids))


def run(args):
    from vllm import LLM, SamplingParams

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or args.model.name != "Qwen3-8B" or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise ValueError("expected one card, Qwen3-8B and spawn")
    root = args.directory.resolve()
    root.mkdir(mode=0o700)
    engines = {}
    meta = {}
    order = schedule(args.first, 0)[:2]
    targets = None
    rows = []
    profile = {}
    with ExitStack() as stack:
        for mode in order:
            cfg = settings(args.scheme, mode)
            path = args.model if mode == "online" else args.offline
            os.environ["VLLM_CACHE_ROOT"] = str(root / ("cache-" + mode))
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(root / ("inductor-" + mode))
            profiler = dict(profiler="torch", torch_profiler_dir=str(root / mode), torch_profiler_with_stack=False)
            llm = engines[mode] = LLM(model=str(path.resolve()), profiler_config=profiler, **cfg)
            stack.callback(llm.llm_engine.engine_core.shutdown, timeout=30)
            audit = json.loads(rpc(llm, "joint_snapshot", args.scheme, mode))
            current = weights(audit, args.scheme, mode)
            if targets is not None and current != targets:
                raise ValueError("parameter mismatch")
            targets = current
            meta[mode] = dict(config=cfg, audit=audit)
            print("LOADED", mode, signature(targets), flush=True)

        cases = list(CASES)
        if args.first == "offline":
            cases.reverse()
        checks = {}
        for name in cases:
            b, n, t = CASES[name]
            prompts = workload(engines[args.first].get_tokenizer(), b, n)
            params = SamplingParams(temperature=0, max_tokens=t, ignore_eos=True, seed=42)
            check = checks[name] = dict(prompt=signature(prompts), replay={}, warm=[])
            for mode in order:
                engine = engines[mode]
                rpc(engine, "joint_trace")
                try:
                    check["warm"].append(measure(engine, prompts, params)["output"])
                finally:
                    check["replay"][mode] = json.loads(rpc(engine, "joint_finish"))
            for i in range(2):
                for mode in schedule(args.first, i):
                    check["warm"].append(measure(engines[mode], prompts, params)["output"])
            for block in range(BLOCKS):
                for pos, mode in enumerate(schedule(args.first, block)):
                    rows.append(
                        dict(case=name, block=block, pos=pos, mode=mode, **measure(engines[mode], prompts, params))
                    )
            print("TIMED", name, len(rows), flush=True)
        for mode, engine in engines.items():
            meta[mode]["stable"] = rpc(engine, "joint_stable")
        result = dict(scheme=args.scheme, card=card, first=args.first, meta=meta, checks=checks, rows=rows)
        (root / "timing.json").write_text(json.dumps(result, allow_nan=False))
        prompts = workload(engines[args.first].get_tokenizer(), 8, 128)
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, seed=42)
        for mode, engine in engines.items():
            warm = measure(engine, prompts, params)
            rpc(engine, "joint_trace")
            try:
                engine.start_profile(profile_prefix=mode, profiler_kwargs={"with_stack": False})
                try:
                    record = measure(engine, prompts, params)
                finally:
                    engine.stop_profile()
            finally:
                replay = json.loads(rpc(engine, "joint_finish"))
            if replay != {"8": 3} or warm["output"] != record["output"] or rpc(engine, "joint_stable") != 145:
                raise ValueError("invalid post-timing trace")
            profile[mode] = dict(replay=replay, output=record["output"])
            print("PROFILED", mode, flush=True)
    (root / "profile.json").write_text(json.dumps(profile))
    print("PASS", args.scheme, args.first, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    p.add_argument("first", choices=MODES)
    p.add_argument("directory", type=Path)
    os.umask(0o077)
    run(p.parse_args())
