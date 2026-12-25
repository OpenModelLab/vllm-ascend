# SPDX-License-Identifier: Apache-2.0
"""Trace warmed single-card Qwen3.5-35B-A3B prefill and decode, independently of throughput timing."""

import argparse
import gzip
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_load_hif8 import config, offline_copy, stage
from tools.profiling.bench_load_mxfp8 import GIB, guard_device, shards
from tools.profiling.bench_stream_hif8 import SIZES
from tools.profiling.bench_stream_mxfp8 import digest, make_body
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.export_glm5_hif8 import check_memory

# One unchunked prefill per generation. Two 2048-token prompts fill a 4096-token step.
CASES = {"low": (1, 128), "high": (32, 128), "long": (2, 2048), "medium": (8, 128)}
STEPS = 8
TIMED_STEPS = 32
REPEATS = 5


def prompts(case):
    batch, length = CASES[case]
    return [make_body(1000 + i, length, STEPS + 1)["prompt"] for i in range(batch)]


def emit(llm, ids, steps, *, metrics=None):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=steps + 1, seed=42)
    inputs = [dict(prompt_token_ids=p) for p in ids]
    begin = perf_counter()
    outputs = generate(llm, inputs, params, True)
    duration = perf_counter() - begin
    by_input = {tuple(o.prompt_token_ids): list(o.outputs[0].token_ids) for o in outputs}
    if len(by_input) != len(outputs) or len(outputs) != len(ids) or any(len(t) != steps + 1 for t in by_input.values()):
        raise ValueError("Unexpected batch or completion length")
    if metrics is not None:
        for output in outputs:
            stats = output.metrics
            if stats is None or not 0 < stats.scheduled_ts < stats.first_token_ts < stats.last_token_ts:
                raise ValueError("Missing engine request timings")
            metrics.append(
                dict(
                    prefill_ms=1000 * (stats.first_token_ts - stats.scheduled_ts),
                    tpot_ms=1000 * (stats.last_token_ts - stats.first_token_ts) / steps,
                )
            )
    return duration, [by_input[tuple(p)] for p in ids]


def collect(llm, case, mode, trace, output):
    ids = prompts(case)
    _, warm = emit(llm, ids, STEPS)
    if warm != emit(llm, ids, STEPS)[1]:
        raise ValueError("Warmup output changed")
    timings = []
    for _ in range(REPEATS):
        metrics = []
        elapsed, tokens = emit(llm, ids, TIMED_STEPS, metrics=metrics)
        if [t[: STEPS + 1] for t in tokens] != warm:
            raise ValueError("Timed output prefix changed")
        timings.append(dict(seconds=elapsed, digest=digest(tokens), metrics=metrics))
    previous = set(trace.rglob("kernel_details.csv"))
    llm.collective_rpc("start_batch_trace")
    try:
        llm.collective_rpc("mx_trace_start")
        try:
            llm.start_profile(profile_prefix=mode + "_" + case, profiler_kwargs={"with_stack": False})
            try:
                _, tokens = emit(llm, ids, STEPS)
            finally:
                llm.stop_profile()
        finally:
            [calls] = llm.collective_rpc("mx_trace_stop")
    finally:
        [steps] = llm.collective_rpc("finish_batch_trace")
    batch, length = CASES[case]
    if (
        steps != [[length] * batch] + [[1] * batch] * STEPS
        or {int(k): v for k, v in calls.items()} != {batch: STEPS}
        or tokens != warm
    ):
        raise ValueError(f"Unexpected generation or graph repeats for {case}: {steps!r}, {calls!r}")
    [kernels] = set(trace.rglob("kernel_details.csv")) - previous
    with kernels.open("rb") as src, gzip.open(output / (case + ".csv.gz"), "xb", compresslevel=2) as dst:
        shutil.copyfileobj(src, dst)
    return dict(case=case, inputs=digest(ids), digest=digest(tokens), steps=steps, replays=calls, timings=timings)


def run(args):
    from vllm import LLM

    if args.gmm_trial and args.mode != "online":
        raise ValueError("The GMM trial requires online HiF8")
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or not 66 * GIB < sum(f.stat().st_size for f in shards(args.model)) < 68 * GIB:
        raise ValueError("Expose one idle A5 and supply the Qwen3.5-35B-A3B BF16 checkpoint")
    check_memory(128 * GIB)
    if shutil.disk_usage(args.scratch).free < 6 * GIB:
        raise ValueError("Need at least 6 GiB of temporary profiler storage")
    args.output.mkdir(exist_ok=False)
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.scratch, prefix="oq-trace-")))
        guard_device(idle_timeout=600)
        if args.mode == "offline":
            meta = offline_copy(args.model, True, root / "source", stack)
        else:
            meta = stage(args.model, root / "source", stack)
        print("STAGED", len(meta["files"]), flush=True)
        trace = root / "trace"
        trace.mkdir()
        cfg = config(args.mode, True)
        cfg.update(
            disable_log_stats=False,
            enforce_eager=False,
            max_num_seqs=32,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            kv_cache_memory_bytes=8 * GIB,
            worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
            compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES),
            profiler_config=dict(
                profiler="torch", torch_profiler_dir=str(trace.resolve()), torch_profiler_with_stack=False
            ),
        )
        if args.gmm_trial == "split":
            cfg["worker_cls"] = "tools.profiling.hif8_gmm_worker.SplitScaleWorker"
        guard_device(idle_timeout=600)
        llm = LLM(model=str(root / "source"), **cfg)
        try:
            [interval] = llm.collective_rpc("load_interval_report")
            rows = []
            for case in CASES:
                print("START", args.mode, case, flush=True)
                row = collect(llm, case, args.mode, trace, args.output)
                rows.append(row)
                print("TRACED", case, row["replays"], row["digest"], flush=True)
            if args.gmm_trial:
                from tools.profiling.bench_qwen3_mxfp8 import accuracy

                answers = accuracy(llm)
                (args.output / "answers.json").write_text(json.dumps(answers, allow_nan=False), encoding="utf-8")
        finally:
            llm.llm_engine.engine_core.shutdown(timeout=30)
        cfg["profiler_config"]["torch_profiler_dir"] = "TRACE"
        result = dict(mode=args.mode, card=card, meta=meta, interval=json.loads(interval), config=cfg, rows=rows)
        (args.output / "probe.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=("online", "bf16", "offline"), required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument(
        "--gmm-trial", choices=("base", "split"), help="Compare experimental expert scales and run 60 generation probes"
    )
    run(p.parse_args())
