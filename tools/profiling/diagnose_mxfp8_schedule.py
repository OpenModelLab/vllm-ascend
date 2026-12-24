# SPDX-License-Identifier: Apache-2.0
"""Separate TP2 scheduling effects from steady-state MXFP8 throughput.

Use bench_qwen3_mxfp8 --diagnose-schedule on an isolated local LLM, then
run this module on offline and online JSON reports from the same devices.
"""

import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

from tools.profiling.compare_qwen3_mxfp8 import compare

BATCH = 8
INPUT = 128
OUTPUT = 64


def check_trace(steps, calls, fixed):
    if len(steps) != 2 or steps[0] != steps[1] or len(calls) != 2 or calls[0] != calls[1]:
        raise ValueError("Missing or inconsistent TP2 trace")
    trace = steps[0]
    if not trace or any(not step or len(step) > BATCH or any(n not in (1, INPUT) for n in step) for step in trace):
        raise ValueError("Unexpected scheduler step")
    if sum(s.count(INPUT) for s in trace) != BATCH or sum(s.count(1) for s in trace) != BATCH * (OUTPUT - 1):
        raise ValueError("Incomplete token trace")
    prefill = [s.count(INPUT) for s in trace if INPUT in s]
    replays = {int(k): v for k, v in calls[0].items()}
    if (
        not replays
        or any(k not in (1, 2, 4, 8) or type(v) is not int or v <= 0 for k, v in replays.items())
        or sum(replays.values()) > len(trace) - len(prefill)
    ):
        raise ValueError("Invalid decode replay counts")
    if fixed and (trace != [[INPUT] * BATCH] + [[1] * BATCH] * (OUTPUT - 1) or replays != {BATCH: OUTPUT - 1}):
        raise ValueError("Expected a single prefill and 63 full decode replays")
    return prefill


def generate(llm, prompts, params, fixed):
    if not fixed:
        return llm.generate(prompts, params, use_tqdm=False)
    # Hold only this benchmark engine. Include both utility RPCs in the timer.
    core = llm.llm_engine.engine_core
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        core.call_utility("resume_scheduler")
    return llm.wait_for_completion(use_tqdm=False)


def trial(llm, prompts, params, fixed, traced):
    row = {"fixed": fixed, "traced": traced}
    with ExitStack() as stack:

        def collect(key, method):
            row[key] = llm.collective_rpc(method)

        if traced:
            llm.collective_rpc("start_batch_trace")
            stack.callback(collect, "steps", "finish_batch_trace")
            llm.collective_rpc("mx_trace_start")
            stack.callback(collect, "calls", "mx_trace_stop")
        start = perf_counter()
        outputs = generate(llm, prompts, params, fixed)
        row["elapsed"] = perf_counter() - start
    if traced:
        check_trace(row["steps"], row["calls"], fixed)
    # Completion order may differ from enqueue order.
    by_prompt = {tuple(o.prompt_token_ids): o for o in outputs}
    if len(by_prompt) != len(outputs) or len(outputs) != BATCH:
        raise ValueError("Incomplete or duplicate output")
    results = [by_prompt[tuple(p["prompt_token_ids"])] for p in prompts]
    ids = [list(o.outputs[0].token_ids) for o in results]
    if any(len(v) != OUTPUT for v in ids):
        raise ValueError("Unexpected generation length")
    row["token_digest"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    row["ttft_ms"] = [o.metrics.first_token_latency * 1000 for o in results]
    row["tpot_ms"] = [(o.metrics.last_token_ts - o.metrics.first_token_ts) * 1000 / (OUTPUT - 1) for o in results]
    return row


def measure_schedule(llm, prompts, repeats, digest):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=OUTPUT, ignore_eos=True, seed=42)
    result = dict(cpus=sorted(os.sched_getaffinity(0)), workers=llm.collective_rpc("mx_affinity"), samples=[])
    for traced in (False, True):
        for index in range(-2, repeats):
            for fixed in (False, True) if index % 2 == 0 else (True, False):
                row = trial(llm, prompts, params, fixed, traced)
                if row["token_digest"] != digest:
                    raise ValueError("Output changed across scheduling policies")
                if index >= 0:
                    result["samples"].append(row)
        print("SCHEDULE", traced, repeats, flush=True)
    return result


def validate(run):
    schedule = run["schedule"]
    cpus = schedule["cpus"]
    if run["mode"] != "graph" or run["tp"] != 2 or not cpus or schedule["workers"] != [cpus, cpus]:
        raise ValueError("Expected matching driver and worker CPU affinity in TP2 graph mode")
    count = len(run["bench"][1]["elapsed"])
    rows = schedule["samples"]
    if count < 2 or len(rows) != 4 * count:
        raise ValueError("Incomplete schedule study")
    for i, row in enumerate(rows):
        traced = i >= 2 * count
        fixed = bool((i // 2 % count + i) % 2)
        if row["fixed"] is not fixed or row["traced"] is not traced:
            raise ValueError("Unexpected scheduling order")
        if row["token_digest"] != run["bench"][1]["token_digest"]:
            raise ValueError("Wrong generated tokens")
        if (
            len(row["ttft_ms"]) != BATCH
            or len(row["tpot_ms"]) != BATCH
            or not all(math.isfinite(x) and x > 0 for x in [row["elapsed"], *row["ttft_ms"], *row["tpot_ms"]])
        ):
            raise ValueError("Invalid request timings")
        if traced:
            check_trace(row["steps"], row["calls"], fixed)
        elif "steps" in row or "calls" in row:
            raise ValueError("Unexpected instrumentation")


def compare_schedules(offline, online):
    base = compare(offline, online)
    if (
        (offline["source"], online["source"]) != ("offline", "online")
        or base["different_layers"]
        or base["equal_sequences"] != 60
        or base["max_logit_delta"] != 0
    ):
        raise ValueError("Expected paired MXFP8 runs with identical weights and outputs")
    if offline["schedule"]["cpus"] != online["schedule"]["cpus"]:
        raise ValueError("CPU affinity mismatch")
    result = {}
    for run in (offline, online):
        validate(run)
        for fixed in (False, True):
            rows = [x for x in run["schedule"]["samples"] if x["fixed"] == fixed]
            timed = [x["elapsed"] for x in rows if not x["traced"]]
            prefill = [check_trace(x["steps"], x["calls"], fixed) for x in rows if x["traced"]]
            mode = result.setdefault("fixed" if fixed else "default", {})
            mode[run["source"]] = dict(tps=BATCH * OUTPUT / median(timed), prefill=prefill)
    for mode in result.values():
        mode["ratio"] = mode["online"]["tps"] / mode["offline"]["tps"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offline", type=Path)
    parser.add_argument("online", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare_schedules(*(json.loads(f.read_text(encoding="utf-8")) for f in (args.offline, args.online))))
    )
