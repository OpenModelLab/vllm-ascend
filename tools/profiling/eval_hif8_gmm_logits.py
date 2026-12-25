# SPDX-License-Identifier: Apache-2.0
"""Compare the first HiF8 GMM generation forks and score a local GPQA Diamond file."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.bench_load_hif8 import config, offline_copy, stage
from tools.profiling.bench_load_mxfp8 import GIB, guard_device
from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.bench_stream_hif8 import SIZES
from tools.profiling.bench_stream_mxfp8 import digest
from tools.profiling.eval_qwen3_mxfp8 import score
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.export_glm5_hif8 import check_memory

PROMPT_HASH = "ab70704da2a0f1dc2f3d9cd48982304afc70ff66a1c510c913096b8d69b92fee"
MODES = ("base", "split", "offline", "bf16")


def forks(base, split):
    result = []
    for i, ((text, target), a, b) in enumerate(zip(questions(), base, split, strict=True)):
        for row in (a, b):
            if row["question"] != text or row["target"] != target or not 1 <= len(row["ids"]) <= 48:
                raise ValueError("Unexpected reference prompts or token sequences")
        for pos, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=False)):
            if x != y:
                result.append(dict(index=i, position=pos, pair=[x, y], prefix=a["ids"][:pos]))
                break
        else:
            if len(a["ids"]) != len(b["ids"]):
                raise ValueError("Only a stop length changed")
    if not result:
        raise ValueError("No first-token differences to inspect")
    return result


def engine_config(mode):
    cfg = config("online" if mode in ("base", "split") else mode, True)
    cfg.update(
        disable_log_stats=False,
        enforce_eager=False,
        max_num_seqs=32,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=8 * GIB,
        logprobs_mode="raw_logits",
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES),
    )
    if mode == "split":
        cfg["worker_cls"] = "tools.profiling.hif8_gmm_worker.SplitScaleWorker"
    return cfg


def prompts(llm):
    tokenizer = llm.get_tokenizer()
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q, _ in questions()
    ]


def generate(llm, items, targets):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=48, logprobs=20, seed=42)
    records = []
    llm.collective_rpc("start_batch_trace")
    llm.collective_rpc("mx_trace_start")
    try:
        for start in range(0, len(items), 8):
            for output in llm.generate(items[start : start + 8], params, use_tqdm=False):
                i = len(records)
                seq = output.outputs[0]
                tokens = list(seq.token_ids)
                record = dict(prompt=digest(list(output.prompt_token_ids)), ids=tokens)
                if i in targets:
                    point = targets[i]
                    pos = point["position"]
                    if len(tokens) <= pos:
                        raise ValueError("Reference step not reached")
                    logits = seq.logprobs[pos]
                    record["top"] = [[int(t), float(v.logprob)] for t, v in logits.items()]
                records.append(record)
    finally:
        [calls] = llm.collective_rpc("mx_trace_stop")
        [steps] = llm.collective_rpc("finish_batch_trace")
    return dict(records=records, calls=calls, steps=steps)


def fixed(llm, items, points):
    from vllm import SamplingParams

    results = []
    tokenizer = llm.get_tokenizer()
    for point in points:
        ids = tokenizer.encode(items[point["index"]], add_special_tokens=False) + point["prefix"]
        pair = point["pair"]
        params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=pair, seed=42)
        [out] = llm.generate([dict(prompt_token_ids=ids)], params, use_tqdm=False)
        seq = out.outputs[0]
        results.append(
            dict(
                index=point["index"],
                context=digest(list(out.prompt_token_ids)),
                length=len(ids),
                chosen=seq.token_ids[0],
                scores=[seq.logprobs[0][t].logprob for t in pair],
            )
        )
    return results


def evaluate(llm, data, points):
    [report] = llm.collective_rpc("load_interval_report")
    items = prompts(llm)
    target = {p["index"]: p for p in points}
    repeats = [generate(llm, items, target) for _ in range(2)]
    print("GENERATED", len(repeats[0]["records"]), repeats[0]["calls"], flush=True)
    matches = [fixed(llm, items, points) for _ in range(2)]
    print("PREFIXES", len(points), flush=True)
    llm.collective_rpc("start_batch_trace")
    gpqa = score(llm, data, batch_size=1)
    [steps] = llm.collective_rpc("finish_batch_trace")
    if gpqa["prompt_hash"] != PROMPT_HASH or len(steps) != 198:
        raise ValueError("Changed GPQA prompt template or scheduling")
    return dict(report=json.loads(report), repeats=repeats, fixed=matches, gpqa=gpqa, steps=steps)


def run(args):
    from vllm import LLM

    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("Unexpected GPQA file")
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal():
        raise ValueError("Expose one A5")
    check_memory(128 * GIB)
    points = forks(json.loads(args.base.read_bytes()), json.loads(args.split.read_bytes()))
    with ExitStack() as stack:
        dst = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.scratch, prefix="oq-logits-"))) / "model"
        guard_device(idle_timeout=60)
        if args.mode == "offline":
            meta = offline_copy(args.model, True, dst, stack)
        else:
            meta = stage(args.model, dst, stack)
        print("STAGED", len(meta["files"]), flush=True)
        cfg = engine_config(args.mode)
        guard_device(idle_timeout=60)
        llm = LLM(model=str(dst), **cfg)
        try:
            result = evaluate(llm, data, points)
        finally:
            llm.llm_engine.engine_core.shutdown(timeout=30)
    result.update(config=cfg, card=card, mode=args.mode, meta=meta)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    run(parser.parse_args())
