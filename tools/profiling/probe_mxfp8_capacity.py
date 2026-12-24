# SPDX-License-Identifier: Apache-2.0
"""Run one TP1 or TP2 service capacity trial. Use a fresh directory per trial."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.diagnose_mxfp8_schedule import generate

BUDGETS = {"dense": {"regular": 0.25, "limited": 0.125}, "moe": {"regular": 0.5, "limited": 0.30}}
LENGTH = 32768
GRAPH_SIZES = (1, 2, 4)
GRAPH_MODE = "FULL_DECODE_ONLY"
NO_BLOCKS = "ValueError: No available memory for the cache blocks."
SHORT_CACHE = f"ValueError: To serve at least one request with the model's max seq len ({LENGTH}),"


def check_cards(cards):
    if len(cards) not in (1, 2) or any(type(i) is not int or i < 0 for i in cards) or cards != sorted(set(cards)):
        raise ValueError("Expose one or two distinct NPUs in ascending order")


def service(kind, profile, graph=False):
    config = dict(
        dtype="bfloat16",
        seed=42,
        enforce_eager=not graph,
        enable_prefix_caching=False,
        language_model_only=kind == "moe",
        max_model_len=LENGTH,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=BUDGETS[kind][profile],
        safetensors_load_strategy="lazy",
    )
    if graph:
        config["compilation_config"] = dict(cudagraph_mode=GRAPH_MODE, cudagraph_capture_sizes=list(GRAPH_SIZES))
    return config


def graph_trial(llm, params, batch, prompt_length, fixed=False):
    """Bound the replay counter to just one generation, excluding graph warmup."""
    inputs = [[42 + i] * prompt_length for i in range(batch)]
    prompts = [{"prompt_token_ids": ids} for ids in inputs]
    details = {}

    def finish(method, key):
        details[key] = llm.collective_rpc(method)

    with ExitStack() as stack:
        if fixed:
            llm.collective_rpc("start_batch_trace")
            stack.callback(finish, "finish_batch_trace", "steps")
        llm.collective_rpc("mx_trace_start")
        stack.callback(finish, "mx_trace_stop", "calls")
        results = generate(llm, prompts, params, fixed)
    calls = details.pop("calls")
    by_prompt = {tuple(r.prompt_token_ids): r for r in results}
    if len(results) != batch or set(by_prompt) != set(map(tuple, inputs)):
        raise ValueError("Unexpected graph request inputs")
    results = [by_prompt[tuple(ids)] for ids in inputs]
    return dict(
        **details,
        batch=batch,
        prompt_length=prompt_length,
        tokens=[list(r.outputs[0].token_ids) for r in results],
        finish=[r.outputs[0].finish_reason for r in results],
        replays=[{str(k): v for k, v in counts.items()} for counts in calls],
    )


def trial(args, cards):
    from vllm import LLM, SamplingParams

    online = args.mode == "online"
    recipe = {"linear": "mxfp8"}
    if args.kind == "moe":
        recipe.update(moe="mxfp8", ignore=["visual.*"])
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=len(cards),
        quantization_config=recipe if online else None,
        load_format="ascend_online" if online else "auto",
        worker_cls="tools.profiling.capacity_worker.CapacityWorker",
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit" if args.graph else "",
        **service(args.kind, args.profile, args.graph),
    )
    try:
        prompt = llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": "请计算 17 + 25，只回答数字。"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        [short] = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=16, seed=42), use_tqdm=False)
        # Force one request to traverse the entire configured context.
        tokens = [42] * (LENGTH - 1)
        [long] = llm.generate(
            [{"prompt_token_ids": tokens}],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, seed=42),
            use_tqdm=False,
        )
        if list(long.prompt_token_ids) != tokens:
            raise ValueError("Unexpected truncation of capacity request")
        details = {}
        if args.graph:
            params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, seed=42)
            details["graph_trials"] = [graph_trial(llm, params, batch, 32, args.fixed_batch) for batch in GRAPH_SIZES]
            details["graph_trials"].append(graph_trial(llm, params, 1, LENGTH - 4, args.fixed_batch))
        return dict(
            **details,
            audits=[json.loads(x) for x in llm.collective_rpc("capacity_projections")],
            short_input=list(short.prompt_token_ids),
            short_tokens=list(short.outputs[0].token_ids),
            text=short.outputs[0].text.strip(),
            long_input=len(long.prompt_token_ids),
            long_tokens=list(long.outputs[0].token_ids),
            finish=long.outputs[0].finish_reason,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def rejection(log, code):
    """Never treat arbitrary crashes, HCCL failures or NPU OOMs as a KV rejection."""
    if code != 1 or re.search(
        r"out of memory|OutOfMemoryError|Segmentation fault|HCCL error|Traceback.*SIG", log, re.I
    ):
        raise ValueError(f"Not a clean KV capacity rejection (return code {code})")
    if NO_BLOCKS in log and SHORT_CACHE not in log:
        return "no_blocks", NO_BLOCKS
    if SHORT_CACHE in log and NO_BLOCKS not in log:
        match = re.search(
            re.escape(SHORT_CACHE)
            + r" \([\d.]+ GiB KV cache is needed, which is larger than the available KV cache memory \([\d.]+ GiB\)\.",
            log,
        )
        if match:
            return "short_cache", match.group()
    raise ValueError("Missing explicit KV planning failure")


def record(args, cards):
    dst = args.output.resolve()
    dst.mkdir()
    hashes = {
        name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")
    }
    with (dst / "trial.log").open("xb") as log:
        result = subprocess.run(
            [sys.executable, "-B", "-u", "-m", "tools.profiling.probe_mxfp8_capacity", *sys.argv[1:], "--child"],
            env={**os.environ, "OQ_CAPACITY_DIR": str(dst)},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    log = (dst / "trial.log").read_text(errors="replace")
    output = None
    if result.returncode:
        status, reason = rejection(log, result.returncode)
    else:
        status, reason = "ready", None
        output = json.loads((dst / "outputs.json").read_text())
    plans = [json.loads((dst / f"rank{i}.json").read_text()) for i in range(len(cards))]
    row = dict(
        kind=args.kind,
        mode=args.mode,
        cards=cards,
        profile=args.profile,
        service=service(args.kind, args.profile, args.graph),
        hashes=hashes,
        status=status,
        reason=reason,
        code=result.returncode,
        plans=plans,
        output=output,
    )
    if args.fixed_batch:
        row["fixed_batch"] = True
    with (dst / "result.json").open("x") as out:
        json.dump(row, out, allow_nan=False)
    print(status, [p["kv_bytes"] for p in plans], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("kind", choices=tuple(BUDGETS))
    p.add_argument("mode", choices=("online", "offline"))
    p.add_argument("profile", choices=("regular", "limited"))
    p.add_argument("output", type=Path)
    p.add_argument("--graph", action="store_true", help="Require actual ACL Graph replay during decode")
    p.add_argument(
        "--fixed-batch",
        action="store_true",
        help="Enqueue each graph probe as one batch and trace actual scheduling steps",
    )
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.fixed_batch and not args.graph:
        p.error("--fixed-batch requires --graph")
    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    check_cards(cards)
    if args.child:
        data = trial(args, cards)
        with (args.output / "outputs.json").open("x") as out:
            json.dump(data, out, allow_nan=False)
    else:
        record(args, cards)
