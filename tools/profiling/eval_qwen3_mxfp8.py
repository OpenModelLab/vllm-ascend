"""Qwen3-8B GPQA Diamond forced-choice scoring and long-context decode replay.

Run once per source using the same local JSONL, engine and NPU. Use compare
to check all choices, full generated sequence digests and every MXFP8 layer.
"""

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from statistics import median

from tools.profiling.bench_qwen3_mxfp8 import run_batch, workload
from tools.profiling.compare_qwen3_mxfp8 import validate_model

SIZES = (1, 2, 4, 8, 16, 32)
CASES = ((32, 128), (32, 1024), (8, 4096), (1, 8192))
LABELS = "ABCD"
SEED = 42


def questions(data):
    rng = random.Random(SEED)
    seen = set()
    for line in data.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["Record ID"]
        if not key or key in seen:
            raise ValueError("Missing or duplicate record ID")
        seen.add(key)
        answers = [row["Correct Answer"].strip()] + [row[f"Incorrect Answer {i}"].strip() for i in (1, 2, 3)]
        if not row["Question"].strip() or not all(answers) or answers.count(answers[0]) != 1:
            raise ValueError("Empty question or ambiguous answer")
        order = list(range(4))
        rng.shuffle(order)
        choices = "\n".join(f"{label}. {answers[i]}" for label, i in zip(LABELS, order, strict=True))
        yield (
            f"Choose the correct answer. Reply with just A, B, C or D.\n{row['Question'].strip()}\n{choices}",
            order.index(0),
        )


def score(llm, data, *, batch_size=16):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    labels = [tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 4:
        raise ValueError("Expected one distinct token per choice")
    ids = [x[0] for x in labels]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=ids, seed=SEED)
    prompts = []
    gold = []
    for question, target in questions(data):
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        gold.append(target)
    if len(prompts) != 198:
        raise ValueError("Expected all 198 GPQA Diamond questions")
    scores = []
    prompt_hash = hashlib.sha256()
    for start in range(0, len(prompts), batch_size):
        for r in llm.generate(prompts[start : start + batch_size], params, use_tqdm=False):
            prompt_hash.update(json.dumps(list(r.prompt_token_ids)).encode())
            row = r.outputs[0].logprobs[0]
            scores.append([row[x].logprob for x in ids])
    result = dict(
        dataset=hashlib.sha256(data).hexdigest(),
        prompt_hash=prompt_hash.hexdigest(),
        labels=ids,
        scores=scores,
        gold=gold,
    )
    print("GPQA", sum(correct(result)), "/", len(gold), flush=True)
    return result


def predictions(result):
    if len(result["scores"]) != 198 or len(result["gold"]) != 198:
        raise ValueError("Incomplete evaluation")
    out = []
    for scores, target in zip(result["scores"], result["gold"], strict=True):
        if target not in range(4) or len(scores) != 4 or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid scores")
        out.append(max(range(4), key=scores.__getitem__))
    return out


def correct(result):
    return [g == p for g, p in zip(result["gold"], predictions(result), strict=True)]


def validate(report, model_check=validate_model):
    if report["version"] != 1 or report["mode"] != "graph":
        raise ValueError("Expected an extended ACL Graph report")
    model_check(report, SIZES)
    if len(report["gpqa"]["labels"]) != 4 or len(set(report["gpqa"]["labels"])) != 4:
        raise ValueError("Expected four distinct label tokens")
    predictions(report["gpqa"])
    if [(x["batch"], x["input_len"]) for x in report["bench"]] != list(CASES):
        raise ValueError("Unexpected workloads")
    for x in report["bench"]:
        if x["output_len"] != 64 or not x["token_digest"] or not x["elapsed"]:
            raise ValueError("Missing sequence or elapsed time")
        for field in ("elapsed", "ttft_ms", "tpot_ms"):
            count = len(x["elapsed"]) * (1 if field == "elapsed" else x["batch"])
            if len(x[field]) != count or not all(t > 0 and math.isfinite(t) for t in x[field]):
                raise ValueError(f"Missing or invalid {field}")


def run(args):
    kwargs = {"quantization_config": {"linear": "mxfp8"}} if args.source == "online" else {}
    evaluate(args, "tools.profiling.mxfp8_audit.MxAudit", validate_model, **kwargs)


def evaluate(args, worker, model_check, *, utilization=0.45, **kwargs):
    """Run the same GPQA, replay and timing protocol for either model."""
    from vllm import LLM

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": list(SIZES)},
        worker_extension_cls=worker,
        max_model_len=8448,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        disable_log_stats=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=6 * 1024**3,
        gpu_memory_utilization=utilization,
        seed=SEED,
        **kwargs,
    )
    report = dict(
        version=1,
        source=args.source,
        mode="graph",
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        affinity=sorted(os.sched_getaffinity(0)),
        audit=json.loads(llm.collective_rpc("mx_inspect")[0]),
    )
    print("AUDIT", len(report["audit"]["rows"]), report["audit"]["total"], flush=True)
    report["gpqa"] = score(llm, args.data.read_bytes())
    llm.collective_rpc("mx_trace_start")
    try:
        from vllm import SamplingParams

        for size in SIZES:
            llm.generate(
                workload(llm.get_tokenizer(), size, 128),
                SamplingParams(temperature=0, ignore_eos=True, max_tokens=4),
                use_tqdm=False,
            )
    finally:
        counts = llm.collective_rpc("mx_trace_stop")[0]
        report["replays"] = {str(k): v for k, v in counts.items()}
    print("REPLAY", counts, flush=True)
    report["stable"] = llm.collective_rpc("mx_check_stability")[0]
    model_check(report, SIZES)
    report["bench"] = [run_batch(llm, b, n, 64, args.repeats, check_tokens=True) for b, n in CASES]
    report["stable"] = llm.collective_rpc("mx_check_stability")[0]
    validate(report, model_check)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("PASS", args.output)


def compare(ref, trial, model_check=validate_model):
    for report in (ref, trial):
        validate(report, model_check)
    a, b = ref["gpqa"], trial["gpqa"]
    if any(a[k] != b[k] for k in ("dataset", "prompt_hash", "labels", "gold")):
        raise ValueError("Mismatched evaluation inputs")
    if (
        any(ref[k] != trial[k] for k in ("version", "mode", "device", "affinity"))
        or ref["audit"]["device"] != trial["audit"]["device"]
    ):
        raise ValueError("Mismatched environment")
    ra, rb = ref["audit"]["rows"], trial["audit"]["rows"]
    if ra.keys() != rb.keys():
        raise ValueError("Mismatched model layers")
    changed = [k for k in ra if any(ra[k][field] != rb[k][field] for field in ("weight", "scale"))]
    ratios = []
    for x, y in zip(ref["bench"], trial["bench"], strict=True):
        if len(x["elapsed"]) != len(y["elapsed"]):
            raise ValueError("Mismatched sample counts")
        ratios.append(
            dict(
                batch=x["batch"],
                input_len=x["input_len"],
                same_ids=x["token_digest"] == y["token_digest"],
                ratio=median(x["elapsed"]) / median(y["elapsed"]),
            )
        )
    before, after = correct(a), correct(b)
    return dict(
        correct=[sum(before), sum(after)],
        lost=sum(x and not y for x, y in zip(before, after, strict=True)),
        gained=sum(y and not x for x, y in zip(before, after, strict=True)),
        matched=sum(u == v for u, v in zip(predictions(a), predictions(b), strict=True)),
        changed_layers=changed,
        max_delta=max(
            abs(u - v) for x, y in zip(a["scores"], b["scores"], strict=True) for u, v in zip(x, y, strict=True)
        ),
        performance=ratios,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("model")
    evaluate.add_argument("data", type=Path)
    evaluate.add_argument("--source", choices=("online", "offline", "bf16"), required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--repeats", type=int, default=11)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        ref, trial = [json.loads(p.read_text(encoding="utf-8")) for p in (args.reference, args.candidate)]
        result = compare(ref, trial)
        print(json.dumps(result, indent=2))
        if "bf16" not in (ref["source"], trial["source"]) and (
            result["changed_layers"]
            or result["max_delta"] != 0
            or not all(x["same_ids"] for x in result["performance"])
        ):
            raise SystemExit("MXFP8 outputs differ")
