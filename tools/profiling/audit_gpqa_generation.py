# SPDX-License-Identifier: Apache-2.0
"""Audit GPQA prompt integrity, answer extraction and length limits on Qwen3-8B."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from statistics import median

from tools.profiling.eval_qwen3_mxfp8 import LABELS, SEED, questions
from tools.profiling.eval_qwen35_hif8 import DATASET

REFERENCE = "349d86bad170d9b57f3c345f23fbc9de6227247806149e1a2fd3439ac02ce367"
MODES = ("direct", "think")
CONTEXT = 40960


def parse_final(text):
    """Accept one unambiguous option, never search for letters inside reasoning."""
    match = re.fullmatch(
        r"(?:[Tt]he (?:correct )?answer is\s*|[Aa]nswer:\s*)?(?:\\boxed\{([A-D])\}|\*\*([A-D])\*\*|([A-D]))[.]?",
        text.strip(),
    )
    return next(x for x in match.groups() if x) if match else None


def summarize(rows):
    if len(rows) != 198 or any(x["finish"] not in ("stop", "length") for x in rows):
        raise ValueError("incomplete evaluation")
    sizes = sorted(r["output"] for r in rows)
    return dict(
        n=len(rows),
        correct=sum(r["correct"] for r in rows),
        length=sum(r["finish"] == "length" for r in rows),
        no_answer=sum(not r["valid"] for r in rows),
        closed=sum(r["closed"] for r in rows),
        literal=sum(r["literal"] for r in rows),
        literal_correct=sum(r["literal"] and r["correct"] for r in rows),
        input_max=max(r["input"] for r in rows),
        input_sum=sum(r["input"] for r in rows),
        output_sum=sum(sizes),
        output_median=median(sizes),
        output_max=max(sizes),
        output_p95=sizes[188],
        over_8192=sum(r["output"] > 8192 for r in rows),
        beyond_old_context=sum(r["input"] + r["output"] > 8448 for r in rows),
        max_total=max(r["input"] + r["output"] for r in rows),
    )


def assess(ids, target, stop, tokenizer, end, thinking, size):
    markers = [i for i, token in enumerate(ids) if token == end]
    valid_end = len(markers) == int(thinking)
    tail = ids[markers[-1] + 1 :] if markers else ids
    text = tokenizer.decode(tail, skip_special_tokens=True).strip() if valid_end and stop == "stop" else ""
    choice = parse_final(text)
    return dict(
        input=size,
        output=len(ids),
        finish=stop,
        closed=bool(markers),
        literal=text in tuple(LABELS),
        valid=choice is not None,
        correct=choice == LABELS[target],
    )


def evaluate(llm, data, mode):
    from vllm import SamplingParams

    thinking = mode == "think"
    tokenizer = llm.get_tokenizer()
    (end,) = tokenizer.encode("</think>", add_special_tokens=False)
    prompts, expected, gold = [], [], []
    limit = 32768 if thinking else 128
    for q, target in questions(data):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        tokens = tokenizer.encode(prompt)
        if len(tokens) + limit > CONTEXT:
            raise ValueError("insufficient output budget")
        prompts.append(prompt)
        expected.append(tokens)
        gold.append(target)
    params = dict(temperature=0.6 if thinking else 0.0, max_tokens=limit, seed=SEED, repetition_penalty=1.0)
    if thinking:
        params.update(top_p=0.95, top_k=20, min_p=0.0)
    digest = hashlib.sha256()
    rows = []
    print("START", mode, flush=True)
    outputs = llm.generate(prompts, SamplingParams(**params), use_tqdm=True)
    for result, tokens, target in zip(outputs, expected, gold, strict=True):
        if tokens != list(result.prompt_token_ids):
            raise ValueError("input changed")
        digest.update(json.dumps(tokens).encode())
        (out,) = result.outputs
        rows.append(assess(out.token_ids, target, out.finish_reason, tokenizer, end, thinking, len(tokens)))
    if not thinking and digest.hexdigest() != REFERENCE:
        raise ValueError("prompt stream differs from the reference")
    summary = summarize(rows)
    print("RESULT", mode, summary, flush=True)
    return dict(mode=mode, params=params, prompt=digest.hexdigest(), summary=summary, rows=rows)


def run(model, dataset, folder):
    from vllm import LLM

    data = dataset.read_bytes()
    if model.name != "Qwen3-8B" or hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("expected Qwen3-8B and the original GPQA Diamond split")
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or folder.exists():
        raise ValueError("use a single card and a fresh directory")
    folder.mkdir(mode=0o700)
    config = dict(
        dtype="bfloat16",
        enable_prefix_caching=False,
        seed=SEED,
        max_model_len=CONTEXT,
        max_num_seqs=64,
        max_num_batched_tokens=8448,
        kv_cache_memory_bytes=64 * 1024**3,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64]
        ),
    )
    llm = LLM(model=str(model), **config)
    try:
        for mode in MODES:
            result = evaluate(llm, data, mode)
            result.update(config=config, card=card, dataset=DATASET)
            (folder / (mode + ".json")).write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.model, args.data, args.folder)
