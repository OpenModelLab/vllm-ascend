# SPDX-License-Identifier: Apache-2.0
"""Measure first-token option coverage and compare two non-thinking formats."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from tools.profiling.audit_gpqa_generation import REFERENCE, parse_final, summarize
from tools.profiling.eval_qwen3_mxfp8 import LABELS, SEED, questions
from tools.profiling.eval_qwen35_hif8 import DATASET

PREFIX = "Choose the correct answer. Reply with just A, B, C or D.\n"
REPLACEMENT = (
    "Solve the following multiple-choice question. Explain your reasoning. "
    "On a separate last line write exactly 'Answer: X', replacing X with A, B, C, or D.\n"
)
GREEDY = dict(temperature=0.0, max_tokens=8192)
SAMPLE = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=32768)


def last_choice(text):
    """Accept explicit final choices only. Never search the reasoning for a letter."""
    last = text.strip().splitlines()[-1].strip() if text.strip() else ""
    last = last.replace("**", "").strip()
    return parse_final(last) or parse_final(re.sub(r"^Final [Aa]nswer:", "Answer:", last))


def make_prompts(tok, data, explicit):
    seq = []
    for q, target in questions(data):
        if not q.startswith(PREFIX):
            raise ValueError("unknown question format")
        if explicit:
            q = REPLACEMENT + q.removeprefix(PREFIX)
        text = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        seq.append((text, tok.encode(text), target))
    if len(seq) != 198:
        raise ValueError("expected 198 questions")
    return seq


def probe(llm, seq):
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    ids = [tok.encode(c, add_special_tokens=False) for c in LABELS]
    if any(len(x) != 1 for x in ids):
        raise ValueError("expected single-token labels")
    ids = [x[0] for x in ids]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=ids, seed=SEED)
    digest = hashlib.sha256()
    option = correct = natural_correct = 0
    scores = []
    for text, tokens, target in seq:
        (r,) = llm.generate([text], params, use_tqdm=False)
        if list(r.prompt_token_ids) != tokens:
            raise ValueError("unexpected input")
        digest.update(json.dumps(tokens).encode())
        (out,) = r.outputs
        (first,) = out.token_ids
        row = [out.logprobs[0][x].logprob for x in ids]
        scores.append(row)
        correct += max(range(4), key=row.__getitem__) == target
        option += first in ids
        natural_correct += first == ids[target]
    return dict(
        prompt=digest.hexdigest(),
        correct=correct,
        first_is_option=option,
        first_is_correct=natural_correct,
        scores=hashlib.sha256(json.dumps(scores, allow_nan=False, separators=(",", ":")).encode()).hexdigest(),
    )


def generate(llm, seq, sample, context):
    from vllm import SamplingParams

    options = dict(SAMPLE if sample else GREEDY, seed=SEED, repetition_penalty=1.0)
    params = SamplingParams(**options)
    if max(len(x[1]) for x in seq) + options["max_tokens"] > context:
        raise ValueError("insufficient output budget")
    digest = hashlib.sha256()
    rows = []
    outputs = llm.generate([x[0] for x in seq], params, use_tqdm=True)
    for r, (_, tokens, target) in zip(outputs, seq, strict=True):
        if tokens != list(r.prompt_token_ids):
            raise ValueError("unexpected input")
        digest.update(json.dumps(tokens).encode())
        (out,) = r.outputs
        text = out.text.strip() if out.finish_reason == "stop" else ""
        answer = last_choice(text)
        rows.append(
            dict(
                input=len(tokens),
                output=len(out.token_ids),
                finish=out.finish_reason,
                closed=False,
                valid=answer is not None,
                literal=text in tuple(LABELS),
                correct=answer == LABELS[target],
                strict=parse_final(text) is not None,
                strict_correct=parse_final(text) == LABELS[target],
            )
        )
    return dict(summary=summarize(rows), prompt=digest.hexdigest(), rows=rows, params=options)


def run(model, dataset, folder, sample):
    from vllm import LLM

    data = dataset.read_bytes()
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if model.name != "Qwen3-8B" or hashlib.sha256(data).hexdigest() != DATASET or not card.isdecimal():
        raise ValueError("expected Qwen3-8B and GPQA Diamond on one card")
    folder.mkdir(mode=0o700)
    config = dict(
        dtype="bfloat16",
        enable_prefix_caching=False,
        seed=SEED,
        max_model_len=40960 if sample else 12288,
        max_num_seqs=64,
        max_num_batched_tokens=8448,
        kv_cache_memory_bytes=(64 if sample else 48) * 1024**3,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64]
        ),
    )
    llm = LLM(model=str(model), **config)
    try:
        modes = ("sample", "sample_explicit") if sample else ("first", "long", "explicit")
        for mode in modes:
            seq = make_prompts(llm.get_tokenizer(), data, mode.endswith("explicit"))
            result = probe(llm, seq) if mode == "first" else generate(llm, seq, sample, config["max_model_len"])
            if not mode.endswith("explicit") and result["prompt"] != REFERENCE:
                raise ValueError("prompt mismatch")
            print("RESULT", mode, result.get("summary", result), flush=True)
            result.update(mode=mode, config=config, card=card, dataset=DATASET)
            (folder / (mode + ".json")).write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sample", action="store_true", help="Use Qwen3 non-thinking sampling and 32K outputs")
    args = parser.parse_args()
    run(args.model, args.data, args.folder, args.sample)
