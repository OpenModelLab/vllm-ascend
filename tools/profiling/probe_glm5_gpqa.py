# SPDX-License-Identifier: Apache-2.0
"""Prepare private GLM token IDs or score a four-card FP8 loader on GPQA Diamond."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.profiling.eval_qwen3_mxfp8 import LABELS, SEED, correct, questions
from tools.profiling.probe_glm5_graph import run

DATA = "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
PROMPTS = "ad328dbe2073affbac10f2fafc1b730c8571d0bc7e27398e0758bcde96223d45"
TARGETS = "9690680f0653f069f4a30e88c7d187f1bb4f12108f1bfd212c0439da047bb11e"


def verify(inputs, gold):
    digest = hashlib.sha256()
    for seq in inputs:
        digest.update(json.dumps(seq).encode())
    if (
        len(inputs) != 198
        or digest.hexdigest() != PROMPTS
        or hashlib.sha256(json.dumps(gold).encode()).hexdigest() != TARGETS
    ):
        raise ValueError("Wrong GPQA split, template or option order")


def prepare(model, raw):
    from transformers import AutoTokenizer

    if hashlib.sha256(raw).hexdigest() != DATA:
        raise ValueError("Expected pinned GPQA Diamond JSONL")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    inputs, gold = [], []
    for prompt, target in questions(raw):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        if not text.endswith("<|assistant|><think>"):
            raise ValueError("Unexpected chat template")
        inputs.append(tokenizer.encode(text + "</think>", add_special_tokens=False))
        gold.append(target)
    verify(inputs, gold)
    return dict(inputs=inputs, gold=gold)


def score(engine, inputs, gold):
    from vllm import SamplingParams

    verify(inputs, gold)
    labels = [engine.get_tokenizer().encode(c, add_special_tokens=False) for c in LABELS]
    if labels != [[32], [33], [34], [35]]:
        raise ValueError("Unexpected GLM choice IDs")
    ids = [x[0] for x in labels]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=ids, seed=SEED)
    results = engine.generate([{"prompt_token_ids": p.copy()} for p in inputs], params)
    scores = []
    for r, original in zip(results, inputs, strict=True):
        if list(r.prompt_token_ids) != original or len(r.outputs[0].token_ids) != 1:
            raise ValueError("Input or result mismatch")
        row = r.outputs[0].logprobs[0]
        scores.append([row[x].logprob for x in ids])
    record = dict(dataset=DATA, prompt_hash=PROMPTS, labels=ids, scores=scores, gold=gold)
    print("GPQA", sum(correct(record)), "/", len(gold), flush=True)
    return dict(gpqa=record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=["prepare", "default", "ordered", "offline"])
    p.add_argument("output", type=Path)
    p.add_argument("data", type=Path, help="Source JSONL for prepare, private prepared JSON for evaluation")
    p.add_argument("--offline", type=Path, help="ModelSlim checkpoint, with the original tokenizer")
    args = p.parse_args()
    if (args.mode == "offline") != (args.offline is not None):
        p.error("Offline mode requires --offline and vice versa")
    if args.mode == "prepare":
        result = prepare(args.model, args.data.read_bytes())
    else:
        payload = json.loads(args.data.read_bytes())
        verify(**payload)
        result = run(args.model, args.mode, False, gpqa=lambda engine: score(engine, **payload), offline=args.offline)
    with args.output.open("x") as f:
        args.output.chmod(0o600)
        json.dump(result, f, allow_nan=False)
