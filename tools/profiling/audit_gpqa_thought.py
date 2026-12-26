# SPDX-License-Identifier: Apache-2.0
"""Score GPQA choices before and after the model's own thinking on Qwen3-8B."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.audit_gpqa_direct import last_choice
from tools.profiling.audit_gpqa_generation import CONTEXT, parse_final
from tools.profiling.bench_joint_head import rpc
from tools.profiling.eval_qwen3_mxfp8 import LABELS, SEED, questions
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.verify_online_lm_head import head_recipe


def token_ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def inputs(tok, data, part, parts):
    stream = []
    for index, (question, gold) in enumerate(questions(data)):
        if index % parts != part:
            continue
        chat = [{"role": "user", "content": question}]
        text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        direct = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if direct != text + "<think>\n\n</think>\n\n":
            raise ValueError("unexpected chat template")
        if len(tok.encode(text)) + 32768 > CONTEXT:
            raise ValueError("insufficient budget")
        stream.append(dict(index=index, prompt=tok.encode(text), direct=tok.encode(direct), gold=gold))
    return stream


def record(tok, row, response):
    if list(response.prompt_token_ids) != row["prompt"]:
        raise ValueError("prompt mismatch")
    (out,) = response.outputs
    ids = list(out.token_ids)
    (end,) = token_ids(tok, "</think>")
    (start,) = token_ids(tok, "<think>")
    closed = ids.count(end) == 1
    cut = ids.index(end) + 1 if closed else 0
    complete = out.finish_reason == "stop" and closed
    text = tok.decode(ids[cut:], skip_special_tokens=True).strip() if complete else ""
    meta = dict(
        finish=out.finish_reason,
        size=len(ids),
        opened=bool(ids and ids[0] == start),
        closed=closed,
        thought=cut,
        strict=parse_final(text),
        last=last_choice(text),
    )
    return dict(**row, meta=meta, prefix=ids[:cut] if complete else [], final=text)


def score_prefix(llm, rows, variant):
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    cue = variant == "cue"
    names = [(" " if cue else "") + label for label in LABELS]
    ids = [token_ids(tok, name) for name in names]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 4:
        raise ValueError("expected four distinct label tokens")
    suffix = "\n\nAnswer:" if cue else "\n\n"
    if any(
        token_ids(tok, suffix + name) != token_ids(tok, suffix) + code for name, code in zip(names, ids, strict=True)
    ):
        raise ValueError("candidate crosses prefix boundary")
    selected = [row for row in rows if variant == "direct" or row["prefix"]]
    prompts = [
        row["direct"] if variant == "direct" else row["prompt"] + row["prefix"] + token_ids(tok, suffix)
        for row in selected
    ]
    if not prompts:
        return
    labels = [x[0] for x in ids]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=labels, seed=SEED)
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=True)
    for r, row, expected in zip(outputs, selected, prompts, strict=True):
        if list(r.prompt_token_ids) != expected:
            raise ValueError("rescore prompt mismatch")
        (out,) = r.outputs
        row[variant + "_scores"] = [out.logprobs[0][x].logprob for x in labels]
        row[variant + "_natural"] = out.token_ids[0] in labels


def run_config(scheme):
    config = dict(
        dtype="bfloat16",
        enable_prefix_caching=False,
        seed=SEED,
        max_model_len=CONTEXT,
        max_num_seqs=64,
        max_num_batched_tokens=8448,
        kv_cache_memory_bytes=64 * 1024**3,
        worker_extension_cls="tools.profiling.bench_joint_head.PairAudit",
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64]
        ),
    )
    if scheme != "bf16":
        config.update(load_format="ascend_online", quantization_config=head_recipe(scheme, True))
    return config


def replay_rows(tok, seq, reference, part, parts):
    if (
        reference["scheme"] != "bf16"
        or reference["mode"] != "own"
        or reference["dataset"] != DATASET
        or (reference["part"], reference["parts"]) != (part, parts)
    ):
        raise ValueError("expected the matching BF16 shard")
    (end,) = token_ids(tok, "</think>")
    rows = []
    for current, old in zip(seq, reference["rows"], strict=True):
        if any(current[k] != old[k] for k in current):
            raise ValueError("different questions or order")
        prefix = old["prefix"]
        meta = old["meta"]
        if meta["finish"] == "stop" and meta["closed"]:
            if not prefix or prefix[-1] != end or prefix.count(end) != 1 or len(prefix) != meta["thought"]:
                raise ValueError("invalid thinking boundary")
        elif prefix:
            raise ValueError("unfinished response has a prefix")
        rows.append(dict(**current, prefix=prefix, meta=meta, final=old["final"]))
    return rows


def run(args):
    from vllm import LLM, SamplingParams

    data = args.data.read_bytes()
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if args.model.name != "Qwen3-8B" or hashlib.sha256(data).hexdigest() != DATASET or not card.isdecimal():
        raise ValueError("expected Qwen3-8B, GPQA Diamond and a single card")
    if not 0 <= args.part < args.parts <= 198:
        raise ValueError("invalid shard")
    if args.scheme == "bf16" and args.replay:
        raise ValueError("use an online scheme for replay")
    args.folder.mkdir(mode=0o700)
    config = run_config(args.scheme)
    tag = "bf16" if args.scheme == "bf16" else args.scheme + "-graph"
    llm = LLM(model=str(args.model), **config)
    try:
        audit = json.loads(rpc(llm, "head_snapshot", tag))
        tok = llm.get_tokenizer()
        seq = inputs(tok, data, args.part, args.parts)
        options = dict(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=32768, seed=SEED, repetition_penalty=1.0
        )
        if args.replay:
            reference = json.loads(args.replay.read_bytes())
            if reference["options"] != options:
                raise ValueError("different sampling settings")
            rows = replay_rows(tok, seq, reference, args.part, args.parts)
        else:
            params = SamplingParams(**options)
            outputs = llm.generate([{"prompt_token_ids": r["prompt"]} for r in seq], params, use_tqdm=True)
            rows = [record(tok, r, out) for r, out in zip(seq, outputs, strict=True)]
        for variant in ("direct", "after", "cue"):
            score_prefix(llm, rows, variant)
        if not rpc(llm, "verify_pair", tag):
            raise ValueError("parameters changed during the run")
        for row in rows:
            row["prefix_hash"] = hashlib.sha256(json.dumps(row["prefix"]).encode()).hexdigest()
            if not args.save_prefixes:
                del row["prefix"]
        result = dict(
            card=card,
            config=config,
            options=options,
            dataset=DATASET,
            part=args.part,
            parts=args.parts,
            rows=rows,
            mode="replay" if args.replay else "own",
            scheme=args.scheme,
            audit=audit,
        )
        with (args.folder / "private.json").open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False)
        print("SCORED", args.part, len(rows), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("part", type=int)
    parser.add_argument("parts", type=int)
    parser.add_argument("--scheme", choices=("bf16", "int8", "mxfp8"), default="bf16")
    parser.add_argument("--save-prefixes", action="store_true", help="Keep private prefixes for local rescoring")
    parser.add_argument("--replay", type=Path, help="Private BF16 JSON with saved prefixes from the same partition")
    run(parser.parse_args())
