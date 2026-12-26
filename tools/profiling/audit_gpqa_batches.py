# SPDX-License-Identifier: Apache-2.0
"""Repeat identical GPQA prefill inputs in serial and grouped submissions on one engine."""

import argparse
import json
import os
from pathlib import Path

from tools.profiling.audit_gpqa_thought import inputs, replay_rows, run_config, score_prefix
from tools.profiling.bench_joint_head import rpc
from tools.profiling.compare_gpqa_quantized import HEADS, check_run, check_weights
from tools.profiling.compare_gpqa_thought import VARIANTS, validate_shards
from tools.profiling.eval_joint_head_gpqa import signature


def run_pass(llm, rows, variant, batch):
    key = variant + "_scores"
    for i in range(0, len(rows), batch):
        score_prefix(llm, rows[i : i + batch], variant)
    return [row.pop(key, None) for row in rows]


def run(args):
    from vllm import LLM

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or args.model.name != "Qwen3-8B" or len(args.bf16) != 2:
        raise ValueError("expected two GPQA partitions and one card")
    refs = sorted([json.loads(f.read_bytes()) for f in args.bf16], key=lambda d: d["part"])
    validate_shards(refs)
    check_run(refs, "bf16", "own", refs[0])
    scheme = args.scheme
    args.output.mkdir(mode=0o700)
    cfg = run_config(scheme)
    engine = LLM(model=str(args.model), **cfg)
    try:
        tag = "bf16" if scheme == "bf16" else scheme + "-graph"
        audit = json.loads(rpc(engine, "head_snapshot", tag))
        backbone = check_weights(audit, scheme)
        tok = engine.get_tokenizer()
        data = args.data.read_bytes()
        entries = []
        for ref in refs:
            part = ref["part"]
            rows = replay_rows(tok, inputs(tok, data, part, 2), ref, part, 2)
            entries.append(
                dict(
                    rows=rows,
                    part=part,
                    prefixes=signature([r["prefix_hash"] for r in ref["rows"]]),
                    scores={k: [] for k in VARIANTS},
                )
            )
        for variant in VARIANTS:
            for size in (99, 1, 1, 99):
                for entry in entries:
                    values = run_pass(engine, entry["rows"], variant, size)
                    entry["scores"][variant].append(dict(batch=size, values=values))
                print("PASS", variant, size, flush=True)
            if not rpc(engine, "verify_pair", tag):
                raise ValueError("unexpected parameter changes")
            for entry in entries:
                part = entry["part"]
                result = dict(
                    part=part,
                    card=card,
                    scheme=scheme,
                    backbone=backbone,
                    config=cfg,
                    prefixes=entry["prefixes"],
                    scores=entry["scores"][variant],
                )
                with (args.output / f"{variant}-{part}.json").open("x", encoding="utf8") as f:
                    json.dump(result, f, allow_nan=False)
    finally:
        engine.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("scheme", choices=HEADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("bf16", nargs="+", type=Path)
    run(parser.parse_args())
