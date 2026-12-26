# SPDX-License-Identifier: Apache-2.0
"""On the same card, rescore private GPQA prefixes through the opposite loading path."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.audit_gpqa_thought import inputs, score_prefix, token_ids
from tools.profiling.bench_joint_head import rpc
from tools.profiling.bench_qwen3_mxfp8 import run_batch
from tools.profiling.compare_gpqa_checkpoint import compare_rows, perf_summary, weights
from tools.profiling.compare_gpqa_thought import VARIANTS, summarize
from tools.profiling.eval_gpqa_checkpoint import OPTIONS, config_for
from tools.profiling.eval_joint_head_gpqa import signature
from tools.profiling.eval_qwen35_hif8 import DATASET


def validate_source(data, ref, card):
    scheme = ref["scheme"]
    mode = ref["mode"]
    if (
        not card.isdecimal()
        or ref["card"] != card
        or ref["parts"] != 2
        or ref["part"] not in (0, 1)
        or scheme not in ("mxfp8", "int8")
        or mode not in ("online", "offline")
        or ref["stable"] != 145
        or ref["dataset"] != DATASET
        or hashlib.sha256(data).hexdigest() != DATASET
        or ref["options"] != OPTIONS
        or ref["config"] != config_for(scheme, mode)
    ):
        raise ValueError("expected the original card, dataset, settings and shard")
    return "offline" if mode == "online" else "online"


def fixed_rows(seq, old, end):
    rows = []
    for item, prior in zip(seq, old, strict=True):
        if any(prior[key] != value for key, value in item.items()):
            raise ValueError("prompt mismatch")
        prefix = prior["prefix"]
        meta = prior["meta"]
        if signature(prefix) != prior["prefix_hash"]:
            raise ValueError("incorrect prefix hash")
        if meta["finish"] == "stop" and meta["closed"]:
            if not prefix or len(prefix) != meta["thought"] or prefix[-1] != end or prefix.count(end) != 1:
                raise ValueError("invalid thinking boundary")
        elif prefix:
            raise ValueError("unfinished response supplied a prefix")
        rows.append({k: v for k, v in prior.items() if not k.endswith(("_scores", "_natural"))})
    return rows


def run(args):
    from vllm import LLM

    ref = json.loads(args.reference.read_bytes())
    data = args.data.read_bytes()
    mode = validate_source(data, ref, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    scheme = ref["scheme"]
    old = ref["rows"]
    baseline = summarize(old)
    before = weights(ref["audit"], scheme, ref["mode"])
    model = args.model if mode == "online" else args.offline
    llm = LLM(model=str(model.resolve()), **config_for(scheme, mode))
    try:
        audit = json.loads(rpc(llm, "joint_snapshot", scheme, mode))
        if weights(audit, scheme, mode) != before:
            raise ValueError("loader changed tensor bytes or layout")
        tok = llm.get_tokenizer()
        (end,) = token_ids(tok, "</think>")
        rows = fixed_rows(inputs(tok, data, ref["part"], 2), old, end)
        for variant in VARIANTS:
            for row in rows:
                score_prefix(llm, [row], variant)
        trial = summarize(rows)
        rpc(llm, "joint_trace")
        perf = perf_summary([run_batch(llm, b, 128, 64, 7, check_tokens=True) for b in (1, 8)])
        replay = json.loads(rpc(llm, "joint_finish"))
        if rpc(llm, "joint_stable") != 145 or not replay:
            raise ValueError("unstable parameters or missing replay")
        result = dict(
            scheme=scheme,
            source=ref["mode"],
            mode=mode,
            card=ref["card"],
            part=ref["part"],
            layout=before["layout"],
            prefixes=signature([r["prefix_hash"] for r in rows]),
            replay=replay,
            scores=compare_rows(old, rows)["scores"],
            baseline=baseline["counts"],
            trial=trial["counts"],
            perf=perf,
        )
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False)
        print("RESCORED", ref["part"], result["scores"]["cue"], flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
