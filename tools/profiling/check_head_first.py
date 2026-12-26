# SPDX-License-Identifier: Apache-2.0
"""Check early LM head conversion, allocation lifetime and Qwen3-8B GPQA digests."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.bench_joint_head import PairAudit, rpc, settings
from tools.profiling.compare_head_interleaved import check_engine
from tools.profiling.compare_joint_lm_head import expected
from tools.profiling.eval_joint_head_gpqa import DATASET, HeadScoring, signature
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions, score
from tools.profiling.verify_qwen3_int8 import check_generation


class HeadFirstAudit(PairAudit, HeadScoring):
    """Combine the load and scoring probes in one worker."""


def run(model, data, scheme, trace):
    from vllm import LLM

    if (
        model.name != "Qwen3-8B"
        or hashlib.sha256(data).hexdigest() != DATASET
        or not os.environ["ASCEND_RT_VISIBLE_DEVICES"].isdecimal()
    ):
        raise ValueError("expected one A5, Qwen3-8B and GPQA Diamond")
    tag = scheme + "-graph"
    cfg = settings(scheme, "graph", trace)
    extension = "tools.profiling.check_head_first.HeadFirstAudit"
    llm = LLM(model=str(model), **dict(cfg, worker_extension_cls=extension))
    try:
        load = json.loads(rpc(llm, "online_load_report"))
        meta = json.loads(rpc(llm, "head_snapshot", tag))
        meta.update(load=load, settings=settings(scheme, "graph", trace))
        measured = check_engine(meta, expected(scheme)[1], scheme, "graph", trace)
        print("MEMORY", measured, flush=True)
        if trace and (measured["lifetime_pass"] is not True or measured["head_order"] != 1):
            raise ValueError("expected one live source with the output head first")
        rpc(llm, "start_scoring", tag)
        gp = score(llm, data, batch_size=1)
        audit = json.loads(rpc(llm, "finish_scoring", tag, str(model), gp["labels"]))
        choices = audit.pop("choices")
        if predictions(dict(gp, scores=choices)) != predictions(gp):
            raise ValueError("inconsistent token probabilities")
        rpc(llm, "start_pair_trace")
        answers = check_generation(llm, serial=True)
        replay = json.loads(rpc(llm, "stop_pair_trace"))
        if not replay.get("1") or not rpc(llm, "verify_pair", tag) or not rpc(llm, "stable_gp", tag):
            raise ValueError("missing graph replay or unstable parameters")
        return dict(
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            scheme=scheme,
            trace=trace,
            extension=extension,
            measured=measured,
            meta=meta,
            worker=audit,
            answers=answers,
            replay=replay,
            gpqa=dict(
                dataset=gp["dataset"],
                order=signature([gp["labels"], gp["gold"]]),
                prompt=gp["prompt_hash"],
                scores=signature(gp["scores"]),
                correct=sum(correct(gp)),
                answers=signature(predictions(gp)),
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("scheme", choices=("int8", "mxfp8"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("use a new output path")
    result = run(args.model, args.data.read_bytes(), args.scheme, args.trace)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", args.scheme, args.trace, result["gpqa"]["correct"], flush=True)
