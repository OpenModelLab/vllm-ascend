# SPDX-License-Identifier: Apache-2.0
"""Score the same local GPQA Diamond prompts under TP1, TP2 and EP2.

Individual labels, scores and predictions are private. Publish aggregates only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.eval_qwen3_mxfp8 import score
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.verify_hccl_reload import build_rollout


def precision(config, *, offline, bf16):
    text = config.get("text_config", {})
    scheme = config.get("quantization_config") or {}
    if text.get("quantization_config"):
        raise ValueError("unexpected text quantization override")
    if offline:
        if bf16 or scheme.get("quant_method") != "mxfp8" or scheme.get("weight_block_size") != [1, 32]:
            raise ValueError("expected an exported MXFP8 reference")
        return "offline_mxfp8"
    if scheme:
        raise ValueError("expected a floating-point checkpoint")
    return "bf16" if bf16 else "mxfp8"


def run(args):
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("wrong GPQA Diamond input")
    args.tp = 1 if args.topology == "tp1" else 2
    args.ep = args.topology == "ep2"
    args.eager = args.qwen35_moe = True
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(cards) != args.tp or len(set(map(int, cards))) != args.tp:
        raise ValueError("unexpected visible device mapping")
    source = precision(json.loads((args.model / "config.json").read_text()), offline=args.offline, bf16=args.bf16)
    llm = build_rollout(args, context=8448, online=source == "mxfp8")
    try:
        result = score(llm, data, batch_size=1)
        report = dict(topology=args.topology, precision=source, cards=cards, gpqa=result)
        with args.output.open("x") as f:
            json.dump(report, f, allow_nan=False)
        print("SCORED", args.topology, report["precision"], result["prompt_hash"], flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("topology", choices=["tp1", "tp2", "ep2"])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--bf16", action="store_true")
    mode.add_argument("--offline", action="store_true")
    os.umask(0o077)
    run(p.parse_args())
