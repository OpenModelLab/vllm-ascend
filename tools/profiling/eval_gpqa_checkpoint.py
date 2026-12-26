# SPDX-License-Identifier: Apache-2.0
"""Run a single private Qwen3-8B GPQA Diamond shard with online or offline joint quantization."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from tools.profiling.audit_gpqa_thought import inputs, record, run_config, score_prefix
from tools.profiling.bench_joint_head import rpc
from tools.profiling.bench_qwen3_mxfp8 import run_batch
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_joint_head_gpqa import signature
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.mxfp8_audit import MxAudit, _digest

OPTIONS = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=32768, seed=42, repetition_penalty=1.0)


def config_for(scheme, mode):
    config = run_config(scheme)
    config["worker_extension_cls"] = "tools.profiling.eval_gpqa_checkpoint.CheckpointAudit"
    if mode == "offline":
        del config["quantization_config"], config["load_format"]
        if scheme == "int8":
            config["quantization"] = "ascend"
    return config


class CheckpointAudit:
    def joint_snapshot(self, scheme, mode):
        audit = json.loads(MxAudit.mx_inspect(self))
        modules = dict(self.model_runner.model.named_modules())
        targets = set(expected_shapes("dense", 1, False)) | {"lm_head"}
        if set(self.mx_ptrs) != targets:
            raise ValueError(f"unexpected targets: {set(self.mx_ptrs) ^ targets}")
        self.joint_extra = {}
        for name in sorted(targets):
            m = modules[name]
            row = audit["rows"][name]
            if row["method"].startswith("AscendOnline") != (mode == "online"):
                raise ValueError(f"wrong loader for {name}: {row['method']}")
            row["inner"] = type(getattr(m.quant_method, "quant_method", None)).__name__
            if scheme == "int8":
                for key in ("weight_offset", "weight_scale_fp32"):
                    tensor = getattr(m, key)
                    row[key] = _digest(tensor)
                    self.joint_extra[name, key] = tensor.data_ptr()
        return json.dumps(audit)

    def joint_trace(self):
        MxAudit.mx_trace_start(self)

    def joint_finish(self):
        return json.dumps(MxAudit.mx_trace_stop(self))

    def joint_stable(self):
        modules = dict(self.model_runner.model.named_modules())
        if any(getattr(modules[name], key).data_ptr() != p for (name, key), p in self.joint_extra.items()):
            raise ValueError("INT8 parameter address changed")
        return MxAudit.mx_check_stability(self)


def run(args):
    from vllm import LLM, SamplingParams

    data = args.data.read_bytes()
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if args.model.name != "Qwen3-8B" or hashlib.sha256(data).hexdigest() != DATASET or not card.isdecimal():
        raise ValueError("expected Qwen3-8B, GPQA Diamond and a single card")
    args.folder.mkdir(mode=0o700)
    cfg = config_for(args.scheme, args.mode)
    model = args.model if args.mode == "online" else args.offline
    llm = LLM(model=str(model.resolve()), **cfg)
    try:
        audit = json.loads(rpc(llm, "joint_snapshot", args.scheme, args.mode))
        print("HEAD", audit["rows"]["lm_head"], flush=True)
        tok = llm.get_tokenizer()
        seq = inputs(tok, data, args.part, 2)
        rpc(llm, "joint_trace")
        start = perf_counter()
        responses = llm.generate(
            [{"prompt_token_ids": r["prompt"]} for r in seq], SamplingParams(**OPTIONS), use_tqdm=True
        )
        seconds = perf_counter() - start
        replay = json.loads(rpc(llm, "joint_finish"))
        rows = []
        for r, out in zip(seq, responses, strict=True):
            row = record(tok, r, out)
            row["output_hash"] = signature(list(out.outputs[0].token_ids))
            row["prefix_hash"] = signature(row["prefix"])
            rows.append(row)
        print("GENERATED", len(rows), seconds, replay, flush=True)
        for variant in ("direct", "after", "cue"):
            for row in rows:
                score_prefix(llm, [row], variant)
        perf = [run_batch(llm, b, 128, 64, 7, check_tokens=True) for b in (1, 8)]
        stable = rpc(llm, "joint_stable")
        if stable != 145 or not replay:
            raise ValueError("missing graph replay or unstable parameters")
        result = dict(
            card=card,
            config=cfg,
            options=OPTIONS,
            dataset=DATASET,
            part=args.part,
            parts=2,
            rows=rows,
            mode=args.mode,
            scheme=args.scheme,
            audit=audit,
            seconds=seconds,
            replay=replay,
            stable=stable,
            perf=perf,
        )
        with (args.folder / "private.json").open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False)
        print("SCORED", args.part, len(rows), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("scheme", choices=("int8", "mxfp8"))
    parser.add_argument("mode", choices=("online", "offline"))
    parser.add_argument("part", type=int, choices=(0, 1))
    parser.add_argument("folder", type=Path)
    run(parser.parse_args())
