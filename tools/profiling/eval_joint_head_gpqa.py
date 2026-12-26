# SPDX-License-Identifier: Apache-2.0
"""Qwen3-8B GPQA with matched backbones and independently measured decode workloads."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.bench_qwen3_mxfp8 import run_batch
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions, score
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.mxfp8_audit import MxAudit, _digest
from tools.profiling.verify_online_lm_head import audit_head, head_recipe, inspect_backbone

TRIALS = ("bf16", "int8-base", "int8-graph", "int8-split", "int8-eager", "mxfp8-base", "mxfp8-graph")
BATCHES = (1, 8)


def config(tag):
    if tag not in TRIALS:
        raise ValueError("unknown GPQA trial")
    cfg = dict(
        dtype="bfloat16",
        tensor_parallel_size=1,
        language_model_only=True,
        enable_prefix_caching=False,
        seed=42,
        disable_log_stats=False,
        max_model_len=8448,
        max_num_batched_tokens=8448,
        max_num_seqs=8,
        kv_cache_memory_bytes=3 * 1024**3,
        worker_extension_cls="tools.profiling.eval_joint_head_gpqa.HeadScoring",
        enforce_eager=tag.endswith("-eager"),
    )
    if not cfg["enforce_eager"]:
        cfg["compilation_config"] = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8])
    if tag != "bf16":
        recipe = head_recipe(tag.split("-")[0], True)
        if tag.endswith("-base"):
            del recipe["lm_head"]
        cfg.update(load_format="ascend_online", quantization_config=recipe)
    if tag == "int8-split":
        cfg["additional_config"] = {"ascend_compilation_config": {"fuse_norm_quant": False}}
    return cfg


def signature(obj):
    return hashlib.sha256(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inspect(model, tag):
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    head = model.lm_head
    if not isinstance(head, ParallelLMHead) or head.tp_size != 1 or head.org_vocab_size != 151936:
        raise ValueError("expected an unsharded Qwen3-8B vocabulary")
    if tag == "bf16":
        if any(type(getattr(m, "quant_method", None)).__name__.startswith("AscendOnline") for m in model.modules()):
            raise ValueError("BF16 run contains online layers")
        methods, ptrs = {}, {}
    else:
        methods, ptrs = inspect_backbone(model, tag.split("-")[0])
    if tag == "bf16" or tag.endswith("-base"):
        if head.weight.dtype != torch.bfloat16 or tuple(head.weight.shape) != (151936, 4096):
            raise ValueError("expected a BF16 head")
    else:
        ptrs["scale"] = head.weight_scale.data_ptr()
    ptrs["lm_head"] = head.weight.data_ptr()
    return methods, ptrs


class HeadScoring:
    def start_scoring(self, tag):
        model = self.model_runner.model
        self.before_gp = inspect(model, tag)
        self.gp_rows = []
        self.gp_compute = model.compute_logits

        def record(hidden_states):
            scores = self.gp_compute(hidden_states)
            if list(scores.shape) != [1, 151936] or list(hidden_states.shape) != [1, 4096]:
                raise ValueError("expected one complete vocabulary row")
            self.gp_rows.append((hidden_states.detach().clone(), scores.detach().clone()))
            return scores

        model.compute_logits = record

    def finish_scoring(self, tag, root, ids):
        import torch
        from vllm.config import set_current_vllm_config

        from vllm_ascend.ascend_config import get_ascend_config

        model = self.model_runner.model
        model.compute_logits = self.gp_compute
        del self.gp_compute
        samples = self.gp_rows
        del self.gp_rows
        if len(samples) != 198 or inspect(model, tag) != self.before_gp:
            raise ValueError("wrong sample count or parameters changed")
        head = model.lm_head
        with set_current_vllm_config(self.vllm_config):
            norm = get_ascend_config().ascend_compilation_config.fuse_norm_quant
            audit = None
            if tag != "bf16" and not tag.endswith("-base"):
                audit = audit_head(model, root, tag.split("-")[0], samples)
        h = torch.cat([x for x, _ in samples])
        y = torch.cat([s for _, s in samples]).float()
        if not torch.isfinite(y).all().item() or not torch.isfinite(h).all().item():
            raise ValueError("nonfinite GPQA projection")
        return json.dumps(
            dict(
                backbone=len(self.before_gp[0]),
                head=type(head.quant_method).__name__,
                head_bytes=head.weight.untyped_storage().nbytes(),
                hidden=_digest(h),
                vocabulary=_digest(y),
                norm_quant=norm,
                audit=audit,
                choices=y[:, ids].cpu().tolist(),
            ),
            allow_nan=False,
        )

    def begin_replay(self):
        MxAudit.mx_trace_start(self)

    def end_replay(self):
        return json.dumps(MxAudit.mx_trace_stop(self))

    def stable_gp(self, tag):
        return self.before_gp == inspect(self.model_runner.model, tag)


def run(model, data, tag):
    from vllm import LLM

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or model.name != "Qwen3-8B" or hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("expected one A5, Qwen3-8B and the complete GPQA Diamond split")
    settings = config(tag)
    llm = LLM(model=str(model), **settings)
    try:

        def rpc(name, *args):
            (result,) = llm.collective_rpc(name, args=args)
            return result

        rpc("start_scoring", tag)
        gp = score(llm, data, batch_size=1)
        report = json.loads(rpc("finish_scoring", tag, str(model), gp["labels"]))
        choices = report.pop("choices")
        if predictions(dict(gp, scores=choices)) != predictions(gp):
            raise ValueError("raw projection choices differ from sampler logprobs")
        graph = not settings["enforce_eager"]
        if graph:
            rpc("begin_replay")
            for b in BATCHES:
                run_batch(llm, b, 128, 8, 1)
        replays = json.loads(rpc("end_replay")) if graph else {}
        if graph and any(not replays.get(str(b)) for b in BATCHES):
            raise ValueError("missing graph replays")
        # The scoring wrappers and graph trace have both been removed.
        bench = [run_batch(llm, b, 128, 64, 7) for b in BATCHES]
        if not rpc("stable_gp", tag):
            raise ValueError("parameters changed during benchmark")
        print("VERIFIED", tag, sum(correct(gp)), replays, flush=True)
        return dict(
            tag=tag,
            card=card,
            model=model.name,
            settings=config(tag),
            worker=report,
            replays=replays,
            bench=bench,
            gpqa=gp,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("output", type=Path, help="Private temporary JSON with GPQA scores and answer keys")
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("provide a new output file")
    result = run(args.model, args.data.read_bytes(), args.trial)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("PASS", args.trial, flush=True)
