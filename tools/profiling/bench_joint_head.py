# SPDX-License-Identifier: Apache-2.0
"""Time two independent Qwen3-8B engines on one idle A5 in alternating blocks."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.eval_joint_head_gpqa import BATCHES, config, inspect, signature
from tools.profiling.mxfp8_audit import MxAudit, _digest
from tools.profiling.verify_online_lm_head import head_storage

VARIANTS = ("base", "graph")
BLOCKS = 8


def settings(scheme, variant, trace):
    if scheme not in ("int8", "mxfp8") or variant not in VARIANTS:
        raise ValueError("invalid head variant")
    cfg = config(f"{scheme}-{variant}")
    worker = "LayerwiseTraceWorker" if trace else "LoadPeakWorker"
    cfg.update(
        worker_cls="tools.profiling.online_quant_worker." + worker,
        worker_extension_cls="tools.profiling.bench_joint_head.PairAudit",
        gpu_memory_utilization=0.35,
    )
    return cfg


def order(block, reverse):
    a, b = VARIANTS
    return [b, a, a, b] if (block + int(reverse)) % 2 else [a, b, b, a]


class PairAudit:
    def head_snapshot(self, tag):
        model = self.model_runner.model
        self.pair_params = inspect(model, tag)
        backbone = {}
        scheme = tag.split("-")[0]
        fields = ["weight", "weight_scale"]
        if scheme == "int8":
            fields += ["weight_offset", "weight_scale_fp32"]
        for name, m in model.named_modules():
            if name in self.pair_params[0]:
                backbone[name] = {k: _digest(getattr(m, k)) for k in fields}
        head = model.lm_head
        online = tag.endswith("-graph")
        storage = head_storage(head, scheme) if online else dict(weight=head.weight.untyped_storage().nbytes())
        from vllm_ascend.ascend_config import get_ascend_config

        return json.dumps(
            dict(
                pid=os.getpid(),
                head=type(head.quant_method).__name__,
                backbone=backbone,
                storage=storage,
                fusion=get_ascend_config().ascend_compilation_config.fuse_norm_quant,
            )
        )

    def start_pair_trace(self):
        MxAudit.mx_trace_start(self)

    def stop_pair_trace(self):
        return json.dumps(MxAudit.mx_trace_stop(self))

    def verify_pair(self, tag):
        return inspect(self.model_runner.model, tag) == self.pair_params


def rpc(engine, name, *args):
    (result,) = engine.collective_rpc(name, args=args)
    return result


def measure(engine, prompts, params):
    start = perf_counter()
    answers = engine.generate(prompts, params, use_tqdm=False)
    elapsed = perf_counter() - start
    if len(answers) != len(prompts):
        raise ValueError("incomplete batch")
    ttft = []
    tpot = []
    tokens = []
    for answer, prompt in zip(answers, prompts, strict=True):
        ids = list(answer.outputs[0].token_ids)
        if list(answer.prompt_token_ids) != prompt["prompt_token_ids"] or len(ids) != 64:
            raise ValueError("incorrect workload")
        m = answer.metrics
        ttft.append(1000 * m.first_token_latency)
        tpot.append(1000 * (m.last_token_ts - m.first_token_ts) / 63)
        tokens.append(ids)
    return dict(elapsed=elapsed, ttft=ttft, tpot=tpot, output=signature(tokens))


def run(model, scheme, trace, directory):
    from vllm import LLM, SamplingParams

    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not visible.isdecimal() or model.name != "Qwen3-8B" or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
        raise ValueError("expected Qwen3-8B, one physical card and spawn")
    directory.mkdir()
    engines = {}
    meta = {}
    times = []
    reverse = not trace
    variants = list(reversed(VARIANTS)) if reverse else list(VARIANTS)
    with ExitStack() as stack:
        for v in variants:
            tag = scheme + "-" + v
            os.environ["VLLM_CACHE_ROOT"] = str(directory.resolve() / ("cache-" + v))
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(directory.resolve() / ("inductor-" + v))
            print("ENGINE", tag, flush=True)
            engine = engines[v] = LLM(model=str(model), **settings(scheme, v, trace))
            stack.callback(engine.llm_engine.engine_core.shutdown, timeout=30)
            load = json.loads(rpc(engine, "online_load_report"))
            snapshot = json.loads(rpc(engine, "head_snapshot", tag))
            if snapshot["backbone"] != meta.get(variants[0], snapshot)["backbone"]:
                raise ValueError("different backbone weights")
            meta[v] = dict(**snapshot, load=load, settings=settings(scheme, v, trace))
            (directory / f"{v}.json").write_text(json.dumps(meta[v]), encoding="utf8")
            print("LOADED", tag, len(load["converted"]), load["after"]["peak_allocated"], flush=True)

        params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, seed=42)
        prompts = {b: workload(engines["base"].get_tokenizer(), b, 128) for b in BATCHES}
        replay = {}
        for v in variants:
            llm = engines[v]
            rpc(llm, "start_pair_trace")
            for b in BATCHES:
                measure(llm, prompts[b], params)
            replay[v] = json.loads(rpc(llm, "stop_pair_trace"))
            if any(replay[v].get(str(b), 0) < 1 for b in BATCHES):
                raise ValueError("missing decode replay")
        for b in reversed(BATCHES) if reverse else BATCHES:
            for v in order(0, reverse):
                measure(engines[v], prompts[b], params)
            for block in range(BLOCKS):
                for pos, v in enumerate(order(block, reverse)):
                    times.append(
                        dict(batch=b, block=block, position=pos, variant=v, **measure(engines[v], prompts[b], params))
                    )
            print("TIMED", scheme, b, BLOCKS, flush=True)
        for v in variants:
            if not rpc(engines[v], "verify_pair", scheme + "-" + v):
                raise ValueError("a parameter address changed")
        result = dict(
            card=visible,
            scheme=scheme,
            trace=trace,
            order=variants,
            replay=replay,
            times=times,
            prompts={str(k): signature(v) for k, v in prompts.items()},
        )
    (directory / "run.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    print("PASS", scheme, trace, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    p.add_argument("directory", type=Path)
    p.add_argument("--trace", action="store_true", help="Trace BF16 lifetimes and launch the BF16 head first")
    args = p.parse_args()
    os.umask(0o077)
    run(args.model, args.scheme, args.trace, args.directory)
