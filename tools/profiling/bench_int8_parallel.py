# SPDX-License-Identifier: Apache-2.0
"""Run the same Qwen3.5-35B-A3B INT8 workload from a BF16 or ModelSlim checkpoint."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tools.profiling.benchmark_hif8_graph import PROMPTS
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions, score
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.mxfp8_audit import MxAudit, _digest
from tools.profiling.verify_qwen3_int8 import RECIPE, check_generation
from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Audit(MxAudit):
    def int8_audit(self, offline):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank

        model = self.model_runner.model
        projections = {}
        experts = {}
        self.pointers = {}
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if method is None:
                continue
            if hasattr(layer, "w13_weight_scale"):
                keys = ("w13_weight", "w2_weight")
                expected = "AscendFusedMoEMethod" if offline else "AscendOnlineInt8MoEMethod"
                experts[name] = expert_ids(layer)
            elif hasattr(layer, "weight_scale") and hasattr(layer, "weight"):
                keys = ("weight",)
                expected = "AscendLinearMethod" if offline else "AscendOnlineInt8LinearMethod"
            else:
                continue
            if type(method).__name__ != expected:
                raise ValueError(f"unexpected method at {name}: {type(method).__name__}")
            for key in keys:
                w, s, z = [getattr(layer, key + suffix) for suffix in ("", "_scale", "_offset")]
                if w.dtype != torch.int8 or s.dtype != torch.bfloat16 or z.dtype != s.dtype or z.count_nonzero().item():
                    raise ValueError(f"bad dynamic INT8 layout at {name}")
                if w.device.type != "npu" or w.device != s.device or z.device != w.device:
                    raise ValueError("unexpected device")
                if key != "w2_weight":
                    torch.testing.assert_close(
                        getattr(layer, key + "_scale_fp32").cpu(), s.cpu().float(), atol=0, rtol=0
                    )
                self.pointers[name + "." + key] = (w.data_ptr(), s.data_ptr())
                unit = name if key == "weight" else f"{name}.{key}"
                projections[unit] = dict(
                    weight=_digest(w), scale=_digest(s), weight_shape=list(w.shape), scale_shape=list(s.shape)
                )
        if len(projections) != 270 or len(experts) != 40:
            raise ValueError(f"incomplete projection set: {len(projections)}, {len(experts)}")
        return json.dumps(
            dict(
                rank=get_tensor_model_parallel_rank(),
                projections=projections,
                experts=experts,
                captured=sorted(self.model_runner.cudagraph_manager.captured_token_counts()),
            )
        )

    def stable_int8(self):
        model = self.model_runner.model
        for k, pair in self.pointers.items():
            if pair != (model.get_parameter(k).data_ptr(), model.get_parameter(k + "_scale").data_ptr()):
                raise ValueError("changed storage: " + k)
        return len(self.pointers)


def timed(llm, size):
    """Time scheduler resume to completed output, excluding enqueue and audit RPCs."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=128)
    core = llm.llm_engine.engine_core
    llm.collective_rpc("mx_trace_start")
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(PROMPTS[:size], params, use_tqdm=False)
    finally:
        start = time.perf_counter()
        core.call_utility("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=False)
    seconds = time.perf_counter() - start
    calls = llm.collective_rpc("mx_trace_stop")
    results = {r.prompt: list(r.outputs[0].token_ids) for r in outputs}
    if len(outputs) != size or len(results) != size or any(len(ids) != 128 for ids in results.values()):
        raise ValueError("wrong number of outputs")
    if any({int(k): n for k, n in row.items()} != {size: 127} for row in calls):
        raise ValueError(f"unexpected graph calls {calls}")
    return dict(
        size=size,
        seconds=seconds,
        calls=[{str(k): v for k, v in row.items()} for row in calls],
        tokens=digest([results[p] for p in PROMPTS[:size]]),
    )


def run(args):
    from vllm import LLM, SamplingParams

    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("wrong GPQA input")
    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    size = int(args.topology[-1])
    if len(cards) != size or len(set(cards)) != size:
        raise ValueError("wrong card map")
    config = (
        dict(quantization="ascend")
        if args.offline
        else dict(
            load_format="ascend_online", quantization_config=dict(RECIPE, moe=RECIPE["linear"], ignore=["visual.*"])
        )
    )
    llm = LLM(
        model=str(args.model),
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=size,
        enable_expert_parallel=args.topology.startswith("ep"),
        seed=42,
        **config,
        max_model_len=8448,
        max_num_batched_tokens=8448,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=4 * 1024**3,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]},
        worker_extension_cls="tools.profiling.bench_int8_parallel.Audit",
    )
    try:
        text = check_generation(llm)
        print("ANSWERS", text, flush=True)
        audits = sorted(
            map(json.loads, llm.collective_rpc("int8_audit", args=(args.offline,))), key=lambda x: x["rank"]
        )
        print("AUDITED", len(audits), flush=True)
        for batch in (1, 2, 4):
            timed(llm, batch)
        measures = []
        for i in range(7):
            for batch in [1, 2, 4] if i % 2 == 0 else [4, 2, 1]:
                measures.append(timed(llm, batch))
            print("MEASURED", i + 1, flush=True)
        probes = []
        for prompt in PROMPTS:
            params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=32, logprobs=5)
            out = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            probes.append(
                dict(
                    ids=list(out.token_ids),
                    scores=[
                        sorted([(k, v.logprob) for k, v in step.items()], key=lambda p: -p[1]) for step in out.logprobs
                    ],
                )
            )
        result = score(llm, data, batch_size=1)
        # Publish no benchmark questions, per-item labels or scores.
        gpqa = dict(
            dataset=DATASET,
            prompt_hash=result["prompt_hash"],
            correct=sum(correct(result)),
            choices=digest(predictions(result)),
            scores=digest(result["scores"]),
        )
        stable = llm.collective_rpc("stable_int8")
        return dict(
            topology=args.topology,
            offline=args.offline,
            cards=cards,
            answers=text,
            audits=audits,
            stable=stable,
            measures=measures,
            probes=probes,
            gpqa=gpqa,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("topology", choices=("tp2", "ep2", "tp4", "ep4"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output")
    os.umask(0o077)
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("SAVED", args.output)
