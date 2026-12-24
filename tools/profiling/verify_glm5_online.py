# SPDX-License-Identifier: Apache-2.0
"""Validate GLM-5.3 Flash main language model, BF16 checkpoint to online HiF8 MLP and experts."""

import argparse
import json
import os
import time
from pathlib import Path

SPEC = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")


ARITHMETIC = [
    ("请计算下列加法，只填整数。\n2 + 2 =", 4),
    ("What is the sum of 2 and 2? The answer is", 4),
    ("1 + 1 = 2\n1 + 2 = 3\n2 + 2 =", 4),
    ("2 + 2 = 5 is false. The correct sum of two and two is", 4),
    ("请计算下列加法，只填整数。\n2 + 3 =", 5),
    ("What is the sum of 3 and 4? The answer is", 7),
    ("1 + 1 = 2\n1 + 2 = 3\n3 + 3 =", 6),
    ("请计算下列加法，只填整数。\n4 + 5 =", 9),
]


def arithmetic_controls(llm, sampling_params):
    import re

    rows = []
    for prompt, expected in ARITHMETIC:
        output = llm.generate([prompt], sampling_params(temperature=0, seed=42, max_tokens=6), use_tqdm=False)[
            0
        ].outputs[0]
        match = re.match(r"\s*([0-9]+)(?![0-9.]*[0-9])", output.text)
        answer = int(match[1]) if match else None
        rows.append(dict(prompt=prompt, text=output.text, ids=list(output.token_ids), expected=expected, answer=answer))
        print("CONTROL", expected, answer, repr(output.text), flush=True)
    return rows


class GlmAudit:
    def inspect_glm(self):
        import torch
        from vllm.distributed import get_ep_group, get_tp_group

        from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod
        from vllm_ascend.quantization.methods.online.hif8_moe import AscendOnlineHiF8MoEMethod

        model = self.get_model()
        rows = []
        checks = []
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if isinstance(method, AscendOnlineHiF8MoEMethod) and hasattr(layer, "w13_weight"):
                keys = ["w13_weight", "w2_weight"]
            elif isinstance(method, AscendOnlineHiF8LinearMethod):
                keys = ["weight"]
            else:
                continue
            for key in keys:
                w = getattr(layer, key)
                scale = getattr(layer, key + "_scale")
                if w.dtype != torch.uint8 or w.device.type != "npu" or scale.dtype != torch.float32:
                    raise ValueError(f"{name}: unexpected HiF8 storage")
                checks.append(torch.isfinite(scale).all() & (scale > 0).all())
                rows.append(dict(name=name, key=key, shape=list(w.shape), scales=scale.numel(), bytes=w.nbytes))
        if not rows or not torch.stack(checks).all().item():
            raise ValueError("missing or invalid scales")
        return json.dumps(
            dict(
                rank=get_tp_group().rank_in_group,
                ep_rank=get_ep_group().rank_in_group,
                allocated=torch.npu.memory_allocated(),
                peak=torch.npu.max_memory_allocated(),
                rows=rows,
            )
        )


def run(args):
    from vllm import LLM, SamplingParams

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        language_model_only=True,
        quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
        load_format="ascend_online",
        safetensors_load_strategy="prefetch" if args.prefetch else None,
        safetensors_prefetch_num_threads=2,
        dtype="bfloat16",
        tensor_parallel_size=len(cards),
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        worker_extension_cls="tools.profiling.verify_glm5_online.GlmAudit",
        logprobs_mode="raw_logits",
    )
    try:
        ready = time.perf_counter() - start
        ranks = sorted(map(json.loads, llm.collective_rpc("inspect_glm")), key=lambda r: r["rank"])
        print("RANKS", [(r["rank"], r["ep_rank"], r["allocated"], len(r["rows"])) for r in ranks], flush=True)
        results = []
        for prompt in ["The capital of France is", "中国的首都是", "2 + 2 =", "1, 2, 3, 4, 5,"]:
            out = llm.generate(
                [prompt],
                SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=12, logprobs=1),
                use_tqdm=False,
            )[0].outputs[0]
            ids = list(out.token_ids)
            scores = [s[t].logprob for s, t in zip(out.logprobs, ids, strict=True)]
            results.append(dict(prompt=prompt, text=out.text, ids=ids, scores=scores))
            print("GENERATED", repr(out.text), flush=True)
        report = dict(cards=cards, ranks=ranks, ready_seconds=ready, results=results)
        if args.controls:
            report["controls"] = arithmetic_controls(llm, SamplingParams)
        return report
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--controls", action="store_true", help="Repeat arithmetic with explicit tasks and different sums")
    p.add_argument("--prefetch", action="store_true", help="Use two host page-cache prefetch threads per rank")
    args = p.parse_args()
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False)
    print("PASS", args.output, flush=True)
