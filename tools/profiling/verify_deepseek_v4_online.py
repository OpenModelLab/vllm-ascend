# SPDX-License-Identifier: Apache-2.0
"""Validate DeepSeek V4 Flash with FP8 shared experts converted to HiF8 and routed FP4 retained."""

import argparse
import json
import os
import time
from pathlib import Path

SPEC = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")


class DeepseekAudit:
    def inspect_deepseek(self, reference=False):
        import torch
        from vllm.distributed import get_ep_group, get_tp_group

        from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod
        from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDSDynamicFusedMoEMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod

        model = self.get_model()
        rows = []
        checks = []
        routed = []
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if isinstance(getattr(method, "quant_method", None), AscendW4A8MXFPDSDynamicFusedMoEMethod) and hasattr(
                layer, "w13_weight"
            ):
                routed.append(dict(name=name, dtype=str(layer.w13_weight.dtype), shape=list(layer.w13_weight.shape)))
                continue
            if reference and ".shared_experts." in name and name.endswith((".gate_up_proj", ".down_proj")):
                if not isinstance(getattr(method, "quant_method", None), AscendW8A8MXFP8DSDynamicLinearMethod):
                    raise ValueError(f"{name}: expected DS MXFP8")
                w = layer.weight
                scale = layer.weight_scale
                if w.device.type != "npu" or scale.device.type != "npu" or scale.element_size() != 1:
                    raise ValueError(f"{name}: unexpected MXFP8 storage")
                rows.append(
                    dict(
                        name=name,
                        key="weight",
                        shape=list(w.shape),
                        scales=scale.numel(),
                        bytes=w.nbytes,
                        dtype=str(w.dtype),
                        scale_dtype=str(scale.dtype),
                    )
                )
                continue
            if isinstance(method, AscendOnlineHiF8LinearMethod):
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
        if not rows or (bool(checks) if reference else not checks or not torch.stack(checks).all().item()):
            raise ValueError("missing or invalid scales")
        return json.dumps(
            dict(
                rank=get_tp_group().rank_in_group,
                ep_rank=get_ep_group().rank_in_group,
                allocated=torch.npu.memory_allocated(),
                peak=torch.npu.max_memory_allocated(),
                rows=rows,
                routed=routed,
            )
        )


def run(args):
    from vllm import LLM, SamplingParams

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        tokenizer_mode="deepseek_v4",
        quantization_config=None if args.reference else dict(targets={"*.shared_experts.*": SPEC}),
        safetensors_load_strategy="prefetch",
        block_size=32,
        kv_cache_dtype="fp8",
        attention_config={"indexer_kv_dtype": "fp8"},
        dtype="bfloat16",
        tensor_parallel_size=len(cards),
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=5 * 1024**3,
        gpu_memory_utilization=0.94,
        worker_extension_cls="tools.profiling.verify_deepseek_v4_online.DeepseekAudit",
        logprobs_mode="raw_logits",
    )
    try:
        ready = time.perf_counter() - start
        ranks = sorted(
            map(json.loads, llm.collective_rpc("inspect_deepseek", args=(args.reference,))), key=lambda r: r["rank"]
        )
        print(
            "RANKS",
            [(r["rank"], r["ep_rank"], r["allocated"], len(r["rows"]), len(r["routed"])) for r in ranks],
            flush=True,
        )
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
        return dict(reference=args.reference, cards=cards, ranks=ranks, ready_seconds=ready, results=results)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", action="store_true", help="Use the default DS MXFP8 shared projections")
    args = p.parse_args()
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False)
    print("PASS", args.output, flush=True)
