# SPDX-License-Identifier: Apache-2.0
"""Record an ordered BF16 to MXFP8 or INT8 load on each local TP or EP rank."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.mxfp8_audit import _digest
from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids


class ParallelAudit:
    def inspect_loaded_weights(self, scheme="mxfp8"):
        """Hash final storage after closing the load-only memory measurement."""
        import torch

        from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
        from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod
        from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
        from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod

        if scheme == "int8":
            linear, moe = AscendOnlineInt8LinearMethod, AscendOnlineInt8MoEMethod
            types = (torch.int8, torch.bfloat16)
        else:
            linear, moe = AscendOnlineLinearMethod, AscendOnlineFusedMoEMethod
            types = (torch.float8_e4m3fn, torch.uint8)
        projections = {}
        experts = {}
        for name, module in self.model_runner.model.named_modules():
            method = getattr(module, "quant_method", None)
            if isinstance(method, linear):
                keys = ("weight",)
            elif isinstance(method, moe):
                keys = ("w13_weight", "w2_weight")
                experts[name] = expert_ids(module)
            else:
                continue
            for key in keys:
                weight = getattr(module, key)
                scale = getattr(module, key + "_scale")
                if (weight.dtype, scale.dtype) != types or weight.device.type != "npu" or weight.device != scale.device:
                    raise ValueError(f"Unpacked target {name}.{key}")
                unit = name if key == "weight" else f"{name}.{key}"
                projections[unit] = dict(
                    weight=_digest(weight),
                    scale=_digest(scale),
                    weight_shape=list(weight.shape),
                    scale_shape=list(scale.shape),
                )
        return json.dumps(dict(rank=self.rank, projections=projections, experts=experts))


def run(args):
    from vllm import LLM, SamplingParams

    cards = list(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
    if len(cards) not in (2, 4) or len(set(cards)) != len(cards):
        raise ValueError("Expose two or four distinct NPUs")
    moe = args.model_kind == "moe"
    if args.ep and not moe:
        raise ValueError("EP requires Qwen3.5 MoE")
    hashes = {
        name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")
    }
    from tools.profiling.verify_qwen3_int8 import RECIPE

    recipe = dict(RECIPE) if args.scheme == "int8" else {"linear": "mxfp8"}
    if moe:
        recipe.update(moe=recipe["linear"], ignore=["visual.*"])
    worker = "ParallelLoadWorker" if args.control else "ParallelTraceWorker"
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        load_format="ascend_online",
        tensor_parallel_size=len(cards),
        enable_expert_parallel=args.ep,
        language_model_only=moe,
        quantization_config=recipe,
        seed=42,
        enforce_eager=True,
        worker_cls="tools.profiling.online_quant_worker." + worker,
        worker_extension_cls="tools.profiling.parallel_load_memory.ParallelAudit",
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.65,
    )
    try:
        loads = [json.loads(x) for x in llm.collective_rpc("online_load_report")]
        for report in loads:
            # Addresses are needed only in the worker to match the allocator events.
            for unit in report.get("units", {}).values():
                unit.pop("address")
        print(
            "PEAK",
            [(x["rank"], x["device"], x["after"]["peak_allocated"], len(x.get("units", {}))) for x in loads],
            flush=True,
        )
        audits = [json.loads(x) for x in llm.collective_rpc("inspect_loaded_weights", args=(args.scheme,))]
        prompts = [
            llm.get_tokenizer().apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for q in (
                "What is the capital of France? Just the city name.",
                "请计算 17 + 25，只回答数字。",
                "中国的首都是哪里？只回答城市名。",
            )
        ]
        answers = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=16, seed=42), use_tqdm=False)
        outputs = [
            dict(inputs=list(r.prompt_token_ids), tokens=list(r.outputs[0].token_ids), text=r.outputs[0].text.strip())
            for r in answers
        ]
        print("OUTPUT", [r["text"] for r in outputs], flush=True)
        return dict(
            cards=cards,
            model=args.model_kind,
            scheme=args.scheme,
            ep=args.ep,
            control=args.control,
            hashes=hashes,
            loads=loads,
            audits=audits,
            outputs=outputs,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("model_kind", choices=("dense", "moe"), help="Qwen3-8B or Qwen3.5-35B-A3B")
    p.add_argument("output", type=Path)
    p.add_argument("--scheme", choices=("mxfp8", "int8"), default="mxfp8")
    p.add_argument("--ep", action="store_true")
    p.add_argument("--control", action="store_true", help="Only measure allocator highs, without conversion probes")
    args = p.parse_args()
    result = run(args)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print("SAVED", args.output, flush=True)
