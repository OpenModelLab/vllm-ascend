# SPDX-License-Identifier: Apache-2.0
"""Verify refusal of explicit online head recipes on a real tied Qwen3.5-2B."""

import argparse
import json
import os
from pathlib import Path

from tools.profiling.verify_online_lm_head import fingerprint, head_recipe

REFUSAL = "Ascend online lm_head requires untied embeddings"
EMBED = "model.language_model.embed_tokens.weight"
TARGET = "*.mlp.down_proj"


def recipe(scheme, mode):
    if mode == "tied-base" and scheme == "bf16":
        return None
    spec = head_recipe(scheme, False)["lm_head"]
    if mode == "tied-reject":
        return {"lm_head": spec}
    if mode == "tied-target":
        return {"targets": {"*.lm_head": spec}}
    if mode == "tied-keep":
        return {"targets": {TARGET: spec}}
    raise ValueError("unknown tied head test")


def validate_source(config, weights):
    text = config["text_config"]
    if (
        config["model_type"] != "qwen3_5"
        or text["num_hidden_layers"] != 24
        or text["hidden_size"] != 2048
        or text["vocab_size"] != 248320
        or not config.get("tie_word_embeddings")
        or not text.get("tie_word_embeddings")
        or config.get("quantization_config")
        or EMBED not in weights
        or any(k.endswith("lm_head.weight") for k in weights)
    ):
        raise ValueError("expected tied Qwen3.5-2B checkpoint")


class TiedAudit:
    def tied_audit(self):
        import torch

        model = self.model_runner.model
        modules = dict(model.named_modules())
        (embed,) = [m for n, m in modules.items() if n.endswith("embed_tokens")]
        (head,) = [m for n, m in modules.items() if n.endswith("lm_head")]
        selected = {
            n: type(m.quant_method).__name__
            for n, m in modules.items()
            if type(getattr(m, "quant_method", None)).__name__.startswith("AscendOnline")
        }
        if (
            head.weight is not embed.weight
            or embed.weight.dtype != torch.bfloat16
            or tuple(embed.weight.shape) != (248320, 2048)
            or hasattr(head, "weight_scale")
        ):
            raise ValueError("shared BF16 parameter lost")
        ptr = embed.weight.data_ptr()
        if not ptr or ptr != getattr(self, "tied_ptr", ptr):
            raise ValueError("tied parameter moved")
        self.tied_ptr = ptr
        return json.dumps(
            dict(
                shared=True,
                shape=list(embed.weight.shape),
                digest=fingerprint(embed.weight),
                selected=selected,
                method=type(head.quant_method).__name__,
            )
        )


def run(model, scheme, mode):
    from safetensors import safe_open
    from vllm import LLM, SamplingParams

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise ValueError("run one in-process engine on one idle NPU")
    weights = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    validate_source(json.loads((model / "config.json").read_bytes()), weights)
    config = recipe(scheme, mode)
    result = dict(card=card, scheme=scheme, mode=mode, config=config)
    try:
        llm = LLM(
            model=str(model),
            dtype="bfloat16",
            language_model_only=True,
            quantization_config=config,
            max_model_len=1024,
            max_num_batched_tokens=2048,
            max_num_seqs=4,
            enable_prefix_caching=False,
            seed=42,
            enforce_eager=True,
            kv_cache_memory_bytes=2 * 1024**3,
            worker_extension_cls="tools.profiling.verify_tied_head.TiedAudit",
        )
    except ValueError as exc:
        if mode not in ("tied-reject", "tied-target") or REFUSAL not in str(exc):
            raise
        return dict(result, refusal=REFUSAL)
    try:
        if mode in ("tied-reject", "tied-target"):
            raise ValueError("explicit head selected on a tied model without refusal")
        (before,) = llm.collective_rpc("tied_audit")
        prompts = ["The capital of France is", "2+2=", "中国的首都是"]
        outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True), use_tqdm=False)
        (after,) = llm.collective_rpc("tied_audit")
        state = json.loads(after)
        if before != after:
            raise ValueError("tied weights or selected methods changed")
        with safe_open(model / weights[EMBED], framework="pt", device="cpu") as f:
            if state["digest"] != fingerprint(f.get_tensor(EMBED)):
                raise ValueError("shared parameter differs from checkpoint")
        return dict(result, **state, ids=[list(o.outputs[0].token_ids) for o in outputs])
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("scheme", choices=("bf16", "int8", "mxfp8"))
    p.add_argument("mode", choices=("tied-base", "tied-reject", "tied-target", "tied-keep"))
    p.add_argument("report", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    result = run(args.model, args.scheme, args.mode)
    with args.report.open("x") as f:
        json.dump(result, f)
    print("PASS", args.mode, args.scheme, len(result.get("selected", {})))
