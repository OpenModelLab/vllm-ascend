# SPDX-License-Identifier: Apache-2.0
"""Compare CLI, Python and JSON online quantization selection without running an engine."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from pydantic import TypeAdapter
from vllm.config.quantization import QuantizationConfigArgs, resolve_quantization_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.weight_utils import get_quant_config
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod
from vllm_ascend.quantization.methods.online.hif8_moe import AscendOnlineHiF8MoEMethod
from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.online.lm_head import AscendOnlineMXFP8LMHeadMethod
from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod

INT8 = {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}
HIF8 = {"weight": "hif8_per_channel_static", "activation": "hif8_per_tensor_dynamic"}
QKV = "model.layers.0.self_attn.qkv_proj"
OUT_PROJ = "model.layers.0.self_attn.o_proj"
MOE = "model.layers.0.mlp.experts"
HEAD = "lm_head"
LAYERS = {QKV: LinearBase, OUT_PROJ: LinearBase, MOE: RoutedExperts, HEAD: ParallelLMHead}
CASES = [
    (
        "mx_ignore",
        dict(linear="mxfp8", moe="mxfp8", ignore=["*.o_proj"]),
        {QKV: AscendOnlineLinearMethod, MOE: AscendOnlineFusedMoEMethod},
    ),
    (
        "int8_dynamic",
        dict(linear=INT8, moe=INT8),
        {QKV: AscendOnlineInt8LinearMethod, OUT_PROJ: AscendOnlineInt8LinearMethod, MOE: AscendOnlineInt8MoEMethod},
    ),
    ("head", dict(lm_head="mxfp8"), {HEAD: AscendOnlineMXFP8LMHeadMethod}),
    (
        "fp8_plus_head",
        dict(linear="mxfp8", lm_head="mxfp8"),
        {HEAD: AscendOnlineMXFP8LMHeadMethod, QKV: "existing_repack", OUT_PROJ: "existing_repack"},
    ),
    (
        "fused_targets",
        dict(targets={"*.q_proj": INT8, "*.k_proj": INT8, "*.v_proj": INT8}),
        {QKV: AscendOnlineInt8LinearMethod},
    ),
    ("unmatched", dict(targets={"*.missing": "mxfp8"}), {}),
    ("hif8_linear", dict(linear=HIF8), {QKV: AscendOnlineHiF8LinearMethod, OUT_PROJ: AscendOnlineHiF8LinearMethod}),
    ("hif8_experts", dict(moe=HIF8), {MOE: AscendOnlineHiF8MoEMethod}),
    (
        "hif8_joint",
        dict(moe=HIF8, linear=HIF8),
        {QKV: AscendOnlineHiF8LinearMethod, OUT_PROJ: AscendOnlineHiF8LinearMethod, MOE: AscendOnlineHiF8MoEMethod},
    ),
    ("hif8_invalid_moe", dict(moe=dict(HIF8, activation="mxfp8")), "OQ_CAPABILITY"),
    ("hif8_head", dict(lm_head=HIF8), "OQ_CAPABILITY"),
    ("hif8_target", dict(targets={"*.o_proj": HIF8}), {OUT_PROJ: AscendOnlineHiF8LinearMethod}),
    ("hif8_moe_target", dict(targets={"*.experts": HIF8}), {MOE: AscendOnlineHiF8MoEMethod}),
    ("hif8_head_target", dict(targets={"lm_head": HIF8}), "OQ_CAPABILITY"),
    ("hif8_weight_only", dict(linear=HIF8["weight"]), "OQ_CAPABILITY"),
    ("hif8_act_only", dict(linear=dict(weight="mxfp8", activation=HIF8["activation"])), "OQ_CAPABILITY"),
    ("hif8_from_fp8", dict(linear=HIF8), "OQ_CAPABILITY"),
    ("int8_omitted", dict(linear=dict(weight=INT8["weight"])), "requires explicit"),
    ("int8_null", dict(linear=dict(INT8, activation=None)), "requires explicit"),
    ("int8_wrong_activation", dict(linear=dict(INT8, activation="mxfp8")), "requires explicit"),
    ("missing_shard", dict(targets={"*.q_proj": "mxfp8"}), "unmatched shards"),
    ("direct_precedence", dict(targets={"*.q_proj": INT8, "*.qkv_proj": "mxfp8"}), {QKV: AscendOnlineLinearMethod}),
    ("duplicate_pattern", dict(targets={"*.qkv_proj": "mxfp8", "*": "mxfp8"}), "multiple"),
    ("conflicting_shards", dict(targets={"*.q_proj": INT8, "*.k_proj": "mxfp8", "*.v_proj": "mxfp8"}), "different"),
]


def selection(args, checkpoint):
    if checkpoint:
        hf = SimpleNamespace(
            quantization_config=dict(
                quant_method="fp8",
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
                modules_to_not_convert=[HEAD],
            )
        )
        model = SimpleNamespace(quantization="fp8", hf_config=hf, quantization_config=args)
        cfg = get_quant_config(model, SimpleNamespace()).online_quantization_config
    else:
        cfg = AscendOnlineQuantizationConfig(args)
    cfg.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    selected = {}
    for prefix, layer in LAYERS.items():
        method = cfg.resolve_quant_method_cls(layer, prefix)
        if method is not None:
            selected[prefix] = method[-1].__name__
        elif prefix in cfg.quantized_layers:
            selected[prefix] = cfg.quantized_layers[prefix][0]
    return dict(selected=selected, unmatched=cfg.unmatched_target_patterns)


def run(model):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    adapter = TypeAdapter(QuantizationConfigArgs)
    results = []
    for case, raw, expect in CASES:
        cli = EngineArgs.from_cli_args(
            parser.parse_args(
                ["--model", model, "--load-format", "ascend_online", "--quantization-config", json.dumps(raw)]
            )
        )
        python = EngineArgs(model=model, load_format="ascend_online", quantization_config=raw)
        assert cli.load_format == python.load_format == "ascend_online"
        mode = "fp8" if case in ("fp8_plus_head", "hif8_from_fp8") else "online"
        a, b = [resolve_quantization_config(mode, x.quantization_config) for x in (cli, python)]
        encoded = adapter.dump_json(a)
        restored = adapter.validate_json(encoded)
        assert a == b == restored and adapter.dump_json(b) == adapter.dump_json(restored) == encoded
        if case in ("int8_null", "int8_omitted"):
            assert json.loads(encoded)["linear"] == raw["linear"]
        outcomes = []
        for args in (a, b, restored):
            try:
                result = selection(args, mode == "fp8")
            except ValueError as exc:
                if not isinstance(expect, str) or expect not in str(exc):
                    raise
                result = dict(rejected=str(exc))
            else:
                assert isinstance(expect, dict), case
                expected = {k: v if isinstance(v, str) else v.__name__ for k, v in expect.items()}
                assert result["selected"] == expected, (case, result, expected)
                unused = {"unmatched": ["*.missing"], "direct_precedence": ["*.q_proj"]}
                assert result["unmatched"] == unused.get(case, []), case
            outcomes.append(result)
        assert outcomes[0] == outcomes[1] == outcomes[2]
        print("AUDIT", case, outcomes[0], flush=True)
        results.append(dict(case=case, raw=raw, encoded=json.loads(encoded), **outcomes[0]))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="Local model directory for offline EngineArgs initialization")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    values = run(args.model)
    args.output.write_text(json.dumps(values))
    print("PASS", args.output, len(values))
