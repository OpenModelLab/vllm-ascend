# SPDX-License-Identifier: Apache-2.0
"""Load actual DeepSeek shared experts through vLLM's online projection loaders."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu as npu
from safetensors import safe_open
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.base_config import resolve_quant_method

from tools.profiling.verify_qwen3_hif8 import SPEC
from vllm_ascend.quantization.configs.fp8_config import AscendDeepseekV4FP8Config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online.block_hif8 import BlockLinearSource
from vllm_ascend.quantization.methods.w8a8 import fp8_block, w8a8_hif8


def validate(layer, w, s, block, x):
    assert s.dtype == torch.float8_e8m0fnu and w.dtype == torch.float8_e4m3fn
    raw = s.view(torch.uint8)
    assert (raw != 255).all()
    scale = torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw.int() - 127)
    r, c = w.shape
    values = w.float() * scale[(torch.arange(r) // block)[:, None], torch.arange(c) // block]
    lo, hi = values.aminmax(dim=-1)
    target = torch.maximum(-lo, hi).clamp_min(1e-12) / 16
    codes = npu.npu_dtype_cast((values / target[:, None]).bfloat16().npu(), npu.hifloat8)
    torch.testing.assert_close(layer.weight_scale.cpu(), target, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight.T.contiguous().cpu(), codes.cpu(), rtol=0, atol=0)
    y = layer.quant_method.apply(layer, x)
    q, a = npu.npu_dynamic_quant(x, dst_type=npu.hifloat8, quant_mode="pertensor", dst_type_max=16.0)

    def decode(t):
        return npu.npu_dtype_cast(t, torch.bfloat16, input_dtype=npu.hifloat8).cpu().float()

    ref = (decode(q) * a.item()) @ (decode(codes) * target[:, None]).T
    diff = (y.cpu().float() - ref).norm() / ref.norm()
    assert torch.isfinite(diff) and diff.item() < 0.005, diff.item()
    return y, dict(
        name=layer.prefix, weight=w.numel(), scales=s.numel(), channels=r, exact=True, relative_l2=diff.item()
    )


def check_model(root, index):
    config = json.loads((root / "config.json").read_text())
    recipe = config["quantization_config"]
    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    count = config.get("text_config", config)["num_hidden_layers"]
    for i in range(count) if index is None else [index]:
        assert 0 <= i < count
        yield check(root, i, recipe, mapping)
        if i % 8 == 7:
            gc.collect()


@torch.no_grad()
def check(root, index, recipe, mapping):
    prefix = f"model.layers.{index}.mlp.shared_experts"
    qc = AscendDeepseekV4FP8Config.from_config(recipe)
    qc.online_quantization_config = AscendOnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*.shared_experts.*": SPEC})
    )
    assert recipe["scale_fmt"] == "ue8m0"

    def read(part, key):
        name = f"layers.{index}.ffn.shared_experts.{part}.{key}"
        f = (root / mapping[name]).resolve()
        assert f.parent == root.resolve()
        with safe_open(f, framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    results = []
    for merged, parts in ((True, ("w1", "w3")), (False, ("w2",))):
        weights = [read(p, "weight") for p in parts]
        scales = [read(p, "scale") for p in parts]
        widths = [len(w) for w in weights]
        k = weights[0].shape[1]
        cls = MergedColumnParallelLinear if merged else RowParallelLinear
        # Single-rank projection fixture. Retain the real v2 loader, meta
        # processing, configuration resolution and target kernel.
        layer = cls.__new__(cls)
        torch.nn.Module.__init__(layer)
        layer.tp_rank, layer.tp_size = 0, 1
        layer.prefix = prefix + (".gate_up_proj" if merged else ".down_proj")
        layer.output_sizes = widths
        layer.shard_ids = tuple(range(len(widths)))
        layer.loaded_shard_ids = {}
        layer.padding_size = 0
        layer.bias = None
        layer.quant_config = qc
        layer.skip_weight_nz_conversion = True
        layer.quant_method = resolve_quant_method(qc, layer, layer.prefix)
        assert isinstance(layer.quant_method.requantization_source, BlockLinearSource)
        with torch.device("npu"):
            layer.quant_method.create_weights(
                layer, k, widths, k, sum(widths), torch.bfloat16, weight_loader=layer.weight_loader_v2
            )
            assert layer.weight.is_meta and layer.weight_scale.is_meta
            for i, (w, s) in enumerate(zip(weights, scales, strict=True)):
                shard = (i,) if merged else ()
                layer.weight.weight_loader(layer.weight, w, *shard)
                assert layer.weight.is_meta
                layer.weight_scale.weight_loader(layer.weight_scale, s, *shard)
        assert not layer.quant_method.requantization_source_parameters
        assert layer.weight.dtype == torch.uint8 and layer.weight.device.type == "npu"
        if merged:
            x = torch.randn(8, k, generator=torch.Generator().manual_seed(420)).bfloat16().npu()
        y, row = validate(layer, torch.cat(weights), torch.cat(scales), recipe["weight_block_size"][0], x)
        if merged:
            x = npu.npu_swiglu(y)
        results.append(row)
        print("AUDIT", root.name, row, flush=True)
    return dict(model=root.name, layer=index, block=qc.weight_block_size, rows=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--layer", type=int, help="Default: all main-model shared experts")
    args = p.parse_args()
    assert torch.npu.device_count() == 1
    cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16), quant_config=None)
    with (
        patch.object(w8a8_hif8, "get_current_vllm_config", return_value=cfg),
        patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config", return_value=cfg),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm_ascend.quantization.method_adapters.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm_ascend.quantization.method_adapters.mlp_tp_enable", return_value=False),
        patch.object(fp8_block, "_mx_quantize", side_effect=AssertionError("unexpected MXFP8")),
    ):
        results = [record for root in args.roots for record in check_model(root, args.layer)]
    args.output.write_text(json.dumps(results))
    print("PASS", args.output, len(results))
