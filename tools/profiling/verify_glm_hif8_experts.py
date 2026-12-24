# SPDX-License-Identifier: Apache-2.0
"""Evaluate a complete GLM-5.3-Flash routed expert layer with assigned tokens."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu as npu
from safetensors import safe_open

from vllm_ascend.ops.fused_moe.moe_mlp import MoEActivation, _unified_apply_activation
from vllm_ascend.quantization.methods.online.hif8_moe import encode_experts
from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic, w8a8_hif8


def read_layer(root, index):
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    assert cfg["model_type"] == "glm5_next_text" and 0 <= index < cfg["num_hidden_layers"]
    size = cfg["hidden_size"]
    width = cfg["moe_intermediate_size"]
    count = cfg["n_routed_experts"]
    assert (count, size, width) == (288, 4096, 2048)
    assert cfg["hidden_act"] == "silu"
    layer = torch.nn.Module()
    layer.layer_name = f"model.language_model.layers.{index}.mlp.experts"
    layer.use_ep = False
    layer.expert_map = None
    layer.num_experts = count
    layer.moe_config = SimpleNamespace(
        num_experts=count,
        num_logical_experts=count,
        num_local_experts=count,
        hidden_dim=size,
        hidden_dim_unpadded=size,
        intermediate_size_per_partition=width,
        intermediate_size_per_partition_unpadded=width,
        tp_rank=0,
        tp_size=1,
    )
    layer.w13_weight = torch.nn.Parameter(
        torch.empty(count, 2 * width, size, dtype=torch.bfloat16, device="npu"), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.empty(count, size, width, dtype=torch.bfloat16, device="npu"), requires_grad=False
    )
    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        files = {}
        for i in range(count):
            for proj, dest in (
                ("gate", layer.w13_weight[i, :width]),
                ("up", layer.w13_weight[i, width:]),
                ("down", layer.w2_weight[i]),
            ):
                key = f"{layer.layer_name}.{i}.{proj}_proj.weight"
                path = (root / mapping[key]).resolve()
                assert path.parent == root.resolve()
                if path not in files:
                    files[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                src = files[path].get_tensor(key)
                assert src.dtype == dest.dtype and src.shape == dest.shape
                dest.copy_(src)
    return layer, cfg["swiglu_limit"]


def offline(weight):
    # CPU row extrema, independent of the online tiling and statistics.
    result = []
    for chunk in weight.split(4):
        w = chunk.cpu().float()
        low, high = torch.aminmax(w, dim=-1)
        scale = torch.maximum(-low, high).clamp_min(1.0e-12) / 16.0
        assert torch.isfinite(scale).all()
        codes = npu.npu_dtype_cast((w / scale[..., None]).bfloat16().npu(), npu.hifloat8).cpu()
        result.append((codes, scale))
    return result


def decoded(x):
    return npu.npu_dtype_cast(x, torch.bfloat16, input_dtype=npu.hifloat8).cpu().float()


def verify_projection(x, y, weight, scale, ref):
    q, a = npu.npu_dynamic_quant(x, dst_type=npu.hifloat8, quant_mode="pertensor", dst_type_max=16.0)
    act = decoded(q) * a.cpu().item()
    torch.testing.assert_close(a.cpu().reshape(()), x.cpu().float().abs().max() / 16, rtol=1e-6, atol=0)
    expected = []
    for i, (codes, s) in enumerate(ref):
        sl = slice(4 * i, 4 * i + len(s))
        torch.testing.assert_close(codes, weight[sl].cpu().transpose(1, 2), rtol=0, atol=0)
        torch.testing.assert_close(s, scale[sl].cpu(), rtol=0, atol=0)
        w = decoded(codes.npu()) * s[..., None]
        expected.append(torch.bmm(w, act[sl, :, None]).squeeze(-1))
    expected = torch.cat(expected)
    assert y.dtype == torch.bfloat16 and y.shape == expected.shape
    diff = (y.cpu().float() - expected).norm(dim=1) / expected.norm(dim=1)
    assert torch.isfinite(diff).all() and diff.max().item() < 0.005, diff.max()
    return dict(
        weight_elements=weight.numel(),
        scales=scale.numel(),
        payload_exact=True,
        scale_exact=True,
        activation_scale=a.cpu().item(),
        relative_l2=diff.tolist(),
    )


@torch.no_grad()
def run(root, index):
    assert torch.npu.device_count() == 1
    layer, limit = read_layer(root, index)
    print("AUDIT loaded", layer.layer_name, limit, flush=True)
    ref13 = offline(layer.w13_weight)
    ref2 = offline(layer.w2_weight)
    # Supply the configuration normally installed by vLLM. Native kernels,
    # parameter conversion, postprocessing and activation are not patched.
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(enable_eplb=False),
        quant_config=None,
    )
    asc = SimpleNamespace(enable_fused_mc2=0, combine_quant_mode=0)
    with (
        patch.object(w8a8_dynamic, "get_current_vllm_config", return_value=cfg),
        patch.object(w8a8_hif8, "get_current_vllm_config", return_value=cfg),
        patch.object(w8a8_dynamic, "get_mc2_group", return_value=None),
        patch.object(w8a8_dynamic, "get_ascend_config", return_value=asc),
        patch.object(w8a8_hif8, "get_ascend_config", return_value=asc),
        patch.object(w8a8_dynamic, "use_cann_megamoe", return_value=False),
        patch.object(w8a8_dynamic, "draft_megamoe_requires_mxfp", return_value=False),
    ):
        method = w8a8_hif8.AscendW8A8HIF8FusedMoEMethod()
        encode_experts(layer, None, lambda _: None, torch.bfloat16)
        method.process_weights_after_loading(layer)
    print("AUDIT converted", flush=True)
    count = layer.num_experts
    x = torch.randn(count, 4096, generator=torch.Generator().manual_seed(420)).bfloat16().npu()
    inputs = SimpleNamespace(
        layer=layer,
        hidden_states=x,
        activation=MoEActivation.SILU,
        swiglu_limit=limit,
        group_list=torch.arange(1, count + 1, dtype=torch.int64, device="npu"),
        group_list_type=0,
        dynamic_scale=None,
    )
    first = method.apply_gmm1(inputs)
    a = verify_projection(x, first, layer.w13_weight, layer.w13_weight_scale, ref13)
    act = _unified_apply_activation(inputs, first.clone(), method)
    codes, scale = method.apply_act_quant(inputs, act)
    y = method.apply_gmm2(inputs, codes, scale)
    b = verify_projection(act, y, layer.w2_weight, layer.w2_weight_scale, ref2)
    # Replay with an alternate partition, including two empty expert slots.
    inputs.group_list[0] = 0
    inputs.group_list[-2] = count
    alt = method.apply_gmm1(inputs)
    assert torch.isfinite(alt).all()
    torch.testing.assert_close(alt[2:-2], first[2:-2], atol=0, rtol=0)
    inputs.hidden_states = x[:0]
    inputs.group_list.zero_()
    assert method.apply_gmm1(inputs).shape == (0, 4096)
    q, s = method.apply_act_quant(inputs, act[:0])
    assert method.apply_gmm2(inputs, q, s).shape == (0, 4096)
    return dict(model=root.name, layer=index, experts=count, swiglu_limit=limit, w13=a, w2=b, empty_dispatch=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layer", type=int, default=10)
    args = p.parse_args()
    result = run(args.root, args.layer)
    args.output.write_text(json.dumps(result))
    print("PASS", args.output, max(result["w13"]["relative_l2"]), max(result["w2"]["relative_l2"]))
