# SPDX-License-Identifier: Apache-2.0
"""Trace direct Qwen3.5 block FP8 to HiFloat8 loading and audit checkpoint pairs."""

import json
import weakref
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu
from safetensors import safe_open
from vllm.model_executor.model_loader.reload import layerwise

from tools.profiling.online_quant_worker import LoadPeakWorker
from tools.profiling.verify_block_fp8_repack import source_inventory
from vllm_ascend.quantization.methods.online import block_hif8, hif8_linear, hif8_moe
from vllm_ascend.quantization.methods.w8a8 import fp8_block


def check_pair(w, s, codes, factors):
    assert w.dtype == torch.float8_e4m3fn and s.dtype in (torch.float32, torch.bfloat16)
    # CPU tile lookup independent of the online repeat_interleave implementation.
    n, k = w.shape[-2:]
    row = torch.arange(n) // 128
    col = torch.arange(k) // 128
    values = w.float() * s.float()[..., row[:, None], col]
    low, high = torch.aminmax(values, dim=-1)
    ref = torch.maximum(-low, high).clamp_min(1e-12) / 16
    torch.testing.assert_close(factors.cpu(), ref, atol=0, rtol=0)
    native = torch_npu.npu_dtype_cast((values / ref[..., None]).bfloat16().npu(), torch_npu.hifloat8)
    torch.testing.assert_close(codes.transpose(-2, -1).contiguous().cpu(), native.cpu(), rtol=0, atol=0)
    return w.numel()


def check_module(layer, name, read):
    base = name.replace("language_model.model.", "model.language_model.", 1)
    if name.endswith(".experts"):
        total = 0
        for start in range(0, 256, 8):
            for key, projections in (("w13_weight", ("gate", "up")), ("w2_weight", ("down",))):

                def stack(suffix, projections=projections, start=start):
                    return torch.stack(
                        [
                            torch.cat([read(f"{base}.{i}.{p}_proj.weight{suffix}") for p in projections], dim=0)
                            for i in range(start, start + 8)
                        ]
                    )

                sl = slice(start, start + 8)
                total += check_pair(
                    stack(""), stack("_scale_inv"), getattr(layer, key)[sl], getattr(layer, key + "_scale")[sl]
                )
        return total
    parent, leaf = base.rsplit(".", 1)
    parts = {
        "qkv_proj": ("q_proj", "k_proj", "v_proj"),
        "gate_up_proj": ("gate_proj", "up_proj"),
        "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    }.get(leaf, (leaf,))
    keys = [f"{parent}.{p}.weight" for p in parts]
    return check_pair(
        torch.cat([read(k) for k in keys]),
        torch.cat([read(k + "_scale_inv") for k in keys]),
        layer.weight,
        layer.weight_scale,
    )


class BlockHiF8Worker(LoadPeakWorker):
    def load_model(self):
        self.sources = {}
        previous = []
        materialize = layerwise.materialize_layer
        encode = block_hif8._encode
        active = None

        def observe(layer, info):
            nonlocal active
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, (hif8_linear.AscendOnlineHiF8LinearMethod, hif8_moe.AscendOnlineHiF8MoEMethod)):
                return materialize(layer, info)
            assert not any(ref() is not None for ref in previous), active
            previous.clear()
            active = None
            if method.requantization_source is None:
                return materialize(layer, info)
            expert = isinstance(method, hif8_moe.AscendOnlineHiF8MoEMethod)
            active = layer.layer_name if expert else layer.prefix
            assert active not in self.sources
            keys = method.requantization_source_parameters
            assert len(keys) == (4 if expert else 2) and all(getattr(layer, k).is_meta for k in keys)
            materialize(layer, info)
            storage = {}
            for k in keys:
                p = getattr(layer, k)
                assert p.device.type == "npu" and p.requantization_source
                previous.append(weakref.ref(p))
                storage[k] = p.nbytes
            self.sources[active] = dict(storage=storage, encoded=0)

        def direct(w, s, block, maxima):
            assert active is not None and w.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
            assert block == (128, 128)
            self.sources[active]["encoded"] += w.numel()
            return encode(w, s, block, maxima)

        def reject(*args, **kwargs):
            raise AssertionError("unexpected intermediate FP8/MXFP8 path")

        with ExitStack() as stack:
            stack.enter_context(patch.object(layerwise, "materialize_layer", observe))
            stack.enter_context(patch.object(block_hif8, "_encode", direct))
            for symbol in ("_mx_quantize", "resolve_block_scales", "requantize_block_fp8_to_mx_inplace"):
                stack.enter_context(patch.object(fp8_block, symbol, reject))
            super().load_model()
        assert not any(ref() is not None for ref in previous)

    def check_block_sources(self, root, reference):
        root = Path(root)
        inventory = source_inventory(root)
        actual = {k: v["encoded"] for k, v in self.sources.items()}
        assert actual == inventory["elements"], (
            set(actual) - set(inventory["elements"]),
            set(inventory["elements"]) - set(actual),
        )
        mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        model = self.model_runner.model
        counts = {}
        with ExitStack() as stack:
            files = {}

            def read(key):
                f = (root / mapping[key]).resolve()
                assert f.parent == root.resolve()
                if f not in files:
                    files[f] = stack.enter_context(safe_open(f, framework="pt", device="cpu"))
                return files[f].get_tensor(key)

            for name, expected in actual.items():
                layer = model.get_submodule(name + (".routed_experts" if name.endswith(".experts") else ""))
                assert not layer.quant_method.requantization_source_parameters
                assert all(
                    not k.endswith("_scale_inv") and not getattr(p, "requantization_source", False)
                    for k, p in layer.named_parameters(recurse=False)
                )
                if reference:
                    counts[name] = check_module(layer, name, read)
                    assert counts[name] == expected
                    if name.endswith(".experts"):
                        print("AUDIT exact", name, expected, flush=True)
        return json.dumps(
            dict(
                sources=self.sources,
                reference=counts,
                pairs=inventory["pairs"],
                after=self.report["after"],
                peak_source_bytes=max(sum(v["storage"].values()) for v in self.sources.values()),
            )
        )
