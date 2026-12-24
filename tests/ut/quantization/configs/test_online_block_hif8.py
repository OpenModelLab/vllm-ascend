# SPDX-License-Identifier: Apache-2.0
"""Checkpoint resolution, meta materialization and direct HiFloat8 conversion."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.base_config import resolve_quant_method
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor

from tests.ut.base import TestBase
from tests.ut.quantization.configs.test_online_hif8_moe import make_method
from tests.ut.quantization.configs.test_online_int8_moe import DYNAMIC, fixture
from vllm_ascend.quantization.configs import fp8_config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import block_hif8, hif8, hif8_linear
from vllm_ascend.quantization.methods.w8a8 import fp8_block
from vllm_ascend.quantization.methods.w8a8 import w8a8_hif8 as scheme

SPEC = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")
PREFIX = "model.layers.0.mlp.shared_experts.gate_up_proj"


def checkpoint(ds=False):
    cls = fp8_config.AscendDeepseekV4FP8Config if ds else fp8_config.AscendFp8Config
    cfg = cls()
    cfg.is_checkpoint_fp8_serialized = True
    cfg.activation_scheme = "dynamic"
    cfg.weight_block_size = (32, 32)
    cfg.online_quantization_config = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=SPEC, moe=SPEC))
    return cfg


def linear(prefix=PREFIX):
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.prefix = prefix
    layer.tp_size, layer.tp_rank = 1, 0
    return layer


def materialize(layer):
    for name, param in list(layer.named_parameters()):
        assert param.is_meta and param.requantization_source
        value = materialize_meta_tensor(param)
        if param.dtype == torch.float32:
            value.copy_(torch.arange(1, value.numel() + 1).reshape(value.shape))
        else:
            value.copy_((torch.arange(value.numel()).reshape(value.shape) % 13 - 6).float())
        layer.register_parameter(name, value)


def reference(w, s):
    x = w.float() * s.repeat_interleave(32, -2).repeat_interleave(32, -1)[..., : w.shape[-2], : w.shape[-1]]
    scale = x.abs().amax(-1).clamp_min(1e-12) / 16
    return (x / scale.unsqueeze(-1)).bfloat16().byte().transpose(-2, -1), scale


class TestBlockHiF8(TestBase):
    def setUp(self):
        super().setUp()
        self.asc = SimpleNamespace(fp8_mode="mxfp8", enable_fused_mc2=0)
        cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
        for ctx in (
            patch.object(fp8_config, "get_ascend_config", return_value=self.asc),
            patch.object(fp8_block, "get_current_vllm_config", return_value=cfg),
            patch.object(fp8_block, "_mx_quantize", side_effect=AssertionError("unexpected MXFP8")),
            patch.object(scheme, "require_hif8_weight_format"),
            patch.object(scheme.torch_npu, "hifloat8", 290, create=True),
            patch.object(scheme, "_resolve_hif8_options", return_value=("dynamic_pertensor", 16.0)),
            patch.object(scheme, "maybe_trans_nz", side_effect=lambda x: x),
            patch.object(hif8, "_cast_hif8", side_effect=lambda x: x.byte()),
            patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config", return_value=cfg),
            patch("vllm.model_executor.layers.quantization.online.requantization.initialize_online_processing"),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
            patch(DYNAMIC + ".get_ascend_config", return_value=self.asc),
            patch(DYNAMIC + ".draft_megamoe_requires_mxfp", return_value=True),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_linear_scales_and_release(self):
        for ds, suffix in ((False, "weight_scale_inv"), (True, "weight_scale")):
            layer = linear()
            cfg = checkpoint(ds)
            method = resolve_quant_method(cfg, layer, layer.prefix)
            self.assertIsInstance(method, hif8_linear.AscendOnlineHiF8LinearMethod)
            self.assertIsInstance(method.requantization_source, block_hif8.BlockLinearSource)
            method.create_weights(layer, 65, [32, 35], 65, 67, torch.bfloat16, weight_loader=MagicMock())
            materialize(layer)
            q, scale = reference(layer.weight, getattr(layer, suffix))
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
            self.assertEqual(method.requantization_source_parameters, {})
            self.assertFalse(hasattr(layer, "weight_scale_inv"))
            self.assertIsNone(layer.weight_block_size)
            self.assertEqual(layer.weight_offset.dtype, torch.bfloat16)
            torch.testing.assert_close(layer.weight, q)
            torch.testing.assert_close(layer.weight_scale, scale, atol=0, rtol=0)

    def test_source_guards(self):
        layer = linear()
        ds = checkpoint(True)
        ds.online_quantization_config = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8"))
        with self.assertRaisesRegex(ValueError, "HiF8 Linear target"):
            resolve_quant_method(ds, layer, layer.prefix)
        with (
            patch.object(fp8_config, "is_fused_moe_layer", return_value=True),
            self.assertRaisesRegex(ValueError, "fp4 routed experts"),
        ):
            resolve_quant_method(checkpoint(True), layer, layer.prefix)
        for size in (None, (32, 128), (4, 4)):
            with self.assertRaisesRegex(ValueError, "source blocks"):
                block_hif8.BlockLinearSource(size)
        for args in ((31, [32], 62, 32), (64, [31, 33], 64, 64)):
            with self.assertRaisesRegex(ValueError, "splits"):
                block_hif8.BlockLinearSource((32, 32)).create_weights(layer, *args, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "shared expert"):
            resolve_quant_method(checkpoint(True), layer, "model.layers.0.self_attn.wo_a")
        self.asc.fp8_mode = "native"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            resolve_quant_method(checkpoint(), layer, layer.prefix)

    def test_moe_conversion_and_failure_before_publish(self):
        layer, _ = fixture()
        layer.tp_size = 1
        layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
        cfg = layer.moe_config
        cfg.hidden_dim = cfg.hidden_dim_unpadded = 64
        cfg.intermediate_size_per_partition = cfg.intermediate_size_per_partition_unpadded = 32
        method = make_method(layer)
        method.set_requantization_source(block_hif8.BlockExpertSource([32, 32], cfg))
        method.create_weights(layer, 4, 64, 32, torch.bfloat16, weight_loader=MagicMock())
        materialize(layer)
        names = ("w13_weight", "w2_weight")
        ref = {n: reference(getattr(layer, n), getattr(layer, n + "_scale_inv")) for n in names}
        layer.w2_weight_scale_inv[-1, -1, -1] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(len(method.requantization_source_parameters), 4)
        layer.w2_weight_scale_inv[-1, -1, -1] = layer.w2_weight_scale_inv.numel()
        method.process_weights_after_loading(layer)
        self.assertFalse(method.requantization_source_parameters)
        for name, (q, s) in ref.items():
            self.assertFalse(hasattr(layer, name + "_scale_inv"))
            torch.testing.assert_close(getattr(layer, name), q)
            torch.testing.assert_close(getattr(layer, name + "_scale"), s, rtol=0, atol=0)
