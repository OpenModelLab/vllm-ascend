# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase

from tests.ut.base import TestBase
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import hif8, hif8_linear
from vllm_ascend.quantization.methods.registry import get_scheme_class
from vllm_ascend.quantization.methods.w8a8 import w8a8_hif8 as scheme
from vllm_ascend.quantization.quant_type import QuantType


class TestHiF8Preparation(TestBase):
    def test_shared_hif8_keeps_tensor_input_with_mixed_routed_experts(self):
        shared = AscendSharedExperts.__new__(AscendSharedExperts)
        shared.lora_context = None
        shared.enable_block_fp8_swiglu_mx = False
        shared.multistream_overlap = False
        states = torch.zeros((1, 128), dtype=torch.bfloat16)
        for method in (
            hif8_linear.AscendOnlineHiF8LinearMethod.__new__(hif8_linear.AscendOnlineHiF8LinearMethod),
            SimpleNamespace(quant_method=scheme.AscendW8A8HIF8LinearMethod.__new__(scheme.AscendW8A8HIF8LinearMethod)),
        ):
            proj = SimpleNamespace(quant_method=method, weight_scale=torch.ones(128), output_size_per_partition=128)
            shared.layer = SimpleNamespace(gate_up_proj=proj, down_proj=proj)
            for routed in (QuantType.W4A8MXFP, QuantType.W8A8):
                with self.subTest(method=type(method), routed=routed):
                    shared.quant_type = routed
                    self.assertIs(shared._select_mlp_path(), SharedExpertMLPPath.LINEAR_WRAPPER)
                    self.assertIs(shared._prepare_gate_up_input(states), states)
                    self.assertIs(shared.quant_type, routed)

    def test_reject_unsupported_configurations(self):
        hif8 = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")
        for spec in (
            dict(linear={"weight": hif8["weight"]}),
            dict(moe=dict(hif8, activation="mxfp8")),
            dict(lm_head=hif8),
            dict(linear="mxfp8", draft_lm_head=hif8),
            dict(targets={"*.missing": dict(hif8, activation=None)}),
            dict(linear=dict(weight="mxfp8", activation=hif8["activation"])),
        ):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "OQ_CAPABILITY"):
                AscendOnlineQuantizationConfig(QuantizationConfigArgs(**spec))

    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    def test_linear_dispatch_and_capability(self, config):
        config.return_value.model_config.dtype = torch.bfloat16
        args = QuantizationConfigArgs(
            linear=dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")
        )
        cfg = AscendOnlineQuantizationConfig(args)
        self.assertIs(
            cfg.resolve_quant_method_cls(LinearBase, "model.proj")[-1], hif8_linear.AscendOnlineHiF8LinearMethod
        )
        self.assertIs(get_scheme_class("W8A8_HIF8", "linear"), scheme.AscendW8A8HIF8LinearMethod)
        with patch.object(scheme, "get_current_hardware_profile") as profile:
            profile.return_value.supports_weight_format.return_value = False
            with self.assertRaisesRegex(ValueError, "OQ_CAPABILITY"):
                hif8_linear.AscendOnlineHiF8LinearMethod()

    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", new=lambda: 0)
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", new=lambda: 1)
    def test_online_storage_and_forward(self, config):
        config.return_value.model_config.dtype = torch.bfloat16
        layer = torch.nn.Module()
        layer.prefix = "model.proj"
        with (
            patch.object(scheme, "require_hif8_weight_format"),
            patch.object(scheme.torch_npu, "hifloat8", 290, create=True),
            patch.object(scheme, "_resolve_hif8_options", return_value=("dynamic_pertensor", 16.0)),
            patch("vllm.model_executor.layers.quantization.online.fp8.initialize_online_processing"),
        ):
            method = hif8_linear.AscendOnlineHiF8LinearMethod()
            method.create_weights(layer, 8, [3, 2], 8, 5, torch.bfloat16, weight_loader=MagicMock())
        self.assertTrue(layer.weight.is_meta)
        w = torch.arange(40, dtype=torch.bfloat16).view(5, 8)
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        with (
            patch.object(hif8_linear, "_cast_hif8", side_effect=lambda t: t.byte()) as cast,
            patch.object(scheme, "maybe_trans_nz", side_effect=lambda t: t) as nz,
        ):
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
            cast.assert_called_once()
            nz.assert_called_once()
        expected = w.float().amax(1) / 16
        torch.testing.assert_close(layer.weight_scale, expected)
        torch.testing.assert_close(layer.weight, (w.float() / expected[:, None]).bfloat16().byte().T)
        self.assertTrue(layer.weight.is_contiguous())
        self.assertEqual(layer.weight_offset.dtype, torch.bfloat16)
        self.assertEqual(layer.weight_offset.count_nonzero().item(), 0)
        with (
            patch.object(
                scheme.torch_npu,
                "npu_dynamic_quant",
                create=True,
                return_value=(torch.zeros(6, 8, dtype=torch.uint8), torch.tensor([0.25])),
            ) as quant,
            patch.object(
                scheme.torch_npu, "npu_quant_matmul", create=True, return_value=torch.zeros(6, 5, dtype=torch.bfloat16)
            ) as mm,
        ):
            out = method.apply(layer, torch.ones(2, 3, 8, dtype=torch.bfloat16), torch.ones(5))
            self.assertEqual(out.shape, (2, 3, 5))
            self.assertTrue((out == 1).all())
            self.assertEqual(quant.call_args.kwargs["quant_mode"], "pertensor")
            torch.testing.assert_close(mm.call_args.kwargs["pertoken_scale"], torch.full((6,), 0.25))

    def test_full_rows_and_zero_tail(self):
        for dtype in (torch.bfloat16, torch.float16):
            w = torch.zeros(129, 4, dtype=dtype)
            w[0] = torch.tensor([-4, 2, 1, 0])
            bands = list(hif8.iter_hif8_bands(w, full_k=4))
            self.assertEqual([b.row for b in bands], [0, 128])
            self.assertIsNone(bands[1].local_expert)
            self.assertEqual(bands[0].normalized.dtype, torch.bfloat16)
            self.assertEqual(bands[0].normalized[0].tolist(), [-16, 8, 4, 0])
            self.assertEqual(bands[0].scale[0].item(), 0.25)
            self.assertTrue((bands[1].scale > 0).all())
            self.assertTrue((bands[1].normalized == 0).all())

    def test_distinct_experts_and_band_placement(self):
        w = torch.ones(2, 129, 4, dtype=torch.bfloat16)
        w[1] *= -2
        w[:, 128, 0] = 4
        # Placement markers only. No emulated HiFloat8 encoding.
        with patch.object(hif8, "_cast_hif8", side_effect=lambda x: (x > 0).byte()) as cast:
            codes, scale = hif8.encode_hif8_weight(w, full_k=4)
        self.assertEqual(cast.call_count, 4)
        self.assertEqual(codes.shape, w.shape)
        self.assertEqual(codes[1, 128].tolist(), [1, 0, 0, 0])
        self.assertEqual(scale.shape, (2, 129, 1))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale[1, 127, 0].item(), 0.125)
        self.assertEqual(scale[1, 128, 0].item(), 0.25)

    def test_e4m3_to_normalized_bands(self):
        w = torch.ones(2, 3, 64).to(torch.float8_e4m3fn)
        s = torch.tensor([[[127, 128]], [[129, 127]]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        a, b = hif8.iter_hif8_bands(w, full_k=64, block_scale=s, block_size=(32, 32))
        self.assertEqual([a.local_expert, b.local_expert], [0, 1])
        self.assertEqual(a.normalized[0, ::32].tolist(), [8, 16])
        self.assertEqual(b.normalized[0, ::32].tolist(), [16, 4])
        self.assertEqual(b.scale[0].item(), 0.25)

    def test_reject_invalid_sources(self):
        w = torch.ones(2, 4, dtype=torch.bfloat16)
        for src, kwargs in [
            (w.float(), {}),
            (w.byte(), {}),
            (w.to(torch.float8_e4m3fn), {}),
            (w[:0], {}),
            (w[0], {}),
            (w * float("nan"), {}),
            (w * float("inf"), {}),
            (w, dict(block_size=(32, 32))),
            (w, dict(block_scale=w)),
            (w, dict(block_size=(32, 32), block_scale=w)),
        ]:
            with self.assertRaises(ValueError):
                hif8.encode_hif8_weight(src, full_k=4, **kwargs)
        with self.assertRaisesRegex(ValueError, "full K"):
            hif8.encode_hif8_weight(w, full_k=8)
        with self.assertRaisesRegex(RuntimeError, "OQ_CAPABILITY"):
            hif8.encode_hif8_weight(w, full_k=4)
