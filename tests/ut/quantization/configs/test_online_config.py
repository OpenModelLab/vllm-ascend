from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from tests.ut.base import TestBase
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod


class TestOnlineLinear(TestBase):
    @patch("vllm_ascend.quantization.methods.online.linear.AscendW8A8MXFP8DynamicLinearMethod")
    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    def test_reload_repacks_into_original_graph_buffers(self, config, scheme):
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

        config.return_value.model_config.dtype = torch.bfloat16
        scheme.return_value.group_size = 32
        scheme.return_value.dynamic_mx_quant_scale_alg = 0
        scheme.return_value.process_weights_after_loading.side_effect = lambda layer: (
            AscendW8A8MXFP8DynamicLinearMethod.process_weights_after_loading(scheme.return_value, layer)
        )
        method = AscendOnlineLinearMethod()
        layer = torch.nn.Module()
        layer.prefix = "model.qkv_proj"
        layer.skip_weight_nz_conversion = True
        ptrs = None
        for version in (1, 2, 1):
            # Upstream resets its own flag and installs a fresh BF16 source.
            layer._already_called_process_weights_after_loading = False
            if hasattr(layer, "weight_scale"):
                # restore_layer_on_meta removes generated kernel parameters.
                del layer.weight_scale
            layer.weight = torch.nn.Parameter(torch.ones(96, 64, dtype=torch.bfloat16), requires_grad=False)
            q = torch.full((96, 64), version).to(torch.float8_e4m3fn)
            s = torch.full((96, 2), 127 + version, dtype=torch.uint8)
            with patch("vllm_ascend.quantization.methods.online.linear._mx_quantize", return_value=(q, s)):
                method.process_weights_after_loading(layer)
            current = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
            if ptrs is None:
                ptrs = current
            self.assertEqual(current, ptrs)
            torch.testing.assert_close(layer.weight.float(), q.T.float())
            torch.testing.assert_close(layer.weight_scale, s.reshape(1, 96, 2))

    def test_dispatch(self):
        self.assertIs(get_quantization_config("online"), AscendOnlineQuantizationConfig)
        self.assertIs(get_quantization_config("mxfp8"), AscendModelOptMxFp8Config)
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8", ignore=["model.skip"]))
        matched = cfg.resolve_quant_method_cls(LinearBase, "model.layer")
        self.assertIsNotNone(matched)
        self.assertIs(matched[-1], AscendOnlineLinearMethod)
        self.assertEqual(matched[-2].activation, kMxfp8Dynamic)
        self.assertIsNone(cfg.resolve_quant_method_cls(ParallelLMHead, "lm_head"))
        layer = LinearBase.__new__(LinearBase)
        torch.nn.Module.__init__(layer)
        self.assertIsInstance(cfg.get_quant_method(layer, "model.skip"), AscendUnquantizedLinearMethod)

    def test_reject_invalid_unmatched_targets_at_construction(self):
        for target, error in (
            ("int8_per_channel_weight_only", NotImplementedError),
            ("fp8_per_channel", NotImplementedError),
            (dict(weight="int8_per_channel_static"), ValueError),
            (dict(weight="mxfp8", activation=None), ValueError),
            (dict(weight="mxfp8", hadamard_size=32), NotImplementedError),
            (dict(weight="hif8_per_channel_static", activation="mxfp8"), ValueError),
        ):
            with self.subTest(target=target):
                args = QuantizationConfigArgs(targets={"*.valid": "mxfp8", "*.missing": target})
                with self.assertRaisesRegex(error, r"targets\[\*\.missing\]"):
                    AscendOnlineQuantizationConfig(args)

    def test_validation_does_not_consume_coverage_or_activation_overrides(self):
        args = QuantizationConfigArgs(
            targets={"*.proj": "mxfp8", "*.override": {"activation": None}, "*.unused": {"weight": "mxfp8"}}
        )
        cfg = AscendOnlineQuantizationConfig(args)
        self.assertEqual(cfg.unmatched_target_patterns, list(args.targets))
        self.assertIsNone(cfg.resolve_quant_method_cls(LinearBase, "model.override"))
        self.assertIn("activation", args.targets["*.override"].fields_set)
        self.assertIsNone(args.targets["*.override"].activation)
        self.assertIs(cfg.resolve_quant_method_cls(LinearBase, "model.proj")[-1], AscendOnlineLinearMethod)
        self.assertEqual(cfg.unmatched_target_patterns, ["*.unused"])

    def test_reject_invalid_moe_activation_before_layer_selection(self):
        for weight in ("int8_per_channel_static", "mxfp8"):
            with self.subTest(weight=weight):
                args = QuantizationConfigArgs(moe={"weight": weight, "activation": None})
                with self.assertRaisesRegex(ValueError, r"moe\.activation"):
                    AscendOnlineQuantizationConfig(args)

    def test_reject_unsupported_recipes(self):
        for key in ("fp8_per_tensor", "fp8_per_block"):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(NotImplementedError, "OQ_CAPABILITY:.*MXFP8, dynamic INT8 and HiF8"),
            ):
                AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=key))
        with self.assertRaisesRegex(ValueError, "dynamic MXFP8"):
            AscendOnlineLinearMethod.resolve_activation_quant_key(None, explicit=True)

    @patch("vllm_ascend.quantization.methods.online.linear.AscendW8A8MXFP8DynamicLinearMethod")
    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", new=lambda: 0)
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", new=lambda: 1)
    def test_layerwise_conversion(self, config, scheme):
        config.return_value.model_config.dtype = torch.bfloat16
        scheme.return_value.group_size = 32
        scheme.return_value.dynamic_mx_quant_scale_alg = 0
        method = AscendOnlineLinearMethod()
        layer = torch.nn.Module()
        layer.prefix = "model.qkv_proj"
        with self.assertRaisesRegex(ValueError, "local K"):
            method.create_weights(layer, 80, [64], 160, 64, torch.bfloat16)
        with patch("vllm.model_executor.layers.quantization.online.fp8.initialize_online_processing") as wrap:
            method.create_weights(layer, 96, [64, 32, 32], 192, 128, torch.bfloat16, weight_loader=MagicMock())
            wrap.assert_called_once_with(layer)
        self.assertTrue(layer.weight.is_meta)
        self.assertEqual(layer.weight.shape, (128, 96))
        layer.weight = torch.nn.Parameter(torch.ones(128, 96, dtype=torch.bfloat16), requires_grad=False)
        quantized = torch.zeros(128, 96, dtype=torch.float8_e4m3fn)
        scale = torch.tensor([1, 2, 3, 255], dtype=torch.uint8).repeat(128, 1)
        with patch(
            "vllm_ascend.quantization.methods.online.linear._mx_quantize", return_value=(quantized, scale)
        ) as op:
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
        op.assert_called_once()
        scheme.return_value.process_weights_after_loading.assert_called_once_with(layer)
        self.assertEqual(layer.weight.data_ptr(), quantized.data_ptr())
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        torch.testing.assert_close(layer.weight_scale, scale[:, :3])
        self.assertFalse(layer.weight_scale.requires_grad)
        x = torch.ones(1, 96, dtype=torch.bfloat16)
        self.assertIs(method.apply(layer, x), scheme.return_value.apply.return_value)
        scheme.return_value.apply.assert_called_once_with(layer, x, None, 0)


class TestOnlineExperts(TestBase):
    def test_explicit_moe_dispatch(self):
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(moe="mxfp8", ignore=["model.ignore"]))
        match = cfg.resolve_quant_method_cls(RoutedExperts, "model.experts")
        self.assertIs(match[-1], AscendOnlineFusedMoEMethod)
        self.assertEqual(match[-2].activation, kMxfp8Dynamic)
        self.assertIsNone(cfg.resolve_quant_method_cls(RoutedExperts, "model.ignore"))
        self.assertIsNone(cfg.resolve_quant_method_cls(LinearBase, "model.q_proj"))
        with self.assertRaisesRegex(ValueError, "dynamic MXFP8"):
            AscendOnlineFusedMoEMethod.resolve_activation_quant_key(None, explicit=True)

    @patch("vllm_ascend.quantization.methods.online.moe.AscendW8A8MXFP8DynamicFusedMoEMethod")
    def test_expert_group_boundaries(self, scheme):
        config = SimpleNamespace(has_bias=False, w13_num_shards=2)
        scheme.return_value.group_size = 32
        method = AscendOnlineFusedMoEMethod(moe=config)
        layer = torch.nn.Module()
        for hidden, intermediate in ((96, 128), (128, 96), (0, 128)):
            with self.subTest(hidden=hidden, intermediate=intermediate), self.assertRaisesRegex(ValueError, "64"):
                method.create_weights(layer, 2, hidden, intermediate, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            method.create_weights(layer, 2, 128, 64, torch.float8_e4m3fn)
        config.has_bias = True
        with self.assertRaisesRegex(ValueError, "bias"):
            method.create_weights(layer, 2, 128, 64, torch.bfloat16)
        self.assertEqual(list(layer.parameters()), [])

    @patch("vllm_ascend.quantization.methods.online.moe.AscendW8A8MXFP8DynamicFusedMoEMethod")
    def test_local_expert_conversion(self, scheme):
        config = SimpleNamespace(
            has_bias=False,
            w13_num_shards=2,
            hidden_dim=128,
            intermediate_size_per_partition=64,
            hidden_dim_unpadded=128,
            intermediate_size_per_partition_unpadded=64,
        )
        scheme.return_value.group_size = 32
        scheme.return_value._dynamic_mx_quant_scale_alg = 0
        method = AscendOnlineFusedMoEMethod(moe=config)
        layer = torch.nn.Module()
        layer.moe_config = config
        loader = MagicMock()
        with patch("vllm.model_executor.layers.quantization.online.moe_base.initialize_online_processing"):
            method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=loader)
        with self.assertRaisesRegex(ValueError, "w13_weight"):
            method.process_weights_after_loading(layer)
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name)
            self.assertTrue(param.is_meta)
            self.assertIs(param.weight_loader, loader)
            setattr(layer, name, torch.nn.Parameter(torch.ones_like(param, device="cpu"), requires_grad=False))

        def quantize(weight, alg):
            rows, k = weight.shape
            scales = torch.arange(rows, dtype=torch.uint8)[:, None].repeat(1, k // 32)
            return weight.to(torch.float8_e4m3fn), scales

        with patch("vllm_ascend.quantization.methods.online.moe._mx_quantize", side_effect=quantize):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape, (2, 128, 128))
        self.assertEqual(layer.w2_weight.shape, (2, 128, 64))
        self.assertEqual(layer.w13_weight_scale.shape, (2, 128, 4))
        self.assertEqual(layer.w2_weight_scale.shape, (2, 128, 2))
        for name in ("w13_weight", "w2_weight"):
            self.assertEqual(getattr(layer, name).dtype, torch.float8_e4m3fn)
            scale = getattr(layer, name + "_scale")
            self.assertEqual(scale[1, 0, 0].item(), 128)
            self.assertFalse(scale.requires_grad)
        scheme.return_value.process_weights_after_loading.assert_called_once_with(layer)
