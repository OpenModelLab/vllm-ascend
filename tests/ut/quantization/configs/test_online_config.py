from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from tests.ut.base import TestBase
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod


class TestOnlineLinear(TestBase):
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

    def test_reject_unsupported_recipes(self):
        for key in ("fp8_per_tensor", "fp8_per_block"):
            with self.subTest(key=key):
                cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=key))
                with self.assertRaisesRegex(NotImplementedError, "only MXFP8 Linear"):
                    cfg.resolve_quant_method_cls(LinearBase, "model.layer")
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
