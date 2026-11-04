from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import COMPRESSED_TENSORS_W8A8_CONFIG
from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig
from vllm_ascend.quantization.method_adapters import AscendKVCacheMethod, AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod


class TestAscendCompressedTensorsQuanType(TestBase):
    def setUp(self):
        self.config = AscendCompressedTensorsConfig(
            target_scheme_map={"Linear": {}},
            ignore=["lm_head"],
            quant_format="",
            config={},
        )

    def _make_weight_quant(self, num_bits=8, strategy="channel", dynamic=False, symmetric=True, group_size=None):
        mock = MagicMock()
        mock.num_bits = num_bits
        mock.strategy = strategy
        mock.dynamic = dynamic
        mock.symmetric = symmetric
        mock.group_size = group_size
        return mock

    def _make_input_quant(self, num_bits=8, strategy="tensor", dynamic=False, symmetric=True):
        mock = MagicMock()
        mock.num_bits = num_bits
        mock.strategy = strategy
        mock.dynamic = dynamic
        mock.symmetric = symmetric
        return mock

    def _make_mx_quant(self, num_bits=4, dynamic=False):
        from compressed_tensors.quantization import QuantizationType

        mock = MagicMock()
        mock.num_bits = num_bits
        mock.type = QuantizationType.FLOAT
        mock.strategy = "group"
        mock.dynamic = dynamic
        mock.symmetric = True
        mock.group_size = 32
        return mock

    def test_detect_w8a8_static(self):
        weight = self._make_weight_quant(num_bits=8, strategy="channel", dynamic=False, symmetric=True)
        input_q = self._make_input_quant(num_bits=8, strategy="tensor", dynamic=False, symmetric=True)
        result = self.config._detect_quant_type(weight, input_q, "int-quantized")
        self.assertEqual(result, "W8A8")

    def test_detect_w8a8_dynamic(self):
        weight = self._make_weight_quant(num_bits=8, strategy="channel", dynamic=False, symmetric=True)
        input_q = self._make_input_quant(num_bits=8, strategy="token", dynamic=True, symmetric=True)
        result = self.config._detect_quant_type(weight, input_q, "int-quantized")
        self.assertEqual(result, "W8A8_DYNAMIC")

    def test_detect_w4a8_dynamic(self):
        weight = self._make_weight_quant(num_bits=4, strategy="channel", dynamic=False, symmetric=True)
        input_q = self._make_input_quant(num_bits=8, strategy="token", dynamic=True, symmetric=True)
        result = self.config._detect_quant_type(weight, input_q, "int-quantized")
        self.assertEqual(result, "W4A8_DYNAMIC")

    def test_detect_w4a16(self):
        from compressed_tensors.quantization import QuantizationType

        weight = MagicMock()
        weight.num_bits = 4
        weight.strategy = "group"
        weight.dynamic = False
        weight.type = QuantizationType.INT
        result = self.config._detect_quant_type(weight, None, None)
        self.assertEqual(result, "W4A16")

    def test_detect_mxfp4_dynamic(self):
        weight = self._make_mx_quant(num_bits=4, dynamic=False)
        input_q = self._make_mx_quant(num_bits=4, dynamic=True)
        result = self.config._detect_quant_type(weight, input_q, "mxfp4-pack-quantized")
        self.assertEqual(result, "W4A4_MXFP4")

    def test_detect_mxfp8_dynamic(self):
        weight = self._make_mx_quant(num_bits=8, dynamic=False)
        input_q = self._make_mx_quant(num_bits=8, dynamic=True)
        result = self.config._detect_quant_type(weight, input_q, "mxfp8-quantized")
        self.assertEqual(result, "W8A8_MXFP8")

    def test_mixed_precision_preserves_input_activations(self):
        from compressed_tensors.quantization.quant_scheme import MXFP4

        config = {
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    **MXFP4,
                }
            },
        }
        scheme_map = self.config._quantization_scheme_map_from_config(config)
        self.assertIsNotNone(scheme_map["Linear"]["input_activations"])

    def test_detect_unsupported_raises(self):
        weight = self._make_weight_quant(num_bits=2, strategy="channel", dynamic=False, symmetric=True)
        input_q = self._make_input_quant(num_bits=2, strategy="tensor", dynamic=False, symmetric=True)
        with self.assertRaises(NotImplementedError):
            self.config._detect_quant_type(weight, input_q, "int_quantized")


class TestAscendCompressedTensorsConfigGetQuantMethod(TestBase):
    def setUp(self):
        self.config = AscendCompressedTensorsConfig.from_config(COMPRESSED_TENSORS_W8A8_CONFIG)

    @patch("vllm_ascend.quantization.method_adapters.AscendLinearMethod.__init__")
    def test_get_linear_quant_method(self, mock_method):
        mock_method.return_value = None
        layer = MagicMock(spec=RowParallelLinear)
        result = self.config.get_quant_method(layer, "model.layers.0.self_attn.q_proj")
        self.assertTrue(isinstance(result, AscendLinearMethod))
        self.assertTrue(isinstance(layer.scheme, AscendW8A8DynamicLinearMethod))

    def test_get_linear_unquantized_method(self):
        layer = MagicMock(spec=RowParallelLinear)
        result = self.config.get_quant_method(layer, "lm_head")
        self.assertTrue(isinstance(result, UnquantizedLinearMethod))

    def test_adds_routed_experts_target_for_linear_scheme(self):
        linear_scheme = self.config.target_scheme_map["Linear"]

        self.config._add_fused_moe_to_target_scheme_map()

        self.assertIs(self.config.target_scheme_map["RoutedExperts"], linear_scheme)

    @patch("vllm_ascend.quantization.configs.compressed_tensors_config.find_matched_target", return_value=None)
    def test_get_scheme_dict_returns_none_for_unmatched_target(self, _mock_find_target):
        layer = MagicMock(spec=Attention)

        result = self.config.get_scheme_dict(layer, "model.layers.0.self_attn.attn")

        self.assertIsNone(result)

    @patch(
        "vllm_ascend.quantization.configs.compressed_tensors_config.find_matched_target",
        return_value="Linear",
    )
    def test_get_scheme_dict_returns_none_for_none_scheme(self, _mock_find_target):
        self.config.target_scheme_map["Linear"] = None
        layer = MagicMock(spec=Attention)

        result = self.config.get_scheme_dict(layer, "model.layers.0.self_attn.attn")

        self.assertIsNone(result)

    @patch("vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod")
    def test_get_routed_experts_quant_method(self, mock_method):
        layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = MagicMock()
        moe_scheme = MagicMock()

        with patch.object(self.config, "_get_moe_scheme", return_value=moe_scheme):
            result = self.config.get_quant_method(layer, "model.layers.0.mlp.experts")

        self.assertIs(result, mock_method.return_value)
        self.assertIs(layer.scheme, moe_scheme)
        mock_method.assert_called_once_with(moe_scheme, layer.moe_config, None)

    def test_no_quant_method(self):
        layer = MagicMock(spec=Attention)
        result = self.config.get_quant_method(layer, "attn")
        self.assertIsNone(result)


class TestAscendCompressedTensorsKVCacheScheme(TestBase):
    """kv_cache_scheme parsing, attention dispatch and scale mapping."""

    KV_CACHE_SCHEME = {
        "num_bits": 8,
        "type": "float",
        "strategy": "channel",
        "symmetric": True,
        # llm-compressor serializes torch dtypes with the "torch." prefix
        "scale_dtype": "torch.uint8",
        "dynamic": False,
        "group_size": None,
    }

    def setUp(self):
        config = dict(COMPRESSED_TENSORS_W8A8_CONFIG)
        config["kv_cache_scheme"] = self.KV_CACHE_SCHEME
        self.config = AscendCompressedTensorsConfig.from_config(config)

    def _patch_cache_dtype(self, dtype):
        vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype=dtype))
        return patch(
            "vllm_ascend.quantization.configs.compressed_tensors_config.get_current_vllm_config_or_none",
            return_value=vllm_config,
        )

    def test_from_config_parses_kv_cache_scheme(self):
        scheme = self.config.kv_cache_scheme
        self.assertIsNotNone(scheme)
        self.assertEqual(scheme.strategy, "channel")
        self.assertEqual(scheme.scale_dtype, torch.uint8)
        self.assertTrue(scheme.symmetric)

    def test_from_config_without_kv_cache_scheme(self):
        config = AscendCompressedTensorsConfig.from_config(COMPRESSED_TENSORS_W8A8_CONFIG)
        self.assertIsNone(config.kv_cache_scheme)

    def test_get_attention_scheme_full_attention(self):
        layer = MagicMock(spec=Attention)
        with self._patch_cache_dtype("mxfp8"):
            scheme = self.config._get_attention_scheme(layer, "model.layers.0.self_attn")
        self.assertIsInstance(scheme, AscendC8MXFPKVCacheAttentionMethod)

    def test_get_attention_scheme_skips_non_full_attention(self):
        layer = MagicMock(spec=AttentionLayerBase)
        with self._patch_cache_dtype("mxfp8"):
            scheme = self.config._get_attention_scheme(layer, "model.layers.0.self_attn")
        self.assertIsNone(scheme)

    @patch("vllm_ascend.quantization.configs.compressed_tensors_config.logger")
    def test_get_attention_scheme_warns_when_dtype_not_enabled(self, mock_logger):
        layer = MagicMock(spec=Attention)
        with self._patch_cache_dtype("auto"):
            scheme = self.config._get_attention_scheme(layer, "model.layers.0.self_attn")
        self.assertIsNone(scheme)
        mock_logger.warning_once.assert_called_once()

    @patch("vllm_ascend.quantization.configs.compressed_tensors_config.logger")
    def test_get_attention_scheme_warns_when_scheme_missing(self, mock_logger):
        self.config.kv_cache_scheme = None
        layer = MagicMock(spec=Attention)
        with self._patch_cache_dtype("mxfp8"):
            scheme = self.config._get_attention_scheme(layer, "model.layers.0.self_attn")
        self.assertIsNone(scheme)
        mock_logger.warning_once.assert_called_once()

    def test_get_quant_method_attention_mxfp8(self):
        layer = MagicMock(spec=Attention)
        with self._patch_cache_dtype("mxfp8"):
            result = self.config.get_quant_method(layer, "model.layers.0.self_attn")
        self.assertIsInstance(result, AscendKVCacheMethod)

    def test_get_cache_scale_mapper_maps_kv_scales(self):
        with self._patch_cache_dtype("mxfp8"):
            mapper = self.config.get_cache_scale_mapper()
        self.assertEqual(
            mapper.map_name("model.layers.0.self_attn.v_scale"),
            "model.layers.0.self_attn.attn.v_cache_scale",
        )
        # K is quantized dynamically at runtime; its scale is dropped.
        self.assertIsNone(mapper.map_name("model.layers.0.self_attn.k_scale"))

    def test_get_cache_scale_mapper_identity_without_scheme(self):
        mapper = self.config.get_cache_scale_mapper()
        self.assertEqual(mapper.map_name("model.layers.0.self_attn.v_scale"), "model.layers.0.self_attn.v_scale")
