from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import COMPRESSED_TENSORS_W8A8_CONFIG
from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod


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
        # Packed INT4 experts (``pack-quantized``) use the scheme of the unpacked ones.
        for quant_format in ("int-quantized", "pack-quantized"):
            with self.subTest(format=quant_format):
                result = self.config._detect_quant_type(weight, input_q, quant_format)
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

    def test_detect_mxfp4_mxfp8_dynamic(self):
        weight = self._make_mx_quant(num_bits=4, dynamic=False)
        input_q = self._make_mx_quant(num_bits=8, dynamic=True)
        result = self.config._detect_quant_type(weight, input_q, "mxfp4-pack-quantized")
        self.assertEqual(result, "W4A8_MXFP")
        self.assertEqual(self.config.quant_description["group_size"], 32)

    def test_mxfp4_mxfp8_dynamic_from_runtime_override(self):
        config = {
            "format": "mixed-precision",
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "dynamic": True,
                        "symmetric": True,
                    },
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "dynamic": False,
                        "symmetric": True,
                    },
                }
            },
        }
        parsed = AscendCompressedTensorsConfig.from_config(config)
        scheme = parsed.target_scheme_map["Linear"]
        self.assertEqual(scheme["input_activations"].num_bits, 8)
        result = parsed._detect_quant_type(scheme["weights"], scheme["input_activations"], scheme["format"])
        self.assertEqual(result, "W4A8_MXFP")

    def test_packed_int4_dynamic_keeps_its_activation_recipe(self):
        """A mixed-precision checkpoint whose INT4 experts are ``pack-quantized``."""
        config = {
            "format": "mixed-precision",
            "quant_method": "compressed-tensors",
            "config_groups": {
                "routed_experts": {
                    "format": "pack-quantized",
                    "targets": ["re:layers\\.\\d+\\.ffn\\.experts\\.\\d+\\.(?:w1|w2|w3)$"],
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "token",
                        "dynamic": True,
                        "symmetric": True,
                    },
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "strategy": "channel",
                        "dynamic": False,
                        "symmetric": True,
                    },
                }
            },
        }
        parsed = AscendCompressedTensorsConfig.from_config(config)
        scheme = next(iter(parsed.target_scheme_map.values()))
        self.assertEqual(scheme["format"], "pack-quantized")
        self.assertEqual(scheme["input_activations"].strategy, "token")
        result = parsed._detect_quant_type(scheme["weights"], scheme["input_activations"], scheme["format"])
        self.assertEqual(result, "W4A8_DYNAMIC")

    def test_packed_int4_experts_get_a_scheme_that_keeps_them_packed(self):
        """The MoE scheme is told to hold the INT4 experts packed until the model has loaded."""
        weight = self._make_weight_quant(num_bits=4, strategy="channel", dynamic=False, symmetric=True)
        input_q = self._make_input_quant(num_bits=8, strategy="token", dynamic=True, symmetric=True)

        class Scheme:
            """Stands in for the registered class, whose constructor needs a vLLM config."""

            weight_packed = None

        with patch("vllm_ascend.quantization.methods.get_scheme_class") as get_scheme_class:
            get_scheme_class.return_value = Scheme
            for quant_format, expected in (("pack-quantized", True), ("int-quantized", False)):
                with self.subTest(format=quant_format):
                    scheme = self.config._create_scheme_for_layer_type(weight, input_q, quant_format, "moe")
                    self.assertIs(scheme.weight_packed, expected)
            self.config.quant_format = "pack-quantized"
            scheme = self.config._create_scheme_for_layer_type(weight, input_q, None, "moe")
            self.assertIs(scheme.weight_packed, True)

    def test_mxfp4_mxfp8_dynamic_rejects_incompatible_formats(self):
        for quant_format in ("int-quantized", "mxfp8-quantized"):
            with self.subTest(format=quant_format), self.assertRaises(NotImplementedError):
                self.config._detect_quant_type(self._make_mx_quant(), self._make_mx_quant(8, True), quant_format)

    def test_mxfp4_mxfp8_dynamic_rejects_invalid_weight_geometry(self):
        for attribute, value in (("num_bits", 8), ("group_size", 16), ("dynamic", True), ("symmetric", False)):
            weight = self._make_mx_quant()
            setattr(weight, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(NotImplementedError):
                self.config._detect_quant_type(weight, self._make_mx_quant(8, True), "mxfp4-pack-quantized")

    def test_native_mxfp4_selects_w4a8(self):
        result = self.config._detect_quant_type(self._make_mx_quant(), None, "mxfp4-pack-quantized")
        self.assertEqual(result, "W4A8_MXFP")
        self.assertEqual(self.config.quant_description["group_size"], 32)

    def test_native_mxfp4_uses_global_format(self):
        self.config.quant_format = "mxfp4-pack-quantized"
        result = self.config._detect_quant_type(self._make_mx_quant(), None, None)
        self.assertEqual(result, "W4A8_MXFP")

    def test_native_mxfp4_from_checkpoint_config(self):
        config = {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": None,
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "dynamic": False,
                        "symmetric": True,
                    },
                }
            },
        }
        parsed = AscendCompressedTensorsConfig.from_config(config)
        scheme = parsed.target_scheme_map["Linear"]
        self.assertIsNone(scheme["input_activations"])
        with patch("vllm_ascend.quantization.methods.get_scheme_class") as get_scheme_class:
            result = parsed._create_scheme_for_layer_type(scheme["weights"], None, scheme["format"], "moe")
        get_scheme_class.assert_called_once_with("W4A8_MXFP", "moe")
        self.assertIs(result, get_scheme_class.return_value.return_value)
        self.assertEqual(parsed.quant_description["group_size"], 32)

    def test_native_mxfp4_rejects_incompatible_formats(self):
        for quant_format in ("int-quantized", "pack-quantized", "mxfp8-quantized"):
            with self.subTest(format=quant_format), self.assertRaises(NotImplementedError):
                self.config._detect_quant_type(self._make_mx_quant(), None, quant_format)

    def test_native_mxfp4_rejects_invalid_weight_geometry(self):
        for attribute, value in (
            ("num_bits", 8),
            ("group_size", 16),
            ("group_size", 64),
            ("strategy", "channel"),
            ("dynamic", True),
            ("symmetric", False),
        ):
            weight = self._make_mx_quant()
            setattr(weight, attribute, value)
            with self.subTest(attribute=attribute, value=value), self.assertRaises(NotImplementedError):
                self.config._detect_quant_type(weight, None, "mxfp4-pack-quantized")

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
        mock_method.assert_called_once_with(moe_scheme, layer.moe_config)

    def test_no_quant_method(self):
        layer = MagicMock(spec=Attention)
        result = self.config.get_quant_method(layer, "attn")
        self.assertIsNone(result)


class TestAscendCompressedTensorsCheckpointNameMapper(TestBase):
    """Scheme lookup for checkpoints whose targets use the checkpoint naming."""

    ROUTED_TARGET = r"re:^(?:layers\.\d+|mtp\.\d+)\.ffn\.experts\.\d+\.(?:w1|w2|w3)$"
    DENSE_TARGET = (
        r"re:^(?:layers\.\d+|mtp\.\d+)\.(?:attn\.(?:wkv|wq_a|wq_b|wo_a|wo_b|indexer\.wq_b)"
        r"|ffn\.shared_experts\.(?:w1|w2|w3)|main_proj)$"
    )

    def setUp(self):
        from vllm_ascend.models.deepseek_v41.model import to_checkpoint_layer_name

        self.config = AscendCompressedTensorsConfig.from_config(
            {
                "format": "mixed-precision",
                "ignore": [r"re:.*engram.*"],
                "config_groups": {
                    "routed_experts": {
                        "targets": [self.ROUTED_TARGET],
                        "format": "mxfp4-pack-quantized",
                        "weights": self._mx_quant_args(4, dynamic=False),
                        "input_activations": self._mx_quant_args(4, dynamic=True),
                    },
                    "dense": {
                        "targets": [self.DENSE_TARGET],
                        "format": "mxfp8-quantized",
                        "weights": self._mx_quant_args(8, dynamic=False),
                        "input_activations": self._mx_quant_args(8, dynamic=True),
                    },
                },
            }
        )
        self.to_checkpoint = to_checkpoint_layer_name

    @staticmethod
    def _mx_quant_args(num_bits: int, dynamic: bool) -> dict:
        return {
            "num_bits": num_bits,
            "type": "float",
            "strategy": "group",
            "symmetric": True,
            "dynamic": dynamic,
            "group_size": 32,
        }

    def test_runtime_prefixes_do_not_match_without_mapper(self):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        moe_layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(moe_layer)
        self.assertIsNone(self.config._get_moe_scheme(moe_layer, "model.layers.10.mlp.experts.0.gate_proj"))
        self.assertIsNone(self.config._get_linear_scheme(MagicMock(), "model.layers.10.self_attn.wq_a"))

    def _quant_types(self, getter, prefix, layer):
        """Return the (quant_type, layer_type) the config would build for ``prefix``."""
        with patch.object(self.config, "_create_scheme_for_layer_type", return_value="scheme") as create:
            self.assertEqual(getter(layer, prefix), "scheme")
        kwargs = create.call_args.kwargs
        quant_type = self.config._detect_quant_type(kwargs["weight_quant"], kwargs["input_quant"], kwargs["format"])
        return quant_type, kwargs["layer_type"]

    def test_mapper_routes_runtime_prefixes_to_checkpoint_targets(self):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        self.config.set_checkpoint_name_mapper(self.to_checkpoint)
        moe_layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(moe_layer)
        for prefix in ("model.layers.10.mlp.experts.0.gate_proj", "model.layers.45.mlp.experts.7.gate_proj"):
            result = self._quant_types(self.config._get_moe_scheme, prefix, moe_layer)
            self.assertEqual(result, ("W4A4_MXFP4", "moe"), prefix)

        for prefix in ("model.layers.10.self_attn.wq_a", "mtp.0.self_attn.wkv", "model.layers.40.main_proj"):
            self.assertEqual(
                self._quant_types(self.config._get_linear_scheme, prefix, MagicMock()), ("W8A8_MXFP8", "linear"), prefix
            )

    def test_mapper_resolves_fused_shared_expert_shards(self):
        self.config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        self.config.set_checkpoint_name_mapper(self.to_checkpoint)
        result = self._quant_types(
            self.config._get_linear_scheme, "model.layers.10.mlp.shared_experts.gate_up_proj", MagicMock()
        )
        self.assertEqual(result, ("W8A8_MXFP8", "linear"))

    def test_mapper_leaves_unquantized_modules_unmatched(self):
        self.config.set_checkpoint_name_mapper(self.to_checkpoint)
        for prefix in ("model.layers.10.mlp.gate", "model.layers.10.self_attn.indexer.wk", "lm_head"):
            self.assertIsNone(self.config._get_linear_scheme(MagicMock(), prefix), prefix)
