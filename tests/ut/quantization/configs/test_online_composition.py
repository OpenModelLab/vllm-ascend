# SPDX-License-Identifier: Apache-2.0
"""Check that the vLLM config loader preserves Ascend checkpoint and online roles."""

from types import SimpleNamespace

from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader import weight_utils

from tests.ut.base import TestBase
from vllm_ascend.quantization.configs.fp8_config import AscendFp8Config
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig, BlockFp8OnlineConfig
from vllm_ascend.quantization.methods.online.lm_head import AscendOnlineMXFP8LMHeadMethod


def load(checkpoint, args):
    model = SimpleNamespace(
        quantization=checkpoint["quant_method"],
        hf_config=SimpleNamespace(quantization_config=checkpoint),
        quantization_config=args,
    )
    return weight_utils.get_quant_config(model, SimpleNamespace())


class TestOnlineComposition(TestBase):
    def test_tagged_mxfp8_preserves_checkpoint_config(self):
        raw = dict(quant_method="mxfp8", ignored_layers=["lm_head"], weight_block_size=[1, 32])
        plain = load(raw, None)
        self.assertIs(type(plain), AscendModelOptMxFp8Config)
        self.assertIsNone(plain.online_quantization_config)
        args = QuantizationConfigArgs(lm_head="mxfp8")
        root = load(raw, args)
        self.assertIs(type(root), AscendModelOptMxFp8Config)
        self.assertEqual(root.exclude_modules, ["lm_head"])
        self.assertTrue(root.is_checkpoint_mxfp8_serialized)
        self.assertIs(type(root.online_quantization_config), AscendOnlineQuantizationConfig)
        self.assertIs(root.online_quantization_config.args, args)
        self.assertIs(
            root.online_quantization_config.resolve_quant_method_cls(ParallelLMHead, "lm_head")[-1],
            AscendOnlineMXFP8LMHeadMethod,
        )
        self.assertIs(get_quantization_config("mxfp8"), AscendModelOptMxFp8Config)

    def test_fp8_checkpoint_and_head_keep_separate_routes(self):
        raw = dict(
            quant_method="fp8",
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
            modules_to_not_convert=["lm_head"],
        )
        args = QuantizationConfigArgs(linear="mxfp8", lm_head="mxfp8")
        root = load(raw, args)
        self.assertIs(type(root), AscendFp8Config)
        self.assertEqual(tuple(root.weight_block_size), (128, 128))
        online = root.online_quantization_config
        self.assertIs(type(online), BlockFp8OnlineConfig)
        self.assertIs(online.args, args)
        self.assertIsNone(online.resolve_quant_method_cls(LinearBase, "model.proj"))
        self.assertEqual(online.quantized_layers["model.proj"][0], "existing_repack")
        self.assertIs(online.resolve_quant_method_cls(ParallelLMHead, "lm_head")[-1], AscendOnlineMXFP8LMHeadMethod)
        self.assertIsNone(load(raw, None).online_quantization_config)

    def test_unrecognised_checkpoint_head_is_rejected(self):
        raw = dict(quant_method="fp8", activation_scheme="dynamic", weight_block_size=[128, 128])
        root = load(raw, QuantizationConfigArgs(lm_head="mxfp8"))
        with self.assertRaisesRegex(NotImplementedError, "excluded"):
            root.online_quantization_config.resolve_quant_method_cls(ParallelLMHead, "lm_head")
