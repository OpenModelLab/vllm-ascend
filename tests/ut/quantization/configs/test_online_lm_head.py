# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from tests.ut.base import TestBase
from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig, BlockFp8OnlineConfig
from vllm_ascend.quantization.methods.online.lm_head import (
    AscendOnlineInt8LMHeadMethod,
    AscendOnlineMXFP8LMHeadMethod,
    validate_head,
)

INT8 = {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}


class TestHead(TestBase):
    def test_only_explicit_targets(self):
        for spec, method in [(INT8, AscendOnlineInt8LMHeadMethod), ("mxfp8", AscendOnlineMXFP8LMHeadMethod)]:
            for args in (QuantizationConfigArgs(lm_head=spec), QuantizationConfigArgs(targets={"*.lm_head": spec})):
                cfg = AscendOnlineQuantizationConfig(args)
                self.assertIs(cfg.resolve_quant_method_cls(AscendParallelLMHead, "model.lm_head")[-1], method)
                self.assertIsNone(cfg.resolve_quant_method_cls(VocabParallelEmbedding, "model.embed_tokens"))
            cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(targets={"*": spec}))
            self.assertIsNone(cfg.resolve_quant_method_cls(ParallelLMHead, "model.lm_head"))

    def test_block_checkpoint(self):
        args = QuantizationConfigArgs(lm_head="mxfp8")
        cfg = BlockFp8OnlineConfig(args, lambda p: p == "lm_head")
        self.assertIs(cfg.resolve_quant_method_cls(ParallelLMHead, "lm_head")[-1], AscendOnlineMXFP8LMHeadMethod)
        with self.assertRaisesRegex(NotImplementedError, "excluded"):
            cfg.resolve_quant_method_cls(ParallelLMHead, "other.lm_head")

    def test_auxiliary_head_and_weight_only(self):
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(lm_head=INT8))
        self.assertIsNone(cfg.resolve_quant_method_cls(ParallelLMHead, "markov_w2"))
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(lm_head={"weight": INT8["weight"]}))
        with self.assertRaisesRegex(ValueError, "int8_per_token_dynamic"):
            cfg.resolve_quant_method_cls(ParallelLMHead, "lm_head")

    @patch("vllm_ascend.ops.vocab_parallel_embedding._resolve_vocab_parallel_plan")
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", new=lambda: 0)
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", new=lambda: 1)
    def test_head_meta_registration(self, plan):
        plan.return_value = SimpleNamespace(
            mode=None,
            token_exchange_group=None,
            output_reduce_group=None,
            output_gather_group=None,
            shard_rank=0,
            shard_world_size=1,
        )
        model = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(), dtype=torch.bfloat16)
        config = SimpleNamespace(model_config=model, speculative_config=None)
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(lm_head=INT8))
        with (
            patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.quantization.methods.online.lm_head.get_current_vllm_config", return_value=config),
            patch("vllm.model_executor.layers.quantization.online.fp8.initialize_online_processing") as init,
        ):
            head = AscendParallelLMHead(
                103, 64, bias=True, params_dtype=torch.bfloat16, quant_config=cfg, prefix="lm_head"
            )
        init.assert_called_once_with(head)
        self.assertIsInstance(head.quant_method, AscendOnlineInt8LMHeadMethod)
        self.assertTrue(head.weight.is_meta)
        self.assertEqual(head.weight.shape, (128, 64))
        self.assertEqual(head.bias.dtype, torch.bfloat16)
        self.assertEqual(head.weight.weight_loader, head.weight_loader)

    @patch("vllm_ascend.quantization.methods.online.lm_head.get_current_vllm_config")
    def test_unsupported_head(self, config):
        model = SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace())
        runtime = SimpleNamespace(model_config=model, speculative_config=None)
        config.return_value = runtime
        validate_head("lm_head")
        for cfg in [model.hf_config, model.hf_text_config]:
            with (
                patch.object(cfg, "tie_word_embeddings", True, create=True),
                self.assertRaisesRegex(ValueError, "untied"),
            ):
                validate_head("lm_head")
        with (
            patch.object(model, "convert_type", "classify", create=True),
            self.assertRaisesRegex(NotImplementedError, "classification"),
        ):
            validate_head("lm_head")
        runtime.speculative_config = object()
        with self.assertRaisesRegex(NotImplementedError, "speculative"):
            validate_head("lm_head")

    @patch("vllm_ascend.ops.vocab_parallel_embedding._resolve_vocab_parallel_plan")
    def test_override_conflict(self, plan):
        plan.return_value = SimpleNamespace(
            mode=None,
            token_exchange_group=None,
            output_reduce_group=None,
            output_gather_group=None,
            shard_rank=0,
            shard_world_size=1,
        )
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(lm_head=INT8))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            AscendParallelLMHead(103, 64, prefix="lm_head", quant_config=cfg, quant_method=object())

    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    def test_vocab_partition_and_padding(self, config):
        config.return_value.model_config.dtype = torch.bfloat16
        src = torch.randn(103, 64, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(17))
        shards = []
        for rank in (0, 1):
            head = AscendParallelLMHead.__new__(AscendParallelLMHead)
            torch.nn.Module.__init__(head)
            head.org_vocab_size = 103
            head.shard_indices = head._get_indices(128, 128, 103, 103, rank, 2)
            head.prefix = "lm_head"
            head.tp_size = 2
            head.tp_rank = rank
            head.weight = torch.nn.Parameter(torch.empty(64, 64, dtype=src.dtype), requires_grad=False)
            head.weight.output_dim = 0
            head.weight_loader(head.weight, src)
            method = AscendOnlineInt8LMHeadMethod()
            method.global_k = 64
            with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda t: t):
                method.process_weights_after_loading(head)
            shards.append(head.weight.T)
            with self.assertRaisesRegex(ValueError, "tied"):
                method.tie_weights(head, object())
        q = torch.cat(shards)
        scale = (src.float().abs().amax(1, keepdim=True) / 127).bfloat16()
        expected = (src.float() / scale.float()).round().clamp(-127, 127).to(torch.int8)
        self.assertTrue(torch.equal(q[:103], expected))
        self.assertEqual(q[103:].count_nonzero().item(), 0)
