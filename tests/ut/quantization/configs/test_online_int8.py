from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from tests.ut.base import TestBase
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import int8

SPEC = {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}


class TestOnlineInt8(TestBase):
    def test_config_and_targets(self):
        for args in [QuantizationConfigArgs(linear=SPEC), QuantizationConfigArgs(targets={"*.proj": SPEC})]:
            cfg = AscendOnlineQuantizationConfig(args)
            method = cfg.resolve_quant_method_cls(LinearBase, "model.proj")
            self.assertIs(method[-1], int8.AscendOnlineInt8LinearMethod)
            self.assertEqual(method[-2].activation, kInt8DynamicTokenSym)
            self.assertIsNone(cfg.resolve_quant_method_cls(ParallelLMHead, "lm_head"))

    def test_no_silent_activation_change(self):
        for spec in (
            {"weight": "int8_per_channel_static"},
            dict(SPEC, activation=None),
            dict(SPEC, activation="mxfp8"),
        ):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "int8_per_token_dynamic"):
                cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=spec))
                cfg.resolve_quant_method_cls(LinearBase, "proj")

    def test_row_maxima_strided_input_and_nonfinite_rows(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                weight = torch.tensor([[-7, 1, 0, float("nan"), -float("inf")], [3, 8, 0, 1, 1]], dtype=dtype).t()
                actual = int8.row_maxima(weight, "proj", allow_fp16=True)
                expected = weight.float().abs().amax(dim=1, keepdim=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    int8.reduced_row_maxima(weight, "proj", allow_fp16=True)

    def test_quantization_uses_rounded_scale_across_row_tiles(self):
        w = torch.randn(33, 257, generator=torch.Generator().manual_seed(23), dtype=torch.bfloat16)
        w[0].zero_()
        w[1].fill_(torch.finfo(torch.bfloat16).tiny / 64)
        w[2].zero_()
        w[2, :6] = torch.tensor([127, -127, 0.5, -0.5, 1.5, -1.5])
        with patch.object(int8, "_TILE_ELEMENTS", 1024):
            q, s, zero, tiny = int8.quantize_rows(w, "proj")
        self.assertEqual((zero, tiny), (1, 1))
        ref = (w.float().abs().amax(-1, keepdim=True) / 127).bfloat16()
        torch.testing.assert_close(s, ref, rtol=0, atol=0)
        expected = (w.float() / ref.float()).nan_to_num().round().clamp(-127, 127).to(torch.int8)
        expected[:2] = 0
        self.assertTrue(torch.equal(q, expected))
        self.assertEqual(q[2, :6].tolist(), [127, -127, 0, 0, 2, -2])
        full = (w[3:].float() * 127 / w[3:].float().abs().amax(-1, keepdim=True)).round().to(torch.int8)
        self.assertFalse(torch.equal(full, q[3:]))

    def test_fp16_preserves_small_rows_with_fp32_scale(self):
        w = torch.tensor([[2**-24, -(2**-24), 0], [0, 0, 0], [65504, -65504, 1]], dtype=torch.float16)
        q, scale, zero, tiny = int8.quantize_rows(w, "proj")
        self.assertEqual((zero, tiny), (1, 0))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertGreater(scale[0].item(), 0)
        self.assertEqual(q.tolist(), [[127, -127, 0], [0, 0, 0], [127, -127, 0]])
        torch.testing.assert_close((q.float() * scale)[:, :2].half(), w[:, :2], atol=0, rtol=0)

        rows = torch.arange(1, 257, dtype=torch.float16).view(-1, 1)
        _, scale, _, _ = int8.quantize_rows(rows, "proj")
        torch.testing.assert_close(scale, rows.float() * (1.0 / 127.0), atol=0, rtol=0)

    def test_subnormal_scale_preserves_finite_quotient(self):
        # Real Qwen3.5 expert rows can have a scale whose FP32 reciprocal is inf.
        w = torch.tensor([[7.8244e-38, -7.8244e-38, 0], [127, -127, 0]], dtype=torch.bfloat16)
        q, s, zero, tiny = int8.quantize_rows(w, "experts")
        self.assertEqual((zero, tiny), (0, 0))
        self.assertTrue(0 < s[0].item() < torch.finfo(torch.float32).tiny)
        self.assertEqual(q.tolist(), [[122, -122, 0], [127, -127, 0]])

    def test_invalid_source(self):
        for val in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                int8.quantize_rows(torch.tensor([[1, val]], dtype=torch.bfloat16), "proj")
        for w in (torch.zeros(1, 1), torch.zeros(0, 1, dtype=torch.bfloat16), torch.empty(2, 2, device="meta")):
            with self.assertRaisesRegex(ValueError, "BF16 matrix"):
                int8.quantize_rows(w, "proj")

    def test_actual_k_group(self):
        group = SimpleNamespace(world_size=2, rank_in_group=1)
        layer = SimpleNamespace(prefix="x", tp_size=2, tp_rank=1, custom_op=SimpleNamespace(comm_group=group))
        with patch.object(int8, "get_tp_group") as default:
            self.assertIs(int8._k_group(layer, 8, 16), group)
            self.assertIsNone(int8._k_group(layer, 16, 16))
            with self.assertRaisesRegex(ValueError, "reduction group"):
                int8._k_group(layer, 8, 24)
            default.assert_not_called()
            layer.custom_op = None
            default.return_value = group
            self.assertIs(int8._k_group(layer, 8, 16), group)
            default.assert_called_once()

    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    def test_invalid_local_shard_still_joins_cpu_preflight(self, config):
        config.return_value.model_config.dtype = torch.bfloat16
        group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object(), device_group=object())
        method = int8.AscendOnlineInt8LinearMethod()
        method.global_k = 64
        method.local_shape = (8, 32)

        def gather(peers, state, group):
            peers[:] = [state, ("proj", (8, 32), torch.bfloat16, None)]

        for weight in (
            torch.zeros(8, 64, dtype=torch.bfloat16),
            torch.zeros(8, 32),
            torch.zeros(8, dtype=torch.bfloat16),
        ):
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.prefix = "proj"
            layer.tp_size, layer.tp_rank = 2, 0
            layer.custom_op = SimpleNamespace(comm_group=group)
            with (
                self.subTest(shape=weight.shape, dtype=weight.dtype),
                patch.object(int8.dist, "all_gather_object", side_effect=gather) as check,
                patch.object(int8.dist, "all_reduce") as reduce,
            ):
                with self.assertRaisesRegex(ValueError, "inconsistent row shards"):
                    method.process_weights_after_loading(layer)
                check.assert_called_once()
                self.assertTrue(check.call_args.args[1][-1])
                reduce.assert_not_called()
                self.assertFalse(hasattr(layer, "weight_scale"))

    def test_split_k_preflight_and_reduction(self):
        group = SimpleNamespace(world_size=2, cpu_group=object(), device_group=object())
        w = torch.tensor([[0, 1]], dtype=torch.bfloat16)
        valid = ("proj", (1, 2), torch.bfloat16, None)
        for peer in [
            ("proj", (1, 2), torch.bfloat16, "non-finite"),
            ("other", (1, 2), torch.bfloat16, None),
            ("proj", (2, 2), torch.bfloat16, None),
            ("proj", (1, 2), torch.float16, None),
            valid,
        ]:

            def gather(out, state, group, peer=peer):
                out[:] = [peer, state]

            with (
                patch.object(int8.dist, "all_gather_object", side_effect=gather) as g,
                patch.object(int8.dist, "all_reduce") as reduce,
            ):
                if peer != valid:
                    with self.assertRaises(ValueError):
                        int8.quantize_rows(w, "proj", group)
                    reduce.assert_not_called()
                else:
                    reduce.side_effect = lambda tensor, **kwargs: tensor.fill_(127)
                    q, s, _, _ = int8.quantize_rows(w, "proj", group)
                    self.assertEqual(s.item(), 1)
                    self.assertEqual(q.tolist(), [[0, 1]])
                    self.assertEqual(reduce.call_args.kwargs, dict(op=int8.dist.ReduceOp.MAX, group=group.device_group))
                self.assertIs(g.call_args.kwargs["group"], group.cpu_group)

    @patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config")
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", new=lambda: 0)
    @patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", new=lambda: 1)
    def test_meta_to_offline_layout(self, config):
        config.return_value.model_config.dtype = torch.bfloat16
        layer = torch.nn.Module()
        layer.prefix = "model.proj"
        method = int8.AscendOnlineInt8LinearMethod()
        with patch("vllm.model_executor.layers.quantization.online.fp8.initialize_online_processing") as meta:
            method.create_weights(layer, 8, [4, 4], 8, 8, torch.bfloat16, weight_loader=MagicMock())
            meta.assert_called_once_with(layer)
        self.assertTrue(layer.weight.is_meta)
        w = torch.arange(64, dtype=torch.bfloat16).view(8, 8)
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        with patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda t: t) as nz:
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
            nz.assert_called_once()
        q, s, _, _ = int8.quantize_rows(w, "proj")
        torch.testing.assert_close(layer.weight, q.T)
        torch.testing.assert_close(layer.weight_scale, s.flatten())
        torch.testing.assert_close(layer.weight_scale_fp32, s.flatten().float())
        self.assertEqual(layer.weight_offset.count_nonzero().item(), 0)
        x = torch.ones(2, 8, dtype=torch.bfloat16)
        with patch.object(method.quant_method, "apply") as apply:
            self.assertIs(method.apply(layer, x), apply.return_value)
            apply.assert_called_once_with(layer, x, None, 0)
