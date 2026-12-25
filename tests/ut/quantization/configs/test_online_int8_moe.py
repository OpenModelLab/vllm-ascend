# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from tests.ut.base import TestBase
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import int8_moe as online
from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod, quantize_rows

DYNAMIC = "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"
SPEC = {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}


def fixture(tp=1, ep=1):
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.use_ep = ep > 1
    layer.expert_map = None if ep == 1 else torch.tensor([0, -1, 1, -1])
    cfg = SimpleNamespace(
        tp_size=tp,
        tp_rank=0,
        ep_size=ep,
        ep_rank=0,
        num_experts=4,
        num_logical_experts=4,
        num_local_experts=4 // ep,
        w13_num_shards=2,
        has_bias=False,
        hidden_dim=8,
        hidden_dim_unpadded=7,
        intermediate_size_per_partition=4,
        intermediate_size_per_partition_unpadded=3,
    )
    layer.moe_config = cfg
    with patch(DYNAMIC + ".get_current_vllm_config"), patch(DYNAMIC + ".get_mc2_group", return_value=None):
        method = online.AscendOnlineInt8MoEMethod(moe=cfg)
    return layer, method


def load(layer, method, dtype=torch.bfloat16):
    loader = MagicMock()
    with patch("vllm.model_executor.layers.quantization.online.moe_base.initialize_online_processing") as init:
        method.create_weights(layer, layer.moe_config.num_local_experts, 8, 4, dtype, weight_loader=loader)
        init.assert_called_once_with(layer)
    for key in ("w13_weight", "w2_weight"):
        param = getattr(layer, key)
        assert param.is_meta and param.weight_loader is loader
        value = torch.arange(param.numel()).reshape(param.shape).to(dtype)
        setattr(layer, key, torch.nn.Parameter(value, requires_grad=False))


class TestInt8Experts(TestBase):
    def test_separate_targets(self):
        for args in [
            QuantizationConfigArgs(moe=SPEC, linear=SPEC),
            QuantizationConfigArgs(targets={"*.experts": SPEC, "*.shared_expert.*": SPEC}),
        ]:
            cfg = AscendOnlineQuantizationConfig(args)
            self.assertIs(
                cfg.resolve_quant_method_cls(RoutedExperts, "model.experts")[-1], online.AscendOnlineInt8MoEMethod
            )
            self.assertIs(
                cfg.resolve_quant_method_cls(LinearBase, "model.shared_expert.down_proj")[-1],
                AscendOnlineInt8LinearMethod,
            )
        with self.assertRaisesRegex(ValueError, "moe.activation.*explicit"):
            AscendOnlineQuantizationConfig(QuantizationConfigArgs(moe={"weight": "int8_per_channel_static"}))

    def test_creation_rejects_unsupported_layouts(self):
        for field, value in (("has_bias", True), ("w13_num_shards", 1), ("num_logical_experts", 3)):
            layer, method = fixture()
            setattr(layer.moe_config, field, value)
            with self.assertRaises(ValueError):
                load(layer, method)
            self.assertFalse(list(layer.parameters()))
        layer, method = fixture(2, 2)
        with self.assertRaisesRegex(ValueError, "TP/EP"):
            load(layer, method)
        layer, method = fixture()
        with self.assertRaisesRegex(ValueError, "BF16"):
            method.create_weights(layer, 4, 8, 4, torch.float32)
        method.quant_method.use_expert_weight_list = True
        with self.assertRaisesRegex(ValueError, "EPLB"):
            load(layer, method)

    def test_real_offline_postprocess_and_padding(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self._check_postprocess(dtype)

    def _check_postprocess(self, dtype):
        layer, method = fixture()
        load(layer, method, dtype)
        expected = {}
        for key in ("w13_weight", "w2_weight"):
            w = getattr(layer, key).detach().clone()
            if key == "w13_weight":
                w[:, [3, 7], :] = 0
                w[:, :, 7] = 0
            else:
                w[:, 7] = 0
                w[:, :, 3] = 0
            q, s, _, _ = quantize_rows(w.flatten(0, 1), key)
            expected[key] = (q.view_as(w).transpose(1, 2), s.view(4, -1))
        with (
            patch("torch_npu.npu_format_cast", side_effect=lambda x, fmt: x) as cast,
            patch(DYNAMIC + ".get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
            patch(DYNAMIC + ".draft_megamoe_requires_mxfp", return_value=True),
        ):
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
            self.assertEqual(cast.call_count, 2)
        for key, (q, s) in expected.items():
            torch.testing.assert_close(getattr(layer, key), q)
            torch.testing.assert_close(getattr(layer, key + "_scale"), s)
            self.assertEqual(getattr(layer, key + "_offset").count_nonzero().item(), 0)
        torch.testing.assert_close(layer.w13_weight_scale_fp32, layer.w13_weight_scale.float())
        self.assertEqual(method.row_counts, {"w13_weight": (8, 0), "w2_weight": (4, 0)})

    def test_bad_second_projection_does_not_replace_first(self):
        layer, method = fixture()
        load(layer, method)
        layer.w2_weight[0, 0, 0] = float("nan")
        ptr = layer.w13_weight.data_ptr()
        with self.assertRaisesRegex(ValueError, "non-finite w2"):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.data_ptr(), ptr)
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)
        self.assertFalse(hasattr(layer, "w13_weight_scale"))

    def test_ep_slot_mapping(self):
        layer, method = fixture(ep=2)
        load(layer, method)
        self.assertEqual(online._local_ids(layer), (0, 2))
        for bad in [
            None,
            torch.tensor([-1, 0, 0, -1]),
            torch.tensor([0, -1, -1, -1]),
            torch.tensor([0, 1]),
            torch.tensor([0, 1, -2, -1]),
        ]:
            layer.expert_map = bad
            with self.assertRaises(ValueError):
                online._local_ids(layer)

    def test_only_w2_reduces_in_tp(self):
        layer, method = fixture(tp=2)
        load(layer, method)
        group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object(), device_group=object())

        def gather(peers, state, group):
            peers[:] = [state, state]

        with (
            patch.object(online.dist, "all_gather_object", side_effect=gather),
            patch.object(online.dist, "all_reduce") as reduce,
        ):
            maxima = online._prepare(layer, group, method._zero_padding)
            reduce.assert_called_once()
            self.assertIs(reduce.call_args.args[0], maxima["w2_weight"])
            self.assertIs(reduce.call_args.kwargs["group"], group.device_group)
            self.assertEqual(reduce.call_args.kwargs["op"], online.dist.ReduceOp.MAX)

    def test_ep_no_reduction_and_rejects_overlap(self):
        layer, method = fixture(ep=2)
        load(layer, method)
        group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object(), device_group=object())
        for other in [(1, 3), (1, 2)]:

            def gather(peers, state, group, other=other):
                peers[:] = [state, (state[0], other, None)]

            with (
                patch.object(online.dist, "all_gather_object", side_effect=gather),
                patch.object(online.dist, "all_reduce") as reduce,
            ):
                if other == (1, 3):
                    online._prepare(layer, group, method._zero_padding)
                else:
                    with self.assertRaisesRegex(ValueError, "overlapping"):
                        online._prepare(layer, group, method._zero_padding)
                reduce.assert_not_called()
