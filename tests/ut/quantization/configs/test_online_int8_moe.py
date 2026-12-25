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

    def test_stack_tp_splits_gate_up_and_down_independently(self):
        for tp in (1, 2, 4):
            layer, method = fixture(tp=tp)
            layer.expert_map_manager = SimpleNamespace(expert_map=None)
            gate = torch.arange(4 * tp * 4 * 8).reshape(4, tp * 4, 8)
            up = gate + 10000
            down = gate.transpose(-1, -2).contiguous() + 20000
            for rank in range(tp):
                with self.subTest(tp=tp, rank=rank):
                    layer.moe_config.tp_rank = rank
                    left = gate.chunk(tp, 1)[rank]
                    right = up.chunk(tp, 1)[rank]
                    for key, weight, reference in (
                        ("w13_weight", torch.cat([gate, up], 1), torch.cat([left, right], 1)),
                        ("w2_weight", down, down.chunk(tp, 2)[rank]),
                    ):
                        result = method.local_expert_stack(layer, key, weight)
                        self.assertEqual(result.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr())
                        torch.testing.assert_close(result.reshape(reference.shape), reference)
                        self.assertIsNone(method.local_expert_stack(layer, key, weight[:-1]))
            layer.expert_map_manager.expert_map = torch.arange(4)
            self.assertIsNone(method.local_expert_stack(layer, "w2_weight", down))

    def test_stack_ep_follows_actual_slots_or_defers(self):
        layer, method = fixture(ep=2)
        x = torch.arange(4 * 8 * 4).reshape(4, 8, 4)
        for slots in ([0, 1, -1, -1], [-1, -1, 0, 1], [0, -1, 1, -1], [1, 0, -1, -1], [-1] * 4, [0, 0, 1, -1]):
            with self.subTest(slots=slots):
                layer.expert_map_manager = SimpleNamespace(map_global_to_local=slots.__getitem__)
                result = method.local_expert_stack(layer, "w2_weight", x)
                if slots in ([0, 1, -1, -1], [-1, -1, 0, 1]):
                    torch.testing.assert_close(result, x[[slots.index(0), slots.index(1)]])
                else:
                    self.assertIsNone(result)

    def test_stack_registration_requires_canonical_loader_and_no_padding(self):
        for condition in ("standard", "custom", "padded", "renamed", "fused"):
            with self.subTest(condition=condition):
                layer, method = fixture(tp=2)
                cfg = layer.moe_config
                cfg.is_act_and_mul = True
                cfg.intermediate_size_per_partition_unpadded = 4
                if condition != "padded":
                    cfg.hidden_dim_unpadded = 8
                layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=int(condition == "fused"))
                layer.ckpt_gate_proj_name = "gate" if condition == "renamed" else "gate_proj"
                layer.ckpt_down_proj_name = "down_proj"
                layer.ckpt_up_proj_name = "up_proj"
                layer._load_expert_or_stack = MagicMock()
                layer.weight_loader = MagicMock()
                loader = MagicMock() if condition == "custom" else layer.weight_loader
                with patch("vllm.model_executor.layers.quantization.online.moe_base.initialize_online_processing"):
                    method.create_weights(layer, 4, 8, 4, torch.bfloat16, weight_loader=loader)
                expected = layer._load_expert_or_stack if condition == "standard" else loader
                for p in (layer.w13_weight, layer.w2_weight):
                    self.assertIs(p.weight_loader, expected)

    def test_tiled_replay_has_no_counting_copy_and_keeps_gate_up_order(self):
        from vllm_ascend.ops.fused_moe import routed_experts as routed

        layer, method = fixture(tp=2)
        layer.moe_config.tp_rank = 1
        layer.expert_map_manager = SimpleNamespace(expert_map=None)
        weight = torch.arange(4 * 16 * 8).reshape(4, 16, 8).bfloat16()
        local = method.local_expert_stack(layer, "w13_weight", weight)
        replay = routed.AscendRoutedExperts._load_expert_or_stack
        dst = torch.empty(4, 8, 8, dtype=torch.bfloat16)
        args = (local, "model.experts.w13_weight", "stacked_local", None, True)
        with patch.object(routed, "_copy_expert_tiles", wraps=routed._copy_expert_tiles) as stage:
            self.assertTrue(replay(layer, dst.to("meta"), *args))
            stage.assert_not_called()
            self.assertTrue(replay(layer, dst, *args))
            stage.assert_called_once()
        torch.testing.assert_close(dst, torch.cat([weight[:, 4:8], weight[:, 12:]], 1))
        with self.assertRaisesRegex(ValueError, "Invalid stacked"):
            replay(layer, dst[:2], *args)

    def test_ep_staging_bound_and_partial_tile(self):
        from vllm_ascend.ops.fused_moe import routed_experts as routed

        source = torch.arange(5, dtype=torch.bfloat16).view(5, 1, 1).expand(5, 2048, 2048)
        dst = torch.empty_like(source, memory_format=torch.contiguous_format)
        sizes = []

        def copy(out, buf):
            self.assertTrue(buf.is_contiguous())
            self.assertNotEqual(buf.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())
            sizes.append(buf.nbytes)
            out.copy_(buf)

        with patch.object(routed, "copy_weight_", side_effect=copy):
            routed._copy_expert_tiles(dst, source)
        self.assertEqual(sizes, [32 * 1024**2, 8 * 1024**2])
        self.assertTrue(torch.equal(dst, source))
