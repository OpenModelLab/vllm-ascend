# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.model_loader.reload import layerwise

from tests.ut.base import TestBase
from tests.ut.quantization.configs.test_online_int8_moe import DYNAMIC, fixture, load
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import hif8_linear, hif8_moe
from vllm_ascend.quantization.methods.registry import get_scheme_class
from vllm_ascend.quantization.methods.w8a8 import w8a8_hif8 as scheme
from vllm_ascend.quantization.quant_type import QuantType


def make_method(layer, fused=0, combine=0):
    with (
        patch.object(scheme, "require_hif8_weight_format"),
        patch.object(scheme.torch_npu, "hifloat8", 290, create=True),
        patch.object(scheme.torch_npu, "npu_grouped_matmul", create=True),
        patch.object(scheme, "_resolve_hif8_options", return_value=("dynamic_pertensor", 16.0)),
        patch.object(
            scheme,
            "get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=fused, combine_quant_mode=combine),
        ),
        patch(DYNAMIC + ".get_mc2_group", return_value=None),
        patch(DYNAMIC + ".get_current_vllm_config") as config,
    ):
        config.return_value.model_config.dtype = torch.bfloat16
        return hif8_moe.AscendOnlineHiF8MoEMethod(moe=layer.moe_config)


def stacked_layer(tp=1, ep=1):
    source, _ = fixture(tp=tp, ep=ep)
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.layer_name = source.layer_name
    layer.moe_config = cfg = source.moe_config
    cfg.moe_parallel_config = SimpleNamespace(use_ep=ep > 1, tp_size=tp)
    cfg.tp_shard_with_padding = False
    cfg.is_act_and_mul = True
    cfg.hidden_dim_unpadded = 8
    cfg.intermediate_size_per_partition_unpadded = 4
    layer.expert_map_manager = SimpleNamespace(
        expert_map=source.expert_map, num_fused_shared_experts=0, map_global_to_local=lambda idx: idx
    )
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.quant_config = None
    layer.quant_method = make_method(layer)
    layer.quant_method.create_weights(
        layer, cfg.num_local_experts, 8, 4, torch.bfloat16, weight_loader=layer.weight_loader
    )
    return layer


class TestStackedHiF8Loading(TestBase):
    def test_layerwise_replay_matches_individual_experts(self):
        gate = torch.arange(256, dtype=torch.bfloat16).view(4, 8, 8)
        down = -torch.arange(128, dtype=torch.bfloat16).view(4, 8, 4)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                layer = stacked_layer()
                items = [("gate_up_proj", gate), ("down_proj", down)]
                if reverse:
                    items.reverse()
                with patch.object(layerwise, "_process_loaded_layer") as finish:
                    loaded = iter(layer.load_weights(iter(items)))
                    names = [next(loaded)]
                    self.assertTrue(layer.w13_weight.is_meta and layer.w2_weight.is_meta)
                    self.assertEqual(layerwise.get_layerwise_info(layer).load_numel, items[0][1].numel())
                    names.extend(loaded)
                    self.assertEqual(sorted(names), ["w13_weight", "w2_weight"])
                    self.assertEqual(finish.call_count, 1)
                reference = stacked_layer()
                with patch.object(layerwise, "_process_loaded_layer"):
                    legacy = list(RoutedExperts.load_weights(reference, items))
                self.assertEqual(len(legacy), 12)
                for name, expected in (("w13_weight", gate), ("w2_weight", down)):
                    self.assertTrue(torch.equal(getattr(reference, name), expected))
                    self.assertTrue(torch.equal(getattr(layer, name), expected))

    def test_unsupported_stack_preserves_upstream_stream(self):
        gate = torch.zeros(4, 8, 8, dtype=torch.bfloat16)
        for tag, key, value in [
            ("tp", "gate_up_proj", gate),
            ("ep", "gate_up_proj", gate),
            ("transpose", "gate_up_proj", gate),
            ("substitution", "gate_up_proj", gate),
            ("placement", "gate_up_proj", gate),
            ("strided", "gate_up_proj", gate.transpose(1, 2)),
            ("dtype", "gate_up_proj", gate.half()),
            ("shape", "gate_up_proj", gate[:2]),
            ("named", "0.gate_proj.weight", gate[0, :4]),
        ]:
            with self.subTest(tag=tag):
                layer = stacked_layer(tp=2 if tag == "tp" else 1, ep=2 if tag == "ep" else 1)
                if tag == "transpose":
                    layer.is_fused_checkpoint_transposed = True
                if tag == "substitution":
                    layer.expert_substitution = object()
                if tag == "placement":
                    layer._static_logical_to_local_slot = {0: 1, 1: 0}
                items = [(key, value), ("down_proj", gate[:, :, :4])]
                with patch.object(RoutedExperts, "load_weights", side_effect=lambda weights: list(weights)):
                    self.assertEqual(list(layer.load_weights(iter(items))), items)
                self.assertEqual(layerwise.get_layerwise_info(layer).load_numel, 0)


class TestHiF8Experts(TestBase):
    def test_ep_padding_cannot_set_the_tensor_scale(self):
        layer, _ = fixture()
        method = make_method(layer).quant_method
        layer.use_ep = True
        x = torch.tensor([[2.0, -5.0], [1.0, 3.0], [float("nan"), float("inf")], [1e20, -1e20]])
        for kind, counts, n in [(0, [0, 2, 2], 2), (1, [1, 0, 1], 2), (0, [0, 0, 0], 0), (1, [0, 0, 0], 0)]:
            inputs = SimpleNamespace(layer=layer, group_list_type=kind, group_list=torch.tensor(counts))
            with patch.object(method, "_quantize_activation", side_effect=lambda t: (t, t.abs().max())):
                masked, amax = method._quantize_routed(inputs, x)
                torch.testing.assert_close(masked[:n], x[:n])
                self.assertEqual(masked[n:].count_nonzero(), 0)
                self.assertEqual(amax.item(), 5 if n else 0)
                self.assertTrue(torch.isnan(x[2, 0]))
        with patch.object(method, "_quantize_activation", side_effect=lambda t: (t, None)):
            layer.use_ep = False
            self.assertIs(method._quantize_routed(inputs, x)[0], x)
            layer.use_ep = True
            method.act_quant_mode = "cast"
            self.assertIs(method._quantize_routed(inputs, x)[0], x)

    def test_registration_and_layout_guards(self):
        spec = {"weight": "hif8_per_channel_static", "activation": "hif8_per_tensor_dynamic"}
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(moe=spec))
        self.assertIs(
            cfg.resolve_quant_method_cls(RoutedExperts, "model.experts")[-1], hif8_moe.AscendOnlineHiF8MoEMethod
        )
        self.assertIs(get_scheme_class("W8A8_HIF8", "moe"), scheme.AscendW8A8HIF8FusedMoEMethod)
        layer, _ = fixture()
        for args in ((1, 0), (0, 1)):
            with self.assertRaisesRegex(ValueError, "OQ_CAPABILITY"):
                make_method(layer, *args)
        method = make_method(layer)
        self.assertEqual(method.quant_method.quant_type, QuantType.W8A8_HIF8)
        self.assertFalse(method.quant_method.fused_activations)
        self.assertFalse(method.quant_method.supports_eplb)
        with self.assertRaisesRegex(ValueError, "BF16/FP16"):
            method.create_weights(layer, 4, 8, 4, torch.float32)
        layer.moe_config.has_bias = True
        with self.assertRaisesRegex(ValueError, "gated"):
            load(layer, method)

    def test_padding_and_offline_postprocess(self):
        layer, _ = fixture()
        method = make_method(layer)
        load(layer, method)
        w13 = layer.w13_weight.clone()
        w2 = layer.w2_weight.clone()
        w13[:, [3, 7], :] = 0
        w13[:, :, 7] = 0
        w2[:, 7, :] = 0
        w2[:, :, 3] = 0
        with (
            patch.object(hif8_linear, "_cast_hif8", side_effect=lambda x: x.byte()) as cast,
            patch(DYNAMIC + ".get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
            patch(DYNAMIC + ".draft_megamoe_requires_mxfp", return_value=True),
            patch("torch_npu.npu_format_cast") as nz,
        ):
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
            self.assertEqual(cast.call_count, 2)
            nz.assert_not_called()
        for name, w in (("w13_weight", w13), ("w2_weight", w2)):
            s = w.float().abs().amax(-1).clamp_min(1e-12) / 16
            q = (w.float() / s[..., None]).bfloat16().byte()
            torch.testing.assert_close(getattr(layer, name), q.transpose(-1, -2))
            torch.testing.assert_close(getattr(layer, name + "_scale"), s, rtol=0, atol=0)
            torch.testing.assert_close(getattr(layer, name + "_offset"), torch.zeros_like(s, dtype=torch.bfloat16))
        self.assertEqual(layer.w13_weight_scale_fp32.data_ptr(), layer.w13_weight_scale.data_ptr())

    def test_bad_w2_before_encoding(self):
        layer, _ = fixture()
        method = make_method(layer)
        load(layer, method)
        layer.w2_weight[0, 0, 1] = float("nan")
        with patch.object(hif8_linear, "_cast_hif8") as cast, self.assertRaisesRegex(ValueError, "non-finite w2"):
            method.process_weights_after_loading(layer)
        cast.assert_not_called()
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)

    def test_independent_activation_scales_and_empty_dispatch(self):
        layer, _ = fixture()
        method = make_method(layer).quant_method
        layer.w13_weight = torch.zeros(4, 8, 6, dtype=torch.uint8)
        layer.w2_weight = torch.zeros(4, 3, 8, dtype=torch.uint8)
        layer.w13_weight_scale_fp32 = torch.ones(4, 6)
        layer.w2_weight_scale = torch.ones(4, 8)
        x = torch.ones(5, 8, dtype=torch.bfloat16)
        inputs = SimpleNamespace(
            layer=layer, hidden_states=x, group_list=torch.tensor([0, 2, 2, 5]), group_list_type=0, dynamic_scale=None
        )
        with (
            patch.object(
                method,
                "_quantize_activation",
                side_effect=[(x.byte(), torch.tensor([0.5])), (x[:, :3].byte(), torch.tensor([0.25]))],
            ) as quant,
            patch.object(scheme.torch_npu, "npu_grouped_matmul", create=True, return_value=[x]) as gmm,
        ):
            method.apply_gmm1(inputs)
            codes, scale = method.apply_act_quant(inputs, x[:, :3])
            method.apply_gmm2(inputs, codes, scale)
            first, second = gmm.call_args_list
            self.assertTrue((first.kwargs["scale"][0] == 0.5).all())
            self.assertTrue((second.kwargs["scale"][0] == 0.25).all())
            inputs.hidden_states = x[:0]
            self.assertEqual(method.apply_gmm1(inputs).shape, (0, 6))
            codes, scale = method.apply_act_quant(inputs, x[:0, :3])
            self.assertIsNone(scale)
            self.assertEqual(method.apply_gmm2(inputs, codes, scale).shape, (0, 8))
            self.assertEqual(quant.call_count, 2)
            self.assertEqual(gmm.call_count, 2)
        inputs.dynamic_scale = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "unquantized"):
            method.apply_gmm1(inputs)
