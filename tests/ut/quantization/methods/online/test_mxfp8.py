# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_processing
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.ut.base import TestBase
from vllm_ascend.quantization.methods.online.mxfp8 import AscendMXFP8OnlineLinearMethod, AscendMXFP8OnlineMoEMethod

MODULE = "vllm_ascend.quantization.methods.online.mxfp8"


def _quantize(weight, scale_alg):
    rows, k = weight.shape
    return weight.to(torch.float8_e4m3fn), torch.full((rows, 2 * ((k + 63) // 64)), scale_alg, dtype=torch.uint8)


class TestOnlineMXFP8(TestBase):
    def test_partial_tp_group_is_rejected_before_allocation(self):
        method = AscendMXFP8OnlineLinearMethod.__new__(AscendMXFP8OnlineLinearMethod)
        method.quant_method = SimpleNamespace(group_size=32)
        with self.assertRaisesRegex(ValueError, "aligned"):
            method.create_weights(SimpleNamespace(prefix="row"), 48, [64], 96, 64, torch.bfloat16)

    def test_linear_discards_extra_scale_and_packs_only_once(self):
        method = AscendMXFP8OnlineLinearMethod.__new__(AscendMXFP8OnlineLinearMethod)
        layer = torch.nn.Module()
        layer.quant_method = method
        layer.weight = torch.nn.Parameter(torch.randn(4, 96, dtype=torch.bfloat16), requires_grad=False)
        with (
            patch(f"{MODULE}._mx_quantize", side_effect=_quantize) as quant,
            patch.object(method.scheme_cls, "process_weights_after_loading") as layout,
        ):
            method.quant_method = method.scheme_cls.__new__(method.scheme_cls)
            method.quant_method.dynamic_mx_quant_scale_alg = 1
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)
        quant.assert_called_once()
        layout.assert_called_once_with(layer)
        self.assertEqual(layer.weight_scale.shape, (4, 3))
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)

    def test_odd_e8m0_scale_groups_are_padded_as_bytes(self):
        method = AscendMXFP8OnlineLinearMethod.__new__(AscendMXFP8OnlineLinearMethod)
        method.quant_method = method.scheme_cls.__new__(method.scheme_cls)
        method.quant_method.dynamic_mx_quant_scale_alg = 0
        layer = torch.nn.Module()
        layer.skip_weight_nz_conversion = True
        layer.weight = torch.nn.Parameter(torch.ones(2, 96, dtype=torch.float16), requires_grad=False)
        scales = torch.arange(1, 9, dtype=torch.uint8).reshape(2, 4)
        with patch(
            f"{MODULE}._mx_quantize",
            return_value=(layer.weight.to(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        self.assertEqual(layer.weight_scale.tolist(), [[[1, 2], [5, 6]], [[3, 0], [7, 0]]])

    def _experts(self):
        layer = torch.nn.Module()
        layer.quant_config = None
        layer.moe_config = SimpleNamespace(
            has_bias=False, w13_num_shards=2, hidden_dim=64, intermediate_size_per_partition=128
        )
        with patch.object(AscendMXFP8OnlineMoEMethod, "scheme_cls"):
            method = AscendMXFP8OnlineMoEMethod(layer.moe_config)
        layer.quant_method = method
        method.quant_method.group_size = 32
        method.quant_method._dynamic_mx_quant_scale_alg = 1
        method.create_weights(layer, 2, 64, 128, torch.bfloat16, weight_loader=default_weight_loader)
        return layer

    def test_moe_rejects_missing_w2_before_quantization(self):
        layer = self._experts()
        p = layer.w13_weight
        p.weight_loader(p, torch.ones(p.shape, dtype=p.dtype))
        with patch(f"{MODULE}._mx_quantize") as quant, self.assertRaisesRegex(ValueError, "missing w2"):
            finalize_layerwise_processing(layer, SimpleNamespace())
        quant.assert_not_called()

    def test_moe_waits_for_both_projections_before_quantization(self):
        layer = self._experts()
        with patch(f"{MODULE}._mx_quantize", side_effect=_quantize) as quant:
            for name in ("w13_weight", "w2_weight"):
                weight = getattr(layer, name)
                self.assertTrue(weight.is_meta)
                quant.assert_not_called()
                weight.weight_loader(weight, torch.randn(weight.shape, dtype=torch.bfloat16))
        self.assertEqual(quant.call_count, 2)
        self.assertEqual(layer.w13_weight_scale.shape, (2, 256, 2))
        self.assertEqual(layer.w2_weight_scale.shape, (2, 64, 4))
        layer.quant_method.quant_method.process_weights_after_loading.assert_called_once_with(layer)
