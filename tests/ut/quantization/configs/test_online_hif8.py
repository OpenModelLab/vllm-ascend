# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import torch
from vllm.config.quantization import QuantizationConfigArgs

from tests.ut.base import TestBase
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online import hif8


class TestHiF8Preparation(TestBase):
    def test_no_online_dispatch_without_execution_scheme(self):
        hif8 = dict(weight="hif8_per_channel_static", activation="hif8_per_tensor_dynamic")
        for spec in (
            dict(linear=hif8),
            dict(moe=hif8),
            dict(lm_head=hif8),
            dict(linear="mxfp8", draft_lm_head=hif8),
            dict(targets={"*.missing": hif8}),
            dict(linear=dict(weight="mxfp8", activation=hif8["activation"])),
        ):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "OQ_CAPABILITY"):
                AscendOnlineQuantizationConfig(QuantizationConfigArgs(**spec))

    def test_full_rows_and_zero_tail(self):
        for dtype in (torch.bfloat16, torch.float16):
            w = torch.zeros(129, 4, dtype=dtype)
            w[0] = torch.tensor([-4, 2, 1, 0])
            bands = list(hif8.iter_hif8_bands(w, full_k=4))
            self.assertEqual([b.row for b in bands], [0, 128])
            self.assertIsNone(bands[1].local_expert)
            self.assertEqual(bands[0].normalized.dtype, torch.bfloat16)
            self.assertEqual(bands[0].normalized[0].tolist(), [-16, 8, 4, 0])
            self.assertEqual(bands[0].scale[0].item(), 0.25)
            self.assertTrue((bands[1].scale > 0).all())
            self.assertTrue((bands[1].normalized == 0).all())

    def test_distinct_experts_and_band_placement(self):
        w = torch.ones(2, 129, 4, dtype=torch.bfloat16)
        w[1] *= -2
        w[:, 128, 0] = 4
        # Placement markers only. No emulated HiFloat8 encoding.
        with patch.object(hif8, "_cast_hif8", side_effect=lambda x: (x > 0).byte()) as cast:
            codes, scale = hif8.encode_hif8_weight(w, full_k=4)
        self.assertEqual(cast.call_count, 4)
        self.assertEqual(codes.shape, w.shape)
        self.assertEqual(codes[1, 128].tolist(), [1, 0, 0, 0])
        self.assertEqual(scale.shape, (2, 129, 1))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale[1, 127, 0].item(), 0.125)
        self.assertEqual(scale[1, 128, 0].item(), 0.25)

    def test_e4m3_to_normalized_bands(self):
        w = torch.ones(2, 3, 64).to(torch.float8_e4m3fn)
        s = torch.tensor([[[127, 128]], [[129, 127]]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        a, b = hif8.iter_hif8_bands(w, full_k=64, block_scale=s, block_size=(32, 32))
        self.assertEqual([a.local_expert, b.local_expert], [0, 1])
        self.assertEqual(a.normalized[0, ::32].tolist(), [8, 16])
        self.assertEqual(b.normalized[0, ::32].tolist(), [16, 4])
        self.assertEqual(b.scale[0].item(), 0.25)

    def test_reject_invalid_sources(self):
        w = torch.ones(2, 4, dtype=torch.bfloat16)
        for src, kwargs in [
            (w.float(), {}),
            (w.byte(), {}),
            (w.to(torch.float8_e4m3fn), {}),
            (w[:0], {}),
            (w[0], {}),
            (w * float("nan"), {}),
            (w * float("inf"), {}),
            (w, dict(block_size=(32, 32))),
            (w, dict(block_scale=w)),
            (w, dict(block_size=(32, 32), block_scale=w)),
        ]:
            with self.assertRaises(ValueError):
                hif8.encode_hif8_weight(src, full_k=4, **kwargs)
        with self.assertRaisesRegex(ValueError, "full K"):
            hif8.encode_hif8_weight(w, full_k=8)
        with self.assertRaisesRegex(RuntimeError, "OQ_CAPABILITY"):
            hif8.encode_hif8_weight(w, full_k=4)
