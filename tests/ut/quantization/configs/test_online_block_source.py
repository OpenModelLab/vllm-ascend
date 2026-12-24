# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.quantization.methods.online.block_source import iter_source_bands


class TestBlockSource(TestBase):
    def test_partial_tail_and_expert_coordinates(self):
        w = torch.ones((2, 79, 35)).to(torch.float8_e4m3fn)
        scales = torch.arange(1, 13, dtype=torch.float32).reshape(2, 3, 2)
        with patch("vllm_ascend.quantization.methods.w8a8.fp8_block._ROWS_PER_DEQUANT_STEP", 32):
            bands = list(
                iter_source_bands(w, scales, (32, 32), global_shape=(111, 99), offset=(32, 64), scale_offset=(1, 2))
            )
        self.assertEqual([b.local_expert for b in bands], [0, 0, 0, 1, 1, 1])
        self.assertEqual([b.global_row for b in bands], [32, 64, 96] * 2)
        for b in bands:
            self.assertEqual(b.global_k_start, 64)
            self.assertEqual(b.values.dtype, torch.float32)
            self.assertEqual(b.values.shape, (15 if b.global_row == 96 else 32, 35))
            expected = scales[b.local_expert, b.global_row // 32 - 1]
            self.assertTrue((b.values[:, :32] == expected[0]).all())
            self.assertTrue((b.values[:, 32:] == expected[1]).all())

    def test_typed_e8m0_exponents(self):
        w = torch.full((128, 256), -2.0).to(torch.float8_e4m3fn)
        s = torch.tensor([[125, 129]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
        (band,) = iter_source_bands(w, s, (128, 128))
        self.assertIsNone(band.local_expert)
        self.assertTrue((band.values[:, :128] == -0.5).all())
        self.assertTrue((band.values[:, 128:] == -8).all())
        self.assertTrue((w.float() == -2).all())

    def test_reject_ambiguous_sources(self):
        w = torch.ones(128, 128).to(torch.float8_e4m3fn)
        s = torch.ones(1, 1)
        for bad, sc in [
            (w.view(torch.int8), s),
            (w, s.byte()),
            (w, s.expand(2, 1)),
            (w, s * 0),
            (w, -s),
            (w, s * float("inf")),
            (w, s * float("nan")),
            (w, torch.tensor([[255]], dtype=torch.uint8).view(torch.float8_e8m0fnu)),
            (w.unsqueeze(0), s),
        ]:
            with self.subTest(dtype=bad.dtype, shape=sc.shape), self.assertRaises(ValueError):
                list(iter_source_bands(bad, sc, (128, 128)))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            list(iter_source_bands(torch.full_like(w.float(), float("nan")).to(w.dtype), s, (128, 128)))

    def test_reject_invalid_shards(self):
        w = torch.ones(128, 128).to(torch.float8_e4m3fn)
        s = torch.ones(1, 1)
        for kwargs in [
            dict(offset=(0, 128)),
            dict(offset=(0, 128), global_shape=(128, 256)),
            dict(offset=(0, 1), global_shape=(128, 256)),
            dict(global_shape=(100, 128)),
            dict(scale_offset=(0, 1)),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(iter_source_bands(w, s, (128, 128), **kwargs))
        with self.assertRaisesRegex(ValueError, "splits"):
            list(iter_source_bands(w[:, :64], s, (128, 128), global_shape=(128, 128)))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            list(iter_source_bands(w, s, (64, 64)))
