# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from tests.ut.base import TestBase
from tests.ut.model_loader.test_qwen35_source import small_config
from vllm_ascend.model_loader.online_source import ordered_weights
from vllm_ascend.model_loader.qwen35_source import qwen35_fp8_shapes, qwen35_shapes


class TestFp8Manifest(TestBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = small_config()
        self.cfg.text_config.moe_intermediate_size = 129
        raw = qwen35_shapes(self.cfg, split_experts=True)
        self.key = "model.language_model.layers.1.mlp.experts.2.down_proj.weight"
        self.scale = self.key + "_scale_inv"
        self.cfg.quantization_config = dict(
            quant_method="fp8",
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
            modules_to_not_convert=[
                k.removesuffix(".weight")
                for k, shape in raw.items()
                if len(shape) == 2 and k.endswith(".weight") and ".experts." not in k
            ],
        )
        self.shapes, self.quantized = qwen35_fp8_shapes(self.cfg)

    def write(self, omit=(), replace=None):
        data = {}
        for name, shape in self.shapes.items():
            if name in omit:
                continue
            dtype = torch.float8_e4m3fn if name in self.quantized else torch.bfloat16
            data[name] = torch.zeros(shape, dtype=dtype)
        data.update(replace or {})
        mapping = {}
        for is_scale, file in [(True, "scales.safetensors"), (False, "weights.safetensors")]:
            items = {k: v for k, v in data.items() if k.endswith("_scale_inv") == is_scale}
            save_file(items, self.root / file)
            mapping.update(dict.fromkeys(items, file))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

    def test_scale_pairing_across_files_and_tail(self):
        self.assertEqual(self.shapes[self.key], (8, 129))
        self.assertEqual(self.shapes[self.scale], (1, 2))
        self.assertEqual(len(self.quantized), 3 * 3 * 3)
        self.write(replace={self.scale: torch.ones(1, 2)})
        stream = dict(ordered_weights(self.root, self.cfg))
        names = list(stream)
        for key in self.quantized:
            self.assertEqual(names[names.index(key) + 1], key + "_scale_inv")
        self.assertEqual(stream[self.key].dtype, torch.float8_e4m3fn)
        self.assertEqual(stream[self.scale].dtype, torch.float32)

    def test_reject_missing_and_malformed_before_first_yield(self):
        for omit, replace in [
            ([self.scale], {}),
            ([self.key], {}),
            ([self.key, self.scale], {}),
            ([], {self.scale: torch.ones(2, 1)}),
            ([], {self.scale: torch.ones(1, 2, dtype=torch.uint8)}),
            ([], {self.key: torch.zeros(8, 129, dtype=torch.bfloat16)}),
        ]:
            with self.subTest(omit=omit, replace=list(replace)):
                self.write(omit, replace)
                with self.assertRaisesRegex(ValueError, "experts.2.down_proj"):
                    next(ordered_weights(self.root, self.cfg))

    def test_invalid_recipe(self):
        before = self.cfg.quantization_config
        for key, value in [
            ("quant_method", "modelopt"),
            ("activation_scheme", "static"),
            ("weight_block_size", [32, 32]),
            ("weight_per_tensor", True),
            ("act_per_tensor", True),
            ("modules_to_not_convert", ["*.experts"]),
            ("modules_to_not_convert", None),
        ]:
            self.cfg.quantization_config = {**before, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                qwen35_fp8_shapes(self.cfg)

    def test_require_explicit_composition(self):
        from vllm.config.load import LoadConfig

        from vllm_ascend.model_loader.online_loader import AscendOnlineLoader

        self.write()
        loader = AscendOnlineLoader(LoadConfig(load_format="ascend_online"))
        cfg = SimpleNamespace(quantization="fp8", model=str(self.root), hf_config=self.cfg)
        with self.assertRaisesRegex(ValueError, "online model"):
            next(loader.get_all_weights(cfg, SimpleNamespace()))
        cfg.quantization_config = {"linear": "mxfp8"}
        self.assertEqual(len(list(loader.get_all_weights(cfg, SimpleNamespace()))), len(self.shapes))
