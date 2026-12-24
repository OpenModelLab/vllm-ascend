# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from tests.ut.base import TestBase
from vllm_ascend.model_loader.online_source import ordered_weights
from vllm_ascend.model_loader.qwen35_source import qwen35_shapes


def small_config():
    text = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        vocab_size=13,
        hidden_size=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        attention_bias=False,
        mlp_only_layers=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        attn_output_gate=True,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=3,
        num_experts=3,
        moe_intermediate_size=4,
        shared_expert_intermediate_size=6,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=1,
    )
    vision = SimpleNamespace(
        depth=1,
        hidden_size=4,
        intermediate_size=6,
        patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        temporal_patch_size=1,
        num_position_embeddings=8,
        deepstack_visual_indexes=[],
        out_hidden_size=8,
    )
    return SimpleNamespace(model_type="qwen3_5_moe", text_config=text, vision_config=vision)


class TestQwen35Source(TestBase):
    def setUp(self):
        super().setUp()
        self.cfg = small_config()
        self.shapes = qwen35_shapes(self.cfg)
        self.first = "model.language_model.layers.0."
        self.second = "model.language_model.layers.1."
        self.experts = self.second + "mlp.experts."
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, change=None):
        tensors = {key: torch.zeros(shape, dtype=torch.bfloat16) for key, shape in self.shapes.items()}
        tensors[self.first + "linear_attn.A_log"] = torch.ones(2)
        tensors[self.first + "linear_attn.norm.weight"] = torch.ones(4)
        if change:
            change(tensors)
        # Force the two projections in every expert stack into distinct files.
        mapping = {}
        for suffix in ("gate", "other"):
            file = suffix + ".safetensors"
            selected = {k: v for k, v in reversed(list(tensors.items())) if ("gate" in k) == (suffix == "gate")}
            mapping.update(dict.fromkeys(selected, file))
            save_file(selected, self.root / file)
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

    def test_unpacked_mtp_and_stacked_language_experts(self):
        self.assertEqual(self.shapes[self.experts + "gate_up_proj"], (3, 8, 8))
        self.assertEqual(self.shapes[self.experts + "down_proj"], (3, 8, 4))
        self.assertEqual(self.shapes["mtp.layers.0.mlp.experts.2.up_proj.weight"], (4, 8))
        self.assertEqual(self.shapes[self.second + "self_attn.q_proj.weight"], (16, 8))
        self.assertEqual(self.shapes[self.second + "self_attn.o_proj.weight"], (8, 8))
        self.assertEqual(self.shapes[self.first + "linear_attn.in_proj_qkv.weight"], (16, 8))
        self.assertEqual(self.shapes["model.visual.patch_embed.proj.weight"], (4, 3, 1, 2, 2))
        self.assertEqual(self.shapes["model.visual.merger.linear_fc2.weight"], (8, 16))

    def test_cross_shard_delivery_order(self):
        self.write()
        stream = dict(ordered_weights(self.root, self.cfg))
        self.assertEqual(stream[self.first + "linear_attn.A_log"].dtype, torch.float32)
        names = list(stream)
        self.assertEqual(
            names[:4],
            [
                prefix + "mlp.experts." + field
                for prefix in (self.first, self.second)
                for field in ("gate_up_proj", "down_proj")
            ],
        )
        for prefix, parts in (
            (self.experts, ["gate_up_proj", "down_proj"]),
            (
                self.first + "linear_attn.",
                ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight"],
            ),
            (self.second + "self_attn.", ["q_proj.weight", "k_proj.weight", "v_proj.weight"]),
        ):
            start = names.index(prefix + parts[0])
            self.assertEqual(names[start : start + len(parts)], [prefix + p for p in parts])

    def test_broken_last_expert_prevents_first_yield(self):
        name = self.experts + "down_proj"
        for bad in (
            None,
            torch.zeros(2, 8, 4, dtype=torch.bfloat16),
            torch.zeros(3, 4, 8, dtype=torch.bfloat16),
            torch.zeros(3, 8, 4),
        ):
            with self.subTest(invalid=bad.shape if bad is not None else "missing"):
                self.write(lambda t, bad=bad: t.pop(name) if bad is None else t.update({name: bad}))
                with self.assertRaisesRegex(ValueError, "experts.down_proj"):
                    next(ordered_weights(self.root, self.cfg))

    def test_unsupported_layout_fails_closed(self):
        for field, value in [
            ("layer_types", ["full_attention"]),
            ("layer_types", ["full_attention", "unknown"]),
            ("quantization_config", {"quant_method": "fp8"}),
            ("mlp_only_layers", [0]),
            ("attention_bias", True),
        ]:
            cfg = small_config()
            setattr(cfg.text_config, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                qwen35_shapes(cfg)
        self.cfg.vision_config.deepstack_visual_indexes = [0]
        with self.assertRaisesRegex(ValueError, "DeepStack"):
            qwen35_shapes(self.cfg)
