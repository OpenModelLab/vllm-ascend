# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.model_loader.glm5_source import glm5_shapes
from vllm_ascend.model_loader.online_source import ordered_weights


def config():
    return SimpleNamespace(
        model_type="glm5_next",
        text_config=SimpleNamespace(
            model_type="glm5_next_text",
            hidden_size=8,
            vocab_size=16,
            num_hidden_layers=3,
            num_nextn_predict_layers=1,
            layer_types=["linear_attention", "indexed_attention", "deepseek_sparse_attention"],
            first_k_dense_replace=1,
            mlp_layer_types=["dense", "sparse", "sparse"],
            attention_bias=False,
            qk_rope_head_dim=0,
            tie_word_embeddings=False,
            mhc=True,
            hc_mult=4,
            linear_attn_config=dict(num_heads=2, head_dim=4, short_conv_kernel_size=3),
            n_routed_experts=2,
            n_shared_experts=1,
            moe_intermediate_size=4,
            intermediate_size=16,
            q_lora_rank=6,
            kv_lora_rank=4,
            num_attention_heads=2,
            index_head_dim=2,
            index_n_heads=3,
            index_kpool_compress=True,
            index_kpool=4,
            qk_nope_head_dim=4,
            v_head_dim=4,
        ),
        vision_config=SimpleNamespace(
            depth=1,
            hidden_size=4,
            out_hidden_size=8,
            patch_size=2,
            in_channels=3,
            num_heads=2,
            projection_intermediate_size=6,
            intermediate_size=16,
            temporal_patch_size=1,
            spatial_merge_size=2,
        ),
    )


def write(root, c, *, missing=None, malformed=None):
    shapes, full = glm5_shapes(c)
    groups = [{}, {}]
    index = {}
    for i, (name, shape) in enumerate(reversed(list(shapes.items()))):
        if name == missing:
            continue
        dtype = torch.float32 if name in full else torch.bfloat16
        if name == malformed:
            dtype = torch.bfloat16 if dtype == torch.float32 else torch.float32
        index[name] = f"{i % 2}.safetensors"
        groups[i % 2][name] = torch.full(shape, i, dtype=dtype)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    for i, group in enumerate(groups):
        save_file(group, root / f"{i}.safetensors")


def test_grouped_experts_and_projection_pairs(tmp_path):
    c = config()
    write(tmp_path, c)
    rows = dict(ordered_weights(tmp_path, c))
    base = "model.language_model.layers."
    assert list(rows)[:18] == [
        f"{base}{layer}.mlp.experts.{expert}.{proj}_proj.weight"
        for layer in (1, 2, 3)
        for expert in (0, 1)
        for proj in ("gate", "up", "down")
    ]
    assert rows[base + "0.hc_ffn_fn"].shape == (24, 32)
    assert rows[base + "0.self_attn.dt_bias"].dtype == torch.float32
    assert rows[base + "0.self_attn.v_conv1d.weight"].shape == (8, 1, 3)
    assert rows[base + "1.self_attn.kv_b_proj.weight"].shape == (16, 4)
    assert rows[base + "2.self_attn.indexer.wq_b.weight"].shape == (6, 6)
    assert rows[base + "3.eh_proj.weight"].shape == (8, 16)
    assert rows["model.visual.blocks.0.attn.qkv.weight"].shape == (12, 4)
    assert rows["model.visual.merger.down_proj.weight"].shape == (8, 6)
    assert rows[base + "1.mlp.gate.e_score_correction_bias"].dtype == torch.float32
    assert rows[base + "1.mlp.gate.weight"].dtype == torch.bfloat16


@pytest.mark.parametrize(
    "key",
    [
        "model.visual.blocks.0.mlp.down_proj.weight",
        "model.language_model.layers.2.mlp.experts.1.down_proj.weight",
        "model.language_model.layers.3.hnorm.weight",
        "model.language_model.layers.1.self_attn.indexer.index_kpool_compress_gate",
    ],
)
def test_missing_late_tensor_fails_before_first_expert(tmp_path, key):
    c = config()
    write(tmp_path, c, missing=key)
    with pytest.raises(ValueError, match="missing"):
        next(ordered_weights(tmp_path, c))


@pytest.mark.parametrize("key", ["0.hc_ffn_scale", "0.self_attn.A_log", "1.mlp.experts.1.down_proj.weight"])
def test_precision_contract(tmp_path, key):
    c = config()
    write(tmp_path, c, malformed="model.language_model.layers." + key)
    with pytest.raises(ValueError, match="expected"):
        next(ordered_weights(tmp_path, c))


@pytest.mark.parametrize(
    "key,value",
    [
        ("quantization_config", {"quant_method": "fp8"}),
        ("layer_types", ["linear_attention", "unknown", "indexed_attention"]),
        ("qk_rope_head_dim", 32),
        ("mlp_layer_types", ["dense"] * 3),
        ("mhc", False),
    ],
)
def test_unsupported_variants(key, value):
    c = config()
    setattr(c.text_config, key, value)
    with pytest.raises(ValueError, match="Unsupported GLM"):
        glm5_shapes(c)
