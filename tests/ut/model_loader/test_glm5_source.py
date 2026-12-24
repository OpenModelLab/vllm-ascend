# SPDX-License-Identifier: Apache-2.0
import json
from itertools import groupby
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.model_loader.glm5_source import glm5_fp8_order, glm5_fp8_shapes, glm5_shapes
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


def write(root, c, *, missing=None, malformed=None, wrong_shape=None, shard=None):
    quantized = set()
    if getattr(c, "quantization_config", None):
        shapes, full, quantized = glm5_fp8_shapes(c)
    else:
        shapes, full = glm5_shapes(c)
    groups = [{}, {}]
    index = {}
    for i, (name, shape) in enumerate(reversed(list(shapes.items()))):
        if name == missing:
            continue
        dtype = torch.float32 if name in full or name.endswith("_scale_inv") else torch.bfloat16
        if name in quantized:
            dtype = torch.float8_e4m3fn
        if name == wrong_shape:
            shape = (2, 1)
        if name == malformed:
            dtype = torch.bfloat16 if dtype == torch.float32 else torch.float32
        owner = i % 2 if shard is None else shard(name)
        index[name] = f"{owner}.safetensors"
        groups[owner][name] = torch.full(shape, i, dtype=torch.float32).to(dtype)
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


def fp8_config():
    c = config()
    shapes, _ = glm5_shapes(c)
    # Build the expected projection set independently of configuration exclusions.
    paired = set()
    for i in range(4):
        stem = f"model.language_model.layers.{i}."
        modules = ["mlp"] if i == 0 else ["mlp.shared_experts", "mlp.experts.0", "mlp.experts.1"]
        for module in modules:
            for proj in ("gate", "up", "down"):
                paired.add(f"{stem}{module}.{proj}_proj.weight")
        if i > 0:
            for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"):
                paired.add(stem + "self_attn." + proj + ".weight")
    assert paired <= shapes.keys()
    skipped = [
        k.replace("model.language_model.", "model.").removesuffix(".weight")
        if not k.startswith("model.visual.")
        else k[6:].removesuffix(".weight")
        for k in shapes
        if k not in paired
    ]
    c.quantization_config = dict(
        quant_method="fp8",
        fmt="e4m3",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        modules_to_not_convert=skipped + ["visual", "weights_proj", "model.layers.0.self_attn.fused_qkvbfg_a_proj"],
    )
    return c, paired


def test_glm_block_order(tmp_path):
    from vllm.config.load import LoadConfig

    from vllm_ascend.model_loader.online_loader import AscendOnlineLoader

    c, paired = fp8_config()
    write(tmp_path, c)
    cfg = SimpleNamespace(model=str(tmp_path), quantization="fp8", hf_config=c, quantization_config={"linear": "mxfp8"})
    loader = AscendOnlineLoader(LoadConfig(load_format="ascend_online"))
    stream = list(loader.get_all_weights(cfg, SimpleNamespace()))
    assert {k for k, v in stream if v.dtype == torch.float8_e4m3fn} == paired
    for i, (name, t) in enumerate(stream):
        if name in paired:
            scale, s = stream[i + 1]
            assert scale == name + "_scale_inv"
            assert s.dtype == torch.float32 and s.shape == (1, 1)
    assert dict(stream)["model.language_model.layers.0.self_attn.o_proj.weight"].dtype == torch.bfloat16
    cfg.quantization_config = None
    with pytest.raises(ValueError, match="online model"):
        next(loader.get_all_weights(cfg, SimpleNamespace()))


@pytest.mark.parametrize(
    "fault", ["missing_scale", "missing_pair", "scale_dtype", "scale_shape", "weight_dtype", "wrong_shard"]
)
def test_glm_fp8_preflight(tmp_path, fault):
    c, _ = fp8_config()
    key = "model.language_model.layers.3.mlp.experts.1.down_proj.weight"
    scale = key + "_scale_inv"
    write(
        tmp_path,
        c,
        malformed=scale if fault == "scale_dtype" else key if fault == "weight_dtype" else None,
        wrong_shape=scale if fault == "scale_shape" else None,
    )
    index = tmp_path / "model.safetensors.index.json"
    meta = json.loads(index.read_text())
    mapping = meta["weight_map"]
    if fault.startswith("missing"):
        del mapping[scale]
        if fault == "missing_pair":
            del mapping[key]
    if fault == "wrong_shard":
        mapping[scale] = mapping[key]
    index.write_text(json.dumps(meta))
    called = []
    with pytest.raises(ValueError, match="missing|wrong shard|expected"):
        next(ordered_weights(tmp_path, c, prefetch=called.append))
    assert not called


@pytest.mark.parametrize(
    "field,value",
    [
        ("fmt", "e5m2"),
        ("activation_scheme", "static"),
        ("quant_method", "mxfp8"),
        ("weight_block_size", [64, 128]),
        ("weight_per_tensor", True),
        ("act_per_tensor", True),
        ("modules_to_not_convert", ["model.layers.*"]),
        ("modules_to_not_convert", None),
    ],
)
def test_reject_bad_glm_fp8_recipe(field, value):
    c, _ = fp8_config()
    c.quantization_config[field] = value
    with pytest.raises(ValueError, match="GLM"):
        glm5_fp8_shapes(c)


def test_glm_fp8_exclusion_contract():
    c, _ = fp8_config()
    ignored = c.quantization_config["modules_to_not_convert"]
    ignored.remove("model.layers.0.self_attn.o_proj")
    with pytest.raises(ValueError, match="missing"):
        glm5_fp8_shapes(c)
    ignored.append("model.layers.0.self_attn.o_proj")
    ignored.append("model.layers.1.self_attn.o_proj")
    with pytest.raises(ValueError, match="unexpected"):
        glm5_fp8_shapes(c)


@pytest.mark.parametrize("split,expected", [(False, [0, 1]), (True, [0, 1, 0, 1])])
def test_glm_fp8_shard_locality_and_prefetch(tmp_path, split, expected):
    c, paired = fp8_config()
    # The first file holds MTP and the second holds the main model, except
    # for the last MTP scale. JSON insertion order must not drive delivery.
    mtp = "model.language_model.layers.3."
    split_scale = mtp + "self_attn.q_b_proj.weight_scale_inv"

    def shard(name):
        return int(not name.startswith(mtp) or (split and name == split_scale))

    write(tmp_path, c, shard=shard)
    index = tmp_path / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"]
    orders = []
    for keys in (sorted(mapping), sorted(mapping, reverse=True)):
        index.write_text(json.dumps({"weight_map": {name: mapping[name] for name in keys}}))
        calls = []
        names = [k for k, _ in ordered_weights(tmp_path, c, prefetch=calls.append)]
        assert calls == [[str(tmp_path / f"{i}.safetensors") for i in (0, 1)]]
        assert sorted(names) == sorted(mapping)
        assert names[: sum(k.startswith(mtp) for k in names)] == sorted(k for k in names if k.startswith(mtp))
        assert [k for k, _ in groupby(names, key=shard)] == expected
        assert all(names[i + 1] == k + "_scale_inv" for i, k in enumerate(names) if k in paired)
        orders.append(names)
    assert orders[0] == orders[1]


def test_glm_fp8_preserves_better_existing_order():
    # Artificial export stored in model order, where lexical sorting would
    # jump back and forth between gate and down projection shards.
    keys = [
        f"model.language_model.layers.3.mlp.experts.{i}.{proj}_proj.weight"
        for i in (0, 1)
        for proj in ("gate", "up", "down")
    ]
    shapes = {k + suffix: (1, 1) for k in keys for suffix in ("", "_scale_inv")}
    owners = {k: "a" if i < 4 else "b" for i, k in enumerate(shapes)}
    assert glm5_fp8_order(shapes, owners) == list(shapes)
