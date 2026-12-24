# SPDX-License-Identifier: Apache-2.0
"""Derive the complete GLM-5.3-Flash checkpoint contract without reading tensor payloads."""

Shapes = dict[str, tuple[int, ...]]


def _gated(h, intermediate):
    return {
        "gate_proj.weight": (intermediate, h),
        "up_proj.weight": (intermediate, h),
        "down_proj.weight": (h, intermediate),
    }


def _attention(c, kind):
    h = c.hidden_size
    if kind == "linear_attention":
        cfg = c.linear_attn_config
        n, d = cfg["num_heads"], cfg["head_dim"]
        size = n * d
        return {
            **{k + "_proj.weight": (size, h) for k in "qkv"},
            "b_proj.weight": (n, h),
            "f_a_proj.weight": (d, h),
            "g_a_proj.weight": (d, h),
            "f_b_proj.weight": (size, d),
            "g_b_proj.weight": (size, d),
            **{k + "_conv1d.weight": (size, 1, cfg["short_conv_kernel_size"]) for k in "qkv"},
            "A_log": (n,),
            "dt_bias": (size,),
            "o_norm.weight": (d,),
            "o_proj.weight": (h, size),
        }
    if kind not in ("deepseek_sparse_attention", "indexed_attention"):
        raise ValueError(f"Unsupported GLM attention kind: {kind}")
    q, kv, heads, dim = c.q_lora_rank, c.kv_lora_rank, c.num_attention_heads, c.index_head_dim
    return {
        "q_a_proj.weight": (q, h),
        "kv_a_proj_with_mqa.weight": (kv, h),
        "q_a_layernorm.weight": (q,),
        "kv_a_layernorm.weight": (kv,),
        "q_b_proj.weight": (heads * c.qk_nope_head_dim, q),
        "kv_b_proj.weight": (heads * (c.qk_nope_head_dim + c.v_head_dim), kv),
        "o_proj.weight": (h, heads * c.v_head_dim),
        "indexer.wk.weight": (dim, h),
        "indexer.weights_proj.weight": (c.index_n_heads, h),
        "indexer.wq_b.weight": (c.index_n_heads * dim, q),
        "indexer.k_norm.weight": (dim,),
        "indexer.k_norm.bias": (dim,),
        "indexer.index_kpool_compress_ape": (c.index_kpool, dim),
        "indexer.index_kpool_compress_gate": (dim, h),
    }


def _vision(c):
    h, out, p = c.hidden_size, c.out_hidden_size, c.patch_size
    shapes = {
        "patch_embed.proj.weight": (h, c.in_channels, c.temporal_patch_size, p, p),
        "patch_embed.proj.bias": (h,),
        "post_layernorm.weight": (h,),
        "downsample.weight": (out, h, c.spatial_merge_size, c.spatial_merge_size),
        "downsample.bias": (out,),
        "merger.proj.weight": (out, out),
        "merger.post_projection_norm.weight": (out,),
        "merger.post_projection_norm.bias": (out,),
        **{"merger." + k: v for k, v in _gated(out, c.projection_intermediate_size).items()},
    }
    for i in range(c.depth):
        pre = f"blocks.{i}."
        for name in ("norm1", "norm2"):
            shapes[pre + name + ".weight"] = (h,)
        for name in ("attn.q_norm", "attn.k_norm"):
            shapes[pre + name + ".weight"] = (h // c.num_heads,)
        for name, shape in {
            "attn.proj.weight": (h, h),
            "attn.qkv.weight": (3 * h, h),
            **{"mlp." + k: v for k, v in _gated(h, c.intermediate_size).items()},
        }.items():
            shapes[pre + name] = shape
            shapes[pre + name.removesuffix("weight") + "bias"] = (shape[0],)
    return shapes


def glm5_shapes(config) -> tuple[Shapes, set[str]]:
    """Keep the 3*E matrices of each routed layer adjacent, even if the index is interleaved."""
    c = config.text_config
    n, h = c.num_hidden_layers, c.hidden_size
    if (
        c.model_type != "glm5_next_text"
        or getattr(config, "quantization_config", None)
        or getattr(c, "quantization_config", None)
        or not c.mhc
        or c.attention_bias
        or c.qk_rope_head_dim
        or not c.index_kpool_compress
        or c.tie_word_embeddings
        or len(c.layer_types) != n
        or c.mlp_layer_types != ["dense"] * c.first_k_dense_replace + ["sparse"] * (n - c.first_k_dense_replace)
        or not c.n_shared_experts
        or not c.n_routed_experts
    ):
        raise ValueError("Unsupported GLM-5.3-Flash layout, expected BF16 with NoPE, mHC and KPool")
    e, m = c.n_routed_experts, c.moe_intermediate_size
    root = "model.language_model."
    shapes = {root + "embed_tokens.weight": (c.vocab_size, h)}
    experts: Shapes = {}
    fp32 = set()
    for i in range(n + c.num_nextn_predict_layers):
        pre = root + f"layers.{i}."
        mtp = i >= n
        if mtp:
            for key in ("enorm", "hnorm", "shared_head.norm"):
                shapes[pre + key + ".weight"] = (h,)
            shapes[pre + "eh_proj.weight"] = (h, 2 * h)
        else:
            width = c.hc_mult * (c.hc_mult + 2)
            for stem in ("hc_attn_", "hc_ffn_"):
                shapes[pre + stem + "base"] = (width,)
                shapes[pre + stem + "fn"] = (width, c.hc_mult * h)
                shapes[pre + stem + "scale"] = (3,)
                fp32.update((pre + stem + "base", pre + stem + "scale"))
        shapes[pre + "input_layernorm.weight"] = (h,)
        attention = _attention(c, "deepseek_sparse_attention" if mtp else c.layer_types[i])
        if "A_log" in attention:
            fp32.update((pre + "self_attn.A_log", pre + "self_attn.dt_bias"))
        shapes.update({pre + "self_attn." + k: v for k, v in attention.items()})
        shapes[pre + "post_attention_layernorm.weight"] = (h,)
        if i < c.first_k_dense_replace:
            shapes.update({pre + "mlp." + k: v for k, v in _gated(h, c.intermediate_size).items()})
            continue
        shapes[pre + "mlp.gate.weight"] = (e, h)
        shapes[pre + "mlp.gate.e_score_correction_bias"] = (e,)
        fp32.add(pre + "mlp.gate.e_score_correction_bias")
        shapes.update({pre + "mlp.shared_experts." + k: v for k, v in _gated(h, c.n_shared_experts * m).items()})
        for j in range(e):
            experts.update({pre + f"mlp.experts.{j}." + k: v for k, v in _gated(h, m).items()})
    shapes[root + "norm.weight"] = (h,)
    shapes["lm_head.weight"] = (c.vocab_size, h)
    shapes.update({"model.visual." + k: v for k, v in _vision(config.vision_config).items()})
    return experts | shapes, fp32
