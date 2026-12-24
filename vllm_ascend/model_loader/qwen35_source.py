# SPDX-License-Identifier: Apache-2.0
"""Logical source order for Qwen3.5 MoE conditional-generation checkpoints."""

Shapes = dict[str, tuple[int, ...]]


def _attention(c, kind: str) -> Shapes:
    h = c.hidden_size
    if kind == "linear_attention":
        v = c.linear_num_value_heads
        value = v * c.linear_value_head_dim
        qkv = 2 * c.linear_num_key_heads * c.linear_key_head_dim + value
        return {
            "linear_attn.in_proj_qkv.weight": (qkv, h),
            "linear_attn.in_proj_z.weight": (value, h),
            "linear_attn.in_proj_b.weight": (v, h),
            "linear_attn.in_proj_a.weight": (v, h),
            "linear_attn.conv1d.weight": (qkv, 1, c.linear_conv_kernel_dim),
            "linear_attn.A_log": (v,),
            "linear_attn.dt_bias": (v,),
            "linear_attn.norm.weight": (c.linear_value_head_dim,),
            "linear_attn.out_proj.weight": (h, value),
        }
    if kind != "full_attention":
        raise ValueError(f"Unsupported Qwen3.5 attention kind {kind!r}")
    q = c.num_attention_heads * c.head_dim
    kv = c.num_key_value_heads * c.head_dim
    return {
        "self_attn.q_proj.weight": (q * (2 if c.attn_output_gate else 1), h),
        "self_attn.k_proj.weight": (kv, h),
        "self_attn.v_proj.weight": (kv, h),
        "self_attn.q_norm.weight": (c.head_dim,),
        "self_attn.k_norm.weight": (c.head_dim,),
        "self_attn.o_proj.weight": (h, q),
    }


def _layer(c, kind: str, *, stacked: bool) -> Shapes:
    h, shared = c.hidden_size, c.shared_expert_intermediate_size
    e, m = c.num_experts, c.moe_intermediate_size
    shapes = {
        "input_layernorm.weight": (h,),
        **_attention(c, kind),
        "post_attention_layernorm.weight": (h,),
        "mlp.gate.weight": (e, h),
        "mlp.shared_expert_gate.weight": (1, h),
        "mlp.shared_expert.gate_proj.weight": (shared, h),
        "mlp.shared_expert.up_proj.weight": (shared, h),
        "mlp.shared_expert.down_proj.weight": (h, shared),
    }
    # The main model stacks all experts and packs gate/up. The MTP checkpoint
    # uses three independent matrices per expert, including the .weight suffix.
    if stacked:
        shapes["mlp.experts.gate_up_proj"] = (e, 2 * m, h)
        shapes["mlp.experts.down_proj"] = (e, h, m)
    else:
        for i in range(e):
            shapes[f"mlp.experts.{i}.gate_proj.weight"] = (m, h)
            shapes[f"mlp.experts.{i}.up_proj.weight"] = (m, h)
            shapes[f"mlp.experts.{i}.down_proj.weight"] = (h, m)
    return shapes


def _vision(c) -> Shapes:
    if c.deepstack_visual_indexes:
        raise ValueError("Unexpected DeepStack visual layers in Qwen3.5 MoE")
    h, m, p = c.hidden_size, c.intermediate_size, c.patch_size
    merged = h * c.spatial_merge_size**2
    shapes = {
        "patch_embed.proj.weight": (h, c.in_channels, c.temporal_patch_size, p, p),
        "patch_embed.proj.bias": (h,),
        "pos_embed.weight": (c.num_position_embeddings, h),
    }
    for i in range(c.depth):
        for name, shape in (
            ("norm1", (h,)),
            ("attn.qkv", (3 * h, h)),
            ("attn.proj", (h, h)),
            ("norm2", (h,)),
            ("mlp.linear_fc1", (m, h)),
            ("mlp.linear_fc2", (h, m)),
        ):
            shapes[f"blocks.{i}.{name}.weight"] = shape
            shapes[f"blocks.{i}.{name}.bias"] = (shape[0],)
    for name, shape in (("norm", (h,)), ("linear_fc1", (merged, merged)), ("linear_fc2", (c.out_hidden_size, merged))):
        shapes[f"merger.{name}.weight"] = shape
        shapes[f"merger.{name}.bias"] = (shape[0],)
    return shapes


def qwen35_shapes(config, *, split_experts: bool = False) -> Shapes:
    """Return global pre-TP shapes. Keep vision and MTP subject to the model's own filters."""
    c = config.text_config
    if (
        c.model_type != "qwen3_5_moe_text"
        or (
            not split_experts
            and (getattr(config, "quantization_config", None) or getattr(c, "quantization_config", None))
        )
        or c.attention_bias
        or c.mlp_only_layers
        or len(c.layer_types) != c.num_hidden_layers
    ):
        raise ValueError("Unsupported Qwen3.5 MoE checkpoint layout")
    h = c.hidden_size
    # Do not leave a 1.5 GiB BF16 expert pair until after all the smaller
    # projections have become resident. Process each pair together, before
    # the linears. Only reorder metadata, never retain a tensor here.
    experts: Shapes = {}
    shapes = {"model.language_model.embed_tokens.weight": (c.vocab_size, h)}
    for i, kind in enumerate(c.layer_types):
        prefix = f"model.language_model.layers.{i}."
        for name, shape in _layer(c, kind, stacked=not split_experts).items():
            group = experts if name.startswith("mlp.experts.") else shapes
            group[prefix + name] = shape
    shapes["model.language_model.norm.weight"] = (h,)
    if not c.tie_word_embeddings:
        shapes["lm_head.weight"] = (c.vocab_size, h)
    shapes.update({"model.visual." + name: shape for name, shape in _vision(config.vision_config).items()})
    if c.mtp_num_hidden_layers:
        shapes["mtp.pre_fc_norm_embedding.weight"] = (h,)
        shapes["mtp.pre_fc_norm_hidden.weight"] = (h,)
        shapes["mtp.fc.weight"] = (h, 2 * h)
        for i in range(c.mtp_num_hidden_layers):
            prefix = f"mtp.layers.{i}."
            shapes.update({prefix + name: shape for name, shape in _layer(c, "full_attention", stacked=False).items()})
        shapes["mtp.norm.weight"] = (h,)
    return experts | shapes


def qwen35_fp8_shapes(config) -> tuple[Shapes, set[str]]:
    """Derive expected pairs from the recipe, not from index entries that may be absent."""
    recipe = config.quantization_config
    if not isinstance(recipe, dict) or (
        recipe.get("quant_method") != "fp8"
        or recipe.get("activation_scheme") != "dynamic"
        or recipe.get("weight_block_size") != [128, 128]
        or recipe.get("weight_per_tensor")
        or recipe.get("act_per_tensor")
    ):
        raise ValueError("Expected Qwen3.5 dynamic block FP8 with 128x128 weights")
    ignore = recipe.get("modules_to_not_convert")
    if not isinstance(ignore, list) or not all(isinstance(k, str) for k in ignore):
        raise ValueError("Expected a list of exact FP8 checkpoint exclusions")
    skipped = set(ignore)
    raw = qwen35_shapes(config, split_experts=True)
    unknown = {name for name in skipped if name + ".weight" not in raw}
    if unknown:
        raise ValueError(f"Unknown FP8 checkpoint exclusions: {sorted(unknown)[:3]}")
    shapes: Shapes = {}
    quantized: set[str] = set()
    for name, shape in raw.items():
        shapes[name] = shape
        if len(shape) != 2 or not name.endswith(".weight") or name.removesuffix(".weight") in skipped:
            continue
        quantized.add(name)
        n, k = shape
        shapes[name + "_scale_inv"] = ((n + 127) // 128, (k + 127) // 128)
    if not quantized:
        raise ValueError("No eligible Qwen3.5 block FP8 projections")
    return shapes, quantized
