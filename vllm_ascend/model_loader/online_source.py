# SPDX-License-Identifier: Apache-2.0
"""Preflight local, indexed model source weights before layerwise conversion."""

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def qwen3_shapes(config) -> dict[str, tuple[int, ...]]:
    """Global checkpoint shapes in packed-loader order, before TP or padding."""
    if config.model_type != "qwen3" or getattr(config, "quantization_config", None):
        raise ValueError("ascend_online expects floating-point Qwen3 dense checkpoints")
    h, m = config.hidden_size, config.intermediate_size
    d = getattr(config, "head_dim", None) or h // config.num_attention_heads
    q, kv = d * config.num_attention_heads, d * config.num_key_value_heads
    shapes = {"model.embed_tokens.weight": (config.vocab_size, h)}
    for i in range(config.num_hidden_layers):
        layer = f"model.layers.{i}."
        attn = layer + "self_attn."
        shapes[layer + "input_layernorm.weight"] = (h,)
        for part, rows in (("q", q), ("k", kv), ("v", kv)):
            shapes[attn + part + "_proj.weight"] = (rows, h)
            if getattr(config, "attention_bias", False):
                shapes[attn + part + "_proj.bias"] = (rows,)
        if getattr(config, "qk_norm", True):
            shapes[attn + "q_norm.weight"] = (d,)
            shapes[attn + "k_norm.weight"] = (d,)
        shapes[attn + "o_proj.weight"] = (h, q)
        shapes[layer + "post_attention_layernorm.weight"] = (h,)
        shapes[layer + "mlp.gate_proj.weight"] = (m, h)
        shapes[layer + "mlp.up_proj.weight"] = (m, h)
        shapes[layer + "mlp.down_proj.weight"] = (h, m)
    shapes["model.norm.weight"] = (h,)
    if not config.tie_word_embeddings:
        shapes["lm_head.weight"] = (config.vocab_size, h)
    return shapes


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate checkpoint index entry: {name}")
        result[name] = value
    return result


def _check_keys(expected, actual, label):
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)[:3]}, unexpected {sorted(extra)[:3]}")


def ordered_weights(
    root: Path, config, *, prefetch: Callable[[list[str]], None] | None = None, head_first: bool = False
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate the entire manifest and all shard headers before the first yield.

    Each iteration owns its file handles and its manifest. No tensor cache is
    needed to reorder interleaved shards, even across different files.
    """
    quantized: set[str] = set()
    fp32: set[str] = set()
    if config.model_type == "glm5_next":
        from .glm5_source import glm5_fp8_order, glm5_fp8_shapes, glm5_shapes

        if getattr(config, "quantization_config", None):
            shapes, fp32, quantized = glm5_fp8_shapes(config)
        else:
            shapes, fp32 = glm5_shapes(config)
    elif config.model_type == "qwen3_5_moe":
        from .qwen35_source import qwen35_fp8_shapes, qwen35_shapes

        if getattr(config, "quantization_config", None):
            shapes, quantized = qwen35_fp8_shapes(config)
        else:
            shapes = qwen35_shapes(config)
    else:
        shapes = qwen3_shapes(config)
    index = root / "model.safetensors.index.json"
    metadata = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(metadata, dict):
        raise ValueError("Invalid safetensors index")
    mapping = metadata.get("weight_map")
    if not isinstance(mapping, dict):
        raise ValueError("Missing safetensors weight_map")
    _check_keys(shapes, mapping, "Checkpoint index")
    paths = {}
    for file in mapping.values():
        if not isinstance(file, str) or Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Expected a local safetensors filename, got {file!r}")
        paths[file] = root / file

    with ExitStack() as stack:
        handles = {}
        owners = {}
        for file, path in paths.items():
            handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            handles[file] = handle
            for name in handle.keys():  # noqa: SIM118 - safe_open is not a mapping
                if name in owners:
                    raise ValueError(f"Duplicate tensor {name} in {owners[name]} and {file}")
                owners[name] = file
        _check_keys(shapes, owners, "Checkpoint headers")
        for name, expected in shapes.items():
            if owners[name] != mapping[name]:
                raise ValueError(f"{name}: checkpoint index points to the wrong shard")
            view = handles[owners[name]].get_slice(name)
            types = ("BF16", "F16")
            if name in quantized:
                types = ("F8_E4M3",)
            elif config.model_type == "glm5_next":
                types = ("F32",) if name in fp32 or name.endswith(".weight_scale_inv") else ("BF16",)
            elif name.endswith(".weight_scale_inv"):
                types = ("BF16", "F32")
            elif name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight")):
                types += ("F32",)
            if view.get_dtype() not in types or tuple(view.get_shape()) != expected:
                raise ValueError(
                    f"{name}: expected {'/'.join(types)} {expected}, got {view.get_dtype()} {view.get_shape()}"
                )
        order: Iterable[str] = shapes
        if head_first:
            if config.model_type != "qwen3" or "lm_head.weight" not in shapes:
                raise ValueError("Head-first delivery requires an independent Qwen3 output head")
            order = ["lm_head.weight", *(name for name in shapes if name != "lm_head.weight")]
        elif config.model_type == "glm5_next" and quantized:
            order = glm5_fp8_order(shapes, owners)
        if prefetch is not None:
            # All ranks must derive the same file order, even when the JSON
            # index is shuffled. Read ahead only into the host page cache.
            files = dict.fromkeys(owners[name] for name in order)
            prefetch([str(paths[file]) for file in files])
        for name in order:
            yield name, handles[owners[name]].get_tensor(name)
