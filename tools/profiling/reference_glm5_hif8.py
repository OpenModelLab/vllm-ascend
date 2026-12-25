# SPDX-License-Identifier: Apache-2.0
"""Rebuild GLM TP8 and EP8 HiF8 codes from the original full-width BF16 weights."""

import hashlib
import json
from contextlib import ExitStack

from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids


def normalize(full, rank, axis):
    import torch

    if full.dtype != torch.bfloat16 or axis not in (None, -1, -2) or rank not in range(8):
        raise ValueError("Invalid BF16 source or TP partition")
    if axis is not None and full.shape[axis] % 8:
        raise ValueError("Uneven projection")
    # Gate/up shard output rows separately. Down projection scales see the entire K dimension.
    x = full.chunk(8, dim=-2)[rank] if axis == -2 else full
    lo, hi = torch.aminmax(x.float(), dim=-1)
    scale = torch.maximum(-lo, hi).clamp_min(1e-12) / 16
    if not scale.isfinite().all():
        raise ValueError("Invalid BF16 projection")
    local = x.chunk(8, dim=-1)[rank] if axis == -1 else x
    return (local.float() / scale.unsqueeze(-1)).bfloat16(), scale


def logical_storage(layer, key):
    import torch
    import torch_npu

    w = getattr(layer, key)
    scale = getattr(layer, key + "_scale")
    offset = getattr(layer, key + "_offset")
    if w.dtype != torch.uint8 or scale.dtype != torch.float32 or offset.count_nonzero().item():
        raise ValueError("Unexpected HiF8 storage or offset")
    actual = w.transpose(-1, -2)
    if torch_npu.get_npu_format(actual) not in (0, 2):
        actual = torch_npu.npu_format_cast(actual, 2)
    if actual.ndim == 2:
        actual = actual.unsqueeze(0)
    scales = scale.view(*actual.shape[:2])
    return actual, scales


def tensor_digest(layer, key):
    """Use the same per-chunk byte order as the BF16 reconstruction."""
    actual, scales = logical_storage(layer, key)
    digest = hashlib.sha256()
    for i in range(0, len(actual), 4):
        digest.update(actual[i : i + 4].contiguous().cpu().numpy())
        digest.update(scales[i : i + 4].contiguous().cpu().numpy())
    return digest.hexdigest()


def inspect_hif8(model, rank, source):
    import torch
    from vllm.distributed import get_ep_group, get_tp_group

    from tools.profiling.compare_glm5_arithmetic import layout

    world = get_tp_group().world_size
    if get_tp_group().rank_in_group != rank or world not in (4, 8) or get_ep_group().world_size != world:
        raise ValueError("Expected matching TP and EP groups of four or eight")
    rows = []
    placement = {}
    expected = layout(True, world)
    for name, key in expected:
        layer = model.get_submodule(name)
        method = layer.quant_method
        scheme = method.quant_method
        w = getattr(layer, key)
        scale = getattr(layer, key + "_scale")
        if w.device.type != "npu" or scale.device != w.device:
            raise ValueError("Expected resident HiF8 tensors")
        if key == "w13_weight":
            placement[name] = expert_ids(layer)
        rows.append(
            dict(
                name=name,
                key=key,
                shape=list(w.shape),
                bytes=w.nbytes,
                scales=scale.numel(),
                adapter=type(method).__name__,
                scheme=type(scheme).__name__,
                activation=scheme.act_quant_mode,
                maximum=scheme.dst_type_max,
                digest=tensor_digest(layer, key),
            )
        )
    return dict(
        source=source,
        capacity_bytes=torch.npu.mem_get_info()[1],
        rank=rank,
        ep_rank=get_ep_group().rank_in_group,
        allocated=torch.npu.memory_allocated(),
        peak=torch.npu.max_memory_allocated(),
        placement=placement,
        rows=rows,
    )


def compare_chunks(layer, key, chunks):
    import torch
    import torch_npu

    actual, scales = logical_storage(layer, key)
    observed = hashlib.sha256()
    reference = hashlib.sha256()
    count = 0
    different = 0
    scale_changes = 0
    for values, expected in chunks:
        if values.ndim == 2:
            values, expected = values.unsqueeze(0), expected.unsqueeze(0)
        sl = slice(count, count + len(values))
        raw = actual[sl].contiguous().cpu()
        want = torch_npu.npu_dtype_cast(values.contiguous().npu(), torch_npu.hifloat8).cpu()
        if raw.shape != want.shape or expected.shape != scales[sl].shape or want.dtype != torch.uint8:
            raise ValueError("Mismatched reference layout")
        local_scale = scales[sl].cpu()
        different += int((raw != want).sum())
        scale_changes += int((local_scale != expected).sum())
        for h, codes, s in ((observed, raw, local_scale), (reference, want, expected)):
            h.update(codes.contiguous().numpy())
            h.update(s.contiguous().numpy())
        count += len(values)
    if count != len(actual):
        raise ValueError("Missing HiF8 shard")
    return dict(
        matrices=count,
        elements=actual.numel(),
        scales=scales.numel(),
        changed=different,
        scale_changes=scale_changes,
        observed=observed.hexdigest(),
        reference=reference.hexdigest(),
    )


def verify_rank(model, root, rank):
    import torch
    from safetensors import safe_open

    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    checks = {}
    placement = {}
    seen = set()
    with ExitStack() as stack:
        handles = {}

        def read(name):
            key = name + ".weight"
            path = (root / index[key]).resolve()
            if key in seen or path.parent != root.resolve():
                raise ValueError("Duplicate or invalid source projection")
            seen.add(key)
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return handles[path].get_tensor(key)

        def projection(src, down, ids=None):
            axes = None if ids is not None else (-1 if down else -2)
            names = ("down_proj",) if down else ("gate_proj", "up_proj")

            def part(name):
                x = read(src + name) if ids is None else torch.stack([read(f"{src}{i}.{name}") for i in ids])
                return normalize(x, rank, axes)

            if down:
                return part("down_proj")
            (gate, gs), (up, us) = map(part, names)
            return torch.cat((gate, up), dim=-2), torch.cat((gs, us), dim=-1)

        for i in range(45):
            src = f"model.language_model.layers.{i}.mlp."
            dst = f"language_model.model.layers.{i}.mlp."
            shared = "" if i < 3 else "shared_experts."
            for down, name in ((False, "gate_up_proj"), (True, "down_proj")):
                prefix = dst + shared + name
                checks[prefix + ".weight"] = compare_chunks(
                    model.get_submodule(prefix), "weight", [projection(src + shared, down)]
                )
            if i >= 3:
                prefix = dst + "experts.routed_experts"
                layer = model.get_submodule(prefix)
                ids = expert_ids(layer)
                if len(ids) != 36 or len(set(ids)) != 36 or min(ids) < 0 or max(ids) >= 288:
                    raise ValueError("Expected 36 local GLM experts")
                placement[str(i)] = ids
                for down, key in ((False, "w13_weight"), (True, "w2_weight")):
                    chunks = (projection(src + "experts.", down, ids[j : j + 4]) for j in range(0, 36, 4))
                    checks[prefix + "." + key] = compare_chunks(layer, key, chunks)
            if (i + 1) % 5 == 0:
                print("CHECKED", rank, i + 1, flush=True)
    return dict(rank=rank, source_count=len(seen), checks=checks, placement=placement)
