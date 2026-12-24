# SPDX-License-Identifier: Apache-2.0
"""Audit FP8 weight metadata and compare streamed source values to a CPU tile reference."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from vllm_ascend.quantization.methods.online.block_source import iter_source_bands


def verify_matrix(w, s, block, device):
    n, k = w.shape
    if s.dtype == torch.float8_e8m0fnu:
        raw = s.view(torch.uint8)
        assert not (raw == 255).any()
        scales = torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw.int() - 127)
    else:
        scales = s.float()
    # Independent block address calculation, without repeat_interleave.
    columns = torch.arange(k) // block[1]
    expected_start = 0
    peak = 0
    bands = 0
    # Keep the reference and typed checkpoint scales on CPU. The decoder
    # transfers only the scales needed for the current band to the weight.
    for band in iter_source_bands(w.to(device), s, block):
        assert band.values.device.type == device
        assert band.global_row == expected_start and band.global_k_start == 0
        stop = band.global_row + len(band.values)
        rows = torch.arange(band.global_row, stop) // block[0]
        ref = w[band.global_row : stop].float() * scales[rows[:, None], columns[None, :]]
        torch.testing.assert_close(band.values.cpu(), ref, atol=0, rtol=0)
        peak = max(peak, band.values.nbytes)
        bands += 1
        expected_start = stop
    assert expected_start == n
    return dict(shape=[n, k], elements=w.numel(), bands=bands, max_band_bytes=peak)


def inspect(root, device):
    cfg = json.loads((root / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    block = tuple(qc.get("weight_block_size") or ())
    expert_dtype = qc.get("expert_dtype", cfg.get("expert_dtype"))
    indices = list(root.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError(f"{root}: expected one shard index")
    index = json.loads(indices[0].read_text())["weight_map"]
    grouped = defaultdict(list)
    for name, shard in index.items():
        path = (root / shard).resolve()
        assert path.parent == root.resolve()
        grouped[path].append(name)
    meta = {}
    for path, names in grouped.items():
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in names:
                item = handle.get_slice(name)
                meta[name] = (item.get_dtype(), item.get_shape())
    counts = Counter()
    layouts = Counter()
    samples = {}
    bad = []
    description = root / "quant_model_description.json"
    md = json.loads(description.read_text()) if description.exists() else {}
    for name, (dtype, shape) in meta.items():
        if not name.endswith(".weight") or len(shape) != 2:
            continue
        counts[dtype] += 1
        prefix = name.removesuffix(".weight")
        n, k = shape
        if dtype == "I8" and ".experts." in name and expert_dtype == "fp4":
            # Two FP4 values per byte and one exponent per 32 values.
            if meta.get(prefix + ".scale") != ("F8_E8M0", [n, (k + 15) // 16]):
                bad.append(name)
                continue
            layouts["packed_fp4_excluded"] += 1
            continue
        if dtype == "U8" and md.get(name) == "W4A4_MXFP4":
            layouts["existing_mxfp4_excluded"] += 1
            continue
        if dtype != "F8_E4M3":
            continue
        if md.get(name) == "W8A8_MXFP8":
            if meta.get(name + "_scale") != ("U8", [n, (k + 31) // 32]):
                bad.append(name)
                continue
            layouts["existing_mxfp8_excluded"] += 1
            continue
        if prefix.endswith(".engram.embed") and block == (32, 32):
            if meta.get(prefix + ".scale") != ("F8_E8M0", [n, (k + 31) // 32]):
                bad.append(name)
                continue
            layouts["engram_excluded"] += 1
            continue
        candidates = [x for x in (prefix + ".scale", name + "_scale_inv") if x in meta]
        if len(candidates) != 1 or block not in ((128, 128), (32, 32)):
            bad.append(name)
            continue
        key = candidates[0]
        scale_type, scale_shape = meta[key]
        expected = [(n + b - 1) // b for n, b in zip(shape, block, strict=True)]
        if scale_shape != expected or scale_type not in ("F8_E8M0", "F32", "BF16"):
            bad.append(name)
            continue
        layouts[scale_type] += 1
        if prefix in (
            "layers.0.attn.wq_a",
            "layers.0.attn.wq_b",
            "layers.0.attn.wo_a",
            "layers.0.ffn.shared_experts.w1",
            "layers.0.ffn.shared_experts.w2",
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.down_proj",
            "model.language_model.layers.45.mlp.experts.0.gate_proj",
            "model.language_model.layers.45.mlp.experts.0.down_proj",
        ):
            samples[name] = key

    def read(name):
        with safe_open(root / index[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    checks = {}
    for name, key in sorted(samples.items()):
        checks[name] = verify_matrix(read(name), read(key), block, device)
    tags = Counter()
    hif8 = Counter()
    for key, value in md.items():
        if isinstance(value, str):
            if key.endswith(".weight"):
                tags[value] += 1
            if "HIF8" in value.upper():
                hif8[value] += 1
    return dict(
        model=root.name,
        device=device,
        shards=len(grouped),
        tensors=len(meta),
        matrices=dict(counts),
        scale_layouts=dict(layouts),
        block=list(block),
        expert_dtype=expert_dtype,
        unpaired=len(bad),
        unpaired_examples=bad[:4],
        checks=checks,
        weight_tags=dict(tags),
        hif8_tags=dict(hif8),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    args = p.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    results = []
    for path in args.models:
        r = inspect(path, args.device)
        print("AUDIT", path.name, r["matrices"], r["scale_layouts"], r["unpaired"], len(r["checks"]), flush=True)
        results.append(r)
    args.output.write_text(json.dumps(results), encoding="utf-8")
    if any(r["unpaired"] for r in results):
        raise ValueError("Unrecognized source layouts, see unpaired_examples in output")
    print("PASS inventory", len(results))


if __name__ == "__main__":
    main()
