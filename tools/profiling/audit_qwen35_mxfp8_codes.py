# SPDX-License-Identifier: Apache-2.0
"""Check unmodified and group-masked digests for Qwen3.5 projections on one NPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu
from safetensors import safe_open


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def inspect(name, x):
    if x.dtype != torch.bfloat16 or x.shape[-1] != 2048:
        raise ValueError(name)
    q, s = torch_npu.npu_dynamic_mx_quant(x.npu(), dst_type=torch.float8_e4m3fn, scale_alg=0)
    w = q.view(torch.uint8).cpu().numpy()
    scale = s.view(torch.uint8).cpu().numpy().reshape(*x.shape[:-1], 32, 2)
    item = dict(name=name, weight=digest(w.swapaxes(-1, -2)), scale=digest(scale.swapaxes(-3, -2)), numel=x.numel())
    mask = scale.reshape(-1) == 0
    codes = w.reshape(-1, 32)
    src = x.view(torch.int16).numpy().reshape(-1, 32)
    lo = 32768
    hi = 0
    hist = np.zeros(256, dtype=np.int64)
    source_zeros = 0
    for start in range(0, len(mask), 131072):
        sl = slice(start, start + 131072)
        if not mask[sl].any():
            continue
        b = src[sl][mask[sl]] & 32767
        source_zeros += int((b == 0).sum())
        lo = min(lo, int(b.min()))
        hi = max(hi, int(b.max()))
        hist += np.bincount(codes[sl][mask[sl]].ravel(), minlength=256)
    # Change only a CPU scratch copy, after capturing the exact runtime-layout digest.
    codes[mask] = 0
    item.update(
        zero_groups=int(mask.sum()),
        zero_mask=digest(np.packbits(mask)),
        unmasked_values=digest(w),
        src_zero=source_zeros,
        src_min_abs_bits=lo if mask.any() else None,
        src_max_abs_bits=hi,
        codes={str(i): int(n) for i, n in enumerate(hist) if n},
    )
    print(json.dumps(item), flush=True)


def main(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(key):
        key = key.replace("language_model.model.", "model.language_model.", 1)
        with safe_open(root / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    if torch.npu.device_count() != 1:
        raise ValueError("Expose one idle NPU")
    torch.npu.set_device(0)
    for i in range(40):
        p = f"language_model.model.layers.{i}."
        if (i + 1) % 4:
            qkv, z = [read(p + "linear_attn.in_proj_" + part + ".weight") for part in ("qkv", "z")]
            inspect(p + "linear_attn.in_proj_qkvz", torch.cat([qkv, z], dim=0))
        inspect(p + "mlp.experts.routed_experts.w13_weight", read(p + "mlp.experts.gate_up_proj"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    main(parser.parse_args().model)
