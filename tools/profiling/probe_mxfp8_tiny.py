# SPDX-License-Identifier: Apache-2.0
"""Capture MXFP8 encoding of a deterministic sweep of tiny BF16 magnitudes."""

import argparse
import hashlib
import json
from pathlib import Path

LIMIT = 2048
WIDTH = 32


def groups():
    """Each 32-element group includes both signs of its exact maximum."""
    import torch

    bits = torch.arange(LIMIT, dtype=torch.int32)[:, None]
    lane = torch.arange(WIDTH, dtype=torch.int32)[None, :]
    exponent = (bits >> 7) - (lane // 2)
    fraction = bits & 127
    # Include increasingly small normal and subnormal values and signed zeros.
    lower = torch.where(exponent > 0, (exponent << 7) | fraction, torch.zeros_like(bits))
    codes = torch.where(lane < 2, bits, lower)
    codes = torch.where(lane >= 28, torch.where(lane < 30, bits // 2, 0), codes)
    return (codes - ((lane % 2) << 15)).to(torch.int16).view(torch.bfloat16).contiguous()


def capture():
    import torch
    import torch_npu

    if torch.npu.device_count() != 1:
        raise ValueError("Expose one NPU")
    torch.npu.set_device(0)
    source = groups()
    report = dict(source=hashlib.sha256(source.view(torch.uint8).numpy()).hexdigest(), cases=[])
    for shape in ([32, 2048], [4, 8, 2048]):
        x = source.reshape(shape).npu()
        for repeat in range(2):
            y, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=0)
            report["cases"].append(
                dict(
                    shape=shape,
                    repeat=repeat,
                    weights=y.view(torch.uint8).cpu().numpy().tobytes().hex(),
                    scales=scales.view(torch.uint8).cpu().numpy().tobytes().hex(),
                )
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(capture(), f)
