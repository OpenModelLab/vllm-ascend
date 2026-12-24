# SPDX-License-Identifier: Apache-2.0
"""Test GLM-shaped BF16 RMSNorm in isolation on one Ascend device."""

import argparse
import json
from pathlib import Path

from tools.profiling.probe_glm5_drift import fingerprint, fp32_norm

LENGTHS = (1, 4, 128, 512, 539, 4096)


def deviations(actual, reference):
    diff = (actual.float() - reference.float()).abs()
    if not diff.isfinite().all():
        raise ValueError("Nonfinite RMSNorm result")
    return dict(changed=int((diff != 0).sum()), max_abs=diff.max().item(), digest=fingerprint(actual)[2])


def sample(n):
    import torch
    import torch_npu

    seed = torch.Generator().manual_seed(42)
    weight = torch.randn(4096, generator=seed).bfloat16()
    x = torch.randn((n, 4096), generator=seed).bfloat16()
    ref = fp32_norm(x, weight, 1e-5)
    nx, nw = x.npu(), weight.npu()

    def op():
        return torch_npu.npu_rms_norm(nx, nw, epsilon=1e-5)[0].cpu()

    output = op()
    if not torch.equal(output, op()):
        raise ValueError("Unstable native RMSNorm")
    return dict(
        tokens=n,
        elements=x.numel(),
        weight=fingerprint(weight)[2],
        inputs=fingerprint(x)[2],
        reference=fingerprint(ref)[2],
        native=deviations(output, ref),
        explicit=deviations(fp32_norm(nx, nw, 1e-5).cpu(), ref),
    )


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if torch.npu.device_count() != 1:
        raise ValueError("Expose one idle NPU")
    torch.npu.set_device(0)
    with args.output.open("x") as f:
        json.dump([sample(n) for n in LENGTHS], f, allow_nan=False)
