# SPDX-License-Identifier: Apache-2.0
"""A5 regression probe for invalid rows in fixed-capacity HiFloat8 expert buffers."""

import json
from types import SimpleNamespace


def probe():
    import torch
    import torch_npu

    from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import AscendW8A8HIF8FusedMoEMethod

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose one available A5")
    method = object.__new__(AscendW8A8HIF8FusedMoEMethod)
    method.act_quant_mode = "dynamic_pertensor"
    method.act_quant_type = torch_npu.hifloat8
    method.dst_type_max = 16.0
    results = []
    for width in (2048, 512):
        live = (torch.arange(8 * width).reshape(8, width) % 129 - 64).bfloat16().npu()
        clean = torch.cat([live, live.new_zeros((24, width))])
        ref, s = method._quantize_activation(clean)
        for value in (2**20, float("nan"), float("inf")):
            dirty = clean.clone()
            dirty[8:] = value
            original, original_scale = method._quantize_activation(dirty)
            mismatches = int((original[:8] != ref[:8]).sum().item())
            for kind, counts in ((0, [2, 2, 5, 8]), (1, [2, 0, 3, 3])):
                inputs = SimpleNamespace(
                    layer=SimpleNamespace(use_ep=True),
                    group_list_type=kind,
                    group_list=torch.tensor(counts, dtype=torch.int64, device="npu"),
                )
                actual, scale = method._quantize_routed(inputs, dirty)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                torch.testing.assert_close(scale, s, rtol=0, atol=0)
                results.append(
                    dict(
                        width=width,
                        kind=kind,
                        padding=str(value),
                        raw_scale=str(original_scale.item()),
                        reference_scale=s.item(),
                        raw_mismatches=mismatches,
                        masked_mismatches=0,
                    )
                )
    return results


if __name__ == "__main__":
    for row in probe():
        print("MASK", json.dumps(row, allow_nan=False))
    print("PASS padding")
