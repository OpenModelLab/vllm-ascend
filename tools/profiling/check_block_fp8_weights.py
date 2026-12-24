"""Compare real 128x128 FP8 matrices against a whole-matrix reference on Ascend 950."""

import argparse
import json
from pathlib import Path


def verify(weight, scale, scale_alg):
    import torch
    import torch_npu

    from vllm_ascend.quantization.methods.w8a8.fp8_block import (
        requantize_block_fp8_to_mx_inplace,
        resolve_block_scales,
    )

    n, k = weight.shape
    if n % 128 or k % 128 or scale.shape != (n // 128, k // 128):
        raise ValueError("This reference requires complete 128x128 tiles")
    assert weight.dtype == torch.float8_e4m3fn
    assert scale.dtype in (torch.bfloat16, torch.float32) and torch.isfinite(scale).all()
    # Compute the reference on the CPU with tile broadcasting, independent
    # of the NPU production path's row bands and repeated scale vectors.
    tiled = weight.float().reshape(n // 128, 128, k // 128, 128)
    dense = (tiled * scale.float()[:, None, :, None]).reshape(n, k).bfloat16()
    assert torch.isfinite(dense).all()
    raw = weight.npu()
    inverse = scale.float().npu()
    actual = resolve_block_scales(raw, inverse, 128, 128, torch.bfloat16)
    torch.testing.assert_close(actual.cpu(), dense, atol=0, rtol=0)
    expected_q, expected_s = torch_npu.npu_dynamic_mx_quant(dense.npu(), dst_type=weight.dtype, scale_alg=scale_alg)
    scales = torch.empty((n, k // 32), device=raw.device, dtype=torch.uint8)
    requantize_block_fp8_to_mx_inplace(raw, inverse, 128, 128, torch.bfloat16, scale_alg, scales)
    torch.testing.assert_close(raw.view(torch.uint8), expected_q.view(torch.uint8), atol=0, rtol=0)
    torch.testing.assert_close(scales, expected_s.view(torch.uint8).reshape_as(scales), atol=0, rtol=0)
    return dict(
        shape=list(weight.shape),
        source_scale=str(scale.dtype),
        algorithm=scale_alg,
        dense_elements=dense.numel(),
        weight_bytes=raw.nbytes,
        scale_bytes=scales.nbytes,
    )


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("layers", nargs="+", help="Unfused checkpoint layer names without .weight")
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "fp8" and config["weight_block_size"] == [128, 128]
    files = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(args.model / files[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    results = []
    for layer in args.layers:
        w = read(layer + ".weight")
        s = read(layer + ".weight_scale_inv")
        for alg in (0, 1):
            result = verify(w, s, alg)
            results.append(dict(layer=layer, **result))
            print("CHECK", layer, result)
    args.output.write_text(json.dumps(dict(model=str(args.model), results=results)), encoding="utf8")
    print("PASS", args.output)


if __name__ == "__main__":
    main()
