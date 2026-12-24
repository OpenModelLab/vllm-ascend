# SPDX-License-Identifier: Apache-2.0
"""Compare streamed HiF8 preparation with a dense offline reference on real weights."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from vllm_ascend.quantization.methods.online.hif8 import encode_hif8_weight, iter_hif8_bands


def samples(root):
    for model, prefix, block in [
        ("Qwen3-8B", "model.layers.0.self_attn.q_proj", None),
        ("GLM-5.3-Flash-BF16", "model.language_model.layers.0.mlp.gate_proj", None),
        ("GLM-5.3-Flash-BF16", "model.language_model.layers.45.mlp.experts.{}.gate_proj", None),
        ("GLM-5.3-Flash-BF16", "model.language_model.layers.45.mlp.experts.{}.down_proj", None),
        ("DeepSeek-V4-Flash-0731", "layers.0.attn.wq_a", 128),
        ("DeepSeek-V4.1-Flash-1214", "layers.0.attn.wq_a", 32),
    ]:
        folder = root / model
        index = json.loads(next(folder.glob("*.safetensors.index.json")).read_text())["weight_map"]

        def read(key, folder=folder, index=index):
            path = (folder / index[key]).resolve()
            assert path.parent == folder.resolve()
            with safe_open(path, framework="pt", device="cpu") as f:
                return f.get_tensor(key)

        if "{}" in prefix:
            w = torch.stack([read(prefix.format(i) + ".weight") for i in range(3)])
        else:
            w = read(prefix + ".weight")
        s = read(prefix + ".scale") if block else None
        yield model, prefix, w, s, block


def reference(w, s, block):
    dense = w.float()
    if block:
        assert s.dtype == torch.float8_e8m0fnu
        raw = s.view(torch.uint8)
        assert (raw != 255).all()
        factor = torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw.int() - 127)
        dense *= factor.repeat_interleave(block, 0).repeat_interleave(block, 1)
    scale = dense.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 16
    return (dense / scale).bfloat16(), scale


def verify_preparation(w, opts, expected, scale):
    count = peak = rows = 0
    for expert, first, x, s in iter_hif8_bands(w, **opts):
        assert (expert, first) == (None if w.ndim == 2 else rows // w.size(-2), rows % w.size(-2))
        idx = slice(first, first + len(x))
        if expert is not None:
            idx = (expert, idx)
        torch.testing.assert_close(x, expected[idx], rtol=0, atol=0)
        torch.testing.assert_close(s, scale[idx], rtol=0, atol=0)
        count += 1
        rows += len(x)
        peak = max(peak, len(x))
    assert rows == scale.numel()
    return dict(bands=count, max_rows=peak, rows=rows, normalized_exact=True, scale_exact=True)


def verify_native(w, opts, expected, scale):
    import torch_npu as npu

    dtype = npu.hifloat8
    codes, scales = encode_hif8_weight(w.npu(), **opts)
    offline = npu.npu_dtype_cast(expected.npu(), dtype)
    torch.testing.assert_close(codes.cpu(), offline.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(scales.cpu(), scale, rtol=0, atol=0)

    def decode(t):
        return npu.npu_dtype_cast(t, torch.bfloat16, input_dtype=dtype).cpu().float()

    deq = decode(offline) * scale
    checks = []
    for m in [1, 17] if w.ndim == 2 else [5]:
        x = torch.randn(m, w.size(-1), generator=torch.Generator().manual_seed(173 + m)).bfloat16().npu()
        q, a = npu.npu_dynamic_quant(x, dst_type=dtype, quant_mode="pertensor", dst_type_max=16.0)
        assert a.numel() == 1 and a.dtype == torch.float32 and q.dtype == torch.uint8
        x_cpu = x.cpu().float()
        a_cpu = a.cpu().reshape(())
        torch.testing.assert_close(a_cpu, x_cpu.abs().max() / 16, rtol=1e-6, atol=0)
        act = decode(q) * a_cpu
        if w.ndim == 2:
            ref = act @ deq.T
            nd = None
            for layout, weight in [("ND", codes.T.contiguous()), ("NZ", npu.npu_format_cast(codes, 29).T)]:
                if layout == "NZ":
                    assert int(npu.get_npu_format(weight)) == 29
                y = npu.npu_quant_matmul(
                    q,
                    weight,
                    scales.flatten(),
                    pertoken_scale=a.reshape(1).expand(m).contiguous(),
                    output_dtype=torch.bfloat16,
                    x1_dtype=dtype,
                    x2_dtype=dtype,
                )
                if layout == "ND":
                    nd = y.cpu()
                else:
                    torch.testing.assert_close(y.cpu(), nd, rtol=0, atol=0)
                checks.append(check_output(y, ref, layout, m, a_cpu.item()))
        else:
            ref = torch.cat([act[:2] @ deq[0].T, act[2:] @ deq[2].T])
            y = npu.npu_grouped_matmul(
                [q],
                [codes.transpose(1, 2).contiguous()],
                scale=[scales.squeeze(-1) * a.reshape(1)],
                x_dtype=dtype,
                weight_dtype=dtype,
                group_list=torch.tensor([2, 2, 5], dtype=torch.int64, device="npu"),
                group_list_type=0,
                split_item=2,
                group_type=0,
                output_dtype=torch.bfloat16,
            )[0]
            checks.append(check_output(y, ref, "GMM", m, a_cpu.item()))
    return dict(native_payload_exact=True, native_scale_exact=True, matmuls=checks)


def check_output(y, ref, layout, m, activation_scale):
    y = y.cpu()
    assert y.shape == ref.shape and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    error = ((y.float() - ref).norm() / ref.norm()).item()
    assert error < 0.005, (layout, m, error)
    return dict(layout=layout, m=m, activation_scale=activation_scale, relative_l2=error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/mnt/share/weight"))
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    results = []
    for model, prefix, w, s, block in samples(args.root):
        opts = dict(full_k=w.size(-1))
        if block:
            opts.update(block_scale=s, block_size=(block, block))
        expected, scale = reference(w, s, block)
        r = dict(
            model=model, projection=prefix, shape=list(w.shape), elements=w.numel(), source=str(w.dtype), block=block
        )
        r.update(verify_preparation(w, opts, expected, scale))
        if args.native:
            r.update(verify_native(w, opts, expected, scale))
        print("AUDIT", json.dumps(r), flush=True)
        results.append(r)
    args.output.write_text(json.dumps(results, indent=2))
    print("PASS", len(results), sum(x["elements"] for x in results))


if __name__ == "__main__":
    main()
