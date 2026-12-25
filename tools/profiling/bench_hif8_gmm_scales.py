# SPDX-License-Identifier: Apache-2.0
"""Compare two scale conventions on A5 with real Qwen3.5 expert projections."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

LAYERS = (0, 13, 26, 39)
SHAPES = {"gate_up_proj": (2048, 1024), "down_proj": (512, 2048)}
# Routed rows, group list type and unused capacity. The final entries stress EP-like layouts.
CASES = (
    (8, 0, 0),
    (16, 0, 0),
    (64, 0, 0),
    (256, 0, 0),
    (1024, 0, 0),
    (32768, 0, 0),
    (64, 1, 0),
    (256, 0, 97),
    (256, 1, 97),
)
EXPERTS = 256
PAIRS = 12


def read_weights(root, name, meta):
    import torch
    from safetensors import safe_open

    from vllm_ascend.quantization.methods.online.hif8_linear import encode_linear

    k, n = SHAPES[name]
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    result = []
    for i in LAYERS:
        key = f"model.language_model.layers.{i}.mlp.experts.{name}"
        path = (root / index[key]).resolve()
        if path.parent != root.resolve():
            raise ValueError("Unexpected checkpoint path")
        with safe_open(path, framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
            if w.dtype != torch.bfloat16 or w.shape != (EXPERTS, n, k) or not w.is_contiguous():
                raise ValueError(f"Unexpected shape or dtype for {key}")
            meta[key] = hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest()
            codes, scale = encode_linear(w.npu().flatten(0, 1), key)
            result.append((codes.view(EXPERTS, n, k).transpose(1, 2), scale.view(EXPERTS, n)))
            del w
        print("ENCODED", key, flush=True)
    return result


def split_gmm(inputs, x, weight, scale, act_scale):
    import torch
    import torch_npu

    per_row = act_scale.reshape(1).float().expand(x.shape[0]).contiguous()
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=[scale],
        per_token_scale=[per_row],
        x_dtype=torch_npu.hifloat8,
        weight_dtype=torch_npu.hifloat8,
        group_list=inputs.group_list,
        group_list_type=inputs.group_list_type,
        split_item=2,
        group_type=0,
        output_dtype=torch.bfloat16,
    )[0]


def make_input(method, k, rows, kind, padding, trial):
    import torch

    rng = torch.Generator().manual_seed(84 + trial)
    # Leave empty experts at both ends and in the middle. Change routing on replay.
    routes = torch.randint(0, 120, (rows - padding,), generator=rng) * 2 + 1 + trial
    counts = torch.bincount(routes, minlength=EXPERTS)
    groups = counts.cumsum(0) if kind == 0 else counts
    x = torch.randn(rows, k, generator=rng).mul_(1 + 2 * trial).bfloat16()
    if padding:
        x[-padding:] = 0
    q, a = method._quantize_activation(x.npu())
    return groups.npu(), q, a, routes.sort().values


def capture(call):
    import torch

    for _ in range(3):
        call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = call()
    graph.replay()
    torch.npu.synchronize()
    return graph, result


def timed(graph, repeat):
    import torch

    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    graph.replay()
    begin.record()
    for _ in range(repeat):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / (repeat * len(LAYERS))


def reference(q, a, weight, scale, routes, indices):
    import torch
    import torch_npu

    def decode(codes):
        return torch_npu.npu_dtype_cast(codes, torch.bfloat16, input_dtype=torch_npu.hifloat8).cpu().float()

    chosen = routes[indices]
    # Decode only selected rows and their assigned expert matrices. All products are FP32 on CPU.
    x = decode(q.index_select(0, indices.npu())) * a.cpu().float().reshape(())
    w = decode(weight.transpose(1, 2).index_select(0, chosen.npu()))
    w.mul_(scale.index_select(0, chosen.npu()).cpu().float().unsqueeze(-1))
    return torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)


def check_outputs(weights, base, split, q, a, routes):
    import torch

    valid = len(routes)
    indices = torch.linspace(0, valid - 1, 8).long()
    records = []
    for i, (w, s), old, new in zip(LAYERS, weights, base, split, strict=True):
        x = old[:valid].cpu()
        y = new[:valid].cpu()
        if (
            x.dtype != torch.bfloat16
            or y.dtype != x.dtype
            or x.shape != y.shape
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError("Invalid live GMM output")
        ref = reference(q, a, w, s, routes, indices)

        def error(t, ref=ref):
            return ((t[indices].float() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)).max().item()

        # Map both signs to a monotone code, including the two zeros.
        diff = x != y
        u = x[diff].view(torch.int16).int()
        v = y[diff].view(torch.int16).int()
        u = torch.where(u < 0, -32768 - u, u)
        v = torch.where(v < 0, -32768 - v, v)
        max_ulp = (u - v).abs().max().item() if len(u) else 0
        records.append(
            dict(
                layer=i,
                elements=x.numel(),
                different=len(u),
                max_ulp=max_ulp,
                max_abs=(x.float() - y.float()).abs().max().item(),
                base_error=error(x),
                split_error=error(y),
            )
        )
    return records


def bench(method, name, weights, case):
    import torch

    k, n = SHAPES[name]
    rows, kind, padding = case
    groups, q, a, routes = make_input(method, k, rows, kind, padding, 0)
    inputs = SimpleNamespace(group_list=groups, group_list_type=kind)

    def original():
        return [method._gmm(inputs, q, w, s, a) for w, s in weights]

    def separate():
        return [split_gmm(inputs, q, w, s, a) for w, s in weights]

    g0, b = capture(original)
    g1, c = capture(separate)
    checks = []
    for trial in range(2):
        if trial:
            groups2, q2, a2, routes = make_input(method, k, rows, kind, padding, trial)
            groups.copy_(groups2)
            q.copy_(q2)
            a.copy_(a2)
        for graph, outputs, fn in [(g0, b, original), (g1, c, separate)]:
            graph.replay()
            for out, expected in zip(outputs, fn(), strict=True):
                if out.shape != (rows, n) or not torch.equal(out[: len(routes)], expected[: len(routes)]):
                    raise ValueError("Replay and eager GMM differ")
        checks.append(
            dict(
                activation_scale=float(a.cpu().item()),
                active_experts=routes.unique().numel(),
                layers=check_outputs(weights, b, c, q, a, routes),
            )
        )
    repeat = 5 if rows > 1024 else 50
    times = []
    for i in range(PAIRS):
        order = [("base", g0), ("split", g1)]
        if i % 2:
            order.reverse()
        times.append({label: timed(graph, repeat) for label, graph in order})
    return dict(name=name, rows=rows, kind=kind, padding=padding, checks=checks, repeat=repeat, times=times)


def run(root, output):
    import torch
    import torch_npu

    from tools.profiling.bench_load_mxfp8 import guard_device
    from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import AscendW8A8HIF8FusedMoEMethod

    guard_device(idle_timeout=60)
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose one idle A5")
    torch.npu.set_device(0)
    method = object.__new__(AscendW8A8HIF8FusedMoEMethod)
    method.in_dtype = torch.bfloat16
    method.act_quant_type = torch_npu.hifloat8
    method.act_quant_mode = "dynamic_pertensor"
    method.dst_type_max = 16.0
    meta = {}
    results = []
    with torch.no_grad(), output.open("x", encoding="utf-8") as f:
        for name in SHAPES:
            weights = read_weights(root, name, meta)
            for case in CASES:
                record = bench(method, name, weights, case)
                print("FINISHED", name, case, flush=True)
                results.append(record)
            del weights
        json.dump(dict(meta=meta, results=results), f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
