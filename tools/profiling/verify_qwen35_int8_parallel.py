# SPDX-License-Identifier: Apache-2.0
"""Check actual Qwen3.5-35B-A3B INT8 ranks against an independent full-K CPU reference."""

import argparse
import json
import os
from pathlib import Path

from tools.profiling.benchmark_hif8_graph import PROMPTS
from tools.profiling.mxfp8_audit import MxAudit
from tools.profiling.verify_qwen3_int8 import RECIPE, check_generation, digest
from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids


def fingerprint(q, scale):
    import torch

    if q.dtype != torch.int8 or scale.dtype != torch.bfloat16 or q.shape[:-1] != scale.shape:
        raise ValueError(f"bad codes/scales: {q.dtype} {q.shape}, {scale.dtype} {scale.shape}")
    return dict(shape=list(q.shape), weight=digest(q), scale=digest(scale))


def encode(source):
    """Compute scales on complete rows, including all columns of down_proj."""
    import torch

    if source.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 checkpoint")
    x = source.float()
    scale = (x.abs().amax(-1) / 127).bfloat16()
    if not torch.isfinite(scale).all():
        raise ValueError("bad reference scale")
    safe = scale.float().masked_fill(scale == 0, 1)
    q = (x / safe.unsqueeze(-1)).round_().clamp_(-127, 127).masked_fill_(scale.unsqueeze(-1) == 0, 0)
    return q.to(torch.int8), scale


def shard(q, scale, gate_up, rank, size):
    """Shard both halves of the fused gate/up; only W2 replicates scales."""
    import torch

    if gate_up:

        def split(t, dim):
            return torch.cat([p.chunk(size, dim)[rank] for p in t.chunk(2, dim)], dim)

        return split(q, -2), split(scale, -1)
    return q.chunk(size, -1)[rank], scale


def reference(root):
    import torch
    from safetensors import safe_open

    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(key):
        path = (root / files[key]).resolve()
        if path.parent != root.resolve():
            raise ValueError("unexpected shard path")
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    refs = {f"{mode}{size}": [[] for _ in range(size)] for mode in ("tp", "ep") for size in (2, 4)}
    for idx in range(40):
        prefix = f"model.language_model.layers.{idx}.mlp."
        for ranks in refs.values():
            for rows in ranks:
                rows.append({})
        for gate_up, proj in ((True, "gate_up_proj"), (False, "down_proj")):
            x = read(prefix + "experts." + proj)
            if x.shape != ((256, 1024, 2048) if gate_up else (256, 2048, 512)):
                raise ValueError("wrong expert shape")
            q = torch.empty_like(x, dtype=torch.int8)
            s = torch.empty(x.shape[:-1], dtype=torch.bfloat16)
            for first in range(0, len(x), 4):
                sl = slice(first, first + 4)
                q[sl], s[sl] = encode(x[sl])
            del x
            parts = ["gate_proj", "up_proj"] if gate_up else ["down_proj"]
            shared = encode(torch.cat([read(prefix + "shared_expert." + part + ".weight") for part in parts]))
            for size in (2, 4):
                for rank in range(size):
                    ep = refs[f"ep{size}"][rank][-1]
                    tp = refs[f"tp{size}"][rank][-1]
                    ep[proj] = fingerprint(q.chunk(size)[rank], s.chunk(size)[rank])
                    tp[proj] = fingerprint(*shard(q, s, gate_up, rank, size))
                    ep["shared_" + proj] = tp["shared_" + proj] = fingerprint(*shard(*shared, gate_up, rank, size))
            del q, s
        print("REFERENCE", idx + 1, flush=True)
    return refs


class Int8Audit(MxAudit):
    def inspect_int8(self):
        import torch
        import torch_npu
        from vllm.distributed import get_tensor_model_parallel_rank

        from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
        from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod

        model = self.model_runner.model
        rank = get_tensor_model_parallel_rank()
        self.int8_ptrs = {}

        def inspect(layer, key, name):
            w = getattr(layer, key)
            s = getattr(layer, key + "_scale")
            offset = getattr(layer, key + "_offset")
            if w.device.type != "npu" or s.device != w.device or offset.count_nonzero().item():
                raise ValueError(f"invalid device or offset: {name}")
            self.int8_ptrs[name] = (w.data_ptr(), s.data_ptr())
            if key != "w2_weight":
                torch.testing.assert_close(getattr(layer, key + "_scale_fp32").cpu(), s.cpu().float(), atol=0, rtol=0)
            logical = w.detach()
            if torch_npu.get_npu_format(logical) not in (0, 2):
                logical = torch_npu.npu_format_cast(logical, 2)
            return fingerprint(logical.cpu().transpose(-2, -1), s.detach().cpu())

        rows = []
        for i in range(40):
            prefix = f"language_model.model.layers.{i}.mlp."
            path = prefix + "experts.routed_experts"
            layer = model.get_submodule(path)
            cfg = layer.moe_config
            if not isinstance(layer.quant_method, AscendOnlineInt8MoEMethod):
                raise ValueError(f"expected online INT8 experts at {path}")
            values = {}
            for key, proj in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                values[proj] = inspect(layer, key, path + "." + key)
                shared = prefix + "shared_expert." + proj
                values["shared_" + proj] = inspect(model.get_submodule(shared), "weight", shared + ".weight")
            rows.append(
                dict(
                    layer=i,
                    ids=expert_ids(layer),
                    tp=cfg.tp_rank,
                    ep=cfg.ep_rank,
                    use_ep=layer.use_ep,
                    tp_size=cfg.tp_size,
                    ep_size=cfg.ep_size,
                    values=values,
                )
            )
            if i % 10 == 9:
                print("INSPECT", rank, i + 1, flush=True)
        linear = 0
        for name, module in model.named_modules():
            if isinstance(getattr(module, "quant_method", None), AscendOnlineInt8LinearMethod):
                linear += 1
                self.int8_ptrs[name + ".weight"] = (module.weight.data_ptr(), module.weight_scale.data_ptr())
        return json.dumps(
            dict(
                rank=rank,
                rows=rows,
                linear=linear,
                total=sum(p.nbytes for p in model.parameters()),
                captured=self.model_runner.cudagraph_manager.captured_token_counts(),
            )
        )

    def check_int8_storage(self):
        model = self.model_runner.model
        for key, pair in self.int8_ptrs.items():
            if pair != (model.get_parameter(key).data_ptr(), model.get_parameter(key + "_scale").data_ptr()):
                raise ValueError("changed parameter storage at " + key)
        return len(self.int8_ptrs)


def run(root, topology):
    from vllm import LLM, SamplingParams

    size = int(topology[-1])
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(cards) != size or len(set(map(int, cards))) != size:
        raise ValueError("unexpected card list")
    llm = LLM(
        model=str(root),
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=size,
        enable_expert_parallel=topology.startswith("ep"),
        seed=42,
        load_format="ascend_online",
        quantization_config=dict(RECIPE, moe=RECIPE["linear"], ignore=["visual.*"]),
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]},
        worker_extension_cls="tools.profiling.verify_qwen35_int8_parallel.Int8Audit",
    )
    try:
        text = check_generation(llm)
        print("GENERATED", text, flush=True)
        audits = list(map(json.loads, llm.collective_rpc("inspect_int8")))
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=32)
        llm.collective_rpc("mx_trace_start")
        tokens = []
        for _ in range(2):
            tokens.append([list(llm.generate([p], params, use_tqdm=False)[0].outputs[0].token_ids) for p in PROMPTS])
        calls = llm.collective_rpc("mx_trace_stop")
        stable = llm.collective_rpc("check_int8_storage")
        return dict(
            topology=topology,
            cards=cards,
            text=text,
            audits=audits,
            tokens=tokens,
            calls=[{str(k): n for k, n in row.items()} for row in calls],
            stable=stable,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("mode", choices=("reference", "ep2", "tp2", "ep4", "tp4"))
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    result = reference(args.root) if args.mode == "reference" else run(args.root, args.mode)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("SAVED", args.output)
