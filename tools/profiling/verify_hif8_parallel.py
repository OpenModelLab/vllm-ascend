# SPDX-License-Identifier: Apache-2.0
"""Audit Qwen3.5 BF16 or block FP8 to HiFloat8 TP2 and EP2 with full-K encoding."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.benchmark_hif8_graph import PROMPTS
from tools.profiling.mxfp8_audit import MxAudit, _digest
from tools.profiling.verify_qwen3_hif8 import SPEC
from tools.profiling.verify_qwen3_int8 import check_generation
from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids, select_shard


def decode_projection(read, prefix, ids, projection):
    """Expand the original 128x128 scales by broadcasting, before selecting TP shards."""
    import torch

    parts = ("gate_proj", "up_proj") if projection == "gate_up_proj" else ("down_proj",)
    out = []
    for part in parts:
        keys = [f"{prefix}.{idx}.{part}.weight" for idx in ids]
        w = torch.stack([read(k) for k in keys])
        s = torch.stack([read(k + "_scale_inv") for k in keys])
        e, n, k = w.shape
        if (
            w.dtype != torch.float8_e4m3fn
            or n % 128
            or k % 128
            or s.shape != (e, n // 128, k // 128)
            or s.dtype not in (torch.bfloat16, torch.float32)
            or not torch.isfinite(s).all()
            or (s <= 0).any()
        ):
            raise ValueError("invalid block FP8 projection")
        blocks = w.float().view(e, n // 128, 128, k // 128, 128)
        out.append((blocks * s.float()[:, :, None, :, None]).reshape(e, n, k))
    return torch.cat(out, dim=1) if len(out) > 1 else out[0]


def check_source(root, mapping, i, layer, ids, name, proj, block):
    import torch
    import torch_npu
    from safetensors import safe_open

    cfg = layer.moe_config
    prefix = f"model.language_model.layers.{i}.mlp.experts"
    weight = getattr(layer, name)
    scale = getattr(layer, name + "_scale")
    offset = getattr(layer, name + "_offset")
    assert weight.is_contiguous() and weight.dtype == torch.uint8 and torch_npu.get_npu_format(weight) in (0, 2)
    assert scale.dtype == torch.float32 and offset.dtype == torch.bfloat16 and offset.shape == scale.shape
    assert not offset.count_nonzero().item()
    with ExitStack() as stack:
        handles = {}

        def read(key):
            file = mapping[key]
            if file not in handles:
                path = (root / file).resolve()
                if path.parent != root.resolve():
                    raise ValueError("invalid checkpoint path")
                handles[file] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return handles[file].get_tensor(key)

        if not block:
            w = read(prefix + "." + proj)
            assert w.dtype == torch.bfloat16 and len(w) == 256
        for j in range(0, len(ids), 8):
            sl = slice(j, j + 8)
            slots = ids[sl]
            if block:
                w = decode_projection(read, prefix, slots, proj)
                slots = list(range(len(slots)))
            # For w2, use every K column when computing the scale even on a TP rank.
            local = select_shard(w, slots, proj, cfg.tp_rank, cfg.tp_size)
            full = w[slots] if proj == "down_proj" and cfg.tp_size > 1 else local
            lo, hi = torch.aminmax(full.float(), dim=-1)
            expected = torch.maximum(-lo, hi).clamp_min(1e-12) / 16
            q = torch_npu.npu_dtype_cast((local.float() / expected[..., None]).bfloat16().npu(), torch_npu.hifloat8)
            torch.testing.assert_close(scale[sl].cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(weight[sl].transpose(1, 2).cpu(), q.cpu(), atol=0, rtol=0)
    return dict(
        shape=list(weight.shape),
        scale_shape=list(scale.shape),
        weight=_digest(weight),
        scale=_digest(scale),
        checked=len(ids),
    )


class ParallelAudit(MxAudit):
    def inspect_parallel(self, source, offline=False):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank

        model = self.model_runner.model
        rank = get_tensor_model_parallel_rank()
        root = Path(source)
        block = root.name.endswith("-FP8")
        mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.ptrs = {}
        rows = []
        for i in range(40):
            prefix = f"language_model.model.layers.{i}.mlp.experts.routed_experts"
            layer = model.get_submodule(prefix)
            cfg = layer.moe_config
            ids = expert_ids(layer)
            assert type(layer.quant_method).__name__ == (
                "AscendFusedMoEMethod" if offline else "AscendOnlineHiF8MoEMethod"
            )
            row = dict(layer=i, ids=ids, tp=cfg.tp_rank, ep=cfg.ep_rank, use_ep=layer.use_ep)
            for name, proj in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                if block and hasattr(layer, name + "_scale_inv"):
                    raise ValueError(f"{prefix} retained source scales")
                row[name] = check_source(root, mapping, i, layer, ids, name, proj, block)
                key = prefix + "." + name
                self.ptrs[key] = (model.get_parameter(key).data_ptr(), model.get_parameter(key + "_scale").data_ptr())
            rows.append(row)
            if i % 5 == 4:
                print("CHECKED", rank, i + 1, flush=True)
        linear_rows = {}
        for name, module in model.named_modules():
            if getattr(module, "weight_scale", None) is None or not hasattr(module, "weight"):
                continue
            assert type(module.quant_method).__name__ == (
                "AscendLinearMethod" if offline else "AscendOnlineHiF8LinearMethod"
            )
            w, s, z = module.weight, module.weight_scale, module.weight_offset
            assert w.dtype == torch.uint8 and s.dtype == torch.float32 and not z.count_nonzero().item()
            linear_rows[name] = dict(
                shape=list(w.shape), scale_shape=list(s.shape), weight=_digest(w), scale=_digest(s)
            )
            self.ptrs[name + ".weight"] = (w.data_ptr(), s.data_ptr())
        if len(linear_rows) != 190:
            raise ValueError(f"expected 190 Linear weights, found {len(linear_rows)}")
        return json.dumps(
            dict(
                rank=rank,
                rows=rows,
                total=sum(p.nbytes for p in model.parameters()),
                linear=len(linear_rows),
                linear_rows=linear_rows,
                graph_mode=str(self.vllm_config.compilation_config.cudagraph_mode),
                captured=self.model_runner.cudagraph_manager.captured_token_counts(),
                peak=torch.npu.max_memory_allocated(),
                mc2=getattr(self, "mc2_sample", None),
            )
        )

    def stable_parallel(self):
        model = self.model_runner.model
        for key, pair in self.ptrs.items():
            if (model.get_parameter(key).data_ptr(), model.get_parameter(key + "_scale").data_ptr()) != pair:
                raise RuntimeError(f"changed storage at {key}")
        return len(self.ptrs)


def run(args):
    from vllm import LLM, SamplingParams

    offline = args.reference is not None
    quant = (
        dict(quantization="ascend")
        if offline
        else dict(load_format="ascend_online", quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["visual.*"]))
    )
    llm = LLM(
        **({"worker_cls": "tools.profiling.trace_hif8_mc2.DispatchProbe"} if args.trace_mc2 else {}),
        model=str(args.reference or args.root),
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enable_expert_parallel=args.ep,
        seed=42,
        **quant,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]},
        worker_extension_cls="tools.profiling.verify_hif8_parallel.ParallelAudit",
    )
    try:
        text = check_generation(llm)
        print("GENERATED", text, flush=True)
        audits = list(map(json.loads, llm.collective_rpc("inspect_parallel", args=(str(args.root), offline))))
        print("AUDIT", [(r["rank"], r["linear"], r["total"], r["captured"]) for r in audits], flush=True)
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=32)
        llm.collective_rpc("mx_trace_start")
        tokens = []
        for _ in range(2):
            tokens.append([list(llm.generate([p], params, use_tqdm=False)[0].outputs[0].token_ids) for p in PROMPTS])
        calls = llm.collective_rpc("mx_trace_stop")
        # Keep the original two uninstrumented greedy rounds and replay counts intact.
        scores = []
        for prompt, ids in zip(PROMPTS, tokens[0], strict=True):
            probe = SamplingParams(temperature=0, ignore_eos=True, max_tokens=32, logprobs=5)
            out = llm.generate([prompt], probe, use_tqdm=False)[0].outputs[0]
            if list(out.token_ids) != ids:
                raise ValueError("logprob probe changed greedy output")
            scores.append(
                [
                    sorted([(idx, v.logprob) for idx, v in step.items()], key=lambda pair: -pair[1])
                    for step in out.logprobs
                ]
            )
        stable = llm.collective_rpc("stable_parallel")
        print("REPLAY", calls, stable, flush=True)
        return dict(
            cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            model=args.root.name,
            source="offline" if offline else "online",
            scores=scores,
            ep=args.ep,
            audits=audits,
            text=text,
            tokens=tokens,
            calls=[{str(k): v for k, v in row.items()} for row in calls],
            stable=stable,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def export_pair(args):
    """Export on the first card and run fresh dual-card workers while the memfds are open."""
    from tools.profiling.export_qwen35_hif8 import reference

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(cards) != 2 or not all(c.isdecimal() for c in cards) or len(set(map(int, cards))) != 2:
        raise ValueError("expose exactly two distinct cards")
    env = os.environ.copy()
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = cards[0]
    try:
        with reference(args.root) as root:
            for mode in ("tp", "ep"):
                status = subprocess.check_output(["npu-smi", "info", "-t", "proc-mem", "-i", cards[1]], text=True)
                if "No process in device" not in status:
                    raise RuntimeError("second card became busy")
                command = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "tools.profiling.verify_hif8_parallel",
                    str(args.root),
                    str(args.output) + f"-{mode}.json",
                    "--reference",
                    str(root),
                ]
                if mode == "ep":
                    command.append("--ep")
                subprocess.run(command, check=True, env=env)
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = env["ASCEND_RT_VISIBLE_DEVICES"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ep", action="store_true")
    p.add_argument("--trace-mc2", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, help="ModelSlim reference produced by export_qwen35_hif8")
    group.add_argument(
        "--export-pair", action="store_true", help="Run both offline modes with output as filename prefix"
    )
    args = p.parse_args()
    if args.export_pair:
        if args.ep or args.trace_mc2:
            p.error("--export-pair runs both modes without tracing")
        export_pair(args)
        sys.exit(0)
    result = run(args)
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    print("PASS", args.output)
