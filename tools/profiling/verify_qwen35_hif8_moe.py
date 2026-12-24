# SPDX-License-Identifier: Apache-2.0
"""Audit Qwen3.5-35B-A3B HiFloat8 experts, with optional independent reference conversion."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.profiling.mxfp8_audit import MxAudit
from tools.profiling.verify_qwen3_hif8 import SPEC
from tools.profiling.verify_qwen3_int8 import check_generation


class ExpertAudit(MxAudit):
    def inspect_hif8(self, root, reference):
        import torch
        import torch_npu
        from safetensors import safe_open

        from vllm_ascend.quantization.methods.online.hif8_linear import AscendOnlineHiF8LinearMethod
        from vllm_ascend.quantization.methods.online.hif8_moe import AscendOnlineHiF8MoEMethod

        model = self.model_runner.model
        root = Path(root)
        mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        rows = []
        self.mx_ptrs = {}
        for i in range(40):
            base = f"language_model.model.layers.{i}.mlp."
            prefix = base + "experts.routed_experts"
            layer = model.get_submodule(prefix)
            assert isinstance(layer.quant_method, AscendOnlineHiF8MoEMethod)
            assert layer.num_experts == 256
            for p in ("gate_up_proj", "down_proj"):
                shared = model.get_submodule(base + "shared_expert." + p)
                assert isinstance(shared.quant_method, AscendOnlineHiF8LinearMethod)
            for key, proj in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                weight = getattr(layer, key)
                scale = getattr(layer, key + "_scale")
                offset = getattr(layer, key + "_offset")
                assert weight.dtype == torch.uint8 and scale.dtype == torch.float32
                assert weight.is_contiguous() and int(torch_npu.get_npu_format(weight)) in (0, 2)
                assert list(scale.shape) == [256, weight.shape[-1]]
                assert (
                    offset.dtype == torch.bfloat16 and offset.shape == scale.shape and not offset.count_nonzero().item()
                )
                assert torch.isfinite(scale).all() and (scale > 0).all()
                assert weight.device.type == scale.device.type == "npu"
                assert list(weight.shape) == ([256, 2048, 1024] if key == "w13_weight" else [256, 512, 2048])
                row = dict(
                    layer=i,
                    key=key,
                    elements=weight.numel(),
                    scales=scale.numel(),
                    experts=256,
                    shape=list(weight.shape),
                )
                self.mx_ptrs[(prefix, key)] = (weight.data_ptr(), scale.data_ptr())
                if reference:
                    name = f"model.language_model.layers.{i}.mlp.experts.{proj}"
                    path = (root / mapping[name]).resolve()
                    assert path.parent == root.resolve()
                    digest = hashlib.sha256()
                    with safe_open(path, framework="pt", device="cpu") as f:
                        source = f.get_slice(name)
                        for start in range(0, 256, 8):
                            part = slice(start, start + 8)
                            raw = source[part]
                            assert raw.dtype == torch.bfloat16
                            w = raw.float()
                            lo, hi = torch.aminmax(w, dim=-1)
                            s = torch.maximum(-lo, hi).clamp_min(1e-12) / 16
                            expected = torch_npu.npu_dtype_cast((w / s[..., None]).bfloat16().npu(), torch_npu.hifloat8)
                            actual = weight[part].transpose(-1, -2).contiguous().cpu()
                            torch.testing.assert_close(scale[part].cpu(), s, atol=0, rtol=0)
                            torch.testing.assert_close(actual, expected.cpu(), atol=0, rtol=0)
                            digest.update(actual.numpy())
                    row.update(sha256=digest.hexdigest(), reference_exact=True)
                rows.append(row)
            print("AUDIT expert", i, flush=True)
        return json.dumps(
            dict(
                rows=rows,
                total=sum(p.nbytes for p in model.parameters()),
                linear=sum(
                    isinstance(getattr(m, "quant_method", None), AscendOnlineHiF8LinearMethod) for m in model.modules()
                ),
                graph_mode=str(self.vllm_config.compilation_config.cudagraph_mode),
            )
        )

    def check_expert_pointers(self):
        for (name, key), pair in self.mx_ptrs.items():
            layer = self.model_runner.model.get_submodule(name)
            assert (getattr(layer, key).data_ptr(), getattr(layer, key + "_scale").data_ptr()) == pair
        return len(self.mx_ptrs)


def main():
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--exact-batches", action="store_true", help="Capture batch 3 as well as 1, 2 and 4")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--block", action="store_true", help="Audit an E4M3 checkpoint instead of BF16")
    p.add_argument("--trace", action="store_true", help="Check allocator lifetimes for every BF16 source unit")
    args = p.parse_args()
    if args.exact_batches and not args.graph:
        p.error("--exact-batches requires --graph")
    sizes = [1, 2, 3, 4] if args.exact_batches else [1, 2, 4]
    kwargs = {"worker_cls": "tools.profiling.online_quant_worker.LayerwiseTraceWorker"} if args.trace else {}
    if args.block:
        if args.trace:
            p.error("--trace expects BF16 sources")
        kwargs["worker_cls"] = "tools.profiling.verify_block_hif8.BlockHiF8Worker"
    config = dict(linear=SPEC, moe=SPEC, ignore=["visual.*"])
    llm = LLM(
        model=str(args.root),
        language_model_only=True,
        quantization_config=config,
        load_format="ascend_online",
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        enforce_eager=not args.graph,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": sizes}
        if args.graph
        else {},
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        worker_extension_cls="tools.profiling.verify_qwen35_hif8_moe.ExpertAudit",
        **kwargs,
    )
    try:
        if args.graph:
            llm.collective_rpc("mx_trace_start")
        answers = [check_generation(llm) for _ in range(3 if args.block else 1)]
        text = answers[0]
        short_calls = llm.collective_rpc("mx_trace_stop")[0] if args.graph else {}
        if args.exact_batches:
            assert 3 in short_calls or "3" in short_calls, short_calls
        print("AUDIT short", answers, short_calls, flush=True)
        print("GENERATED", text, flush=True)
        result = json.loads(
            llm.collective_rpc("inspect_hif8", args=(str(args.root), args.reference and not args.block))[0]
        )
        if args.block:
            result["block"] = json.loads(
                llm.collective_rpc("check_block_sources", args=(str(args.root), args.reference))[0]
            )
        if args.trace:
            from tools.profiling.verify_qwen35_mxfp8_moe import summarize_trace

            report = json.loads(llm.collective_rpc("online_load_report")[0])
            assert report["loader"] == "AscendOnlineLoader"
            assert len(report["hif8"]) == result["linear"] == 190
            assert not any(name.endswith(("w13_weight", "w2_weight")) for name in report["bf16"])
            assert report["trace_length"] < 500000
            summary = summarize_trace(report, result["linear"])
            assert summary["peak_sources"] == 2 and summary["peak_source_bytes"] == 1536 * 1024**2
            assert len(report["units"]) == 270
            for unit in report["units"].values():
                assert sum(s[3] for s in unit["shards"]) * 2 == unit["size"]
            result.update(report=report, summary=summary)
            print("AUDIT lifetimes", summary, report["after"], flush=True)
        if args.graph:
            assert result["graph_mode"] == "FULL_DECODE_ONLY"
            llm.collective_rpc("mx_trace_start")
        ids = []
        for prompt in (
            "Explain why ice floats on water.",
            "请列举三个常见的编程语言。",
            "What is the derivative of x squared?",
            "Write Python code to reverse a list.",
        ):
            out = llm.generate([prompt], SamplingParams(temperature=0, ignore_eos=True, max_tokens=32), use_tqdm=False)[
                0
            ]
            ids.append(list(out.outputs[0].token_ids))
        calls = llm.collective_rpc("mx_trace_stop")[0] if args.graph else {}
        assert not args.graph or sum(calls.values()) >= 124
        assert all(len(row) == 32 for row in ids)
        stable = llm.collective_rpc("check_expert_pointers")[0]
        assert stable == 80
        result.update(text=text, tokens=ids, calls=calls, stable=stable)
        result.update(answers=answers, short_calls=short_calls, capture_sizes=sizes if args.graph else [])
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    print("PASS", args.output, text, result["linear"], stable, calls)


if __name__ == "__main__":
    main()
