"""Check Qwen3.5-35B-A3B expert layouts and generated tokens with TP or EP on A5."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.profiling.mxfp8_audit import MxAudit


def expert_ids(layer):
    if not layer.use_ep:
        return list(range(256))
    mapping = layer.expert_map.cpu().tolist()
    local = sorted((slot, global_id) for global_id, slot in enumerate(mapping) if slot >= 0)
    if [slot for slot, _ in local] != list(range(layer.local_num_experts)):
        raise ValueError("Invalid local expert mapping")
    return [global_id for _, global_id in local]


def select_shard(source, ids, projection, rank, size):
    # Checkpoint w13 is [gate ; up]. Each rank gets a slice of both halves.
    # Keep contiguous expert ranges as views of the memory-mapped checkpoint.
    local = source[ids[0] : ids[-1] + 1] if ids == list(range(ids[0], ids[-1] + 1)) else source[ids]
    if size == 1:
        return local
    if projection == "gate_up_proj":
        gate, up = local.chunk(2, dim=1)
        import torch

        return torch.cat([part.chunk(size, dim=1)[rank] for part in (gate, up)], dim=1)
    if projection != "down_proj":
        raise ValueError(f"Unknown expert projection {projection}")
    return local.chunk(size, dim=2)[rank].contiguous()


class ExpertAudit(MxAudit):
    def verify_expert_sources(self, root):
        """Read the original checkpoint independently from the model loader."""
        import torch
        import torch_npu
        from safetensors import safe_open

        root = Path(root)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        layers = dict(self.model_runner.model.named_modules())
        checked = 0
        for i in range(40):
            prefix = f"language_model.model.layers.{i}.mlp.experts"
            layer = layers[prefix + ".routed_experts"]
            ids = expert_ids(layer)
            config = layer.moe_config
            for name, projection in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                key = f"model.language_model.layers.{i}.mlp.experts.{projection}"
                path = (root / index[key]).resolve()
                if path.parent != root.resolve():
                    raise ValueError("Invalid shard path")
                weight = getattr(layer, name).detach()
                scale = getattr(layer, name + "_scale").detach()
                if torch_npu.get_npu_format(weight) not in (0, 2):
                    weight = torch_npu.npu_format_cast(weight, 2, customize_dtype=torch.float8_e4m3fn)
                with safe_open(path, framework="pt", device="cpu") as f:
                    source = f.get_tensor(key)
                    if len(source) != 256 or source.dtype != torch.bfloat16:
                        raise ValueError(f"Unexpected source {key}")
                    for start in range(0, len(ids), 32):
                        sl = slice(start, start + 32)
                        shard = select_shard(source, ids[sl], projection, config.tp_rank, config.tp_size)
                        q, s = torch_npu.npu_dynamic_mx_quant(shard.npu(), dst_type=torch.float8_e4m3fn, scale_alg=0)
                        if not torch.equal(q.view(torch.uint8), weight[sl].transpose(1, 2).view(torch.uint8)):
                            raise ValueError(f"Weight mismatch at {key}, experts {sl}")
                        if not torch.equal(s.view(torch.uint8), scale[sl].transpose(1, 2)):
                            raise ValueError(f"Scale mismatch at {key}, experts {sl}")
                        checked += len(q)
        return checked

    def inspect_experts(self):
        import torch

        rows = {}
        methods = Counter()
        model = self.model_runner.model
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if method is None:
                continue
            methods[type(method).__name__] += 1
            if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight"):
                continue
            attrs = {}
            for key in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
                weight = getattr(layer, key, None)
                if weight is not None:
                    attrs[key] = [list(weight.shape), str(weight.dtype), weight.nbytes]
            rows[name] = dict(
                method=type(method).__name__,
                attrs=attrs,
                ids=expert_ids(layer),
                tp_rank=layer.moe_config.tp_rank,
                ep_rank=layer.moe_config.ep_rank,
            )
        return json.dumps(
            dict(
                rows=rows,
                methods=methods,
                device=torch.npu.get_device_name(torch.npu.current_device()),
                allocated=torch.npu.memory_allocated(),
                peak=torch.npu.max_memory_allocated(),
                parameters=sum(p.nbytes for p in model.parameters()),
            )
        )


def validate_rank(result, audit):
    source = result["source"]
    expected = "AscendUnquantizedFusedMoEMethod" if source == "bf16" else "AscendOnlineFusedMoEMethod"
    linear = audit["methods"].get("AscendOnlineLinearMethod", 0)
    if linear != (190 if source == "mixed" else 0) or audit["methods"].get(expected) != 40:
        raise ValueError("Unexpected quantization dispatch")
    world = result.get("world", 1)
    ep = result.get("ep", False)
    n = 256 // world if ep else 256
    k = 512 if ep else 512 // world
    shapes = {"w13_weight": [n, 2048, 2 * k], "w2_weight": [n, k, 2048]}
    if source != "bf16":
        shapes.update(w13_weight_scale=[n, 32, 2 * k, 2], w2_weight_scale=[n, k // 64, 2048, 2])
    if len(audit["rows"]) != 40:
        raise ValueError("Missing experts")
    for i in range(40):
        row = audit["rows"][f"language_model.model.layers.{i}.mlp.experts.routed_experts"]
        if row["method"] != expected or row["attrs"].keys() != shapes.keys():
            raise ValueError(f"Unexpected layer {i}")
        for key, shape in shapes.items():
            actual, dtype, _ = row["attrs"][key]
            target = (
                "torch.bfloat16"
                if source == "bf16"
                else ("torch.uint8" if key.endswith("_scale") else "torch.float8_e4m3fn")
            )
            if actual != shape or dtype != target:
                raise ValueError(f"Invalid {key} at {i}")


def validate(result):
    audits = [result["audit"], *result.get("other_ranks", [])]
    for audit in audits:
        validate_rank(result, audit)
    world = result.get("world", 1)
    if len(audits) != world:
        raise ValueError("Missing worker report")
    if world > 1:
        for name in audits[0]["rows"]:
            rows = [audit["rows"][name] for audit in audits]
            if result["ep"]:
                if any(len(row["ids"]) != 256 // world for row in rows):
                    raise ValueError(f"Unexpected local expert count in {name}")
                if sorted(i for row in rows for i in row["ids"]) != list(range(256)):
                    raise ValueError(f"Missing or repeated expert in {name}")
            elif any(row["ids"] != list(range(256)) for row in rows):
                raise ValueError(f"Missing TP expert in {name}")
            key = "ep_rank" if result["ep"] else "tp_rank"
            if sorted(row[key] for row in rows) != list(range(world)):
                raise ValueError(f"Missing {key} at {name}")
    answers = result["answers"]
    if len(answers) != 4 or not all(a["tokens"] for a in answers):
        raise RuntimeError("Empty output")
    if [a["text"] for a in answers[:3]] != ["Paris", "42", "北京"]:
        raise RuntimeError("Unexpected short answers")
    if result["graph"] and any(result["replays"].get(str(n), 0) < 1 for n in (1, 2, 4)):
        raise RuntimeError("Missing decode replay")


def summarize_trace(report, linear_count):
    from tools.profiling.online_quant_memory import summarize

    units = report["units"]
    summary = summarize(units)
    layers = {}
    for name, u in units.items():
        if "conversion" not in u or not u["shards"] or not u["prior_read_done"]:
            raise ValueError(f"Incomplete conversion or pending device read at {name}")
        if any(s[1:3] != ["cpu", "torch.bfloat16"] for s in u["shards"]):
            raise ValueError(f"Unexpected device staging at {name}")
        layer = layers.setdefault(u["layer"], {})
        layer[name] = u
    spans = {}
    experts = 0
    for name, params in layers.items():
        if set(params) == {name + ".w13_weight", name + ".w2_weight"}:
            experts += 1
        elif set(params) != {name}:
            raise ValueError(f"Missing expert projection at {name}")
        spans[name] = dict(
            alloc=min(x["alloc"] for x in params.values()),
            free=max(x["free"] for x in params.values()),
            size=sum(x["size"] for x in params.values()),
            block_bytes=sum(x["block_bytes"] for x in params.values()),
        )
    if experts != 40 or len(spans) != 40 + linear_count:
        raise ValueError("Missing MoE or Linear loading units")
    summary["peak_layers"] = summarize(spans)["peak_sources"]
    summary["expert_layers"] = experts
    if summary["peak_layers"] != 1 or summary["peak_source_bytes"] > 1536 * 1024**2:
        raise ValueError(f"Excess BF16 residency: {summary}")
    return summary


def run(args):
    from vllm import LLM, SamplingParams

    kwargs = {}
    if args.ordered:
        kwargs["load_format"] = "ascend_online"
    if args.trace:
        kwargs["worker_cls"] = "tools.profiling.online_quant_worker.LayerwiseTraceWorker"
    if args.source != "bf16":
        recipe = {"moe": "mxfp8"}
        if args.source == "mixed":
            # The vision tower is constructed even for language_model_only.
            # Its fc2 K shard splits a 32-element MX group at TP=2.
            recipe = {"moe": "mxfp8", "linear": "mxfp8", "ignore": ["visual.*"]}
        kwargs["quantization_config"] = recipe
    if args.graph:
        kwargs["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
    llm = LLM(
        model=args.model,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.ep,
        seed=42,
        enforce_eager=not args.graph,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.92,
        worker_extension_cls="tools.profiling.verify_qwen35_mxfp8_moe.ExpertAudit",
        **kwargs,
    )
    try:
        audit_model(llm, args, SamplingParams)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def audit_model(llm, args, SamplingParams):
    audits = list(map(json.loads, llm.collective_rpc("inspect_experts")))
    audit = audits[0]
    print("AUDIT", len(audit["rows"]), audit["methods"], audit["allocated"], audit["peak"], audit["parameters"])
    print("SAMPLE", next(iter(audit["rows"].items()), None))
    questions = [
        "What is the capital of France? Just the city name.",
        "请计算 17 + 25，只回答数字。",
        "中国的首都是哪里？只回答城市名。",
        "Explain what a binary tree is in a sentence.",
    ]
    prompts = [
        llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": x}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for x in questions
    ]
    if args.graph:
        llm.collective_rpc("mx_trace_start")
    counts = {}
    try:
        outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=48), use_tqdm=False)
        if args.graph:
            for n in (1, 2, 4):
                llm.generate(prompts[:n], SamplingParams(temperature=0, max_tokens=5, ignore_eos=True), use_tqdm=False)
    finally:
        if args.graph:
            workers = llm.collective_rpc("mx_trace_stop")
            counts = {str(n): min(row.get(n, row.get(str(n), 0)) for row in workers) for n in (1, 2, 4)}
            print("REPLAY", counts)
    answers = [dict(text=r.outputs[0].text.strip(), tokens=list(r.outputs[0].token_ids)) for r in outputs]
    print("ANSWERS", [r["text"] for r in answers])
    result = dict(
        source=args.source,
        graph=args.graph,
        audit=audit,
        other_ranks=audits[1:],
        world=args.tp,
        ep=args.ep,
        answers=answers,
        replays=counts,
    )
    validate(result)
    if args.trace:
        trace = json.loads(llm.collective_rpc("online_load_report")[0])
        if args.ordered and trace["loader"] != "AscendOnlineLoader":
            raise RuntimeError("Strict loader not active")
        args.output.with_suffix(".trace.json").write_text(json.dumps(trace), encoding="utf-8")
        result["summary"] = summarize_trace(trace, audit["methods"].get("AscendOnlineLinearMethod", 0))
        print("SUMMARY", result["summary"])
    if args.verify_sources:
        checked = llm.collective_rpc("verify_expert_sources", args=(args.model,))
        if checked != [40 * 256 * 2 // (args.tp if args.ep else 1)] * args.tp:
            raise RuntimeError(f"Only checked {checked} projections")
        print("CHECKED", checked)
        result["verified_projections"] = checked
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PASS", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--source", choices=["bf16", "moe", "mixed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--ordered", action="store_true", help="Use the strict Ascend online checkpoint loader")
    parser.add_argument("--tp", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--ep", action="store_true")
    args = parser.parse_args()
    if (args.ep and args.tp == 1) or (args.trace and args.tp != 1):
        parser.error("EP needs multiple ranks and source traces require TP=1")
    if (args.verify_sources or args.trace or args.ordered) and args.source == "bf16":
        parser.error("--verify-sources, --ordered and --trace need quantized experts")
    run(args)
