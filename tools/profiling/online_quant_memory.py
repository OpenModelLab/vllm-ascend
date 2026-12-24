"""Audit Qwen3-8B BF16 -> MXFP8 or HiFloat8 cold loads. Run with one visible A5.

    PYTHONPATH=. python -m tools.profiling.online_quant_memory /path/to/Qwen3-8B --output trace.json
    PYTHONPATH=. python -m tools.profiling.online_quant_memory /path/to/Qwen3-8B --output control.json --control

The control measures peak memory without recording allocation history.
"""

import argparse
import json
import os
from pathlib import Path

# (local K, output rows per source shard) for TP=1.
PROJECTIONS = {
    "self_attn.qkv_proj": (4096, {"q": 4096, "k": 1024, "v": 1024}),
    "self_attn.o_proj": (4096, {None: 4096}),
    "mlp.gate_up_proj": (4096, {0: 12288, 1: 12288}),
    "mlp.down_proj": (12288, {None: 4096}),
}


def expected_bf16() -> dict[str, int]:
    """Only vocabulary and normalization parameters stay in BF16."""
    params = {
        "model.embed_tokens.weight": 151936 * 4096 * 2,
        "lm_head.weight": 151936 * 4096 * 2,
        "model.norm.weight": 4096 * 2,
    }
    for i in range(36):
        for name in ("input_layernorm", "post_attention_layernorm"):
            params[f"model.layers.{i}.{name}.weight"] = 4096 * 2
        for name in ("q_norm", "k_norm"):
            params[f"model.layers.{i}.self_attn.{name}.weight"] = 128 * 2
    return params


def match_allocations(units: dict, events: list) -> None:
    """Pair tagged addresses with free_completed in allocator order, including address reuse."""
    active = {}
    # One expert layer materializes both w13 and w2 under the same tag.
    by_storage = {(u.get("layer", name), u["address"]): name for name, u in units.items()}
    if len(by_storage) != len(units):
        raise ValueError("Ambiguous storage in the same layer")
    for index, event in enumerate(events):
        action = event["action"]
        addr = event.get("addr")
        if action == "alloc":
            tag = event.get("user_metadata", "")
            if addr in active:
                raise ValueError("Storage reused before free_completed")
            if not tag.startswith("online:"):
                continue
            name = by_storage.get((tag.removeprefix("online:"), addr))
            if name is None:
                continue
            unit = units[name]
            if "alloc" in unit or event["size"] < unit["size"]:
                raise ValueError(f"{name}: invalid allocator trace")
            active[addr] = unit
            unit.update(alloc=index, block_bytes=event["size"], stream=event["stream"])
        elif action == "free_completed" and addr in active:
            active.pop(addr)["free"] = index


def summarize(units: dict) -> dict:
    """Sweep real lifetimes. Two small units can overlap below the largest unit's byte limit."""
    events = []
    for name, unit in units.items():
        if "alloc" not in unit or "free" not in unit or unit["alloc"] >= unit["free"]:
            raise ValueError(f"{name}: missing or invalid BF16 allocation lifetime")
        events.extend([(unit["alloc"], name, True), (unit["free"], name, False)])
    if not events or len({e[0] for e in events}) != len(events):
        raise ValueError("Missing or ambiguous trace events")
    live = set()
    peak_count = peak_bytes = peak_blocks = 0
    overlap = None
    for _, name, start in sorted(events):
        if start:
            live.add(name)
            peak_count = max(peak_count, len(live))
            peak_bytes = max(peak_bytes, sum(units[n]["size"] for n in live))
            peak_blocks = max(peak_blocks, sum(units[n]["block_bytes"] for n in live))
            if len(live) > 1 and overlap is None:
                overlap = sorted(live)
        else:
            live.remove(name)
    return dict(
        peak_sources=peak_count, peak_source_bytes=peak_bytes, peak_allocator_bytes=peak_blocks, first_overlap=overlap
    )


def validate(report: dict) -> None:
    expected = {f"model.layers.{i}.{key}": value for i in range(36) for key, value in PROJECTIONS.items()}
    if set(report["converted"]) != expected.keys():
        raise ValueError("Expected all 144 quantized projections")
    retained = expected_bf16()
    for name in report.get("hif8", []):
        retained[name + ".weight_offset"] = 2 * sum(expected[name][1].values())
    if report["bf16"] != retained:
        raise ValueError("Retained BF16 parameters differ from expected Qwen3-8B parameters")
    if report["control"]:
        return
    units = report["units"]
    if units.keys() != expected.keys():
        raise ValueError("Incomplete layerwise coverage")
    for name, (k, rows) in expected.items():
        unit = units[name]
        n = sum(rows.values())
        if unit["shape"] != [n, k] or unit["size"] != n * k * 2 or "conversion" not in unit:
            raise ValueError(f"{name}: unexpected shape, storage or missing conversion")
        shards = unit["shards"]
        if len(shards) != len(rows) or {s[0]: s[3] for s in shards} != {i: r * k for i, r in rows.items()}:
            raise ValueError(f"{name}: invalid source fragments")
        if any(s[1:3] != ["cpu", "torch.bfloat16"] for s in shards):
            raise ValueError(f"{name}: device buffering or unexpected dtype")
    summary = summarize(units)
    report["summary"] = summary
    summary["source_shards"] = sum(len(u["shards"]) for u in units.values())
    summary["pending_reads"] = [name for name, u in units.items() if not u["prior_read_done"]]
    if summary["peak_sources"] != 1:
        raise ValueError(f"Overlapping sources: {summary['first_overlap']}")
    if summary["pending_reads"]:
        raise ValueError(f"Prior quantization still in flight before {summary['pending_reads'][0]}")


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--hif8", action="store_true", help="Use HiF8 instead of MXFP8")
    parser.add_argument("--ordered", action="store_true", help="Use the strict Ascend online checkpoint loader")
    parser.add_argument("--bf16", action="store_true", help="Time the original unquantized model as a control")
    args = parser.parse_args()
    if args.bf16 and (args.hif8 or args.ordered or not args.control):
        parser.error("--bf16 requires --control and the default loader")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    worker = "LoadPeakWorker" if args.control else "LayerwiseTraceWorker"
    # Keep trace replay and unit tests independent of the accelerator runtime.
    from vllm import LLM, SamplingParams

    recipe = {"weight": "hif8_per_channel_static", "activation": "hif8_per_tensor_dynamic"} if args.hif8 else "mxfp8"
    llm = LLM(
        model=args.model,
        load_format="ascend_online" if args.ordered else "auto",
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        quantization_config=None if args.bf16 else {"linear": recipe},
        worker_cls="tools.profiling.online_quant_worker." + worker,
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        kv_cache_memory_bytes=512 * 1024 * 1024,
        gpu_memory_utilization=0.35,
        seed=42,
    )
    report = {}
    try:
        report = json.loads(llm.collective_rpc("online_load_report")[0])
        report.update(visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), model=args.model, control=args.control)
        if args.ordered:
            if report["loader"] != "AscendOnlineLoader":
                raise RuntimeError("Ordered loader was not selected")
            if not args.control:
                expected = [
                    f"model.layers.{i}.{p}"
                    for i in range(36)
                    for p in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
                ]
                if list(report["units"]) != expected:
                    raise RuntimeError("Incorrect materialization order")
        if args.bf16:
            expected_bf = expected_bf16()
            for i in range(36):
                for key, (k, rows) in PROJECTIONS.items():
                    expected_bf[f"model.layers.{i}.{key}.weight"] = 2 * k * sum(rows.values())
            if report["converted"] or report["bf16"] != expected_bf:
                raise ValueError("Unexpected BF16 baseline")
            report["baseline"] = "bf16"
        else:
            if len(report["hif8"]) != (144 if args.hif8 else 0):
                raise ValueError("Unexpected HiF8 layer coverage")
            validate(report)
        prompt = llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": "What is the capital of France? Respond with just the city name."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        text = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)[0].outputs[0].text
        report["generated"] = text
        if "Paris" not in text:
            raise RuntimeError(f"Unexpected generation: {text!r}")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print({k: v for k, v in report.items() if k not in {"units", "bf16", "converted"}})
    print("PASS", args.output)


if __name__ == "__main__":
    main()
