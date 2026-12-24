"""Audit default, explicit and native Qwen3.5 block FP8 execution on one Ascend 950."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def source_inventory(root):
    """Independent counts for Qwen3.5 language layers, without loading tensors."""
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((root / "config.json").read_text())["quantization_config"]
    assert config["weight_block_size"] == [128, 128] and config["activation_scheme"] == "dynamic"
    header = {}
    for shard in sorted(set(weight_map.values())):
        with (root / shard).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header length in {shard}")
            for key, item in json.loads(f.read(size)).items():
                if key.startswith("model.language_model.layers."):
                    assert weight_map[key] == shard and key not in header, key
                    header[key] = item
    fp8 = {k for k, v in header.items() if v["dtype"] == "F8_E4M3"}
    assert fp8 and fp8 == {k.removesuffix("_scale_inv") for k in header if k.endswith(".weight_scale_inv")}
    elements = Counter()
    scale_types = Counter()
    packed = {
        "q_proj": "qkv_proj",
        "k_proj": "qkv_proj",
        "v_proj": "qkv_proj",
        "gate_proj": "gate_up_proj",
        "up_proj": "gate_up_proj",
        "in_proj_qkv": "in_proj_qkvz",
        "in_proj_z": "in_proj_qkvz",
    }
    for key in fp8:
        n, k = header[key]["shape"]
        scale = header[key + "_scale_inv"]
        # Qwen3.5 serializes BF16 scales. The checkpoint loader casts these
        # into the scheme's FP32 scale_inv parameters before processing.
        assert scale["dtype"] in ("BF16", "F32") and scale["shape"] == [math.ceil(n / 128), math.ceil(k / 128)], key
        scale_types[scale["dtype"]] += 1
        path = key.replace("model.language_model.", "language_model.model.", 1).removesuffix(".weight")
        if ".experts." in path:
            name = path.split(".experts.")[0] + ".experts"
        else:
            parent, leaf = path.rsplit(".", 1)
            name = parent + "." + packed.get(leaf, leaf)
        elements[name] += n * k
    return {"elements": dict(sorted(elements.items())), "pairs": len(fp8), "scale_types": dict(scale_types)}


def validate(result, reference=None):
    mode = result["mode"]
    rows = result["rows"]
    kinds = {v["kind"] for v in rows.values()}
    assert kinds == {"linear", "moe"}
    floating = set()
    if mode == "mixed":
        floating = {k.removesuffix("in_proj_qkvz") + "in_proj_ba" for k in rows if k.endswith("in_proj_qkvz")}
        assert floating
    assert set(result["online"]) == floating
    assert {k: v["source"] for k, v in rows.items()} == result["inventory"]["elements"]
    expected = set()
    for name, r in rows.items():
        assert r["native"] == (mode == "native"), name
        assert r["mx"] == (mode != "native"), name
        assert r["source"] > 0 and r["converted"] == (r["source"] if r["mx"] else 0), name
        if r["mx"]:
            stems = (
                [name + ".weight"]
                if r["kind"] == "linear"
                else [name + ".routed_experts." + key for key in ("w13_weight", "w2_weight")]
            )
            for stem in stems:
                for suffix, dtype in [("", "torch.float8_e4m3fn"), ("_scale", "torch.uint8")]:
                    key = stem + suffix
                    expected.add(key)
                    assert result["digests"][key][0] == dtype, key
    assert expected == {k for k in result["digests"] if not k.endswith("_scale_inv")}
    if mode in ("explicit", "mixed"):
        assert result["targets"].keys() == rows.keys() | floating
        for name, selection in result["targets"].items():
            if name in floating:
                assert selection[0] == "linear"
                continue
            assert selection[0] == "existing_repack" and rows[name]["mx"], name
        assert reference and reference["mode"] == "default"
        for key in ("model", "inventory", "rows", "digests"):
            assert result[key] == reference[key], key
        if not floating:
            assert result["tokens"] == reference["tokens"]
    else:
        assert not result["targets"]
    assert len(result["tokens"]) == 4 and all(result["tokens"])


def main():
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mode", choices=["default", "explicit", "native", "mixed"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--ordered", action="store_true", help="Use the strict index and scale preflight")
    args = parser.parse_args()
    inventory = source_inventory(Path(args.model))
    kwargs = {}
    if args.ordered:
        if args.mode not in ("explicit", "mixed"):
            parser.error("--ordered requires an explicit online recipe")
        kwargs["load_format"] = "ascend_online"
    if args.mode in ("explicit", "mixed"):
        if args.reference is None:
            parser.error("explicit and mixed require --reference with default results")
        ignore = ["visual.*", "*.gate", "*.shared_expert_gate", "*.conv1d"]
        if args.mode == "explicit":
            ignore.extend(["*.in_proj_ba", "*.in_proj_a", "*.in_proj_b"])
        kwargs["quantization_config"] = {
            "linear": "mxfp8",
            "moe": "mxfp8",
            "ignore": ignore,
        }
    if args.mode == "native":
        kwargs["additional_config"] = {"fp8_mode": "native"}
    llm = LLM(
        model=args.model,
        language_model_only=True,
        dtype="bfloat16",
        seed=42,
        enforce_eager=True,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.92,
        worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker",
        **kwargs,
    )
    try:
        verify(llm, args, inventory, SamplingParams)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def verify(llm, args, inventory, SamplingParams):
    result = json.loads(llm.collective_rpc("block_audit")[0])
    result["ordered"] = args.ordered
    if args.ordered:
        assert (result["ordered_keys"], result["ordered_pairs"]) == (64196, 31745)
    result["inventory"] = inventory
    print(
        "AUDIT",
        Counter(r["kind"] for r in result["rows"].values()),
        len(result["digests"]),
        len(result["targets"]),
        result["online"][:5],
    )
    prompts = [
        llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q in ["What is the capital of France?", "17 + 25 = ?", "中国的首都是哪里？", "Explain binary trees."]
    ]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)
    result.update(
        mode=args.mode,
        model=args.model,
        tokens=[list(o.outputs[0].token_ids) for o in outputs],
        text=[o.outputs[0].text for o in outputs],
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    validate(result, json.loads(args.reference.read_text()) if args.reference else None)
    print("PASS", args.output, result["text"])


if __name__ == "__main__":
    main()
