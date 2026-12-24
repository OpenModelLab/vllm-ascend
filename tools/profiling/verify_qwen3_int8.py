"""Check every Qwen3-8B Linear against a CPU reference, then verify TP1 NPU weights."""

import argparse
import hashlib
import json
from pathlib import Path

RECIPE = {"linear": {"weight": "int8_per_channel_static", "activation": "int8_per_token_dynamic"}}
PACKED = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}


def digest(t):
    import torch

    b = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(b).hexdigest()


def reference(root):
    import torch
    from safetensors import safe_open

    from vllm_ascend.quantization.methods.online.int8 import quantize_rows

    manifest = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((root / "config.json").read_text())
    assert config["num_hidden_layers"] == 36 and config["hidden_size"] == 4096

    def read(name):
        with safe_open(root / manifest[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    result = {}
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}."
        for packed, parts in PACKED.items():
            name = prefix + packed
            w = torch.cat([read(prefix + p + ".weight") for p in parts])
            q, s, zeros, tiny = quantize_rows(w, name)
            # Independent reference in the original output-row order. Use
            # separate extrema instead of absolute reduction and split at
            # different row boundaries from the production converter.
            for start in range(0, len(w), 301):
                part = slice(start, start + 301)
                f = w[part].float()
                low, high = torch.aminmax(f, dim=1, keepdim=True)
                scale = (torch.maximum(-low, high) / 127).bfloat16()
                denom = scale.float().masked_fill(scale == 0, 1)
                expected = (f / denom).round().clamp(-127, 127).masked_fill(scale == 0, 0).to(torch.int8)
                torch.testing.assert_close(s[part], scale, rtol=0, atol=0)
                torch.testing.assert_close(q[part], expected)
            result[name] = dict(
                shape=list(w.shape), weight=digest(q), scale=digest(s), zero_rows=zeros, underflow_rows=tiny
            )
            del w, q, s
        print("AUDIT", i + 1, len(result), flush=True)
    return result


class Int8Audit:
    def inspect_int8(self):
        import torch

        from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod

        model = self.model_runner.model
        result = {}
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, AscendOnlineInt8LinearMethod):
                continue
            w = layer.weight.data.cpu().T
            scale = layer.weight_scale.data.cpu()
            assert w.dtype == torch.int8 and scale.dtype == torch.bfloat16 and scale.shape == (w.shape[0],)
            assert layer.weight_offset.count_nonzero().item() == 0
            torch.testing.assert_close(layer.weight_scale_fp32.cpu(), scale.float(), atol=0, rtol=0)
            result[name] = dict(
                shape=list(w.shape),
                weight=digest(w),
                scale=digest(scale),
                zero_rows=method.zero_rows,
                underflow_rows=method.underflow_rows,
            )
        for key in ("model.embed_tokens", "lm_head"):
            assert model.get_submodule(key).weight.dtype == torch.bfloat16
        return json.dumps(result)


def run(model, expected):
    from vllm import LLM

    llm = LLM(
        model=str(model),
        quantization_config=RECIPE,
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=4,
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=1024**3,
        seed=42,
        worker_extension_cls="tools.profiling.verify_qwen3_int8.Int8Audit",
    )
    try:
        rows = json.loads(llm.collective_rpc("inspect_int8")[0])
        text = check_generation(llm)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    assert len(rows) == 144 and rows.keys() == expected.keys()
    for key, value in rows.items():
        assert value == expected[key], key
    return dict(rows=rows, text=text)


def check_generation(llm, *, serial=False):
    from vllm import SamplingParams

    questions = [
        "What is the capital of France? Only the city name.",
        "17+25=? Only the number.",
        "中国的首都是哪里？只回答城市名。",
    ]
    prompts = [
        llm.get_tokenizer().apply_chat_template(
            [dict(role="user", content=q)], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q in questions
    ]
    batches = [[prompt] for prompt in prompts] if serial else [prompts]
    outputs = [
        output
        for batch in batches
        for output in llm.generate(batch, SamplingParams(temperature=0, max_tokens=24), use_tqdm=False)
    ]
    text = [o.outputs[0].text for o in outputs]
    assert all(s in t for s, t in zip(["Paris", "42", "北京"], text, strict=True)), text
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Run NPU verification against an existing CPU reference")
    args = parser.parse_args()
    if args.reference:
        result = run(args.model, json.loads(args.reference.read_text())["rows"])
    else:
        result = {"rows": reference(args.model)}
    assert len(result["rows"]) == 144
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    print("PASS", args.output, result.get("text", []))


if __name__ == "__main__":
    main()
