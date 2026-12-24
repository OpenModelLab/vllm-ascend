"""Read back INT8 experts from a TP1 Qwen3.5 engine and verify against BF16 files."""

import argparse
import json
from pathlib import Path

from tools.profiling.verify_qwen3_int8 import RECIPE


class ExpertWeights:
    def check_int8_experts(self, root):
        import torch
        import torch_npu
        from safetensors import safe_open

        from tools.profiling.verify_qwen35_int8_moe import check_reference
        from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
        from vllm_ascend.quantization.methods.online.int8_moe import AscendOnlineInt8MoEMethod

        model = self.model_runner.model
        root = Path(root)
        manifest = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

        def read(key):
            path = (root / manifest[key]).resolve()
            assert path.parent == root.resolve()
            with safe_open(path, framework="pt", device="cpu") as f:
                return f.get_tensor(key)

        def unpack(weight):
            t = weight.detach()
            assert t.dtype == torch.int8
            if torch_npu.get_npu_format(t) not in (0, 2):
                t = torch_npu.npu_format_cast(t, 2)
            return t.cpu().transpose(-2, -1)

        rows = []
        for i in range(40):
            prefix = f"language_model.model.layers.{i}.mlp."
            src = f"model.language_model.layers.{i}.mlp."
            layer = model.get_submodule(prefix + "experts.routed_experts")
            assert isinstance(layer.quant_method, AscendOnlineInt8MoEMethod)
            assert layer.num_experts == 256
            elements = 0
            scales = 0
            for key, projection in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                full = read(src + "experts." + projection)
                q = unpack(getattr(layer, key))
                s = getattr(layer, key + "_scale").detach().cpu().unsqueeze(-1)
                assert not getattr(layer, key + "_offset").count_nonzero().item()
                if key == "w13_weight":
                    torch.testing.assert_close(layer.w13_weight_scale_fp32.cpu(), s.squeeze(-1).float(), atol=0, rtol=0)
                for first in range(0, 256, 4):
                    sl = slice(first, first + 4)
                    check_reference(full[sl], q[sl], s[sl])
                elements += q.numel()
                scales += s.numel()
                del full, q, s
            shared = 0
            for key, parts in (("gate_up_proj", ["gate_proj", "up_proj"]), ("down_proj", ["down_proj"])):
                proj = model.get_submodule(prefix + "shared_expert." + key)
                assert isinstance(proj.quant_method, AscendOnlineInt8LinearMethod)
                full = torch.cat([read(src + "shared_expert." + p + ".weight") for p in parts])
                q = unpack(proj.weight)
                check_reference(full, q, proj.weight_scale.detach().cpu().reshape(-1, 1))
                shared += q.numel()
            rows.append(
                dict(layer=i, experts=layer.num_experts, elements=elements, scales=scales, shared_elements=shared)
            )
            print("INT8_EXPERT_LAYER", i, flush=True)
        return json.dumps(rows)


def main():
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = dict(RECIPE, moe=RECIPE["linear"], ignore=["visual.*"])
    llm = LLM(
        model=str(args.model),
        quantization_config=config,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        enforce_eager=True,
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        worker_extension_cls="tools.profiling.verify_qwen35_int8_npu.ExpertWeights",
    )
    qs = [
        "What is the capital of France? Only the city name.",
        "17+25=? Only the number.",
        "中国的首都是哪里？只回答城市名。",
    ]
    prompts = [
        llm.get_tokenizer().apply_chat_template(
            [dict(role="user", content=q)], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q in qs
    ]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=24), use_tqdm=False)
    text = [o.outputs[0].text for o in outputs]
    print("GENERATED", text, flush=True)
    rows = json.loads(llm.collective_rpc("check_int8_experts", args=(str(args.model),))[0])
    args.output.write_text(json.dumps({"rows": rows, "text": text}, ensure_ascii=False), encoding="utf8")
    assert all(s in t for s, t in zip(["Paris", "42", "北京"], text, strict=True)), text
    print("PASS", args.output, len(rows), text)


if __name__ == "__main__":
    main()
