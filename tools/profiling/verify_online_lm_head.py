# SPDX-License-Identifier: Apache-2.0
"""Check an untied Qwen output head against BF16 and a same-recipe offline layer."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.verify_qwen3_int8 import RECIPE, check_generation


def fingerprint(tensor):
    import torch

    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def validate_gather(results):
    ranks = sorted(results, key=lambda r: r["rank"])
    if len(ranks) != 2 or [r["rank"] for r in ranks] != [0, 1]:
        raise ValueError("expected both TP ranks")
    first, second = ranks
    for key in (
        "scheme",
        "name",
        "vocab",
        "partition",
        "graph",
        "replays",
        "generation_rows",
        "generation_calls",
        "hidden",
    ):
        if first[key] != second[key]:
            raise ValueError(f"inconsistent TP {key}")
    n = first["vocab"]
    width = first["partition"]
    if not width < n <= 2 * width or [r["span"] for r in ranks] != [[0, width], [width, n]]:
        raise ValueError("wrong vocabulary partition")
    count = first["generation_calls"]
    if not count or len(first["hidden"]) != count or not first["generation_rows"]:
        raise ValueError("missing output projection")
    for r in ranks:
        if (
            len(r["local"]) != count
            or len(r["gathered"]) != count
            or r["generation_logits"] != (r["span"][1] - r["span"][0]) * r["generation_rows"]
            or r["offline_max_error"] != 0
        ):
            raise ValueError("incomplete local logits")
    for i in range(count):
        expected = [r["local"][i] for r in ranks]
        if first["gathered"][i] != expected or second["gathered"][i] not in (None, expected):
            raise ValueError(f"incorrect TP gather at call {i}")
    return sum(r["generation_logits"] for r in ranks)


class AuditHead:
    def start_head_audit(self, graph):
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from tools.profiling.mxfp8_audit import MxAudit

        heads = [m for m in self.model_runner.model.modules() if isinstance(m, ParallelLMHead)]
        assert len(heads) == 1
        head = heads[0]
        self.head_samples = []
        self.head_pointers = (head.weight.data_ptr(), head.weight_scale.data_ptr())
        if graph:
            MxAudit.mx_trace_start(self)

        # Decode graph replay and the output projection are distinct operations.
        # Capture the actual input and result of each head call, before sampling.
        original = head.quant_method.apply

        def trace(layer, x, bias=None):
            assert layer is head and bias is None and x.ndim == 2
            result = original(layer, x, bias)
            self.head_samples.append((x.detach().clone(), result.detach().clone()))
            return result

        self.audited_head = head
        head.quant_method.apply = trace
        if head.tp_size == 2:
            from vllm.model_executor.layers.logits_processor import LogitsProcessor

            processors = [m for m in self.model_runner.model.modules() if isinstance(m, LogitsProcessor)]
            if len(processors) != 1:
                raise ValueError("expected a single main logits processor")
            processor = self.audited_logits = processors[0]
            project = processor._get_logits
            self.gathered_logits = []

            def capture(*args, **kwargs):
                result = project(*args, **kwargs)
                self.gathered_logits.append(None if result is None else result.detach().clone())
                return result

            processor._get_logits = capture

    def inspect_head(self, root, scheme, graph):
        from vllm.config import set_current_vllm_config

        from tools.profiling.mxfp8_audit import MxAudit

        head = self.audited_head
        del head.quant_method.apply
        del self.audited_head
        if head.tp_size == 2:
            del self.audited_logits._get_logits
            del self.audited_logits
        calls = MxAudit.mx_trace_stop(self) if graph else {}
        assert (head.weight.data_ptr(), head.weight_scale.data_ptr()) == self.head_pointers
        if graph:
            assert str(self.vllm_config.compilation_config.cudagraph_mode) == "FULL_DECODE_ONLY"
            assert sum(calls.values()) > 0
        samples = self.head_samples
        del self.head_samples
        with set_current_vllm_config(self.vllm_config):
            data = audit_head(self.model_runner.model, root, scheme, samples)
        if head.tp_size == 2:
            width = head.num_embeddings_per_partition
            n = head.org_vocab_size
            data["hidden"] = [fingerprint(x) for x, _ in samples]
            data["local"] = [fingerprint(y[:, : head.num_org_embeddings_per_partition].float()) for _, y in samples]
            data["gathered"] = []
            for (hidden, _), scores in zip(samples, self.gathered_logits, strict=True):
                if scores is None:
                    data["gathered"].append(None)
                    continue
                if scores.shape != (len(hidden), n):
                    raise ValueError("wrong vocabulary after gather")
                data["gathered"].append([fingerprint(part.float()) for part in scores.split(width, dim=1)])
            del self.gathered_logits
        data.update(graph=graph, replays=calls)
        return json.dumps(data)


def audit_head(model, root, scheme, samples):
    import torch
    import torch_npu
    from safetensors import safe_open
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from vllm_ascend.quantization.methods.online.lm_head import (
        AscendOnlineInt8LMHeadMethod,
        AscendOnlineMXFP8LMHeadMethod,
    )
    from vllm_ascend.quantization.methods.w8a8.fp8_block import _mx_quantize
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    path = (root / index["lm_head.weight"]).resolve()
    assert path.parent == root.resolve()
    with safe_open(path, framework="pt", device="cpu") as f:
        src = f.get_tensor("lm_head.weight")
    assert src.dtype == torch.bfloat16
    heads = [(n, m) for n, m in model.named_modules() if isinstance(m, ParallelLMHead)]
    assert len(heads) == 1
    name, head = heads[0]
    assert head.tp_size in (1, 2) and head.org_vocab_size == src.size(0) and head.bias is None
    start = head.shard_indices.org_vocab_start_index
    end = head.shard_indices.org_vocab_end_index
    assert start == head.tp_rank * head.num_embeddings_per_partition
    assert end == min(len(src), start + head.num_embeddings_per_partition)
    src = src[start:end]
    embedding = next(m for n, m in model.named_modules() if n.endswith("embed_tokens"))
    assert embedding.weight.dtype == torch.bfloat16
    device = head.weight.device
    full = torch.nn.functional.pad(src, (0, 0, 0, head.num_embeddings_per_partition - src.size(0)))
    offline = torch.nn.Module()
    offline.input_size_per_partition = src.size(1)
    offline.tp_rank = head.tp_rank
    if scheme == "int8":
        assert isinstance(head.quant_method, AscendOnlineInt8LMHeadMethod)
        ref = AscendW8A8DynamicLinearMethod()
        scale = (full.float().abs().amax(1, keepdim=True) / 127).bfloat16()
        q = (full.float() / scale.float().masked_fill(scale == 0, 1)).round().clamp(-127, 127).to(torch.int8)
        offline.weight_offset = torch.zeros_like(scale, device=device)
    else:
        assert isinstance(head.quant_method, AscendOnlineMXFP8LMHeadMethod)
        ref = AscendW8A8MXFP8DynamicLinearMethod()
        q, scale = _mx_quantize(full.to(device), ref.dynamic_mx_quant_scale_alg)
    offline.weight = q.to(device)
    offline.weight_scale = scale.to(device)
    ref.process_weights_after_loading(offline)

    def bytes_of(x):
        x = x.detach()
        if torch_npu.get_npu_format(x) not in (0, 2):
            x = torch_npu.npu_format_cast(x, 2)
        return x.cpu().contiguous().view(torch.uint8)

    for attr in ("weight", "weight_scale"):
        a, b = getattr(head, attr), getattr(offline, attr)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(bytes_of(a), bytes_of(b)), attr
    x = torch.randn(
        16, src.size(1), generator=torch.Generator(device="cpu").manual_seed(123), device="cpu", dtype=src.dtype
    ).to(device)
    bf16 = torch.nn.functional.linear(x, src.to(device)).float().cpu()
    logits = head.quant_method.apply(head, x).float().cpu()[:, : len(src)]
    reference = ref.apply(offline, x).float().cpu()[:, : len(src)]
    torch.testing.assert_close(logits, reference, atol=0, rtol=0)
    assert torch.isfinite(logits).all()
    top = logits.topk(5).indices
    base = bf16.topk(5).indices
    data = dict(
        rank=head.tp_rank,
        vocab=head.org_vocab_size,
        span=[start, end],
        partition=head.num_embeddings_per_partition,
        name=name,
        scheme=scheme,
        shape=list(src.shape),
        scale_shape=list(head.weight_scale.shape),
        logits=logits.numel(),
        offline_max_error=(logits - reference).abs().max().item(),
        bf16_cosine=torch.nn.functional.cosine_similarity(logits, bf16).mean().item(),
        bf16_top1=int((top[:, 0] == base[:, 0]).sum()),
        bf16_top5=int((top[:, :, None] == base[:, None, :]).any(2).sum()),
    )
    assert samples
    rows = 0
    top1 = 0
    top5 = 0
    cosine = 0.0
    bf16_weight = src.to(device)
    for hidden, scores in samples:
        logits = scores[:, : len(src)].float().cpu()
        expected = ref.apply(offline, hidden).float().cpu()[:, : len(src)]
        assert logits.shape == (len(hidden), len(src)) and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        baseline = torch.nn.functional.linear(hidden, bf16_weight).float().cpu()
        top = logits.topk(5).indices
        base = baseline.topk(5).indices
        rows += len(hidden)
        top1 += int((top[:, 0] == base[:, 0]).sum())
        top5 += int((top[:, :, None] == base[:, None, :]).any(2).sum())
        cosine += torch.nn.functional.cosine_similarity(logits, baseline).sum().item()
    data.update(
        generation_calls=len(samples),
        generation_rows=rows,
        generation_logits=rows * len(src),
        generation_bf16_top1=top1,
        generation_bf16_top5=top5,
        generation_bf16_cosine=cosine / rows,
    )
    return data


def main():
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("scheme", choices=("int8", "mxfp8"))
    p.add_argument("output", type=Path)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument("--serial", action="store_true", help="Issue one prompt at a time for cross-host checks")
    args = p.parse_args()
    if args.tp == 2:
        cards = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if len(cards) != 2 or not all(i.isdecimal() for i in cards) or len(set(map(int, cards))) != 2:
            p.error("expose exactly two distinct physical cards")
    spec = RECIPE["linear"] if args.scheme == "int8" else "mxfp8"
    llm = LLM(
        model=str(args.model),
        quantization_config={"lm_head": spec},
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        enforce_eager=not args.graph,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
        if args.graph
        else {},
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        kv_cache_memory_bytes=2 * 1024**3,
        seed=42,
        enable_prefix_caching=False,
        language_model_only=True,
        worker_extension_cls="tools.profiling.verify_online_lm_head.AuditHead",
    )
    try:
        llm.collective_rpc("start_head_audit", args=(args.graph,))
        text = check_generation(llm, serial=args.serial)
        ranks = list(
            map(json.loads, llm.collective_rpc("inspect_head", args=(str(args.model), args.scheme, args.graph)))
        )
        if len(ranks) != args.tp:
            raise ValueError("unexpected number of workers")
        result = ranks[0] if args.tp == 1 else dict(cards=cards, ranks=ranks, checked=validate_gather(ranks))
        result["model"] = args.model.name
        result["serial"] = args.serial
        if args.serial and any(r["generation_rows"] != r["generation_calls"] for r in ranks):
            raise ValueError("serial generation should project exactly one row per call")
        result["text"] = text
        print("AUDIT", result if args.tp == 1 else (args.scheme, args.graph, result["checked"]), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    print("PASS", args.output, result["text"])


if __name__ == "__main__":
    main()
