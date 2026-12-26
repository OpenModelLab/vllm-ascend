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


def head_recipe(scheme, with_backbone):
    if scheme not in ("int8", "mxfp8"):
        raise ValueError("unknown head scheme")
    spec = RECIPE["linear"] if scheme == "int8" else "mxfp8"
    return {"linear": spec, "lm_head": spec} if with_backbone else {"lm_head": spec}


def validate_backbone(names, scheme):
    from tools.profiling.verify_qwen3_int8 import PACKED

    expected = {f"model.layers.{i}.{p}" for i in range(36) for p in PACKED}
    method = {"int8": "AscendOnlineInt8LinearMethod", "mxfp8": "AscendOnlineLinearMethod"}[scheme]
    if set(names) != expected or set(names.values()) != {method}:
        raise ValueError("wrong Qwen3-8B online backbone coverage or scheme")


def inspect_backbone(model, scheme):
    methods = {}
    pointers = {}
    for name, layer in model.named_modules():
        method = type(getattr(layer, "quant_method", None)).__name__
        if method.startswith("AscendOnline") and name != "lm_head":
            methods[name] = method
            pointers[name] = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
    validate_backbone(methods, scheme)
    return methods, pointers


def head_storage(head, scheme):
    names = ["weight", "weight_scale"]
    if scheme == "int8":
        names.extend(["weight_offset", "weight_scale_fp32"])
    seen = set()
    sizes = {}
    for name in names:
        t = getattr(head, name)
        s = t.untyped_storage()
        addr = (t.device, s.data_ptr())
        if t.is_meta or addr in seen or not s.nbytes():
            raise ValueError(f"bad head storage {name}")
        seen.add(addr)
        sizes[name] = s.nbytes()
    return sizes


def paired_projection(head, hidden, bf16_weight):
    """Single-row local head microbenchmark, alternating order after warmup."""
    import torch

    x = hidden[:1].contiguous()
    funcs = {
        "bf16": lambda: torch.nn.functional.linear(x, bf16_weight),
        "online": lambda: head.quant_method.apply(head, x),
    }
    for _ in range(10):
        for fn in funcs.values():
            fn()
    torch.npu.synchronize()
    before = torch.npu.Event(enable_timing=True)
    after = torch.npu.Event(enable_timing=True)
    samples = []
    for i in range(12):
        pair = {}
        for label in ("bf16", "online") if i % 2 == 0 else ("online", "bf16"):
            fn = funcs[label]
            before.record()
            for _ in range(32):
                fn()
            after.record()
            after.synchronize()
            pair[label] = before.elapsed_time(after) / 32
        samples.append(pair)
    return samples


class AuditHead:
    def start_head_audit(self, graph, backbone=None):
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from tools.profiling.mxfp8_audit import MxAudit

        heads = [m for m in self.model_runner.model.modules() if isinstance(m, ParallelLMHead)]
        assert len(heads) == 1
        head = heads[0]
        self.head_backbone = backbone
        if backbone:
            self.head_methods, self.head_backbone_ptrs = inspect_backbone(self.model_runner.model, backbone)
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

    def inspect_head(self, root, scheme, graph, serial_output=None):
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
            data = audit_head(self.model_runner.model, root, scheme, samples, joint=bool(self.head_backbone))
            if self.head_backbone:
                methods, ptrs = inspect_backbone(self.model_runner.model, scheme)
                if methods != self.head_methods or ptrs != self.head_backbone_ptrs:
                    raise ValueError("backbone pointers changed")
                from vllm_ascend.ascend_config import get_ascend_config

                data["norm_quant"] = get_ascend_config().ascend_compilation_config.fuse_norm_quant
                data["backbone"] = methods
                del self.head_methods, self.head_backbone_ptrs
            del self.head_backbone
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
            if serial_output is not None:
                import numpy as np
                import torch

                if any(len(h) != 1 or h.dtype != torch.bfloat16 for h, _ in samples):
                    raise ValueError("expected a single BF16 input per serial call")
                path = Path(serial_output).with_suffix(f".rank{data['rank']}.npz")
                with path.open("xb") as f:
                    np.savez_compressed(
                        f,
                        hidden=torch.cat([h for h, _ in samples]).float().cpu().numpy(),
                        scores=torch.cat([y for _, y in samples]).float().cpu().numpy(),
                    )
        data.update(graph=graph, replays=calls)
        return json.dumps(data)


def shard_stats(baseline, online, start):
    """Sufficient statistics for FP64 full-vocabulary checks across TP ranks."""
    import torch

    if baseline.shape != online.shape or baseline.ndim != 2 or baseline.shape[1] < 5:
        raise ValueError("incompatible local scores")
    a, b = baseline.double(), online.double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite projection")

    def top(row):
        # Within equal scores prefer the smaller original vocabulary ID.
        return [(int(i) + start, float(row[i])) for i in torch.argsort(row, descending=True, stable=True)[:5]]

    return [
        dict(
            bf16=top(p),
            online=top(q),
            pp=float(p @ p),
            qq=float(q @ q),
            pq=float(p @ q),
            log_p=float(torch.logsumexp(p, 0)),
            log_q=float(torch.logsumexp(q, 0)),
            delta=float(torch.softmax(p, 0) @ (p - q)),
        )
        for p, q in zip(a, b, strict=True)
    ]


def audit_head(model, root, scheme, samples, *, joint=False):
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
    parts = []
    for hidden, scores in samples:
        logits = scores[:, : len(src)].float().cpu()
        expected = ref.apply(offline, hidden).float().cpu()[:, : len(src)]
        assert logits.shape == (len(hidden), len(src)) and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        baseline = torch.nn.functional.linear(hidden, bf16_weight).float().cpu()
        if joint and head.tp_size == 2:
            parts.append(shard_stats(baseline, logits, start))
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
    if joint and head.org_vocab_size != head.num_embeddings_per_partition * head.tp_size:
        width = head.num_embeddings_per_partition
        pad = width - len(src)
        if any(y.shape != (len(h), width) for h, y in samples):
            raise ValueError("incorrect local projection width")
        if pad and any(torch.count_nonzero(y[:, len(src) :]).item() for _, y in samples):
            raise ValueError("nonzero logits on padded vocabulary rows")
        # This checkpoint has no native bias. A nonzero, exactly representable
        # probe on zero hidden states isolates bias handling from GEMM rounding.
        probe = torch.zeros_like(x[:1])
        bias = torch.full((width,), 0.25, device=device, dtype=torch.float32)
        bias[1::2] = -0.25
        observed = head.quant_method.apply(head, probe, bias).float()
        expected = ref.apply(offline, probe, bias).float()
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
        torch.testing.assert_close(observed, bias.unsqueeze(0), atol=0, rtol=0)
        data.update(
            padded_rows=pad, zero_scores=rows * pad, bias_scores=observed.numel(), source_digest=fingerprint(src)
        )
    if joint:
        if head.tp_size == 2:
            data["parts"] = parts
        data["storage"] = head_storage(head, scheme)
        data["bf16_bytes"] = bf16_weight.untyped_storage().nbytes()
        data["timing_ms"] = paired_projection(head, samples[-1][0], bf16_weight)
        data["generation_hashes"] = [(fingerprint(h), fingerprint(y)) for h, y in samples]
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
    p.add_argument(
        "--with-backbone",
        action="store_true",
        help="Quantize 144 Qwen3-8B projections and the independent head using the same recipe",
    )
    p.add_argument(
        "--disable-norm-quant",
        action="store_true",
        help="Keep graph replay but disable Ascend norm-quant fusion in joint INT8 checks",
    )
    p.add_argument(
        "--save-serial",
        action="store_true",
        help="Save temporary per-rank states and scores for a joint serial TP2 comparison",
    )
    p.add_argument("--vocab-tail", action="store_true", help="Use the tokenizer-sized Qwen3-8B TP2 fixture")
    args = p.parse_args()
    if args.save_serial:
        if not (args.with_backbone and args.serial and args.tp == 2):
            p.error("--save-serial requires --serial --with-backbone --tp 2")
        if args.output.suffix != ".json" or args.output.exists():
            p.error("use a new .json output in a private directory")
        os.umask(0o077)
    if args.disable_norm_quant and not (args.with_backbone and args.graph and args.scheme == "int8"):
        p.error("--disable-norm-quant requires a joint INT8 graph trial")
    if args.vocab_tail and (not args.with_backbone or args.tp != 2):
        p.error("--vocab-tail requires --with-backbone --tp 2")
    if args.with_backbone:
        from tools.profiling.prepare_vocab_tail import ORIGINAL, TRIMMED

        cfg = json.loads((args.model / "config.json").read_bytes())
        if (
            cfg["model_type"] != "qwen3"
            or cfg["num_hidden_layers"] != 36
            or cfg["hidden_size"] != 4096
            or cfg["vocab_size"] != (TRIMMED if args.vocab_tail else ORIGINAL)
            or cfg.get("tie_word_embeddings")
            or cfg.get("quantization_config")
        ):
            p.error("--with-backbone requires an untied floating-point Qwen3-8B checkpoint")
    if args.tp == 2:
        cards = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if len(cards) != 2 or not all(i.isdecimal() for i in cards) or len(set(map(int, cards))) != 2:
            p.error("expose exactly two distinct physical cards")

    llm = LLM(
        model=str(args.model),
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False}} if args.disable_norm_quant else {},
        quantization_config=head_recipe(args.scheme, args.with_backbone),
        load_format="ascend_online" if args.with_backbone else "auto",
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
        llm.collective_rpc("start_head_audit", args=(args.graph, args.scheme if args.with_backbone else None))
        target = llm
        serial_output = None
        if args.save_serial:
            from tools.profiling.probe_joint_int8_fusion import Capture

            target = Capture(llm)
            serial_output = str(args.output.resolve())
        text = check_generation(target, serial=args.serial)
        inspect_args = (str(args.model), args.scheme, args.graph, serial_output)
        ranks = list(map(json.loads, llm.collective_rpc("inspect_head", args=inspect_args)))
        if len(ranks) != args.tp:
            raise ValueError("unexpected number of workers")
        result = ranks[0] if args.tp == 1 else dict(cards=cards, ranks=ranks, checked=validate_gather(ranks))
        result["model"] = args.model.name
        result["serial"] = args.serial
        if args.serial and any(r["generation_rows"] != r["generation_calls"] for r in ranks):
            raise ValueError("serial generation should project exactly one row per call")
        result["text"] = text
        if args.save_serial:
            result["batches"] = target.outputs
        if args.with_backbone:
            if any(r["norm_quant"] is not (not args.disable_norm_quant) for r in ranks):
                raise ValueError("unexpected effective norm-quant setting")
            result["recipe"] = head_recipe(args.scheme, True)
            result["cards"] = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
            print("JOINT", args.scheme, args.graph, [len(r["backbone"]) for r in ranks], flush=True)
        else:
            print("AUDIT", result if args.tp == 1 else (args.scheme, args.graph, result["checked"]), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    print("PASS", args.output, result["text"])


if __name__ == "__main__":
    main()
