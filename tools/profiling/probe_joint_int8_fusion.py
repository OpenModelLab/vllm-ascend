# SPDX-License-Identifier: Apache-2.0
"""Isolate RMSNorm + INT8 fusion from decode graph replay on a single A5.

Use a private output directory. The temporary score arrays are required only
until compare_joint_int8_fusion has emitted its aggregate tables.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.profiling.mxfp8_audit import MxAudit, _digest
from tools.profiling.verify_online_lm_head import AuditHead, fingerprint, head_recipe, inspect_backbone
from tools.profiling.verify_qwen3_int8 import check_generation

MODES = ("eager", "graph", "split")


def settings(mode):
    if mode not in MODES:
        raise ValueError("invalid execution mode")
    graph = mode != "eager"
    return dict(
        quantization_config=head_recipe("int8", True),
        load_format="ascend_online",
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=not graph,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
        if graph
        else {},
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False}} if mode == "split" else {},
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        kv_cache_memory_bytes=2 * 1024**3,
        seed=42,
        enable_prefix_caching=False,
        language_model_only=True,
        worker_extension_cls="tools.profiling.probe_joint_int8_fusion.FusionAudit",
    )


def compare_pair(a, b):
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("different layouts")
    d = (a.float() - b.float()).cpu()
    if not torch.isfinite(d).all():
        raise ValueError("nonfinite device comparison")
    return dict(
        shape=list(a.shape),
        dtype=str(a.dtype),
        count=d.numel(),
        different=int(d.count_nonzero()),
        max_abs=d.abs().max().item(),
        rmse=d.square().mean().sqrt().item(),
        left=fingerprint(a),
        right=fingerprint(b),
    )


def first_layer(model, samples):
    import torch
    import torch_npu

    norm = model.model.layers[0].post_attention_layernorm
    gate = model.model.layers[0].mlp.gate_up_proj
    x, r, y, res = samples["norm"]
    if norm.bias is not None or norm.variance_epsilon != 1e-6:
        raise ValueError("unexpected RMSNorm")
    q, s = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
    f = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
        x, r, norm.weight, beta=None, epsilon=norm.variance_epsilon, output_mask=[True, False]
    )

    def project(codes, scale):
        return torch_npu.npu_quant_matmul(
            codes, gate.weight, gate.weight_scale, pertoken_scale=scale, bias=None, output_dtype=y.dtype
        )

    base = project(q, s)
    torch.testing.assert_close(samples["gate"], base, rtol=0, atol=0)
    return dict(
        residual=compare_pair(res, f[2]),
        codes=compare_pair(q, f[0]),
        scale=compare_pair(s, f[3]),
        gate=compare_pair(base, project(f[0], f[3])),
        codes_only=compare_pair(base, project(f[0], s)),
        scale_only=compare_pair(base, project(q, f[3])),
    )


class FusionAudit(AuditHead):
    def begin_compare(self, mode):
        from vllm_ascend.ascend_config import get_ascend_config

        config = get_ascend_config().ascend_compilation_config
        self.norm_enabled = config.fuse_norm_quant
        if self.norm_enabled != (mode != "split") or self.vllm_config.model_config.enforce_eager != (mode == "eager"):
            raise ValueError("unexpected effective fusion or engine mode")
        self.start_head_audit(mode != "eager", "int8")
        model = self.model_runner.model
        self.first = {}
        self.handles = []
        if mode == "eager":

            def collect_norm(module, args, result):
                if "norm" not in self.first:
                    self.first["norm"] = [t.detach().clone() for t in (*args, *result)]

            def collect_gate(module, args, result):
                if "gate" not in self.first:
                    self.first["gate"] = result[0].detach().clone()

            first = model.model.layers[0]
            self.handles = [
                first.post_attention_layernorm.register_forward_hook(collect_norm),
                first.mlp.gate_up_proj.register_forward_hook(collect_gate),
            ]
        MxAudit.start_batch_trace(self)

    def end_compare(self, mode, output):
        import numpy as np
        import torch

        for hook in self.handles:
            hook.remove()
        steps = MxAudit.finish_batch_trace(self)
        head = self.audited_head
        del head.quant_method.apply
        calls = MxAudit.mx_trace_stop(self) if mode != "eager" else {}
        if (head.weight.data_ptr(), head.weight_scale.data_ptr()) != self.head_pointers:
            raise ValueError("head buffers moved")
        model = self.model_runner.model
        methods, ptrs = inspect_backbone(model, "int8")
        if ptrs != self.head_backbone_ptrs:
            raise ValueError("backbone buffers moved")
        modules = dict(model.named_modules())
        weights = {}
        for name in [*sorted(methods), "lm_head"]:
            layer = modules[name]
            weights[name] = [
                _digest(getattr(layer, k)) for k in ("weight", "weight_scale", "weight_scale_fp32", "weight_offset")
            ]
        hidden = []
        scores = []
        hashes = []
        for h, y in self.head_samples:
            if (
                h.dtype != torch.bfloat16
                or y.dtype != torch.bfloat16
                or h.shape != (len(y), 4096)
                or y.shape[1] != 151936
            ):
                raise ValueError("unexpected score or input shape")
            hidden.append(h.float().cpu().numpy())
            scores.append(y.float().cpu().numpy())
            hashes.append([fingerprint(h), fingerprint(y)])
        if len(steps) != len(hashes):
            raise ValueError("schedule and projection mismatch")
        with open(output, "xb") as f:
            np.savez(f, hidden=np.concatenate(hidden), scores=np.concatenate(scores))
        local = first_layer(model, self.first) if mode == "eager" else {}
        return json.dumps(
            dict(
                enabled=self.norm_enabled,
                steps=steps,
                calls=calls,
                hashes=hashes,
                rows=[len(h) for h in hidden],
                weights=weights,
                local=local,
                pid=os.getpid(),
            ),
            allow_nan=False,
        )


class Capture:
    def __init__(self, llm):
        self.llm = llm
        self.outputs = []

    def get_tokenizer(self):
        return self.llm.get_tokenizer()

    def generate(self, *args, **kwargs):
        batch = self.llm.generate(*args, **kwargs)
        self.outputs.append(
            [
                dict(
                    prompt=hashlib.sha256(json.dumps(r.prompt_token_ids).encode()).hexdigest(),
                    tokens=list(r.outputs[0].token_ids),
                )
                for r in batch
            ]
        )
        return batch


def run(model, mode, out):
    from vllm import LLM

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not cards.isdecimal():
        raise ValueError("expose one idle A5")
    cfg = settings(mode)
    llm = LLM(model=str(model), **cfg)
    try:
        llm.collective_rpc("begin_compare", args=(mode,))
        capture = Capture(llm)
        text = [check_generation(capture, serial=serial) for serial in (False, True)]
        (record,) = llm.collective_rpc("end_compare", args=(mode, str((out / f"{mode}.npz").resolve())))
        data = json.loads(record)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    with (out / f"{mode}.json").open("x") as f:
        json.dump(
            dict(mode=mode, card=cards, config=cfg, text=text, batches=capture.outputs, **data), f, allow_nan=False
        )
    print("CHECKED", mode, data["rows"], data["calls"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=MODES)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    run(args.model, args.mode, args.out)
