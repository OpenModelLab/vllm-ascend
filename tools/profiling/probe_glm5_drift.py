# SPDX-License-Identifier: Apache-2.0
"""Compare repeated GLM FP8 prefills and locate the first layer with different activations."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tools.profiling.probe_glm5_block_fp8 import FixedArrival, setup
from tools.profiling.probe_glm5_gpqa import score, verify
from tools.profiling.probe_glm5_graph import BATCHES, GlmGraphAudit
from tools.profiling.probe_mxfp8_capacity import graph_trial


def fingerprint(t):
    import torch

    data = t.detach().cpu().contiguous()
    return [str(data.dtype), list(data.shape), hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy()).hexdigest()]


def fp32_norm(x, weight, epsilon):
    import torch

    data = x.float()
    return (data * torch.rsqrt(data.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(x.dtype)


class PrefillAudit(GlmGraphAudit):
    def remaining_parameters(self, known):
        import torch

        torch.npu.synchronize()
        params = self.model_runner.model.named_parameters()
        seen = set(known)
        return json.dumps(
            dict(rank=self.rank, tensors={k: fingerprint(v) for k, v in params if k not in seen and v.numel()})
        )

    def start_norm_control(self):
        from vllm_ascend.models.glm5next import model as glm

        self.norm_calls = 0

        def normalize(x, weight, epsilon, linear):
            self.norm_calls += 1
            return fp32_norm(x, weight, epsilon)

        self.norm_patch = patch.object(glm, "maybe_fused_rms_norm_quant", normalize)
        self.norm_patch.start()

    def stop_norm_control(self):
        self.norm_patch.stop()
        return self.norm_calls

    def trace_mixing(self, stack, glm, capture, layer):
        norm = glm.maybe_fused_rms_norm_quant
        self.norm_detail = []

        def inspect(x, weight, epsilon, linear):
            index = len(self.norm_detail)
            if index >= 2:
                return norm(x, weight, epsilon, linear)
            tag = ("attn", "ffn")[index]
            capture(tag + ".pre_norm", x)
            capture(tag + ".gamma", weight)
            out = norm(x, weight, epsilon, linear)
            capture(tag + ".post_norm", out)
            cpu = x.detach().cpu()
            reference = fp32_norm(cpu, weight.detach().cpu(), epsilon)
            capture(tag + ".cpu_norm", reference)
            raw = out.detach().cpu()
            self.norm_detail.append(
                dict(
                    name=tag,
                    epsilon=epsilon,
                    elements=raw.numel(),
                    changed=int((raw != reference).sum()),
                    max_abs=(raw.float() - reference.float()).abs().max().item(),
                )
            )
            return out

        def track(method, tag):
            original = getattr(layer, method)

            def read(*args, **kwargs):
                capture(tag + ".input", args[0])
                result = original(*args, **kwargs)
                capture(tag + ".output", result)
                return result

            stack.enter_context(patch.object(layer, method, read))

        track("hc_pre", "hc_pre")
        track("hc_post", "hc_post")
        stack.enter_context(patch.object(glm, "maybe_fused_rms_norm_quant", inspect))

    def start_prefill_trace(self, mixing=False):
        import torch

        from vllm_ascend.models.glm5next import model as glm

        model = self.model_runner.model.language_model.model
        self.boundaries = []
        self.detail = []
        self.prefill_stack = stack = ExitStack()

        def capture(label, values):
            if torch.is_tensor(values):
                self.boundaries.append([label, *fingerprint(values)])
            elif isinstance(values, (list, tuple)):
                for i, part in enumerate(values):
                    capture(label + "." + str(i), part)

        def observe(name, module, *, inputs=False):
            if inputs:

                def before(mod, args, kwargs):
                    capture(name + ".in", args[0] if args else kwargs["hidden_states"])

                stack.callback(module.register_forward_pre_hook(before, with_kwargs=True).remove)

            def after(mod, args, output):
                capture(name + ".out", output)

            stack.callback(module.register_forward_hook(after).remove)

        def wrap(target, attr, name):
            original = getattr(target, attr)

            def traced(*args, **kwargs):
                value = original(*args, **kwargs)
                capture(name, value)
                return value

            stack.enter_context(patch.object(target, attr, traced))

        try:
            self.norm_detail = []
            if mixing:
                self.trace_mixing(stack, glm, capture, model.layers[0])
            observe("embedding", model.embed_tokens)
            wrap(glm, "sp_reduce_scatter", "scatter")
            for i, layer in enumerate(model.layers):
                tag = f"L{i:02}"
                attn = layer.self_attn
                observe(tag + ".attn", attn, inputs=True)
                observe(tag + ".mlp", layer.mlp, inputs=True)
                if i < 4:
                    self.detail.append(
                        dict(sp=layer.is_sequence_parallel, mhc=layer.mhc, reduce=attn.o_proj.reduce_results)
                    )
                    for name in ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_norm", "o_proj"):
                        if hasattr(attn, name):
                            observe(tag + "." + name, getattr(attn, name), inputs=name in ("o_norm", "o_proj"))
                    wrap(attn.o_proj.quant_method, "apply", tag + ".local_o")
                    if i < 3:
                        observe(tag + ".gate_up", layer.mlp.gate_up_proj)
                        observe(tag + ".down", layer.mlp.down_proj)
                        wrap(layer.mlp.down_proj.quant_method, "apply", tag + ".local_down")
            self.start_batch_trace()
            stack.callback(self.finish_batch_trace)
        except BaseException:
            stack.close()
            raise

    def stop_prefill_trace(self):
        self.prefill_stack.close()
        return json.dumps(
            dict(
                rank=self.rank,
                events=self.boundaries,
                norm=self.norm_detail,
                detail=self.detail,
                steps=self.batch_steps,
            )
        )


def traced_batch(llm, inputs, mixing):
    from vllm import SamplingParams

    labels = [32, 33, 34, 35]
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=labels, seed=42)
    llm.collective_rpc("start_prefill_trace", args=(mixing,))
    try:
        outputs = FixedArrival(llm, len(inputs)).generate([dict(prompt_token_ids=p.copy()) for p in inputs], params)
    finally:
        ranks = sorted(map(json.loads, llm.collective_rpc("stop_prefill_trace")), key=lambda r: r["rank"])
    rows = []
    for result, seq in zip(outputs, inputs, strict=True):
        if list(result.prompt_token_ids) != seq:
            raise ValueError("Traced prompts out of order")
        logits = result.outputs[0].logprobs[0]
        rows.append([logits[x].logprob for x in labels])
    print("TRACE", [len(r["events"]) for r in ranks], flush=True)
    return dict(ranks=ranks, scores=rows)


def run(model, payload, mixing=False):
    from vllm import LLM, SamplingParams

    verify(**payload)
    cards, hashes, config = setup(model, "ordered")
    config.update(
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=8,
        disable_log_stats=False,
        enforce_eager=False,
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(BATCHES)),
    )
    llm = LLM(
        model=str(model),
        worker_cls="tools.profiling.block_fp8_worker.BlockAuditWorker",
        worker_extension_cls="tools.profiling.probe_glm5_drift.PrefillAudit",
        **config,
    )
    try:
        print("READY", cards, flush=True)
        ranks = sorted(map(json.loads, llm.collective_rpc("parallel_block_audit")), key=lambda r: r["rank"])
        names = list(ranks[0]["digests"])
        before = llm.collective_rpc("glm_addresses", args=(names,))
        rest = sorted(
            map(json.loads, llm.collective_rpc("remaining_parameters", args=(names,))), key=lambda r: r["rank"]
        )
        print("AUDIT", [len(r["tensors"]) for r in rest], flush=True)
        params = SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=16)
        trials = [graph_trial(llm, params, b, 128, fixed=True) for b in BATCHES]
        runs = []
        for _ in range(2):
            llm.collective_rpc("start_batch_trace")
            try:
                item = score(FixedArrival(llm, 4), **payload)["gpqa"]
            finally:
                steps = llm.collective_rpc("finish_batch_trace")
            runs.append(dict(steps=steps, gpqa=item))
        first = payload["inputs"][:4]
        synthetic = [[42 + i] * 128 for i in range(4)]
        traces = [traced_batch(llm, p, mixing) for p in (first, first, synthetic)]
        final = score(FixedArrival(llm, 4), **payload)["gpqa"]
        control = None
        if mixing:
            llm.collective_rpc("start_norm_control")
            try:
                changed = score(FixedArrival(llm, 4), **payload)["gpqa"]
            finally:
                calls = llm.collective_rpc("stop_norm_control")
            print("CONTROL", calls, flush=True)
            restored = score(FixedArrival(llm, 4), **payload)["gpqa"]
            control = dict(gpqa=changed, calls=calls, restored=restored)
        return dict(
            control=control,
            mode="ordered",
            cards=cards,
            hashes=hashes,
            config=config,
            ranks=ranks,
            rest=rest,
            before=before,
            after=llm.collective_rpc("glm_addresses"),
            trials=trials,
            runs=runs,
            traces=traces,
            final=final,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--mixing", action="store_true", help="Trace first-layer mHC and test an FP32 RMSNorm control")
    args = parser.parse_args()
    with args.output.open("x") as f:
        args.output.chmod(0o600)
        json.dump(run(args.model, json.loads(args.data.read_bytes()), args.mixing), f, allow_nan=False)
