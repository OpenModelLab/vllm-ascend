# SPDX-License-Identifier: Apache-2.0
"""Capture Eager Qwen3.5 prefill activations in a private diagnostic directory."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tools.profiling.verify_hccl_reload import build_rollout

PROMPT = "Next after 41? A: 42. B: 40. Answer:"


def split_projection(method, original, mlp, hidden, scale):
    """Run the normal GMM twice on the two K halves of this EP partition."""
    from dataclasses import replace
    from types import SimpleNamespace

    def part(t, i):
        chunk = t.chunk(2, dim=1)[i]
        if t.ndim > 2 and not t.is_contiguous() and t.transpose(1, 2).is_contiguous():
            return chunk.transpose(1, 2).contiguous().transpose(1, 2)
        return chunk.contiguous()

    layer = mlp.layer
    if method.use_expert_weight_list or not layer.use_ep or hidden.shape[-1] != 512 or scale.shape[-2:] != (8, 2):
        raise ValueError("expected EP2 MXFP8 K=512")
    outputs = []
    for i in range(2):
        local = SimpleNamespace(w2_weight=part(layer.w2_weight, i), w2_weight_scale=part(layer.w2_weight_scale, i))
        outputs.append(original(method, replace(mlp, layer=local), part(hidden, i), part(scale, i)))
    return outputs


def restore_tp_rows(parts, first, rows, group):
    """Reorder EP-local valid rows into a full expert list for this TP half."""
    import torch
    import torch.distributed as dist

    payload = torch.stack(parts)
    if group.world_size != 2 or len(parts) != 2 or len(parts[0]) != rows or not 0 <= first <= rows:
        raise ValueError("unexpected padded EP layout")
    both = payload.new_empty((4, *payload.shape[1:]))
    dist.all_gather_single(both, payload, group=group.device_group)
    rank = group.rank_in_group
    return torch.cat((both[rank, :first], both[rank + 2, : rows - first]))


class TraceWorker:
    def start_moe_trace(self, mode):
        import torch
        import torch_npu

        from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8 as mx

        model = self.get_model().language_model.model
        stack = self._trace_stack = ExitStack()
        recorded = self._trace_tensors = {}
        self._trace_info = {}
        self._trace_layer = None

        def remember(key, t):
            if t is None:
                return
            if isinstance(t, (list, tuple)):
                t = t[0]
            if key in recorded:
                raise ValueError(f"duplicate trace {key}")
            if t.dtype == torch.float8_e4m3fn:
                t = t.contiguous().view(torch.uint8)
            recorded[key] = t.detach().clone()

        def hook(i, tag):
            def save(module, args, out):
                remember(f"{i}.{tag}", out)
                if tag == "norm" and isinstance(out, tuple):
                    remember(f"{i}.residual", out[1])

            return save

        for i, block in enumerate(model.layers):
            for tag, layer in (("norm", block.post_attention_layernorm), ("mlp", block.mlp), ("block", block)):
                stack.callback(layer.register_forward_hook(hook(i, tag)).remove)
            for tag in ("gate", "shared_expert"):
                if getattr(block.mlp, tag, None) is not None:
                    stack.callback(getattr(block.mlp, tag).register_forward_hook(hook(i, tag)).remove)
        scheme = mx.AscendW8A8MXFP8DynamicFusedMoEMethod
        original = scheme.apply

        def traced_apply(method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            i = len(self._trace_info)
            self._trace_info[str(i)] = dict(comm=type(mx._EXTRA_CTX.moe_comm_method).__name__, ep=bool(layer.use_ep))
            self._trace_layer = i
            remember(f"{i}.ids", topk_ids)
            remember(f"{i}.weights", topk_weights)
            if not i:
                self._trace_first = layer
                remember("0.x", x)
            try:
                result = original(method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
                remember(f"{i}.routed", result.routed_out)
                return result
            finally:
                self._trace_layer = None

        stack.enter_context(patch.object(scheme, "apply", traced_apply))

        fused = torch_npu.npu_grouped_matmul_swiglu_quant_v2

        def trace_fused(*args, **kwargs):
            if self._trace_layer == 0:
                remember("0.q1", kwargs["x"])
                remember("0.s1", kwargs["x_scale"])
                remember("0.ends", kwargs["group_list"])
            return fused(*args, **kwargs)

        stack.enter_context(patch.object(torch_npu, "npu_grouped_matmul_swiglu_quant_v2", trace_fused))

        def restore():
            return mode == "tp_order" or (mode == "first" and self._trace_layer == 0)

        if mode in ("tp_order", "first"):
            from copy import copy
            from dataclasses import replace

            from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather as Dispatcher

            dispatch = Dispatcher.token_dispatch
            combine = Dispatcher.token_combine

            def collect_metadata(dispatcher, token_dispatch_input):
                if restore():
                    # Recover TP unpermute indices and unmasked coefficients using
                    # the stock dispatcher. The real GMM1 still sees EP-local rows.
                    x = token_dispatch_input
                    if dispatcher.num_experts_local != 128:
                        raise ValueError("expected 128 local experts")
                    full = copy(dispatcher)
                    full.num_experts_local = 256
                    inp = replace(x, routing=replace(x.routing, expert_map=None))
                    self._trace_meta = dispatch(full, inp).combine_metadata
                    self._trace_cut = int((x.topk_ids < 128).sum().item())
                    self._trace_rows = x.topk_ids.numel()
                return dispatch(dispatcher, token_dispatch_input)

            def merge(dispatcher, hidden_states, combine_metadata, bias=None):
                if restore():
                    combine_metadata = self._trace_meta
                    del self._trace_meta
                return combine(dispatcher, hidden_states, combine_metadata, bias)

            stack.enter_context(patch.object(Dispatcher, "token_dispatch", collect_metadata))
            stack.enter_context(patch.object(Dispatcher, "token_combine", merge))

        gmm = scheme.apply_gmm2

        def trace_down(method, mlp_compute_input, hidden_states, act_out_scale):
            if self._trace_layer == 0:
                remember("0.q2", hidden_states)
                remember("0.s2", act_out_scale)
                remember("0.groups", mlp_compute_input.group_list)
                self._trace_info["0"]["group_type"] = mlp_compute_input.group_list_type
            if mode == "split" or restore():
                parts = split_projection(method, gmm, mlp_compute_input, hidden_states, act_out_scale)
                if self._trace_layer == 0:
                    remember("0.part0", parts[0])
                    remember("0.part1", parts[1])
                if restore():
                    from vllm.distributed import get_tp_group

                    result = restore_tp_rows(parts, self._trace_cut, self._trace_rows, get_tp_group())
                else:
                    result = parts[0] + parts[1]
            else:
                result = gmm(method, mlp_compute_input, hidden_states, act_out_scale)
            if self._trace_layer == 0:
                remember("0.down", result)
            return result

        stack.enter_context(patch.object(scheme, "apply_gmm2", trace_down))

    def finish_moe_trace(self, directory):
        import torch
        from safetensors.torch import save_file
        from vllm.distributed import get_tensor_model_parallel_rank

        self._trace_stack.close()
        torch.npu.synchronize()
        rank = get_tensor_model_parallel_rank()
        cpu = {name: t.contiguous().cpu() for name, t in self._trace_tensors.items()}
        self._trace_tensors.clear()
        info = self._trace_info
        if "0.groups" in cpu:
            from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids

            layer = self._trace_first
            ids = expert_ids(layer)
            info["0"]["experts"] = ids
            counts = cpu["0.groups"].long().flatten()
            if info["0"]["group_type"] == 0:
                counts = torch.diff(counts, prepend=torch.zeros(1, dtype=torch.long))
            if len(counts) != len(ids):
                raise ValueError(f"unexpected expert counts {len(counts)} for {len(ids)}")
            active = counts.nonzero().flatten()
            for name in ("w2_weight", "w2_weight_scale"):
                raw = getattr(layer, name).detach().contiguous().view(torch.uint8)
                cpu[f"0.{name}"] = raw.cpu().index_select(0, active)
            del self._trace_first
        save_file(cpu, str(Path(directory) / f"rank{rank}.safetensors"))
        return dict(
            rank=rank,
            layers=info,
            tensors={k: [list(t.shape), str(t.dtype)] for k, t in cpu.items() if k.startswith("0.")},
            count=len(cpu),
        )


def run(args):
    from vllm import SamplingParams

    def measure(llm):
        req = llm.generate(
            [PROMPT], SamplingParams(temperature=0, max_tokens=1, logprobs=5, ignore_eos=True), use_tqdm=False
        )[0]
        out = req.outputs[0]
        return dict(
            prompt_ids=list(req.prompt_token_ids),
            token=out.token_ids[0],
            scores=sorted((k, v.logprob) for k, v in out.logprobs[0].items()),
        )

    args.tp = 2
    args.eager = args.qwen35_moe = True
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(cards) != 2 or len(set(map(int, cards))) != 2:
        raise ValueError("expose exactly two distinct devices")
    args.output.mkdir(mode=0o700)
    llm = build_rollout(args, worker_extension_cls="tools.profiling.trace_mxfp8_parallel.TraceWorker")
    try:
        if args.qa:
            from tools.profiling.bench_qwen3_mxfp8 import accuracy

            answers = accuracy(llm)
            (args.output / "qa.json").write_text(json.dumps(answers, allow_nan=False))
        before = measure(llm)
        print("BASE", before, flush=True)
        for mode in ["native", "split", "first", "tp_order"] if args.intervene else ["native"]:
            root = args.output if mode == "native" else args.output / mode
            root.mkdir(exist_ok=True)
            llm.collective_rpc("start_moe_trace", args=(mode,))
            traced = measure(llm)
            ranks = llm.collective_rpc("finish_moe_trace", args=(str(root.resolve()),))
            after = measure(llm)
            for row in ranks:
                print("CAPTURE", mode, row["rank"], len(row["layers"]), row["count"], flush=True)
            if (mode == "native" and before != traced) or before != after:
                raise ValueError(f"trace changed native output {before} {traced} {after}")
            print("RESULT", mode, traced, flush=True)
            report = dict(
                mode=mode,
                ep=args.ep,
                cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                ranks=ranks,
                before=before,
                traced=traced,
                after=after,
            )
            (root / "meta.json").write_text(json.dumps(report, allow_nan=False))
        print("PASS", args.output, flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--qa", action="store_true", help="Run native generation probes before tracing")
    p.add_argument("--ep", action="store_true")
    p.add_argument("--intervene", action="store_true")
    options = p.parse_args()
    if options.intervene and not options.ep:
        p.error("interventions require --ep")
    run(options)
