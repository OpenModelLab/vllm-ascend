"""Compare Qwen3-8B BF16 trainer updates with cold online MXFP8 loads under ACL Graph."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from tools.profiling.mxfp8_audit import MxAudit, _digest


class ReloadAudit(MxAudit):
    def reject_bad_revision(self):
        # Catch the expected rejection inside the worker so that retry can
        # exercise the same process and the same captured graphs.
        before = self._online_reload.generation
        try:
            self.finish_weight_update()
        except ValueError as exc:
            if (
                "OQ_RELOAD" not in str(exc)
                or self._weight_update_active
                or False not in self._incomplete_weight_updates
            ):
                raise
            if self._online_reload.generation != before:
                raise RuntimeError("Failed update committed a new revision") from exc
            return str(exc)
        raise RuntimeError("Invalid revision was accepted")

    def snapshot_revision(self):
        import torch
        import torch_npu
        from vllm.model_executor.model_loader.reload.direct import reloads_directly

        from vllm_ascend.ascend_config import get_ascend_config

        model = self.get_model()
        if reloads_directly(model) or get_ascend_config().weight_nz_mode:
            raise ValueError("Expected layerwise ND weight reload")
        rows = {}
        ptrs = {}
        for name, p in model.named_parameters():
            key = (p.data_ptr(), str(p.dtype), tuple(p.shape), p.stride(), torch_npu.get_npu_format(p))
            ptrs[name] = key
            rows[name] = _digest(p)
        # These modules are restored via the loader's no-weight fallback.
        # Check generated constants separately from checkpoint parameters.
        constants = {}
        for prefix, module in model.named_modules():
            kind = type(module).__name__
            if kind not in ("AscendMRotaryEmbedding", "FusedMMInputNorm"):
                continue
            for key, buf in module.named_buffers(recurse=False):
                name = f"{kind}.{prefix}.{key}"
                if key not in module._non_persistent_buffers_set or buf.is_meta:
                    raise ValueError(f"unexpected generated buffer {name}")
                ptrs[name] = (buf.data_ptr(), str(buf.dtype), tuple(buf.shape), buf.stride(), str(buf.device))
                constants[name] = (
                    hashlib.sha256(buf.detach().contiguous().view(torch.uint8).numpy()).hexdigest()
                    if buf.device.type == "cpu"
                    else _digest(buf)
                )
        if not hasattr(self, "initial_constants"):
            self.initial_constants = constants
        elif constants != self.initial_constants:
            raise RuntimeError("generated buffers changed during reload")
        if not hasattr(self, "initial_layout"):
            self.initial_layout = ptrs
        elif self.initial_layout != ptrs:
            bad = [k for k in self.initial_layout.keys() | ptrs.keys() if self.initial_layout.get(k) != ptrs.get(k)]
            raise RuntimeError(f"Changed graph-visible storage: {bad[:4]}")
        scales = sum(k.endswith("weight_scale") for k in rows)
        if self.vllm_config.model_config.hf_config.model_type == "qwen3_5_moe":
            from tools.profiling.qwen35_fsdp_turbo import valid_snapshot

            if not valid_snapshot(rows):
                raise ValueError(f"Wrong MoE coverage {len(rows)} {scales} {list(rows)[:6]}")
        elif scales != 144 or len(rows) != 435:
            raise ValueError(f"Wrong coverage {len(rows)} {scales}")
        torch.npu.synchronize()
        return json.dumps(
            dict(
                rows=rows,
                constants=constants,
                scales=scales,
                allocated=torch.npu.memory_allocated(),
                peak=torch.npu.max_memory_allocated(),
                generation=self._online_reload.generation,
            )
        )

    def reset_update_peak(self):
        import torch

        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        return torch.npu.memory_allocated()

    def update_memory(self):
        import torch

        torch.npu.synchronize()
        return dict(peak=torch.npu.max_memory_allocated(), after=torch.npu.memory_allocated())

    def receive_packed_bytes(self, meta, handles, interrupt=False):
        """Pass only builtin values over msgpack. Restore the fixed uint8 buffer types locally."""
        import torch

        restored = {}
        for device, args in handles.items():
            size, stride, offset, *rest = args
            restored[device] = (
                torch.Tensor,
                torch.Size(size),
                tuple(stride),
                offset,
                torch.storage.TypedStorage,
                torch.uint8,
                *rest,
            )
        if not interrupt:
            return self.update_weights(dict(meta, ipc_handles=restored))
        # Simulate an incomplete payload at the real packed receiver. The
        # size check must abort before accessing a truncated tensor.
        before = self._online_reload.generation
        meta["tensor_sizes"][0] -= 1
        try:
            self.update_weights(dict(meta, ipc_handles=restored))
        except ValueError as exc:
            if (
                "metadata says" not in str(exc)
                or self._weight_update_active
                or False not in self._incomplete_weight_updates
            ):
                raise
            if self._online_reload.generation != before:
                raise RuntimeError("Interrupted revision was published") from exc
            return str(exc)
        raise RuntimeError("Truncated IPC batch was accepted")


def check_match(cold, hot):
    if cold["rows"] != hot["rows"]:
        bad = [
            name for name in cold["rows"].keys() | hot["rows"].keys() if cold["rows"].get(name) != hot["rows"].get(name)
        ]
        raise ValueError(f"Weight or scale changed vs cold load: {len(bad)} {bad[:3]}")
    if cold["outputs"] != hot["outputs"]:
        raise ValueError("Generated tokens or raw logits differ from cold load")


def snapshot(llm, tag):
    from vllm import SamplingParams

    prompts = [
        "Next after 41? A: 42. B: 40. Answer:",
        "Next after 17? A: 16. B: 18. Answer:",
        "The capital of France is",
        "北京是",
    ]
    llm.collective_rpc("mx_trace_start")
    try:
        responses = llm.generate(
            prompts, SamplingParams(temperature=0, max_tokens=8, logprobs=1, ignore_eos=True), use_tqdm=False
        )
    finally:
        counts = llm.collective_rpc("mx_trace_stop")[0]
    if counts.get(4, counts.get("4", 0)) != 7:
        raise ValueError(f"Missing ACL graph replays {counts}")
    data = json.loads(llm.collective_rpc("snapshot_revision")[0])
    outputs = []
    for response in responses:
        out = response.outputs[0]
        ids = list(out.token_ids)
        logits = [p[t].logprob for p, t in zip(out.logprobs, ids, strict=True)]
        outputs.append(dict(ids=ids, logits=logits))
    if len(outputs) != 4 or any(len(x["ids"]) != 8 for x in outputs):
        raise ValueError("Incomplete generation")
    data.update(tag=tag, outputs=outputs, replays=counts)
    print("ROUND", tag, len(data["rows"]), counts, [x["logits"][0] for x in outputs], flush=True)
    return data


def send(llm, root, tag, fault=None):
    import torch
    from transformers import AutoModelForCausalLM
    from vllm.distributed.weight_transfer.base import ModuleSource
    from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient

    from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import (
        NPUIPCTrainerInitInfo,
        NPUIPCTrainerWeightTransferEngine,
    )

    class Source(ModuleSource):
        def iter_full(self):
            for name, p in super().iter_full():
                if name == "model.layers.0.self_attn.k_proj.weight":
                    if fault == "missing":
                        continue
                    if fault == "duplicate":
                        yield name, p
                yield name, p

    class Client(LLMWeightSyncClient):
        chunks = 0
        tensors = 0
        rejection = None

        def finish_weight_update(self, weight_version=None):
            if fault:
                self.rejection = self.llm.collective_rpc("reject_bad_revision")[0]
                if fault not in self.rejection:
                    raise ValueError(self.rejection)
            else:
                super().finish_weight_update(weight_version)

        def update_weights(self, update_info):
            handles = {}
            meta = dict(update_info)
            for device, args in meta.pop("ipc_handles").items():
                if args[0] is not torch.Tensor or args[4] is not torch.storage.TypedStorage or args[5] != torch.uint8:
                    raise ValueError(f"Expected packed byte buffer, got {args[0]}, {args[4]}, {args[5]}")
                handles[device] = [list(args[1]), list(args[2]), args[3], *args[6:]]
            interrupt = fault == "truncated" and self.chunks == 2
            result = self.llm.collective_rpc("receive_packed_bytes", args=(meta, handles, interrupt))[0]
            if interrupt:
                self.rejection = result
                raise InterruptedError(result)
            self.chunks += 1
            self.tensors += len(meta["names"])

    trainer = AutoModelForCausalLM.from_pretrained(
        root, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
    ).to("npu:0")
    client = Client(llm)
    engine = NPUIPCTrainerWeightTransferEngine.trainer_init(
        NPUIPCTrainerInitInfo(rank=0, packed=True, packed_buffer_size_bytes=1536 * 1024**2),
        client=client,
        source=Source(trainer),
    )
    try:
        baseline = llm.collective_rpc("reset_update_peak")[0]
        start = perf_counter()
        try:
            engine.send_weights()
        except InterruptedError:
            if fault != "truncated" or not client.rejection:
                raise
        seconds = perf_counter() - start
        memory = llm.collective_rpc("update_memory")[0]
        if fault:
            print("REJECTED", fault, client.tensors, client.rejection, flush=True)
            return dict(fault=fault, tensors=client.tensors, chunks=client.chunks, rejection=client.rejection, **memory)
        print("UPDATED", tag, client.chunks, client.tensors, seconds, flush=True)
        if client.tensors != 399:
            raise ValueError("Incomplete BF16 transfer")
        return dict(seconds=seconds, chunks=client.chunks, tensors=client.tensors, baseline=baseline, **memory)
    finally:
        llm.shutdown_weight_transfer_engine()


def main(args):
    from vllm import LLM

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=42,
        quantization_config={"linear": "mxfp8"},
        weight_transfer_config={"backend": "npu_ipc"},
        additional_config={"rl_config": {"enabled": True}},
        worker_extension_cls="tools.profiling.reload_qwen3_mxfp8.ReloadAudit",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.45,
    )
    initial = snapshot(llm, "A" if args.revision else "B")
    rounds = [initial]
    if args.revision:
        b = json.loads(args.reference.read_text())[0]
        changed = [k for k, v in initial["rows"].items() if b["rows"][k] != v]
        if not any(k.endswith(".weight_scale") for k in changed) or b["outputs"] == initial["outputs"]:
            raise ValueError("B must change scales and outputs")
        if args.faults:
            initial["rejected"] = [
                send(llm, args.revision, "B", fault) for fault in ("missing", "duplicate", "truncated")
            ]
        for tag, src, ref in [("B", args.revision, b), ("A", args.model, initial)] * args.cycles:
            timing = send(llm, src, tag)
            hot = snapshot(llm, tag)
            if hot["generation"] != len(rounds):
                raise RuntimeError("Invalid committed generation")
            hot["update"] = timing
            check_match(ref, hot)
            rounds.append(hot)
    args.output.write_text(json.dumps(rounds, indent=2, allow_nan=False))
    print("PASS", args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--revision")
    p.add_argument("--reference", type=Path)
    p.add_argument("--faults", action="store_true")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if bool(args.revision) != bool(args.reference):
        p.error("--revision requires --reference and vice versa")
    if args.cycles < 1 or (not args.revision and (args.cycles != 1 or args.faults)):
        p.error("Use at least one cycle and supply a revision for fault injection or repeated updates")
    main(args)
