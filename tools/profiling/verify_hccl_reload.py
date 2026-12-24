# SPDX-License-Identifier: Apache-2.0
"""Qwen3-8B BF16 trainer to online MXFP8 TP workers over a dedicated HCCL group."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from tools.profiling.reload_qwen3_mxfp8 import ReloadAudit, check_match


class HcclAudit(ReloadAudit):
    def probe_rejection(self):
        from vllm.distributed import get_tensor_model_parallel_rank

        message = self.reject_bad_revision()
        if not self.has_incomplete_weight_update():
            raise RuntimeError("invalid update reopened inference")
        try:
            self.execute_model(None)
        except RuntimeError as exc:
            if "OQ_RELOAD: cannot serve" not in str(exc):
                raise
        else:
            raise RuntimeError("incomplete revision served")
        return dict(
            reason=message,
            rank=get_tensor_model_parallel_rank(),
            generation=self._online_reload.generation,
            blocked=True,
        )

    def inspect_rank(self):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank

        data = json.loads(self.snapshot_revision())
        data.update(
            rank=get_tensor_model_parallel_rank(),
            device=torch.npu.current_device(),
            incomplete=bool(self._incomplete_weight_updates),
            active=self._weight_update_active,
        )
        return json.dumps(data)


def capture(llm, tag, tp):
    from vllm import SamplingParams

    prompts = [
        "Next after 41? A: 42. B: 40. Answer:",
        "Next after 17? A: 16. B: 18. Answer:",
        "The capital of France is",
        "北京是",
    ]
    llm.collective_rpc("mx_trace_start")
    outputs = []
    try:
        for prompt in prompts:
            params = SamplingParams(temperature=0, max_tokens=8, logprobs=1, ignore_eos=True)
            response = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            ids = list(response.token_ids)
            outputs.append(dict(ids=ids, logits=[p[t].logprob for p, t in zip(response.logprobs, ids, strict=True)]))
    finally:
        calls = llm.collective_rpc("mx_trace_stop")
    replays = [{str(k): v for k, v in r.items()} for r in calls]
    ranks = sorted(map(json.loads, llm.collective_rpc("inspect_rank")), key=lambda r: r["rank"])
    if replays != [{"1": 28}] * tp or [r["rank"] for r in ranks] != list(range(tp)):
        raise RuntimeError(f"incomplete TP/graph coverage {replays}")
    if any(r["active"] or r["incomplete"] for r in ranks):
        raise RuntimeError("invalid worker state after successful generation")
    print("ROUND", tag, [(r["rank"], r["device"], r["generation"], len(r["rows"])) for r in ranks], replays, flush=True)
    return dict(tag=tag, outputs=outputs, ranks=ranks, replays=replays)


def check_round(ref, got, version):
    if got["tag"] != ref["tag"] or got["replays"] != ref["replays"]:
        raise ValueError("wrong revision or replay count")
    for a, b in zip(ref["ranks"], got["ranks"], strict=True):
        if a["rank"] != b["rank"] or b["generation"] != version or b["incomplete"] or b["active"]:
            raise ValueError("wrong version or worker state")
        check_match(dict(rows=a["rows"], outputs=ref["outputs"]), dict(rows=b["rows"], outputs=got["outputs"]))


class Rejected(Exception):
    """Expected worker rejection propagated back to the sender for session cleanup."""


def inject_fault(payload, fault):
    """Keep byte counts and collective order intact even for malformed updates."""
    if fault not in ("duplicate", "shape"):
        return payload
    payload = dict(payload)
    index = payload["names"].index("model.layers.0.self_attn.k_proj.weight")
    if fault == "duplicate":
        if index == 0:
            raise ValueError("need one prior name for duplicate")
        payload["names"] = list(payload["names"])
        payload["names"][index] = payload["names"][index - 1]
    else:
        payload["shapes"] = list(payload["shapes"])
        payload["shapes"][index] = list(reversed(payload["shapes"][index]))
    return payload


def transfer(args, llm, report, cold):
    import torch
    from transformers import AutoModelForCausalLM
    from vllm.distributed.weight_transfer.base import ModuleSource
    from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient
    from vllm.utils.network_utils import get_open_port

    from vllm_ascend.distributed.weight_transfer.hccl_engine import HCCLTrainerInitInfo, HCCLTrainerWeightTransferEngine

    class Source(ModuleSource):
        sent = 0
        omit = None

        def omit_head(self):
            self.omit = "lm_head.weight"
            self.metadata = [m for m in self.metadata if m.name != self.omit]
            if len(self.metadata) != 398:
                raise ValueError("missing head in original source")

        def iter_full(self):
            self.sent = 0
            for name, tensor in super().iter_full():
                if name == self.omit:
                    continue
                if tensor.dtype != torch.bfloat16 or tensor.device.index != args.tp or tensor.device.type != "npu":
                    raise ValueError("expected BF16 from dedicated sender")
                self.sent += 1
                yield name, tensor

    class Client(LLMWeightSyncClient):
        fault = None
        version = 0

        def update_weights(self, update_info):
            self.metadata_count = len(update_info.get("names") or [])
            return super().update_weights(inject_fault(update_info, self.fault))

        def finish_weight_update(self, weight_version=None):
            if self.fault:
                self.rejected = self.llm.collective_rpc("probe_rejection")
                raise Rejected(self.fault)
            super().finish_weight_update(f"revision-{self.version}")

    trainer = args.tp
    torch.npu.set_device(trainer)
    models = {}
    for tag, path in (("B", args.revision), ("A", args.model)):
        models[tag] = (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
            )
            .to(f"npu:{trainer}")
            .eval()
        )
    torch.npu.synchronize()
    source = Source(models["B"])
    if len(source.metadata) != 399 or source.metadata != Source(models["A"]).metadata:
        raise ValueError("expected matching A and B manifests")
    client = Client(llm)
    info = HCCLTrainerInitInfo(
        master_address="127.0.0.1",
        master_port=get_open_port(),
        rank=0,
        world_size=trainer + 1,
        packed=not args.unpacked,
        packed_buffer_size_bytes=256 * 1024**2,
        packed_num_buffers=2,
    )
    report.update(
        packed=info.packed,
        trainer=trainer,
        world_size=info.world_size,
        training=json.loads((args.revision / "training.json").read_text()),
    )
    print("SENDER", trainer, info.world_size, info.packed, flush=True)
    report["faults"] = []
    if args.faults:
        for fault, expected in (
            ("missing", "missing 1 tensors"),
            ("duplicate", "duplicate tensor"),
            ("shape", "expected BF16"),
        ):
            bad = Source(models["B"])
            if fault == "missing":
                bad.omit_head()
            failing = Client(llm)
            failing.fault = fault
            prior = llm.get_weight_version()
            session = HCCLTrainerWeightTransferEngine.trainer_init(
                replace(info, master_port=get_open_port()), client=failing, source=bad
            )
            try:
                session.send_weights()
            except Rejected:
                errors = sorted(failing.rejected, key=lambda row: row["rank"])
                if (
                    [r["rank"] for r in errors] != list(range(args.tp))
                    or any(expected not in r["reason"] or r["generation"] != 0 or not r["blocked"] for r in errors)
                    or llm.get_weight_version() != prior
                    or bad.sent != (398 if fault == "missing" else 399)
                ):
                    raise RuntimeError(f"unexpected rejection {errors}") from None
                report["faults"].append(dict(fault=fault, tensors=bad.sent, errors=errors))
                print("REJECTED", fault, bad.sent, len(errors), flush=True)
            else:
                raise RuntimeError("malformed transfer was committed")
            finally:
                session.shutdown()
                llm.shutdown_weight_transfer_engine()
    engine = HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=source)
    print("CONNECTED", engine.device.index, flush=True)
    try:
        if engine.device.index != trainer:
            raise RuntimeError("wrong sender device")
        for tag, ref in [("B", cold), ("A", report["rounds"][0])] * args.cycles:
            source._module = models[tag]
            version = len(report["rounds"])
            client.version = version
            client.metadata_count = None
            before = llm.collective_rpc("reset_update_peak")
            start = perf_counter()
            engine.send_weights()
            seconds = perf_counter() - start
            memory = llm.collective_rpc("update_memory")
            print("UPDATED", version, tag, source.sent, client.metadata_count, seconds, flush=True)
            if source.sent != 399 or client.metadata_count != (399 if version == 1 else 0):
                raise ValueError("unexpected tensor or metadata count")
            result = capture(llm, tag, args.tp)
            result["published"] = llm.get_weight_version()
            if result["published"] != f"revision-{version}":
                raise RuntimeError("coordinator and ranks disagree on revision")
            check_round(ref, result, version)
            result.update(
                seconds=seconds, tensors=source.sent, metadata_count=client.metadata_count, before=before, memory=memory
            )
            report["rounds"].append(result)
    finally:
        engine.shutdown()
        llm.shutdown_weight_transfer_engine()


def run(args):
    from vllm import LLM

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    count = args.tp + int(bool(args.revision))
    if len(cards) != count or len(set(map(int, cards))) != count:
        raise ValueError("expose the inference ranks first, then a separate sender for a live run")
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        seed=42,
        tensor_parallel_size=args.tp,
        quantization_config={"linear": "mxfp8"},
        weight_transfer_config={"backend": "hccl"},
        additional_config={"rl_config": {"enabled": True}},
        worker_extension_cls="tools.profiling.verify_hccl_reload.HcclAudit",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.45,
    )
    try:
        initial = capture(llm, "A" if args.revision else "B", args.tp)
        report = dict(cards=cards, tp=args.tp, rounds=[initial])
        if args.revision:
            reference = json.loads(args.reference.read_text())
            if reference["cards"] != cards[:-1] or len(reference["rounds"]) != 1:
                raise ValueError("expected a matching independent cold run")
            cold = reference["rounds"][0]
            if cold["outputs"] == initial["outputs"] or cold["tag"] != "B":
                raise ValueError("trainer step must change model output")
            for a, b in zip(initial["ranks"], cold["ranks"], strict=True):
                if not any(k.endswith(".weight_scale") and b["rows"][k] != v for k, v in a["rows"].items()):
                    raise ValueError("trainer step did not change scales")
            transfer(args, llm, report, cold)
        return report
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tp", type=int, choices=[1, 2], default=2)
    p.add_argument("--revision", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--unpacked", action="store_true")
    p.add_argument("--faults", action="store_true")
    args = p.parse_args()
    if bool(args.revision) != bool(args.reference) or args.cycles < 1:
        p.error("provide --revision and --reference together and a positive cycle count")
    report = run(args)
    args.output.write_text(json.dumps(report, allow_nan=False))
    print("PASS", args.output, flush=True)
