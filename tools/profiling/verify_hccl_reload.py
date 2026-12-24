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
    def start_reload_profile(self):
        """Time only the worker handling one refresh. No stream waits inside event probes."""
        from contextlib import ExitStack
        from unittest.mock import patch

        import torch

        from vllm_ascend.quantization.methods.online import linear

        self.timings = {"broadcast": [], "quantize": [], "layout": []}
        self.sync_seconds = []
        self.received = 0

        def watch(key, fn):
            def wrapped(*args, **kwargs):
                stream = torch.npu.current_stream()
                if key == "broadcast":
                    if kwargs.get("stream", stream) != stream:
                        raise RuntimeError("unexpected transfer stream")
                    self.received += args[0].nbytes
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record(stream)
                value = fn(*args, **kwargs)
                end.record(stream)
                self.timings[key].append((begin, end))
                return value

            return wrapped

        group = self.weight_transfer_engine.model_update_group
        scheme = linear.AscendW8A8MXFP8DynamicLinearMethod
        original_sync = self.synchronize_device

        def sync():
            start = perf_counter()
            value = original_sync()
            self.sync_seconds.append(perf_counter() - start)
            return value

        with ExitStack() as stack:
            stack.enter_context(patch.object(group, "broadcast", watch("broadcast", group.broadcast)))
            stack.enter_context(patch.object(linear, "_mx_quantize", watch("quantize", linear._mx_quantize)))
            stack.enter_context(
                patch.object(
                    scheme, "process_weights_after_loading", watch("layout", scheme.process_weights_after_loading)
                )
            )
            stack.enter_context(patch.object(self, "synchronize_device", sync))
            self.probes = stack.pop_all()

    def stop_reload_profile(self):
        import torch

        self.clear_reload_probes()
        torch.npu.synchronize()
        stats = {
            key: dict(calls=len(events), ms=sum(a.elapsed_time(b) for a, b in events))
            for key, events in self.timings.items()
        }
        stats.update(sync_ms=sum(self.sync_seconds) * 1000, sync_calls=len(self.sync_seconds), received=self.received)
        del self.timings, self.sync_seconds
        return stats

    def clear_reload_probes(self):
        self.probes.close()
        del self.probes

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

    def full_expert_hashes(self):
        from tools.profiling.qwen35_fsdp_turbo import collect_full_experts

        return collect_full_experts(self.get_model())

    def inspect_rank(self):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        data = json.loads(self.snapshot_revision())
        if (
            get_tensor_model_parallel_world_size() == 2
            and self.vllm_config.model_config.hf_config.model_type == "qwen3_5_moe"
        ):
            from tools.profiling.verify_qwen35_mxfp8_moe import ExpertAudit

            audit = json.loads(ExpertAudit.inspect_experts(self))
            data["experts"] = {key: audit[key] for key in ("methods", "rows")}
        data.update(
            graph_mode=str(self.vllm_config.compilation_config.cudagraph_mode),
            rank=get_tensor_model_parallel_rank(),
            device=torch.npu.current_device(),
            incomplete=bool(self._incomplete_weight_updates),
            active=self._weight_update_active,
        )
        return json.dumps(data)


def full_experts(llm):
    from tools.profiling.qwen35_fsdp_turbo import validate_full_experts

    leader, peer = llm.collective_rpc("full_expert_hashes")
    if peer:
        raise ValueError("unexpected secondary expert digest")
    validate_full_experts(leader)
    return leader


def capture(llm, tag, tp, eager=False, *, top5=False):
    from vllm import SamplingParams

    prompts = [
        "Next after 41? A: 42. B: 40. Answer:",
        "Next after 17? A: 16. B: 18. Answer:",
        "The capital of France is",
        "北京是",
    ]
    if not eager:
        llm.collective_rpc("mx_trace_start")
    generate_seconds = 0
    outputs = []
    candidates = []
    try:
        for prompt in prompts:
            params = SamplingParams(temperature=0, max_tokens=8, logprobs=5 if top5 else 1, ignore_eos=True)
            start = perf_counter()
            response = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            generate_seconds += perf_counter() - start
            ids = list(response.token_ids)
            if top5:
                candidates.append(
                    [sorted([(int(k), v.logprob) for k, v in step.items()]) for step in response.logprobs]
                )
            outputs.append(dict(ids=ids, logits=[p[t].logprob for p, t in zip(response.logprobs, ids, strict=True)]))
    finally:
        calls = [{} for _ in range(tp)] if eager else llm.collective_rpc("mx_trace_stop")
    replays = [{str(k): v for k, v in r.items()} for r in calls]
    ranks = sorted(map(json.loads, llm.collective_rpc("inspect_rank")), key=lambda r: r["rank"])
    if len(outputs) != 4 or any(len(out["ids"]) != 8 for out in outputs):
        raise RuntimeError("expected four complete eight-token generations")
    if any(r["graph_mode"] != ("NONE" if eager else "FULL_DECODE_ONLY") for r in ranks):
        raise RuntimeError("worker graph mode differs from request")
    if replays != [{} if eager else {"1": 28}] * tp or [r["rank"] for r in ranks] != list(range(tp)):
        raise RuntimeError(f"incomplete TP/graph coverage {replays}")
    if any(r["active"] or r["incomplete"] for r in ranks):
        raise RuntimeError("invalid worker state after successful generation")
    print("ROUND", tag, [(r["rank"], r["device"], r["generation"], len(r["rows"])) for r in ranks], replays, flush=True)
    result = dict(tag=tag, outputs=outputs, ranks=ranks, replays=replays, generate_seconds=generate_seconds)
    if top5:
        result["candidates"] = candidates
    return result


def check_round(ref, got, version):
    if not ref["ranks"] or got["tag"] != ref["tag"] or got["replays"] != ref["replays"]:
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

        def start_weight_update(self):
            start = perf_counter()
            super().start_weight_update()
            self.start_seconds = perf_counter() - start

        def update_weights(self, update_info):
            self.metadata_count = len(update_info.get("names") or [])
            start = perf_counter()
            super().update_weights(inject_fault(update_info, self.fault))
            self.update_seconds = perf_counter() - start

        def finish_weight_update(self, weight_version=None):
            if self.fault:
                self.rejected = self.llm.collective_rpc("probe_rejection")
                raise Rejected(self.fault)
            start = perf_counter()
            super().finish_weight_update(f"revision-{self.version}")
            self.finish_seconds = perf_counter() - start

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

    def reject_invalid(generation):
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
                    or any(
                        expected not in r["reason"] or r["generation"] != generation or not r["blocked"] for r in errors
                    )
                    or llm.get_weight_version() != prior
                    or bad.sent != (398 if fault == "missing" else 399)
                ):
                    raise RuntimeError(f"unexpected rejection {errors}") from None
                report["faults"].append(dict(fault=fault, tensors=bad.sent, errors=errors, previous=prior))
                print("REJECTED", fault, bad.sent, len(errors), flush=True)
            else:
                raise RuntimeError("malformed transfer was committed")
            finally:
                session.shutdown()
                llm.shutdown_weight_transfer_engine()

    engine = None
    try:
        for tag, ref in [("B", cold), ("A", report["rounds"][0])] * args.cycles:
            version = len(report["rounds"])
            if args.faults and version == args.fault_after + 1:
                if engine is not None:
                    engine.shutdown()
                    llm.shutdown_weight_transfer_engine()
                    engine = None
                reject_invalid(version - 1)
            fresh = engine is None
            if fresh:
                engine = HCCLTrainerWeightTransferEngine.trainer_init(
                    replace(info, master_port=get_open_port()), client=client, source=source
                )
                print("CONNECTED", engine.device.index, flush=True)
                if engine.device.index != trainer:
                    raise RuntimeError("wrong sender device")
            source._module = models[tag]
            client.version = version
            client.metadata_count = None
            if args.profile:
                llm.collective_rpc("start_reload_profile")
            try:
                before = llm.collective_rpc("reset_update_peak")
                start = perf_counter()
                engine.send_weights()
                seconds = perf_counter() - start
                memory = llm.collective_rpc("update_memory")
            except Exception:
                if args.profile:
                    llm.collective_rpc("clear_reload_probes")
                raise
            profiles = llm.collective_rpc("stop_reload_profile") if args.profile else []
            if args.profile:
                print("PROFILE", version, profiles, flush=True)
                validate_profile(profiles, args.tp, sum(p.nbytes for p in models[tag].parameters()))
            print("UPDATED", version, tag, source.sent, client.metadata_count, seconds, flush=True)
            if source.sent != 399 or client.metadata_count != (399 if fresh else 0):
                raise ValueError("unexpected tensor or metadata count")
            result = capture(llm, tag, args.tp, args.eager)
            result["published"] = llm.get_weight_version()
            if result["published"] != f"revision-{version}":
                raise RuntimeError("coordinator and ranks disagree on revision")
            check_round(ref, result, version)
            result.update(
                profiles=profiles,
                start_seconds=client.start_seconds,
                update_seconds=client.update_seconds,
                finish_seconds=client.finish_seconds,
                seconds=seconds,
                tensors=source.sent,
                metadata_count=client.metadata_count,
                before=before,
                memory=memory,
            )
            report["rounds"].append(result)
    finally:
        if engine is not None:
            engine.shutdown()
            llm.shutdown_weight_transfer_engine()


def validate_profile(profiles, tp, expected_bytes):
    import math

    if len(profiles) != tp:
        raise ValueError("missing worker profile")
    for rank in profiles:
        if (
            rank["received"] != expected_bytes
            or rank["broadcast"]["calls"] < 1
            or rank["quantize"]["calls"] != 144
            or rank["layout"]["calls"] != 144
            or rank["sync_calls"] < 1
        ):
            raise ValueError("unexpected profile coverage")
        times = [rank[key]["ms"] for key in ("broadcast", "quantize", "layout")] + [rank["sync_ms"]]
        if any(not math.isfinite(t) or t < 0 for t in times):
            raise ValueError("invalid phase duration")


def build_rollout(
    args, *, worker_extension_cls="tools.profiling.verify_hccl_reload.HcclAudit", context=512, online=True
):
    from vllm import LLM

    if getattr(args, "gpqa", None):
        context = 8448
    moe = getattr(args, "qwen35_moe", False)
    recipe = {"linear": "mxfp8"}
    if moe:
        recipe.update(moe="mxfp8", ignore=["visual.*"])
    return LLM(
        model=str(args.model),
        dtype="bfloat16",
        seed=42,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=getattr(args, "ep", False),
        quantization_config=recipe if online else None,
        language_model_only=moe,
        weight_transfer_config={"backend": "hccl"},
        additional_config={"rl_config": {"enabled": True}},
        worker_extension_cls=worker_extension_cls,
        enforce_eager=args.eager,
        compilation_config={}
        if args.eager
        else {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        max_model_len=context,
        max_num_seqs=4,
        max_num_batched_tokens=1024 if context <= 1024 else 8192,
        enable_prefix_caching=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=(6 if moe else 1) * 1024**3,
        gpu_memory_utilization=0.90 if moe else 0.45,
    )


def run(args):
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    count = args.tp + int(bool(args.revision))
    if len(cards) != count or len(set(map(int, cards))) != count:
        raise ValueError("expose the inference ranks first, then a separate sender for a live run")
    llm = build_rollout(args)
    try:
        initial = capture(llm, "A" if args.revision or args.top5 else "B", args.tp, args.eager, top5=args.top5)
        if getattr(args, "gpqa", None):
            from tools.profiling.reload_gpqa import RevisionScores

            RevisionScores(args.gpqa).collect(llm, initial)
        if args.qwen35_moe and args.tp == 2:
            initial["full_experts"] = full_experts(llm)
        report = dict(cards=cards, tp=args.tp, rounds=[initial], eager=args.eager, ep=args.ep)
        if args.revision:
            reference = json.loads(args.reference.read_text())
            if (
                reference["cards"] != cards[:-1]
                or len(reference["rounds"]) != 1
                or reference.get("eager", False) != args.eager
            ):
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
    p.add_argument("--fault-after", type=int, default=0, help="Complete this many updates before injecting faults")
    p.add_argument(
        "--top5", action="store_true", help="Collect five raw candidate logits for the original Qwen3.5 model only"
    )
    p.add_argument("--ep", action="store_true", help="Shard the Qwen3.5 experts across both rollout ranks")
    p.add_argument("--qwen35-moe", action="store_true", help="Load a cold Qwen3.5-35B-A3B reference")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--profile", action="store_true", help="Trace HCCL and MXFP8 phases using NPU events")
    p.add_argument("--gpqa", type=Path, help="Check GPQA Diamond on the cold Qwen3.5 reference")
    args = p.parse_args()
    if args.gpqa and (not args.qwen35_moe or args.revision or args.top5):
        p.error("--gpqa requires a Qwen3.5 cold B reference")
    if (
        not 0 <= args.fault_after < 2 * args.cycles
        or (args.fault_after and not args.faults)
        or (not args.revision and (args.faults or args.profile or args.unpacked))
    ):
        p.error("fault injection needs a live run and a subsequent complete update")
    if args.top5 and (not args.qwen35_moe or args.revision):
        p.error("top5 is a standalone Qwen3.5 checkpoint diagnostic")
    if args.ep and (not args.qwen35_moe or args.tp != 2):
        p.error("expert parallel verification requires Qwen3.5 TP2")
    if args.qwen35_moe and args.revision:
        p.error("Qwen3.5 only supports a cold reference here")
    if bool(args.revision) != bool(args.reference) or args.cycles < 1:
        p.error("provide --revision and --reference together and a positive cycle count")
    report = run(args)
    args.output.write_text(json.dumps(report, allow_nan=False))
    print("PASS", args.output, flush=True)
