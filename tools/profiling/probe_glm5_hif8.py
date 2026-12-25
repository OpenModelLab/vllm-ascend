# SPDX-License-Identifier: Apache-2.0
"""Pair GLM-5.3-Flash BF16 and online HiF8 GPQA on four or eight A5 devices."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tools.profiling.eval_glm5_arithmetic import ArithmeticAudit
from tools.profiling.probe_glm5_block_fp8 import FixedArrival
from tools.profiling.probe_glm5_gpqa import score, verify
from tools.profiling.probe_glm5_graph import BATCHES, GlmGraphAudit, benchmark
from tools.profiling.probe_mxfp8_capacity import graph_trial
from tools.profiling.verify_glm5_online import SPEC


def settings(source, world=8):
    if world not in (4, 8) or (world == 4 and source == "bf16"):
        raise ValueError("Expected TP8 for BF16 or TP4/TP8 for HiF8")
    cfg = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=world,
        enable_expert_parallel=True,
        enforce_eager=False,
        seed=42,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=8,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        logprobs_mode="raw_logits",
        safetensors_load_strategy="lazy",
        disable_log_stats=False,
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(BATCHES)),
    )
    if source == "online":
        cfg.update(
            load_format="ascend_online",
            quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
        )
    elif source == "offline":
        cfg.update(quantization="ascend")
    elif source != "bf16":
        raise ValueError("Expected BF16, offline or online HiF8")
    return cfg


class PrecisionAudit(GlmGraphAudit):
    def precision_weights(self, source, digests=False):
        if digests:
            from tools.profiling.reference_glm5_hif8 import inspect_hif8

            result = inspect_hif8(self.get_model(), self.rank, source)
        else:
            result = json.loads(ArithmeticAudit.arithmetic_weights(self, source))
        result["captured"] = sorted(self.model_runner.cudagraph_manager.captured_token_counts())
        return json.dumps(result)

    def precision_reference(self, root):
        from tools.profiling.reference_glm5_hif8 import verify_rank

        return json.dumps(verify_rank(self.get_model(), Path(root), self.rank))


def run(
    model,
    source,
    payload,
    reference=False,
    interim=None,
    offline=None,
    digests=False,
    world=8,
    timing=False,
    load_audit=None,
):
    from vllm import LLM, SamplingParams

    if load_audit is None:
        verify(**payload)
    elif (
        load_audit not in ("control", "trace")
        or payload is not None
        or source != "online"
        or world != 4
        or not digests
        or reference
        or interim
        or timing
    ):
        raise ValueError("Load audit requires online --tp 4 --digests without GPQA, timing or reconstruction")
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if (source == "offline") != (offline is not None) or (offline is not None and not digests):
        raise ValueError("Offline mode requires --offline and --digests")
    if (
        (world == 8 and cards != list("01234567"))
        or len(cards) != world
        or len(set(cards)) != world
        or not set(cards) <= set("01234567")
    ):
        raise ValueError("Unexpected TP device list")
    if (
        (reference and (source != "online" or world != 8))
        or (world == 4 and not digests)
        or (source == "bf16" and (digests or timing))
    ):
        raise ValueError("TP4 needs HiF8 digests. BF16 reconstruction requires online TP8")
    hashes = {
        f: hashlib.sha256((model / f).read_bytes()).hexdigest()
        for f in (
            "config.json",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }
    checkpoint = None
    if offline is not None:
        from tools.profiling.export_glm5_hif8 import manifest

        checkpoint = manifest(model, offline)
    cfg = settings(source, world)
    started_ns = time.time_ns()
    start = time.perf_counter()
    worker = {}
    if load_audit:
        cls = "GlmTraceWorker" if load_audit == "trace" else "ParallelLoadWorker"
        worker["worker_cls"] = "tools.profiling.online_quant_worker." + cls
    llm = LLM(
        model=str(offline or model),
        **worker,
        worker_extension_cls="tools.profiling.probe_glm5_hif8.PrecisionAudit",
        **cfg,
    )
    try:
        ready = time.perf_counter() - start
        print("READY", source, ready, flush=True)
        ranks = sorted(
            map(json.loads, llm.collective_rpc("precision_weights", args=(source, digests))), key=lambda r: r["rank"]
        )
        print("AUDIT", [(r["rank"], len(r["rows"]), r["captured"]) for r in ranks], flush=True)
        names = []
        for row in ranks[0]["rows"]:
            name = row["name"] + "." + row["key"]
            names.append(name)
            if source != "bf16":
                names.append(name + "_scale")
        before = llm.collective_rpc("glm_addresses", args=(names,))
        params = SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=16)
        trials = []
        for b in BATCHES:
            trials.append(graph_trial(llm, params, b, 128, fixed=True))
            print("REPLAY", b, trials[-1]["replays"], flush=True)
        if load_audit:
            after = llm.collective_rpc("glm_addresses")
            loads = sorted(map(json.loads, llm.collective_rpc("online_load_report")), key=lambda x: x["rank"])
            for load in loads:
                if load_audit == "trace":
                    print(
                        "HISTORY",
                        load["rank"],
                        load["trace_length"],
                        load["history_limit"],
                        sum("free" in unit for unit in load["units"].values()),
                        flush=True,
                    )
                for unit in load.get("units", {}).values():
                    unit.pop("address")
                    unit.pop("stream", None)
            print(
                "PEAK", [(r["rank"], r["after"]["peak_allocated"], len(r.get("units", {}))) for r in loads], flush=True
            )
            return dict(
                source=source,
                cards=cards,
                config=cfg,
                hashes=hashes,
                ready=ready,
                ranks=ranks,
                before=before,
                after=after,
                trials=trials,
                load_audit=load_audit,
                loads=loads,
            )
        runs = []
        for _ in range(2):
            llm.collective_rpc("start_batch_trace")
            try:
                item = score(FixedArrival(llm, 4), **payload)["gpqa"]
            finally:
                steps = llm.collective_rpc("finish_batch_trace")
            runs.append(dict(steps=steps, gpqa=item))
        params = SamplingParams(temperature=0, seed=42, ignore_eos=True, max_tokens=128)
        bench = {str(b): benchmark(llm, b, params, timing=timing) for b in BATCHES}
        if timing:
            from tools.profiling.probe_glm5_graph import short_trials

            short = short_trials(llm)
        after = llm.collective_rpc("glm_addresses")
        result = dict(
            source=source,
            cards=cards,
            config=cfg,
            hashes=hashes,
            ready=ready,
            ranks=ranks,
            before=before,
            after=after,
            trials=trials,
            runs=runs,
            bench=bench,
        )
        if timing:
            result.update(short=short, started_ns=started_ns, finished_ns=time.time_ns())
        if checkpoint is not None:
            result["checkpoint"] = checkpoint
        if interim is not None:
            with interim.open("x") as snapshot:
                interim.chmod(0o600)
                json.dump(result, snapshot, allow_nan=False)
        if reference:
            checks = llm.collective_rpc("precision_reference", args=(str(model),))
            result["checks"] = sorted(map(json.loads, checks), key=lambda r: r["rank"])
            print("VERIFIED", len(checks), flush=True)
        return result
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", choices=["bf16", "online", "offline"])
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="?")
    p.add_argument("--load-audit", choices=("control", "trace"), help="TP4 cold load and graph checks without GPQA")
    p.add_argument("--reference", action="store_true", help="Check the HiF8 projections after measurement")
    p.add_argument("--interim", type=Path, help="Private snapshot of measurements before reconstruction")
    p.add_argument("--offline", type=Path, help="Sealed temporary ModelSlim checkpoint")
    p.add_argument("--digests", action="store_true", help="Record HiF8 dispatch, expert ownership and logical SHA-256")
    p.add_argument("--tp", type=int, choices=(4, 8), default=8)
    p.add_argument("--timing", action="store_true", help="Record queue and prefill timing plus rotated short trials")
    args = p.parse_args()
    if bool(args.inputs) == bool(args.load_audit):
        p.error("Provide either GPQA inputs or --load-audit")
    with args.output.open("x") as f:
        args.output.chmod(0o600)
        json.dump(
            run(
                args.model,
                args.source,
                json.loads(args.inputs.read_bytes()) if args.inputs else None,
                args.reference,
                args.interim,
                args.offline,
                args.digests,
                args.tp,
                args.timing,
                args.load_audit,
            ),
            f,
            allow_nan=False,
        )
