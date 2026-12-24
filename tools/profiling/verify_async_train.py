# SPDX-License-Identifier: Apache-2.0
"""Drive successive Qwen3-8B policy steps from an async TP2 rollout and compare each with a fresh engine."""

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from tools.profiling.stage_qwen3_revision import save_anonymous
from tools.profiling.verify_async_mxfp8 import (
    PROBE,
    Bridge,
    ShutdownOnce,
    check_drain,
    check_probe,
    digest,
    drain,
    rejected,
    request,
)
from tools.profiling.verify_hccl_reload import Rejected, validate_profile

# Use the same temperature for sampling and the two-action policy loss.
# With temperature 1, later steps can saturate and yield identical MXFP8 probes.
TEMPERATURE = 2.0


def examples(step):
    n = 19 + 3 * step
    return [
        f"Next after {n}? A: {n + 1}. B: {n - 1}. Answer:",
        f"Previous before {n + 2}? A: {n + 3}. B: {n + 1}. Answer:",
    ]


async def rollout(engine, version, step, choices):
    from vllm import SamplingParams

    batch = []
    for i, text in enumerate(examples(step)):
        params = SamplingParams(temperature=TEMPERATURE, seed=100 * step + i, max_tokens=1, allowed_token_ids=choices)
        result = None
        async for response in engine.generate(text, params, f"action-{step}-{i}"):
            result = response
        if result is None or not result.finished:
            raise ValueError("unfinished action")
        out = result.outputs[0]
        spans = [[s.version, s.start, s.end] for s in out.weight_versions or []]
        if spans != [[version, 0, 1]] or len(out.token_ids) != 1:
            raise ValueError("action came from the wrong version")
        action = choices.index(out.token_ids[0])
        batch.append(
            dict(ids=list(result.prompt_token_ids), action=action, spans=spans, reward=1 if action == i else -1)
        )
    return batch


class Trainer:
    """One dedicated thread owns the NPU context, optimizer and transfer group."""

    def __init__(self, root, stack):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.npu.set_device(2)
        torch.manual_seed(42)
        self.root = root
        self.stack = stack
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                root, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
            )
            .to("npu:2")
            .train()
        )
        # Exercise scale changes on both TP shards even when a nearly certain
        # action yields a tiny gradient. Limit L2 regularization to one matrix.
        target = self.model.model.layers[0].mlp.down_proj.weight
        self.target = target
        self.optim = torch.optim.SGD(
            [
                {"params": [target], "weight_decay": 0.5},
                {"params": [p for p in self.model.parameters() if p is not target]},
            ],
            lr=0.015625,
            foreach=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        choices = [self.tokenizer.encode(t, add_special_tokens=False) for t in ("A", "B")]
        if any(len(t) != 1 for t in choices) or choices[0] == choices[1]:
            raise ValueError("need two single-token actions")
        self.choices = [t[0] for t in choices]
        self.session = None

    def advance(self, step, batch, path):
        import torch

        start = perf_counter()
        self.optim.zero_grad(set_to_none=True)
        losses = []
        for text, sample in zip(examples(step), batch, strict=True):
            ids = sample["ids"]
            if ids != self.tokenizer.encode(text):
                raise ValueError("trainer/rollout token mismatch")
            logits = self.model(input_ids=torch.tensor([ids], device="npu:2"), use_cache=False).logits
            logps = (logits[0, -1, self.choices].float() / TEMPERATURE).log_softmax(0)
            loss = -logps[sample["action"]] * sample["reward"] / len(batch)
            loss.backward()
            losses.append(loss.item())
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
        if not norm.item() > 0:
            raise ValueError("no policy gradient")
        if self.target.grad is None:
            raise ValueError("target projection received no gradient")
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        torch.npu.synchronize()
        self.optimizer_seconds = perf_counter() - start
        # Hold an immutable checkpoint before the sender enumerates live parameters.
        path.mkdir()
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "generation_config.json",
            "merges.txt",
            "vocab.json",
            "chat_template.jinja",
        ):
            if (self.root / name).is_file():
                shutil.copyfile(self.root / name, path / name)
        cpu = {k: p.detach().cpu() for k, p in self.model.named_parameters()}
        save_anonymous(SimpleNamespace(named_parameters=cpu.items), path, self.stack)
        print("TRAINED", step, norm.item(), sum(losses), flush=True)
        return dict(step=step, temperature=TEMPERATURE, loss=sum(losses), norm=norm.item(), samples=batch)

    def close(self):
        if self.session is not None:
            self.session.shutdown()
            self.session = None
            self.client.shutdown_weight_transfer_engine()

    def send(self, bridge, fault, profile=False):
        import torch
        from vllm.distributed.weight_transfer.base import ModuleSource
        from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient
        from vllm.utils.network_utils import get_open_port

        from vllm_ascend.distributed.weight_transfer.hccl_engine import (
            HCCLTrainerInitInfo,
            HCCLTrainerWeightTransferEngine,
        )

        class Source(ModuleSource):
            def iter_full(self):
                self.sent = 0
                self.total = 0
                for name, weight in super().iter_full():
                    if self.omit and name == "lm_head.weight":
                        continue
                    if weight.device != torch.device("npu:2") or weight.dtype != torch.bfloat16:
                        raise ValueError("expected a live BF16 parameter")
                    self.sent += 1
                    self.total += weight.nbytes
                    yield name, weight

        if fault:
            self.close()
        if self.session is None:
            self.source = Source(self.model)
            self.source.omit = fault
            if fault:
                self.source.metadata = [m for m in self.source.metadata if m.name != "lm_head.weight"]
            self.client = LLMWeightSyncClient(bridge)
            info = HCCLTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=get_open_port(),
                rank=0,
                world_size=3,
                packed=True,
                packed_buffer_size_bytes=256 * 1024**2,
                packed_num_buffers=2,
            )
            self.session = HCCLTrainerWeightTransferEngine.trainer_init(info, client=self.client, source=self.source)
        self.client.llm = bridge
        if profile:
            bridge.collective_rpc("start_reload_profile")
        before = bridge.collective_rpc("reset_update_peak")
        start = perf_counter()
        try:
            self.session.send_weights()
        except Rejected:
            if not fault:
                raise
            self.close()
            return dict(errors=bridge.errors, tensors=self.source.sent)
        if fault:
            raise ValueError("incomplete policy committed")
        elapsed = perf_counter() - start
        memory = bridge.collective_rpc("update_memory")
        if profile:
            self.profiles = bridge.collective_rpc("stop_reload_profile")
            validate_profile(self.profiles, 2, self.source.total)
        return dict(
            tensors=self.source.sent,
            nbytes=self.source.total,
            metadata=bridge.metadata,
            before=before,
            memory=memory,
            seconds=elapsed,
        )


class HcclBridge(Bridge):
    def __init__(self, engine, version, *, fault=False):
        super().__init__(engine, version)
        self.fault = fault

    def update_weights(self, req):
        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

        self.metadata = len(req["update_info"].get("names") or [])
        self.call(self.engine.update_weights(WeightTransferUpdateRequest(**req)))
        self.checked.append(self.call(rejected(self.engine, "received-" + self.version)))

    def finish_weight_update(self, weight_version=None):
        if self.fault:
            self.errors = self.collective_rpc("probe_rejection")
            raise Rejected("missing head")
        return super().finish_weight_update(weight_version)


async def snapshot(engine, step, generation):
    version = await engine.get_weight_version()
    miss = await request(engine, "first-" + version, PROBE, 16, version)
    hit = await request(engine, "repeat-" + version, PROBE, 16, version)
    ranks = []
    for raw in await engine.collective_rpc("inspect_rank"):
        state = json.loads(raw)
        if state["incomplete"] or state["active"] or state["graph_mode"] != "FULL_DECODE_ONLY":
            raise ValueError("rank not ready")
        weights = state["rows"]
        scales = {k: v for k, v in weights.items() if k.endswith(".weight_scale")}
        ranks.append(
            dict(
                rank=state["rank"],
                generation=state["generation"],
                count=len(weights),
                scales=len(scales),
                manifest=digest(weights),
                scale=digest(scales),
            )
        )
    ranks.sort(key=lambda r: r["rank"])
    print("RANK_DIGESTS", step, [(r["manifest"][:12], r["scale"][:12]) for r in ranks], flush=True)
    print("PROBE", step, generation, version, miss["scores"][:12], miss["cached"], hit["cached"], flush=True)
    return dict(
        tag=step,
        generation=generation,
        version=version,
        miss=miss,
        hit=hit,
        ranks=ranks,
        manifest=digest([r["manifest"] for r in ranks]),
        scale=digest([r["scale"] for r in ranks]),
    )


def round_timing(clock, optimizer):
    """All timestamps are from the parent process monotonic clock."""
    return dict(
        actions=clock["sampled"] - clock["begin"],
        optimizer=optimizer,
        staging=clock["streams"] - clock["sampled"] - optimizer,
        stream_start=clock["pause"] - clock["streams"],
        drain=clock["drained"] - clock["pause"],
        paused_after_drain=clock["resumed"] - clock["drained"],
        pause=clock["resumed"] - clock["pause"],
        total=clock["resumed"] - clock["begin"],
    )


def check_timing(row):
    u = row["update"]
    validate_profile(row["profiles"], 2, u["nbytes"])
    t = row["timing"]
    if not all(0 < d < math.inf for d in t.values()):
        raise ValueError("invalid duration")
    if not math.isclose(t["drain"] + t["paused_after_drain"], t["pause"]):
        raise ValueError("inconsistent pause")
    expected = sum(t[k] for k in ("actions", "optimizer", "staging", "stream_start", "pause"))
    if (
        not math.isclose(t["total"], expected)
        or u["seconds"] > t["paused_after_drain"]
        or t["stream_start"] + t["drain"] > row["drain_window"]
        or t["stream_start"] + t["pause"] > row["window"]
    ):
        raise ValueError("inconsistent round timing")


async def train(engine, args, stack, root):
    loop = asyncio.get_running_loop()
    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    report = dict(cards=cards, steps=args.steps, changes=[], rounds=[await snapshot(engine, 0, 0)], cold=[])
    report["profile"] = args.profile
    with ThreadPoolExecutor(max_workers=1) as pool:
        trainer = await loop.run_in_executor(pool, Trainer, args.model, stack)
        try:
            for step in range(1, args.steps + 1):
                old, new = f"policy-{step - 1}", f"policy-{step}"
                clock = {"begin": perf_counter()}
                batch = await rollout(engine, old, step, trainer.choices)
                clock["sampled"] = perf_counter()
                training = await loop.run_in_executor(pool, trainer.advance, step, batch, root / new)
                start = perf_counter()
                clock["streams"] = start
                row = await drain(engine, old, new, clock=clock if args.profile else None)
                row["training"] = training
                row["drain_window"] = perf_counter() - start
                if step == 2:
                    bad = HcclBridge(engine, "failed-" + new, fault=True)
                    row["fault"] = await loop.run_in_executor(pool, trainer.send, bad, True)
                    row["unpublished"] = await engine.get_weight_version()
                    if row["unpublished"] != old:
                        raise ValueError("bad version published")
                    row["retries"].extend(bad.checked)
                    row["retries"].append(await rejected(engine, "failed-" + new))
                bridge = HcclBridge(engine, new)
                row["update"] = await loop.run_in_executor(pool, trainer.send, bridge, False, args.profile)
                row["retries"].extend(bridge.checked)
                if await engine.get_weight_version() != new:
                    raise ValueError("new version not published")
                row["retries"].append(await rejected(engine, "published-" + new))
                await engine.resume_generation()
                clock["resumed"] = perf_counter()
                if await engine.is_paused():
                    raise ValueError("resume failed")
                row["window"] = perf_counter() - start
                if args.profile:
                    row["profiles"] = trainer.profiles
                    row["timing"] = round_timing(clock, trainer.optimizer_seconds)
                    print("TIMING", new, row["timing"], flush=True)
                print("TRANSFER", new, row["update"], flush=True)
                report["changes"].append(row)
                report["rounds"].append(await snapshot(engine, step, step))
        finally:
            await loop.run_in_executor(pool, trainer.close)
    return report


async def run(args, stack, root):
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    SamplingParams(temperature=TEMPERATURE, max_tokens=1)

    class Engine(ShutdownOnce, AsyncLLM):
        pass

    config = AsyncEngineArgs(
        model=str(args.model),
        dtype="bfloat16",
        seed=42,
        tensor_parallel_size=2,
        quantization_config={"linear": "mxfp8"},
        weight_transfer_config={"backend": "hccl"},
        additional_config={"rl_config": {"enabled": True}},
        worker_extension_cls="tools.profiling.verify_hccl_reload.HcclAudit",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        enable_prefix_caching=True,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.45,
    )
    engine = Engine.from_engine_args(config)
    try:
        await engine.update_weight_version(f"policy-{args.cold or 0}")
        if args.cold:
            return dict(
                cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","), result=await snapshot(engine, args.cold, 0)
            )
        return await train(engine, args, stack, root)
    finally:
        engine.shutdown(timeout=30)


def validate_snapshot(s, step, gen):
    if s["tag"] != step or s["generation"] != gen or s["version"] != f"policy-{step}":
        raise ValueError("wrong policy")
    ranks = s["ranks"]
    if [r["rank"] for r in ranks] != [0, 1] or any(
        (r["count"], r["scales"], r["generation"]) != (435, 144, gen) for r in ranks
    ):
        raise ValueError("incomplete TP snapshot")
    for key in ("scale", "manifest"):
        if s[key] != digest([r[key] for r in ranks]):
            raise ValueError("inconsistent rank digest")
    check_probe(s, s)
    if any(s["miss"][key] != s["hit"][key] for key in ("ids", "prompt", "scores", "input_tokens")):
        raise ValueError("cached prefix altered output")


def validate(report):
    n = report["steps"]
    rounds = report["rounds"]
    cards = report["cards"]
    if (
        n < 3
        or len(cards) != 3
        or len(set(cards)) != 3
        or len(rounds) != n + 1
        or len(report["cold"]) != n
        or len(report["changes"]) != n
    ):
        raise ValueError("incomplete policy chain")
    validate_snapshot(rounds[0], 0, 0)
    for step, (change, current, cold) in enumerate(zip(report["changes"], rounds[1:], report["cold"], strict=True), 1):
        old, new = f"policy-{step - 1}", f"policy-{step}"
        if change["old"] != old or change["new"] != new or cold["cards"] != cards[:2]:
            raise ValueError("wrong reference or transition")
        validate_snapshot(current, step, step)
        validate_snapshot(cold["result"], step, 0)
        check_probe(current, cold["result"])
        if current["miss"]["prompt"] != rounds[0]["miss"]["prompt"]:
            raise ValueError("different prefix")
        t = change["training"]
        if (
            t["temperature"] != TEMPERATURE
            or t["step"] != step
            or not math.isfinite(t["loss"])
            or not 0 < t["norm"] < math.inf
            or len(t["samples"]) != 2
        ):
            raise ValueError("invalid optimizer step")
        for i, s in enumerate(t["samples"]):
            if (
                s["action"] not in (0, 1)
                or s["reward"] != (1 if s["action"] == i else -1)
                or s["spans"] != [[old, 0, 1]]
                or not s["ids"]
            ):
                raise ValueError("stale policy or incorrect reward")
        profile = report.get("profile", False)
        if ("profiles" in change) != profile or ("timing" in change) != profile:
            raise ValueError("incomplete profiling")
        if profile:
            check_timing(change)
        check_drain(change, old)
        expected = ["draining-" + new, "drained-" + new]
        if ("fault" in change) != (step == 2) or change["trace_ranks"] != 2:
            raise ValueError("missing TP trace or unexpected fault")
        if step == 2:
            fault = change["fault"]
            errors = sorted(fault["errors"], key=lambda r: r["rank"])
            if (
                change["unpublished"] != old
                or fault["tensors"] != 398
                or [r["rank"] for r in errors] != [0, 1]
                or any(
                    not r["blocked"]
                    or r["generation"] != 1
                    or "missing 1 tensors" not in r["reason"]
                    or "lm_head.weight" not in r["reason"]
                    for r in errors
                )
            ):
                raise ValueError("failed update not isolated")
            expected += ["received-failed-" + new, "failed-" + new]
        if change["retries"] != expected + ["received-" + new, "published-" + new]:
            raise ValueError("incomplete rejection checks")
        u = change["update"]
        if (
            u["tensors"] != 399
            or u["metadata"] != (399 if step <= 2 else 0)
            or u["nbytes"] != 16_381_470_720
            or u["nbytes"] != report["changes"][0]["update"]["nbytes"]
            or not 0 < u["seconds"] <= change["window"] < math.inf
            or not 0 < change["drain_window"] < change["window"]
            or len(u["memory"]) != 2
            or len(u["before"]) != 2
        ):
            raise ValueError("invalid HCCL evidence")
        for rank, (before, mem) in enumerate(zip(u["before"], u["memory"], strict=True)):
            if not (0 < before == mem["after"] == report["changes"][0]["update"]["before"][rank] <= mem["peak"]):
                raise ValueError("allocation drift")
    for rank in (0, 1):
        if len({s["ranks"][rank]["scale"] for s in rounds}) != n + 1:
            raise ValueError("repeated rank scales")
    if len({s["miss"]["scores"] for s in rounds}) != n + 1:
        raise ValueError("repeated probe scores")


def check_devices(devices, cold):
    ids = list(map(int, devices.split(",")))
    if len(ids) != (2 if cold else 3) or ids != sorted(set(ids)) or ids[0] < 0:
        raise ValueError("expose ascending NPU IDs, TP2 first and a separate trainer for the live run")
    return devices.split(",")


def main(args):
    cards = check_devices(os.environ["ASCEND_RT_VISIBLE_DEVICES"], args.cold)
    if args.output.exists():
        raise FileExistsError(args.output)
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        report = asyncio.run(run(args, stack, root))
        if not args.cold:
            for step in range(1, args.steps + 1):
                path = root / f"cold-{step}.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "tools.profiling.verify_async_train",
                        str(root / f"policy-{step}"),
                        str(path),
                        "--cold",
                        str(step),
                    ],
                    check=True,
                    env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(cards[:2])),
                )
                report["cold"].append(json.loads(path.read_text()))
            try:
                validate(report)
            except Exception:
                with args.output.with_suffix(".failed.json").open("x") as f:
                    json.dump(report, f, allow_nan=False)
                raise
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("PASS", args.output.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--profile", action="store_true", help="Time the live round and trace each successful HCCL update")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--steps", type=int, choices=range(3, 9), default=3)
    group.add_argument("--cold", type=int, choices=range(1, 9))
    args = p.parse_args()
    if args.cold and args.profile:
        p.error("--profile needs live training")
    main(args)
