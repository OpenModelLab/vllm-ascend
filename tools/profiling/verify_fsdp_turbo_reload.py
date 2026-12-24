# SPDX-License-Identifier: Apache-2.0
"""Exercise real FSDPTurbo training shards and Ascend online MXFP8 reload."""

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from time import perf_counter

from tools.profiling.stage_qwen3_revision import save_anonymous
from tools.profiling.verify_hccl_reload import Rejected, build_rollout, capture, check_round

COUNT = 399
FULL_BYTES = 16381470720
TRAINERS = 2


def open_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def local_shards(module, device):
    import torch
    from torch.distributed.tensor import DTensor, Replicate, Shard

    shards = {}
    for name, p in module.named_parameters():
        if not isinstance(p, DTensor) or p.dtype != torch.bfloat16:
            raise ValueError(f"expected sharded BF16 {name}")
        shard = p.to_local().detach()
        if (
            [x.dim for x in p.placements if isinstance(x, Shard)] != [0]
            or not all(isinstance(x, (Replicate, Shard)) for x in p.placements)
            or p.device_mesh.mesh.flatten().tolist() != [0, 1]
            or shard.nbytes * TRAINERS != p.nbytes
            or shard.device != device
        ):
            raise ValueError(f"unexpected layout {name} {p.placements} {shard.shape} {shard.device}")
        shards[name] = shard
    if len(shards) != COUNT or sum(x.nbytes for x in shards.values()) * TRAINERS != FULL_BYTES:
        raise ValueError("expected half of Qwen3-8B on each trainer")
    return shards


def train(args, rank, device):
    import torch
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    plan = FSDPPlanConfig(
        apply_modules={"model.layers.{*}": {}, "model.embed_tokens": {}, "lm_head": {}},
        param_dtype="bf16",
        reduce_dtype="fp32",
    )
    config = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=TRAINERS, fsdp_plan=plan))
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
    )
    if base.config.model_type != "qwen3" or base.config.num_hidden_layers != 36:
        raise ValueError("expected Qwen3-8B")
    trainer = FSDPTurbo(config, base.to(device)).train()
    shard_a = {k: x.clone() for k, x in local_shards(trainer.model, device).items()}
    print("SHARDED", rank, len(shard_a), sum(x.nbytes for x in shard_a.values()), flush=True)
    optimizer = torch.optim.SGD(trainer.parameters(), lr=0.05, foreach=False)
    prompts = ["Next after 41? A: 42. B: 40. Answer:", "Next after 17? A: 16. B: 18. Answer:"]
    tokens = tok(prompts[rank], return_tensors="pt").to(device)
    choices = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(x) != 1 for x in choices):
        raise ValueError("expected single-token choices")
    labels = torch.tensor([x[0] for x in choices], device=device)
    logits = trainer(**tokens, use_cache=False).logits[:, -1].index_select(1, labels).float()
    logps = torch.log_softmax(logits, dim=-1)
    action = torch.multinomial(logps.detach().cpu().exp(), 1, generator=torch.Generator().manual_seed(42 + rank))
    reward = 1 if int(action[0, 0]) == rank else -1
    loss = -logps.gather(1, action.to(device)).mean() * reward
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    shard_b = {k: x.clone() for k, x in local_shards(trainer.model, device).items()}
    # Batch the 399 device checks so the validation pays for one host read.
    changed = torch.stack([torch.any(shard_a[k] != x) for k, x in shard_b.items()]).sum().item()
    stats = dict(
        rank=rank,
        local_bytes=sum(x.nbytes for x in shard_b.values()),
        params=len(shard_b),
        changed=changed,
        action=int(action[0, 0]),
        reward=reward,
        loss=loss.item(),
        norm=norm.item(),
    )
    if not (stats["changed"] and stats["norm"] > 0 and math.isfinite(stats["loss"])):
        raise ValueError("trainer step did not update local weights")
    print("TRAINED", stats, flush=True)
    return trainer, {"A": shard_a, "B": shard_b}, stats


def cold_checkpoint(rank, module, device, args, root, stack):
    """Reconstruct B by rank order, independently of ModuleSource and DTensor.full_tensor."""
    import torch
    import torch.distributed as dist

    weights = {}
    for name, x in local_shards(module, device).items():
        full = torch.empty((2 * x.shape[0], *x.shape[1:]), device=device, dtype=x.dtype)
        dist.all_gather_single(full, x.contiguous())
        if rank == 0:
            weights[name] = full.cpu()
        del full

    if rank == 0:

        class State:
            def named_parameters(self):
                return weights.items()

        root.mkdir()
        save_anonymous(State(), root, stack)
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "generation_config.json",
            "merges.txt",
            "vocab.json",
            "chat_template.jinja",
        ):
            if (args.model / name).is_file():
                shutil.copyfile(args.model / name, root / name)
    dist.barrier()


def synchronize_live(args, rank, device, trainer, states, llm, report):
    """Both ranks gather the sharded parameters. Only rank zero drives rollout RPCs."""
    import torch
    import torch.distributed as dist
    from vllm.distributed.weight_transfer.base import ModuleSource
    from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient

    from vllm_ascend.distributed.weight_transfer.hccl_engine import HCCLTrainerInitInfo, HCCLTrainerWeightTransferEngine

    class Source(ModuleSource):
        omit_head = False

        def iter_full(self):
            self.count = 0
            self.size = 0
            for name, t in trainer.export_hf_weights(super().iter_full()):
                if self.omit_head and name == "lm_head.weight":
                    continue
                if (
                    t.device != device
                    or t.dtype != torch.bfloat16
                    or t.shape != (states["A"][name].shape[0] * TRAINERS, *states["A"][name].shape[1:])
                ):
                    raise ValueError(f"bad gather {name}")
                self.count += 1
                self.size += t.nbytes
                yield name, t

    class Client(LLMWeightSyncClient):
        reject = False

        def update_weights(self, update_info):
            self.metadata = len(update_info.get("names") or [])
            super().update_weights(update_info)

        def finish_weight_update(self, weight_version=None):
            if self.reject:
                self.errors = self.llm.collective_rpc("probe_rejection")
                raise Rejected("missing head")
            super().finish_weight_update(f"revision-{self.version}")

    source = Source(trainer.model)
    if len(source.metadata) != COUNT or any(m.owners != (0, 1) for m in source.metadata):
        raise ValueError("expected two shard owners")
    client = Client(llm) if rank == 0 else None
    info = HCCLTrainerInitInfo(
        master_address="127.0.0.1",
        master_port=open_port(),
        rank=rank,
        world_size=args.tp + 1,
        packed=True,
        packed_buffer_size_bytes=256 * 1024**2,
        packed_num_buffers=2,
    )

    def connect(src, control):
        return HCCLTrainerWeightTransferEngine.trainer_init(
            replace(info, master_port=open_port()), client=control, source=src
        )

    def disconnect(session):
        session.shutdown()
        if rank == 0:
            llm.shutdown_weight_transfer_engine()

    def reject_partial():
        partial = Source(trainer.model)
        partial.omit_head = True
        partial.metadata = [m for m in partial.metadata if m.name != "lm_head.weight"]
        if len(partial.metadata) != COUNT - 1:
            raise ValueError("expected a single head")
        control = Client(llm) if rank == 0 else None
        if control is not None:
            control.reject = True
        session = connect(partial, control)
        try:
            try:
                session.send_weights()
            except Rejected:
                if rank != 0:
                    raise
                report["rejection"] = dict(previous=llm.get_weight_version(), errors=control.errors)
            else:
                if rank == 0:
                    raise RuntimeError("partial update was accepted")
            if partial.count != COUNT - 1:
                raise RuntimeError("incomplete fault injection")
            report["partial_count"] = partial.count
            print("PARTIAL", rank, partial.count, flush=True)
        finally:
            disconnect(session)
        dist.barrier()

    engine = None
    try:
        for version, tag in enumerate(["B", "A"] * args.cycles, 1):
            if version > 1:
                for name, x in local_shards(trainer.model, device).items():
                    x.copy_(states[tag][name])
            torch.npu.synchronize()
            if args.reject and version == 2:
                disconnect(engine)
                engine = None
                reject_partial()
            if engine is None:
                engine = connect(source, client)
            if rank == 0:
                before = llm.collective_rpc("reset_update_peak")
                client.version = version
                client.metadata = None
            dist.barrier()
            start = perf_counter()
            engine.send_weights()
            seconds = perf_counter() - start
            if source.count != COUNT or source.size != FULL_BYTES:
                raise RuntimeError("incomplete trainer gather")
            print("TRANSFER", rank, version, tag, source.count, seconds, flush=True)
            row = dict(rank=rank, version=version, tag=tag, tensors=source.count, nbytes=source.size, seconds=seconds)
            report["transfers"].append(row)
            if rank == 0:
                memory = llm.collective_rpc("update_memory")
                result = capture(llm, tag, args.tp, args.eager)
                result.update(
                    published=llm.get_weight_version(), before=before, memory=memory, metadata_count=client.metadata
                )
                if tag == "A":
                    check_round(report["rounds"][0], result, version)
                report["rounds"].append(result)
            dist.barrier()
    finally:
        if engine is not None:
            disconnect(engine)


def worker(rank, args, port, ready):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    report = dict(transfers=[], rounds=[])
    with ExitStack() as stack:
        llm = None
        with ExitStack() as running:
            if rank == 0:
                llm = build_rollout(args)
                running.callback(llm.llm_engine.engine_core.shutdown, timeout=30)
                report["rounds"].append(capture(llm, "A", args.tp, args.eager))
                ready.set()
            elif not ready.wait(timeout=300):
                raise TimeoutError("rollout startup did not finish")
            device = torch.device("npu", args.tp + rank)
            torch.npu.set_device(device)
            torch.manual_seed(42)
            dist.init_process_group(
                "hccl",
                init_method=f"tcp://127.0.0.1:{port}",
                rank=rank,
                world_size=TRAINERS,
                timeout=timedelta(seconds=360),
            )
            running.callback(dist.destroy_process_group)
            model, states, stats = train(args, rank, device)
            running.callback(model.close)
            report["training"] = stats
            root = args.temp / "B"
            cold_checkpoint(rank, model.model, device, args, root, stack)
            synchronize_live(args, rank, device, model, states, llm, report)
            (args.temp / f"{rank}.json").write_text(json.dumps(report, allow_nan=False))
        if rank == 0:
            cmd = [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "tools.profiling.verify_hccl_reload",
                str(root),
                str(args.temp / "cold.json"),
                "--tp",
                str(args.tp),
            ]
            if args.eager:
                cmd.append("--eager")
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(args.cards[: args.tp]))
            subprocess.run(cmd, env=env, check=True, timeout=240)


def validate(report):
    """Fail closed on mixed versions, missing ranks, stale scales or a partial transfer."""
    ranks = report["trainers"]
    # Initial no-fault records predate the optional rejection test.
    reject = report.get("reject", False)
    if not reject and any("rejection" in r or "partial_count" in r for r in ranks):
        raise ValueError("unexpected fault record")
    tp = report["tp"]
    rounds = report["rounds"]
    cold = report["cold"]
    if len(ranks) != TRAINERS or len(rounds) != 1 + 2 * report["cycles"] or report["cycles"] < 1:
        raise ValueError("incomplete run")
    if (
        len(cold["ranks"]) != tp
        or cold["tag"] != "B"
        or rounds[0]["tag"] != "A"
        or cold["outputs"] == rounds[0]["outputs"]
    ):
        raise ValueError("invalid cold reference")
    cards = report["cards"]
    if tp not in (1, 2) or len(cards) != tp + TRAINERS or len(set(map(int, cards))) != len(cards):
        raise ValueError("invalid device allocation")
    expected_mode = "NONE" if report["eager"] else "FULL_DECODE_ONLY"
    for revision, snap in [(0, cold), *enumerate(rounds)]:
        if (
            snap["replays"] != ([{}] if report["eager"] else [{"1": 28}]) * tp
            or len(snap["ranks"]) != tp
            or len(snap["outputs"]) != 4
        ):
            raise ValueError("missing inference coverage")
        for rank, worker in enumerate(snap["ranks"]):
            if (
                worker["rank"] != rank
                or worker["graph_mode"] != expected_mode
                or worker["generation"] != revision
                or worker["active"]
                or worker["incomplete"]
                or len(worker["rows"]) != 435
                or sum(k.endswith(".weight_scale") for k in worker["rows"]) != 144
            ):
                raise ValueError("bad worker snapshot")
        if any(
            len(o["ids"]) != 8 or len(o["logits"]) != 8 or not all(map(math.isfinite, o["logits"]))
            for o in snap["outputs"]
        ):
            raise ValueError("invalid generated sequence")
    for rank, trainer in enumerate(ranks):
        step = trainer["training"]
        if (
            step["rank"] != rank
            or step["local_bytes"] * TRAINERS != FULL_BYTES
            or step["params"] != COUNT
            or not 0 < step["changed"] <= COUNT
            or not math.isfinite(step["loss"])
            or not 0 < step["norm"] < math.inf
        ):
            raise ValueError("invalid trainer shard")
        for v, (tx, r) in enumerate(zip(trainer["transfers"], rounds[1:], strict=True), 1):
            if (
                tx["rank"] != rank
                or tx["version"] != v
                or tx["tag"] != r["tag"]
                or tx["tensors"] != COUNT
                or tx["nbytes"] != FULL_BYTES
                or not 0 < tx["seconds"] < math.inf
            ):
                raise ValueError("invalid gather")
        if reject and trainer.get("partial_count") != COUNT - 1:
            raise ValueError("missing partial gather")
    if reject:
        rejection = ranks[0]["rejection"]
        errors = sorted(rejection["errors"], key=lambda e: e["rank"])
        if (
            rejection["previous"] != "revision-1"
            or [e["rank"] for e in errors] != list(range(tp))
            or any(
                not e["blocked"]
                or e["generation"] != 1
                or "missing 1 tensors" not in e["reason"]
                or "lm_head.weight" not in e["reason"]
                for e in errors
            )
        ):
            raise ValueError("failed revision was not isolated")
    for a, b in zip(rounds[0]["ranks"], cold["ranks"], strict=True):
        if not any(k.endswith(".weight_scale") and b["rows"][k] != v for k, v in a["rows"].items()):
            raise ValueError("expected scale updates on each rank")
    for v, r in enumerate(rounds[1:], 1):
        if r["published"] != f"revision-{v}" or r["metadata_count"] != (COUNT if v == 1 or (reject and v == 2) else 0):
            raise ValueError("publication or metadata mismatch")
        check_round(cold if v % 2 else rounds[0], r, v)
        if (
            r["before"] != rounds[1]["before"]
            or len(r["before"]) != tp
            or any(m["after"] != b or m["peak"] < b for b, m in zip(r["before"], r["memory"], strict=True))
        ):
            raise ValueError("worker allocation drift")


def run(args):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(dir=".") as temp:
        args.temp = Path(temp).resolve()
        ready = mp.get_context("spawn").Event()
        mp.spawn(worker, args=(args, open_port(), ready), nprocs=TRAINERS, join=True)
        trainers = [json.loads((args.temp / f"{i}.json").read_text()) for i in range(TRAINERS)]
        cold = json.loads((args.temp / "cold.json").read_text())
        if cold["cards"] != args.cards[: args.tp] or cold["eager"] != args.eager:
            raise ValueError("cold launch mismatch")
        report = dict(
            trainers=trainers,
            cold=cold["rounds"][0],
            rounds=trainers[0].pop("rounds"),
            eager=args.eager,
            tp=args.tp,
            cards=args.cards,
            cycles=args.cycles,
            reject=args.reject,
        )
        validate(report)
        args.output.write_text(json.dumps(report, allow_nan=False))
        print("PASS", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tp", type=int, choices=[1, 2], default=1)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument(
        "--reject", action="store_true", help="Omit the head when returning to A, then retry all weights"
    )
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    args.cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(args.cards) != args.tp + 2 or len(set(map(int, args.cards))) != len(args.cards) or args.cycles < 1:
        parser.error("expose inference ranks then two trainers, use positive cycles")
    run(args)
