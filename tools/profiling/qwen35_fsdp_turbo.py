# SPDX-License-Identifier: Apache-2.0
"""FSDPTurbo and MXFP8 verification for the Qwen3.5-35B-A3B target."""

import math

COUNT = 1026
FULL_BYTES = 70214363872
TRAINERS = 4


def rows_on_rank(rows, rank):
    size = (rows + TRAINERS - 1) // TRAINERS
    return min(size, max(0, rows - size * rank))


def local_shards(module, device):
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Replicate, Shard

    rank = dist.get_rank()
    shards = {}
    for name, p in module.named_parameters():
        if not isinstance(p, DTensor) or p.dtype != torch.bfloat16:
            raise ValueError(f"expected sharded BF16 {name} {type(p)} {p.dtype}")
        local = p.to_local().detach()
        if (
            [x.dim for x in p.placements if isinstance(x, Shard)] != [0]
            or not all(isinstance(x, (Replicate, Shard)) for x in p.placements)
            or p.device_mesh.mesh.flatten().tolist() != list(range(TRAINERS))
            or local.shape != (rows_on_rank(p.shape[0], rank), *p.shape[1:])
            or local.device != device
        ):
            raise ValueError(f"unexpected layout {name} {p.placements} {local.shape} {local.device}")
        shards[name] = local
    if len(shards) != COUNT or sum(t.nbytes for t in module.parameters()) != FULL_BYTES:
        raise ValueError("unexpected Qwen3.5 trainer manifest")
    return shards


def optimizer_groups(module):
    # One clipped step changes expert bytes but can leave every E8M0
    # exponent untouched. Exercise scale refresh via a real SGD L2 term.
    routed, other = [], []
    for name, param in module.named_parameters():
        (routed if ".experts." in name else other).append(param)
    if len(routed) != 80 or len(other) != COUNT - 80:
        raise ValueError("invalid routed expert parameter group")
    return [{"params": routed, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}]


def train(args, rank, device):
    import torch
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.models.qwen import Qwen3_5MoeForConditionalGeneration
    from transformers import AutoConfig, AutoTokenizer

    plan = FSDPPlanConfig(
        apply_modules={
            "model.visual.blocks.{*}": {},
            "model.visual.patch_embed": {},
            "model.visual.pos_embed": {},
            "model.language_model.layers.{*}": {},
            "model.language_model.embed_tokens": {},
            "lm_head": {},
        },
        param_dtype="bf16",
        reduce_dtype="fp32",
    )
    config = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=TRAINERS, fsdp_plan=plan))
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    cfg._attn_implementation = "eager"
    cfg.text_config.use_grouped_expert_matmul = True
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).bfloat16()
    print("SOURCE", rank, len(list(base.parameters())), flush=True)
    trainer = FSDPTurbo(config, base).train()
    shard_a = {k: x.clone() for k, x in local_shards(trainer.model, device).items()}
    print(
        "SHARDED",
        rank,
        len(shard_a),
        sum(x.nbytes for x in shard_a.values()),
        torch.npu.max_memory_allocated(),
        flush=True,
    )
    optimizer = torch.optim.SGD(optimizer_groups(trainer.model), lr=0.05, foreach=False)
    prompts = [
        "Next after 41? A: 42. B: 40. Answer:",
        "Next after 17? A: 16. B: 18. Answer:",
        "Next after 31? A: 32. B: 30. Answer:",
        "Next after 25? A: 24. B: 26. Answer:",
    ]
    tokens = tok(prompts[rank], return_tensors="pt").to(device)
    choices = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(x) != 1 for x in choices):
        raise ValueError("expected single-token choices")
    labels = torch.tensor([x[0] for x in choices], device=device)
    logits = trainer(**tokens, use_cache=False).logits[:, -1].index_select(1, labels).float()
    logps = torch.log_softmax(logits, dim=-1)
    action = torch.multinomial(logps.detach().cpu().exp(), 1, generator=torch.Generator().manual_seed(42 + rank))
    reward = 1 if int(action[0, 0]) == rank % 2 else -1
    loss = -logps.gather(1, action.to(device)).mean() * reward
    print("FORWARD", rank, torch.npu.max_memory_allocated(), flush=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    shard_b = {k: x.clone() for k, x in local_shards(trainer.model, device).items()}
    changed = torch.stack([torch.any(shard_a[k] != x) for k, x in shard_b.items()]).cpu().tolist()
    stats = dict(
        rank=rank,
        local_bytes=sum(x.nbytes for x in shard_b.values()),
        params=len(shard_b),
        changed=sum(changed),
        expert_weight_decay=optimizer.param_groups[0]["weight_decay"],
        experts_changed=sum(flag for k, flag in zip(shard_b, changed, strict=True) if ".experts." in k),
        empty=sum(x.numel() == 0 for x in shard_b.values()),
        peak=torch.npu.max_memory_allocated(),
        action=int(action[0, 0]),
        reward=reward,
        loss=loss.item(),
        norm=norm.item(),
    )
    if not (stats["experts_changed"] and stats["norm"] > 0 and math.isfinite(stats["loss"])):
        raise ValueError(f"no expert change {stats}")
    print("TRAINED", stats, flush=True)
    return trainer, {"A": shard_a, "B": shard_b}, stats


def shard_bytes(rank):
    # Forty [1, 2048] BF16 shared routing gates live wholly on rank zero.
    uneven = 40 * 2048 * 2
    return (FULL_BYTES - uneven) // TRAINERS + (uneven if rank == 0 else 0)


def valid_snapshot(rows):
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    expected = expected_shapes()
    return (
        len(rows) == 873
        and sum(name.endswith("weight_scale") for name in rows) == len(expected)
        and all(k in rows and k + "_scale" in rows for k in expected)
    )


def validate_change(a, b):
    if a.keys() != b.keys():
        raise ValueError("different cold parameter sets")
    for suffix in ("weight", "weight_scale"):
        if not any(".experts." in name and name.endswith(suffix) and value != b[name] for name, value in a.items()):
            raise ValueError(f"no changed expert {suffix}")


def validate_parallel(workers, ep):
    """Require each physical TP shard or disjoint EP partition on all 40 layers."""
    from tools.profiling.verify_qwen35_mxfp8_moe import validate_rank

    if [worker["rank"] for worker in workers] != [0, 1] or sorted(worker["device"] for worker in workers) != [0, 1]:
        raise ValueError("incomplete two-rank rollout")
    for rank, worker in enumerate(workers):
        audit = worker["experts"]
        validate_rank(dict(source="mixed", world=2, ep=ep), audit)
        for name, row in audit["rows"].items():
            if row["ep_rank" if ep else "tp_rank"] != rank:
                raise ValueError(f"wrong parallel rank at {name}")
            if not ep and row["ids"] != list(range(256)):
                raise ValueError(f"wrong TP expert order at {name}")
            if ep and len(row["ids"]) != 128:
                raise ValueError(f"wrong EP shard size at {name}")
    if ep:
        for name, row in workers[0]["experts"]["rows"].items():
            if sorted(row["ids"] + workers[1]["experts"]["rows"][name]["ids"]) != list(range(256)):
                raise ValueError(f"missing or duplicate expert at {name}")
