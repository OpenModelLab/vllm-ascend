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


def restore_projection(shards, projection, ep_ids=None):
    """Reassemble postprocessed [E, K, N, ...] bytes in original expert order."""
    import torch

    if projection not in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        raise ValueError(projection)
    if ep_ids is not None:
        if sorted(ep_ids) != list(range(len(shards))):
            raise ValueError("inconsistent expert ownership")
        if ep_ids == sorted(ep_ids):
            return shards
        order = sorted(range(len(ep_ids)), key=ep_ids.__getitem__)
        return shards.index_select(0, torch.tensor(order, dtype=torch.int32, device=shards.device))
    left, right = shards.chunk(2, dim=0)
    if projection.startswith("w2_"):
        return torch.cat((left, right), dim=1)
    # Each rank holds [gate_i, up_i]. Scales separate the final pair axis.
    lgate, lup = left.chunk(2, dim=2)
    rgate, rup = right.chunk(2, dim=2)
    return torch.cat((lgate, rgate, lup, rup), dim=2)


def collect_full_experts(model):
    """Use the rollout group after timed steps, hashing one projection at a time."""
    import torch
    import torch.distributed as dist
    import torch_npu
    from vllm.distributed import get_tp_group

    from tools.profiling.mxfp8_audit import _digest
    from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids

    group = get_tp_group()
    if group.world_size != 2:
        raise ValueError("two rollout ranks required")

    def gather(tensor):
        joined = tensor.new_empty((2 * len(tensor), *tensor.shape[1:]))
        dist.all_gather_single(joined, tensor.contiguous(), group=group.device_group)
        return joined

    result = {}
    for i in range(40):
        prefix = f"language_model.model.layers.{i}.mlp.experts.routed_experts"
        layer = model.get_submodule(prefix)
        ids = None
        if layer.use_ep:
            ids = (
                gather(torch.tensor(expert_ids(layer), dtype=torch.int32, device=layer.w2_weight.device)).cpu().tolist()
            )
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            tensor = getattr(layer, name).detach()
            if torch_npu.get_npu_format(tensor) not in (0, 2):
                tensor = torch_npu.npu_format_cast(tensor, 2, customize_dtype=tensor.dtype)
            shards = gather(tensor.contiguous().view(torch.uint8))
            if group.rank_in_group == 0:
                whole = restore_projection(shards, name, ids)
                result[f"{prefix}.{name}"] = _digest(whole)
                del whole
            else:
                torch.npu.current_stream().synchronize()
            del shards
    return result


def validate_full_experts(rows):
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    keys = {name + suffix for name in expected_shapes() if ".experts." in name for suffix in ("", "_scale")}
    if rows.keys() != keys or not all(len(v) == 64 and set(v) <= set("0123456789abcdef") for v in rows.values()):
        raise ValueError("incomplete reconstructed expert digest")


def compare_single_rank(reference, trial):
    """Cross-check the restored A and independently loaded B against TP1."""
    if reference["tp"] != 1 or trial["tp"] != 2 or reference["eager"] != trial["eager"]:
        raise ValueError("expected matching execution modes for TP1 and TP2")
    for key, snap, base in (
        ("A", trial["rounds"][-1], reference["rounds"][0]),
        ("B", trial["cold"], reference["cold"]),
    ):
        actual = snap["full_experts"]
        validate_full_experts(actual)
        expected = base["ranks"][0]["rows"]
        bad = [name for name, v in actual.items() if expected.get(name) != v]
        if bad:
            raise ValueError(f"{key} differs from TP1 for {len(bad)} expert tensors: {bad[:2]}")


def first_differences(left, right):
    """Compare only the first differing token of each prompt under a shared prefix."""
    differences = []
    pairs = zip(left["outputs"], right["outputs"], left["candidates"], right["candidates"], strict=True)
    for prompt, (x, y, xrows, yrows) in enumerate(pairs, 1):
        for position, (u, v, xrow, yrow) in enumerate(zip(x["ids"], y["ids"], xrows, yrows, strict=True), 1):
            for chosen, output, scores in ((u, x, dict(xrow)), (v, y, dict(yrow))):
                if (
                    len(scores) < 5
                    or not all(math.isfinite(val) for val in scores.values())
                    or chosen not in scores
                    or scores[chosen] != output["logits"][position - 1]
                    or scores[chosen] != max(scores.values())
                ):
                    raise ValueError("invalid candidate logits")
            if u != v:
                differences.append(
                    dict(
                        prompt=prompt,
                        position=position,
                        left=u,
                        right=v,
                        left_scores=[dict(xrow).get(k) for k in (u, v)],
                        right_scores=[dict(yrow).get(k) for k in (u, v)],
                    )
                )
                break
    return differences


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from tools.profiling.verify_fsdp_turbo_reload import validate

    parser = argparse.ArgumentParser(description="Compare reconstructed Qwen3.5 MXFP8 expert projections against TP1")
    parser.add_argument("single", type=Path)
    parser.add_argument("parallel", type=Path)
    options = parser.parse_args()
    reference, trial = (json.loads(p.read_text()) for p in (options.single, options.parallel))
    validate(reference)
    validate(trial)
    compare_single_rank(reference, trial)
    print("PASS: all 160 expert weights and scales match TP1 in both A and B")
