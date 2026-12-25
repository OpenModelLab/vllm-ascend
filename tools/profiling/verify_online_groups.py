# SPDX-License-Identifier: Apache-2.0
"""Four-rank A5 load-time checks. Run with torchrun --standalone --nproc-per-node=4.

The DP4/TP1 topology uses Ascend's group construction and operator selection.
No PD server, graph capture or decode requests are needed for weight conversion.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import init_model_parallel_group

from vllm_ascend import ascend_config
from vllm_ascend.distributed import parallel_state
from vllm_ascend.ops.linear_op import get_parallel_op
from vllm_ascend.quantization.methods.online import hif8_linear, int8, int8_moe


def settings():
    fine = ascend_config.FinegrainedTPConfig(oproj_tensor_parallel_size=2, mlp_tensor_parallel_size=4)
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        data_parallel_size=4,
    )
    vc = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(
            is_moe=True,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(first_k_dense_replace=1, n_routed_experts=8),
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, max_cudagraph_capture_size=8),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=8),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
        speculative_config=None,
    )
    fine._validate_preconditions(vc)
    cfg = SimpleNamespace(
        finegrained_tp_config=fine,
        kvpp_config=SimpleNamespace(size=1),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        ascend_compilation_config=None,
        eplb_config=None,
    )
    return cfg, vc


def reference(full, local):
    maxima = full.float().abs().amax(-1, keepdim=True)
    scale = maxima * (1 / 127.0) if full.dtype == torch.float16 else (maxima / 127.0).bfloat16()
    denominator = scale.float().masked_fill(scale == 0, 1)
    code = (local.float() / denominator).round().clamp(-127, 127).masked_fill(scale == 0, 0).to(torch.int8)
    return code, scale


def exact(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def projection(name, size):
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0." + name
    layer.custom_op, layer.tp_rank, layer.tp_size = get_parallel_op(False, layer.prefix, layer, "row")
    group = int8._k_group(layer, 256 // size, 256)
    rank = dist.get_rank()
    first = rank // size * size
    assert group.world_size == size and group.rank_in_group == rank % size
    assert group.ranks == list(range(first, first + size))
    assert int8._k_group(layer, 256, 256) is None
    return layer, group


def linear(layer, group, dtype):
    import torch_npu

    rank, size = group.rank_in_group, group.world_size
    # Different replicas intentionally have different maxima. A world MAX
    # would silently corrupt the scales for the first pair of ranks.
    full = torch.randint(-23, 24, (64, 256), generator=torch.Generator().manual_seed(910)).to(dtype)
    full[0].zero_()
    for i in range(1, len(full)):
        full[i, (i % size) * (256 // size)] = (-1) ** i * (64 + group.ranks[0] * 16 + i % 7)
    shard = full.chunk(size, dim=1)[rank].contiguous()
    local = shard.npu()
    q, s, zeros, tiny = int8.quantize_rows(local, layer.prefix, group, expected_shape=shard.shape)
    ref, scale = reference(full, shard)
    exact(q, ref)
    exact(s, scale)
    assert (zeros, tiny) == (1, 0)
    _, independent = reference(shard, shard)
    changed = int((independent != scale).sum())
    assert changed > 0
    hq, hs = hif8_linear.encode_linear(local, layer.prefix, group, expected_shape=shard.shape)
    target = full.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 16
    exact(hs, target)
    expected = torch_npu.npu_dtype_cast((shard.float() / target).bfloat16().npu(), torch_npu.hifloat8)
    exact(hq, expected.cpu())
    return dict(
        prefix=layer.prefix,
        op=type(layer.custom_op).__name__,
        members=group.ranks,
        dtype=str(dtype),
        local_only_errors=changed,
        scale_sample=float(scale[1]),
        elements=q.numel(),
        rows=len(full),
    )


def expert_layer(group, ep, dtype):
    rank, size = group.rank_in_group, group.world_size
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.1.mlp.experts"
    layer.use_ep = ep
    layer.num_experts = 8 // size if ep else 8
    layer.expert_map = None
    if ep:
        layer.expert_map = torch.full((8,), -1, dtype=torch.int64)
        layer.expert_map[rank::size] = torch.arange(8 // size)
    layer.moe_config = SimpleNamespace(
        num_experts=8,
        num_logical_experts=8,
        num_local_experts=layer.num_experts,
        hidden_dim=128,
        hidden_dim_unpadded=128,
        intermediate_size_per_partition=128 if ep else 128 // size,
        intermediate_size_per_partition_unpadded=128 if ep else 128 // size,
        tp_rank=0 if ep else rank,
        tp_size=1 if ep else size,
        ep_rank=rank if ep else 0,
        ep_size=size if ep else 1,
    )
    refs = {}
    rng = torch.Generator().manual_seed(221)
    for name, rows in (("w13_weight", 256), ("w2_weight", 128)):
        w = torch.randint(-17, 18, (8, rows, 128), generator=rng).to(dtype)
        for e in range(8):
            w[e, :, e * 16] = 48 + 8 * e
        if ep:
            local = full = w[rank::size]
        elif name == "w13_weight":
            indices = torch.arange(128 // size) + rank * (128 // size)
            local = full = w.index_select(1, torch.cat([indices, indices + 128]))
        else:
            local = w.chunk(size, dim=-1)[rank]
            full = w
        refs[name] = reference(full, local)
        layer.register_parameter(name, torch.nn.Parameter(local.contiguous().npu(), requires_grad=False))
    return layer, refs


def experts(group, ep, dtype):
    layer, refs = expert_layer(group, ep, dtype)
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as calls:
        int8_moe.quantize_experts(layer, group, lambda _: None, dtype)
    assert calls.call_count == int(not ep)
    if not ep:
        assert calls.call_args.kwargs == dict(op=dist.ReduceOp.MAX, group=group.device_group)
    for key, (codes, scale) in refs.items():
        exact(getattr(layer, key), codes)
        exact(getattr(layer, key + "_scale"), scale)
    return dict(
        mode="EP" if ep else "TP",
        members=group.ranks,
        dtype=str(dtype),
        reductions=calls.call_count,
        ids=list(int8_moe._local_ids(layer)),
        elements=sum(q.numel() for q, _ in refs.values()),
    )


def reject_linear(layer, group, kind, fault):
    method = int8.AscendOnlineInt8LinearMethod() if kind == "int8" else hif8_linear.AscendOnlineHiF8LinearMethod()
    method.global_k = 256
    method.local_shape = (16, 256 // group.world_size)
    local = torch.ones(method.local_shape, dtype=torch.bfloat16, device="npu")
    module = torch.nn.Module()
    module.tp_size, module.tp_rank = layer.tp_size, layer.tp_rank
    module.custom_op, module.prefix = layer.custom_op, layer.prefix
    if group.rank_in_group == 1:
        if fault == "order":
            module.prefix += ".next"
        elif fault == "bad-dtype":
            local = local.float()
        elif fault == "mixed-dtype":
            local = local.half()
        elif fault == "full-width":
            local = local.repeat(1, group.world_size)
        elif fault == "empty":
            local = local[:0]
        elif fault == "meta":
            local = local.to("meta")
        elif fault == "nonfinite":
            local[0, 1] = float("nan")
    module.weight = torch.nn.Parameter(local, requires_grad=False)
    method.process_weights_after_loading(module)


def faults(layer, group):
    failures = []
    cases = [
        (kind, fault)
        for kind in ("int8", "hif8")
        for fault in ("order", "bad-dtype", "mixed-dtype", "full-width", "empty", "meta", "nonfinite")
    ]
    cases.extend([("ep", "owner"), ("ep", "shape")])
    rank = group.rank_in_group
    for kind, fault in cases:
        reason = "inconsistent row shards"
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as calls:
            try:
                if kind == "ep":
                    module, _ = expert_layer(group, True, torch.bfloat16)
                    reason = "overlapping EP ownership" if fault == "owner" else "expert shard:"
                    if rank == 1:
                        if fault == "owner":
                            module.expert_map = module.expert_map.roll(-1)
                        else:
                            module.w2_weight.data = module.w2_weight.data[:, :-1]
                    int8_moe.quantize_experts(module, group, lambda _: None)
                else:
                    reject_linear(layer, group, kind, fault)
            except ValueError as exc:
                assert reason in str(exc), str(exc)
            else:
                raise AssertionError(f"unexpected success for {kind}/{fault}")
        assert calls.call_count == 0
        # A real follow-up reduction proves every member survived the failure.
        healthy = torch.tensor([rank + 1], dtype=torch.float32, device="npu")
        dist.all_reduce(healthy, group=group.device_group)
        assert healthy.item() == group.world_size * (group.world_size + 1) // 2
        failures.append(
            dict(case=f"{kind}/{fault}", reason=reason, reductions=calls.call_count, followup=healthy.item())
        )
    return failures


def run():
    cfg, vc = settings()
    rank = dist.get_rank()
    world = SimpleNamespace(local_rank=rank, device_group=dist.group.WORLD)

    def make_group(*args, **kwargs):
        return init_model_parallel_group(*args, **kwargs, use_device_communicator=False)

    with (
        patch.object(ascend_config, "_ASCEND_CONFIG", cfg),
        patch.object(parallel_state, "get_world_group", return_value=world),
        patch.object(parallel_state, "init_model_parallel_group", side_effect=make_group),
    ):
        parallel_state.init_ascend_model_parallel(vc.parallel_config)
        result = dict(rank=rank, linear=[], experts=[], faults=[])
        try:
            with set_current_vllm_config(vc):
                for name, size in (("self_attn.o_proj", 2), ("mlp.down_proj", 4)):
                    layer, group = projection(name, size)
                    for dtype in (torch.bfloat16, torch.float16):
                        result["linear"].append(linear(layer, group, dtype))
                        for ep in (False, True):
                            result["experts"].append(experts(group, ep, dtype))
                    result["faults"].append(dict(members=group.ranks, errors=faults(layer, group)))
            return result
        finally:
            parallel_state.destroy_ascend_model_parallel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if int(os.environ["WORLD_SIZE"]) != 4 or int(os.environ["LOCAL_WORLD_SIZE"]) != 4 or torch.npu.device_count() != 4:
        raise ValueError("Expose exactly four local NPUs to four torchrun ranks")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=150))
    try:
        result = run()
        with (args.output / f"rank-{dist.get_rank()}.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("PASS", dist.get_rank(), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
