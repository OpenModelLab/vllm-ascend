"""Compare Qwen3.5-35B-A3B BF16 expert shards to full-row INT8 on two Gloo ranks."""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from safetensors import safe_open

from vllm_ascend.quantization.methods.online.int8 import quantize_rows
from vllm_ascend.quantization.methods.online.int8_moe import quantize_experts


def check_reference(source, quantized, scales):
    """Use full K for scales, even for the TP down projection."""
    minimum, maximum = torch.aminmax(source.float(), dim=-1, keepdim=True)
    expected_scale = (torch.maximum(-minimum, maximum) / 127).bfloat16()
    torch.testing.assert_close(scales, expected_scale, rtol=0, atol=0)
    if source.shape[-1] != quantized.shape[-1]:
        source = source.chunk(2, dim=-1)[dist.get_rank()]
    assert source.shape == quantized.shape
    denom = expected_scale.float().masked_fill(expected_scale == 0, 1)
    expected = (source.float() / denom).round().clamp(-127, 127).masked_fill(expected_scale == 0, 0).to(torch.int8)
    torch.testing.assert_close(quantized, expected)


def run_layer(read, index, group, ep):
    rank = group.rank_in_group
    prefix = f"model.language_model.layers.{index}.mlp."
    layer = torch.nn.Module()
    layer.layer_name = prefix + "experts"
    layer.use_ep = ep
    layer.num_experts = 128 if ep else 256
    local_i = 512 if ep else 256
    layer.moe_config = SimpleNamespace(
        num_experts=256,
        num_logical_experts=256,
        num_local_experts=layer.num_experts,
        tp_size=1 if ep else 2,
        tp_rank=0 if ep else rank,
        ep_size=2 if ep else 1,
        ep_rank=rank if ep else 0,
        hidden_dim=2048,
        hidden_dim_unpadded=2048,
        intermediate_size_per_partition=local_i,
        intermediate_size_per_partition_unpadded=local_i,
    )
    # Round-robin ownership checks a noncontiguous global ID set.
    layer.expert_map = None
    if ep:
        layer.expert_map = torch.full((256,), -1, dtype=torch.int64)
        layer.expert_map[rank::2] = torch.arange(128)
    source = {}
    for attr, proj in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
        full = read(layer.layer_name + "." + proj)
        if ep:
            shard = full[rank::2].contiguous()
            source[attr] = full[rank::2]
        elif attr == "w13_weight":
            gate, up = full.chunk(2, dim=1)
            shard = torch.cat([p.chunk(2, dim=1)[rank] for p in (gate, up)], dim=1)
            # Use a second index computation for the reference.
            rows = torch.arange(256) + rank * 256
            source[attr] = full.index_select(1, torch.cat([rows, rows + 512]))
        else:
            shard = full.chunk(2, dim=2)[rank].contiguous()
            source[attr] = full
        layer.register_parameter(attr, torch.nn.Parameter(shard, requires_grad=False))
    del full, shard
    # All tested Qwen3.5 dimensions are unpadded.
    counts = quantize_experts(layer, group, lambda _: None)
    elements = 0
    channels = 0
    for key, ref in source.items():
        q = getattr(layer, key)
        s = getattr(layer, key + "_scale")
        assert not torch.count_nonzero(getattr(layer, key + "_offset"))
        for first in range(0, layer.num_experts, 4):
            sl = slice(first, first + 4)
            check_reference(ref[sl], q[sl], s[sl])
        elements += q.numel()
        channels += s.numel()
    return dict(
        layer=index,
        mode="ep" if ep else "tp",
        rank=rank,
        local_experts=layer.num_experts,
        elements=elements,
        scale_count=channels,
        zero_rows=sum(v[0] for v in counts.values()),
        underflow_rows=sum(v[1] for v in counts.values()),
    )


def shared(read, index, group):
    rank = group.rank_in_group
    prefix = f"model.language_model.layers.{index}.mlp.shared_expert."
    elements = 0
    for proj in ("gate_proj", "up_proj", "down_proj"):
        name = prefix + proj
        full = read(name + ".weight")
        split = proj == "down_proj"
        shard = full.chunk(2, dim=1 if split else 0)[rank].contiguous()
        q, s, _, _ = quantize_rows(shard, name, group if split else None)
        check_reference(full if split else shard, q, s)
        elements += q.numel()
    return elements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((args.model / "config.json").read_text())["text_config"]
    assert (cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"]) == (
        40,
        256,
        2048,
        512,
    )

    def read(key):
        path = (args.model / manifest[key]).resolve()
        assert path.parent == args.model.resolve()
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        assert dist.get_world_size() == 2
        group = SimpleNamespace(
            world_size=2, rank_in_group=dist.get_rank(), cpu_group=dist.group.WORLD, device_group=dist.group.WORLD
        )
        rows = []
        for index in range(40):
            for ep in (False, True):
                row = run_layer(read, index, group, ep)
                row["shared_elements"] = 0 if ep else shared(read, index, group)
                rows.append(row)
            if dist.get_rank() == 0:
                print("AUDIT", index + 1, "of 40", flush=True)
        both = [None, None]
        dist.all_gather_object(both, rows)
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps(both), encoding="utf8")
            print("PASS", args.output, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
