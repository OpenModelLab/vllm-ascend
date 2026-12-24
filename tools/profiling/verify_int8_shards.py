"""Run with torchrun --standalone --nproc-per-node=2 -m tools.profiling.verify_int8_shards."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm_ascend.quantization.methods.online.int8 import quantize_rows


def check_shards(group, rank):
    for n, k in [(1, 4), (33, 514), (512, 16384)]:
        full = torch.randn(n, k, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(n))
        full[0].zero_()
        full[0, :2] = torch.tensor([127, -63])
        full[0, -1] = 1
        x = full.chunk(2, dim=1)[rank].contiguous()
        q, scale, _, _ = quantize_rows(x, "model.down_proj", group)
        expected_scale = (full.float().abs().amax(1, keepdim=True) / 127).bfloat16()
        expected = (full.float() / expected_scale.float()).round().clamp(-127, 127).to(torch.int8)
        torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
        torch.testing.assert_close(q, expected.chunk(2, dim=1)[rank])
        print("PASS", rank, "split K", n, k, q.numel(), flush=True)

    # Both ranks must reject each fault and proceed to the next collective.
    for fault in ["order", "rows", "non-finite"]:
        name = "proj"
        local = torch.ones(8, 32, dtype=torch.bfloat16)
        if rank == 1:
            if fault == "order":
                name = "other"
            elif fault == "rows":
                local = local[:-1]
            else:
                local[0, 0] = float("nan")
        try:
            quantize_rows(local, name, group)
        except ValueError as error:
            assert ("non-finite" if fault == "non-finite" else "inconsistent") in str(error)
        else:
            raise AssertionError(f"rank {rank} accepted {fault}")
        dist.barrier()
        print("PASS", rank, "rejected", fault, flush=True)


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("Expected two processes")
        group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
        check_shards(group, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
