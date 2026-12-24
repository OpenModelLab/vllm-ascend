# SPDX-License-Identifier: Apache-2.0
"""Hold a BF16 training revision in anonymous host memory during independent cold/hot runs."""

import argparse
import json
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path


def save_anonymous(model, root, stack):
    """Serialize layers individually so the largest extra byte string is one layer."""
    from collections import defaultdict

    import torch
    from safetensors.torch import save

    groups = defaultdict(dict)
    for name, p in model.named_parameters():
        if p.dtype != torch.bfloat16 or p.device.type != "cpu":
            raise ValueError("expected CPU BF16 parameters")
        group = ".".join(name.split(".")[:3]) if name.startswith("model.layers.") else name
        if name.startswith(("model.language_model.layers.", "model.visual.blocks.")):
            group = ".".join(name.split(".")[:4])
        groups[group][name] = p.detach().contiguous()
    mapping = {}
    total = 0
    for i, weights in enumerate(groups.values(), 1):
        shard = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        fd = os.memfd_create("oq-bf16")
        stack.callback(os.close, fd)
        with os.fdopen(os.dup(fd), "wb") as stream:
            stream.write(save(weights, metadata={"format": "pt"}))
        (root / shard).symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        mapping.update(dict.fromkeys(weights, shard))
        total += sum(p.nbytes for p in weights.values())
    (root / "model.safetensors.index.json").write_text(
        json.dumps(dict(metadata=dict(total_size=total), weight_map=mapping))
    )
    print("STAGED", len(mapping), len(groups), total, flush=True)


def hold(src, control, timeout):
    import gc

    import torch

    from tools.profiling.train_qwen3_mxfp8_revision import train

    control.mkdir(mode=0o700, exist_ok=False)
    with ExitStack() as stack:
        temp = stack.enter_context(tempfile.TemporaryDirectory(dir=control))
        revision = Path(temp).resolve() / "revision"
        train(src, revision, save_model=lambda m, d: save_anonymous(m, d, stack))
        gc.collect()
        torch.npu.empty_cache()
        link = control / "ready"
        link.symlink_to(revision, target_is_directory=True)
        stack.callback(link.unlink, missing_ok=True)
        print("READY", flush=True)
        end = time.monotonic() + timeout
        while not (control / "release").exists():
            if time.monotonic() >= end:
                raise TimeoutError("revision lease expired")
            time.sleep(1)
    print("RELEASED", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("control", type=Path, help="New private directory. Create release here once all child runs exit.")
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("timeout must be positive")
    hold(args.src, args.control, args.timeout)
