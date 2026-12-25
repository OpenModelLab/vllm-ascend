# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3.5 BF16, online and offline HiF8 under streamed HTTP load on a single A5."""

import argparse
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from tools.profiling import bench_service_hif8 as service
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.bench_load_hif8 import offline_copy, sealed_status, stage
from tools.profiling.bench_load_mxfp8 import GIB, guard_device, shards
from tools.profiling.export_glm5_hif8 import check_memory

# Input/output tokens, closed-loop concurrency, offered rate (zero = unpaced), requests.
CASES = {
    "low1": (128, 64, 1, 0, 12),
    "high32": (128, 64, 32, 0, 192),
    "long_input": (2048, 64, 8, 0, 48),
    "long_output": (128, 512, 8, 0, 16),
}
SIZES = [1, 2, 4, 8, 16, 24, 32]
ORDER = ("online", "offline", "offline", "online", "bf16")


def command(model, socket, mode, moe):
    return service.command(
        model,
        socket,
        mode,
        moe,
        worker="StreamHiF8Worker",
        sizes=SIZES,
        max_model_len=4096,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=8 * GIB,
    )


async def workload(server, socket, start):
    trials = await stream.run(server, socket, 3, cases=CASES, model=service.NAME, fresh_connections=True)
    return dict(trials=trials, end=perf_counter())


def run(model, output):
    journal = output.with_suffix(".jsonl")
    if output.suffix != ".json" or output.exists() or journal.exists() or not output.parent.is_dir():
        raise ValueError("Choose a fresh JSON output in an existing directory")
    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    size = sum(f.stat().st_size for f in shards(model))
    if not card.isdecimal() or not 66 * GIB < size < 68 * GIB:
        raise ValueError("Expose one device and provide Qwen3.5-35B-A3B BF16 weights")
    check_memory(3 * size)
    with ExitStack() as stack, journal.open("x") as log:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="oq-stream-")))
        guard_device(idle_timeout=600)
        meta = {"source": stage(model, root / "source", stack)}
        print("STAGED", size, flush=True)
        meta["offline"] = offline_copy(model, True, root / "offline", stack)
        ids = {k: sealed_status(root / k)["identity"] for k in meta}
        data = dict(card=card, meta=meta, identities=ids)
        print(json.dumps(data, allow_nan=False), file=log, flush=True)
        rows = []
        for i, mode in enumerate(ORDER, 1):
            guard_device(idle_timeout=600)
            print("START", i, mode, flush=True)
            key = "offline" if mode == "offline" else "source"
            row = service.launch_service(root / key, mode, True, command, workload)
            row.update(mode=mode, stop=perf_counter())
            if row["worker"]["mode"] != mode or row["worker"]["interval"]["identity"] != ids[key]:
                raise ValueError("Changed service mode or checkpoint")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print("STOP", i, mode, row["shutdown"], flush=True)
            rows.append(row)
        data["rows"] = rows
        with output.open("x") as f:
            json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
