# SPDX-License-Identifier: Apache-2.0
"""Reproduce warm or cold BF16 and INT8 startup pairs on one idle TP/EP group.

Run from the vllm-ascend root with PYTHONPATH=. and ASCEND_RT_VISIBLE_DEVICES
set to the physical cards in local rank order. Reserve enough host RAM for
the full BF16 source plus 128 GiB of headroom. For client-cold starts,
--cold-dir must point to a filesystem with room for a private BF16 copy.
This never evicts pages of the original checkpoint or clears system caches.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.compare_int8_startup import interval, summarize, write


def check_cards(topology, mapping):
    cards = mapping.split(",")
    if (
        topology not in ("tp2", "ep2", "tp4", "ep4")
        or len(cards) != int(topology[-1])
        or any(not c.isdecimal() or str(int(c)) != c for c in cards)
        or len(set(cards)) != len(cards)
    ):
        raise ValueError("set ASCEND_RT_VISIBLE_DEVICES to distinct physical card numbers")
    return cards


def run(root, out, topology, pairs, *, cold_dir=None):
    cards = check_cards(topology, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    if pairs < 5:
        raise ValueError("need at least five pairs")
    from tools.profiling.bench_load_hif8 import check_memory, cold_status, disk_identity, sealed_status, stage

    size = sum(p.stat().st_size for p in root.glob("*.safetensors"))
    check_memory(size)
    cold = cold_dir is not None
    if cold and shutil.disk_usage(cold_dir).free < size + 1024**3:
        raise ValueError("not enough space for a private checkpoint")
    out.mkdir(mode=0o700)
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        HCCL_OP_EXPANSION_MODE="AIV",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    env.pop("VLLM_RELOAD_MODE", None)
    trials = []
    with tempfile.TemporaryDirectory(dir=cold_dir) as tmp, ExitStack() as stack:
        checkpoint = Path(tmp).resolve() / "source"
        meta = stage(root, checkpoint, stack, disk=cold)
        if cold:
            disk_identity(checkpoint.parent, checkpoint, evict=True)
            meta.update(cache="cold", status=cold_status(checkpoint))
        else:
            meta["status"] = sealed_status(checkpoint)
        (out / "source.json").write_text(json.dumps(meta, sort_keys=True))
        for pair in range(pairs):
            modes = ["bf16", "int8"]
            if (pair + topology.startswith("ep")) % 2:
                modes.reverse()
            for mode in modes:
                if trials:
                    time.sleep(9)
                if cold and trials:
                    identity = disk_identity(checkpoint.parent, checkpoint, evict=True)
                    if identity != meta["status"]["identity"]:
                        raise ValueError("private checkpoint changed")
                for c in cards:
                    status = subprocess.check_output(
                        ["npu-smi", "info", "-t", "proc-mem", "-i", c], text=True, timeout=15
                    )
                    if "No process in device" not in status:
                        raise RuntimeError(f"Device {c} not idle")
                dest = out / f"{topology}-{mode}-{pair}.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "tools.profiling.bench_int8_startup",
                        str(checkpoint),
                        topology,
                        mode,
                        str(pair),
                        str(dest),
                        *(["--cold"] if cold else []),
                    ],
                    env=env,
                    check=True,
                )
                row = json.loads(dest.read_bytes())
                interval(row, meta)
                trials.append(row)
    detail, results = summarize(trials, meta)
    write(out / "trials.csv", detail)
    write(out / "results.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("topology", choices=("ep2", "tp2", "ep4", "tp4"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--cold-dir", type=Path, help="stage a private disk copy and evict its pages before each run")
    args = parser.parse_args()
    run(args.root, args.out, args.topology, args.pairs, cold_dir=args.cold_dir)
