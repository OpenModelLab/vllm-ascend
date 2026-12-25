# SPDX-License-Identifier: Apache-2.0
"""Run matched INT8 schedule probes on the same two idle devices using sealed sources."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from tools.profiling.run_int8_startup import check_cards, source_stamp, stage_reference


@contextmanager
def checkpoint_pair(model, out, topologies):
    from tools.profiling.bench_load_hif8 import check_memory, sealed_status, stage
    from tools.profiling.bench_load_mxfp8 import shards

    cards = check_cards(topologies[0], os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    if len(set(topologies)) != len(topologies):
        raise ValueError("duplicate topology")
    check_memory(3 * sum(p.stat().st_size for p in shards(model)))
    out.mkdir(mode=0o700)
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HCCL_OP_EXPANSION_MODE="AIV",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
    )
    env.pop("VLLM_RELOAD_MODE", None)
    with tempfile.TemporaryDirectory(prefix="oq-int8-plan-") as temp, ExitStack() as stack:
        paths = {mode: Path(temp) / mode for mode in ("online", "offline")}
        stamp = source_stamp(model)
        source = stage(model, paths["online"], stack)
        reference = stage_reference(model, paths["offline"], stack, source, False)
        if source_stamp(model) != stamp:
            raise ValueError("changed checkpoint")
        for mode, meta in (("online", source), ("offline", reference)):
            meta["status"] = sealed_status(paths[mode])
        with (out / "manifest.json").open("x") as f:
            json.dump(dict(cards=cards, topologies=topologies, online=source, offline=reference), f, allow_nan=False)
        yield paths, cards, env


def check_idle(cards):
    for card in cards:
        status = subprocess.check_output(["npu-smi", "info", "-t", "proc-mem", "-i", card], text=True, timeout=15)
        if "No process in device" not in status:
            raise RuntimeError(f"card {card} in use")


def run(model, out, topologies):
    with checkpoint_pair(model, out, topologies) as (paths, cards, env):
        for topo in topologies:
            for mode, path in paths.items():
                check_idle(cards)
                print("START", topo, mode, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "tools.profiling.probe_int8_schedule",
                        str(path),
                        topo,
                        mode,
                        str(out / f"{topo}-{mode}.json"),
                    ],
                    env=env,
                    check=True,
                )
                print("DONE", topo, mode, flush=True)
                time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("topologies", nargs="+", choices=("ep2", "tp2"))
    args = p.parse_args()
    os.umask(0o077)
    run(args.model, args.output, args.topologies)
