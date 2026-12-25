# SPDX-License-Identifier: Apache-2.0
"""Run sequential BF16, exported and online INT8 engines. Keep no raw model or GPQA data."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tools.profiling.bench_int8_parallel import digest
from tools.profiling.eval_int8_accuracy import MODES, VOCAB, N
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions
from tools.profiling.run_int8_startup import check_cards, source_stamp


def read_logits(tmp, mode, gp):
    import numpy as np
    import torch

    with (tmp / (mode + ".npy")).open("rb") as f:
        rows = [np.load(f, allow_pickle=False) for _ in range(N)]
        if f.read(1) or any(row.shape != (1, VOCAB) or row.dtype != np.float32 for row in rows):
            raise ValueError("invalid vocab capture")
    x = torch.from_numpy(np.concatenate(rows))
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite logits")
    selected = x.log_softmax(-1)[:, gp["labels"]]
    error = (selected - torch.tensor(gp["scores"])).abs().max().item()
    if error > 1e-3:
        raise ValueError(f"choice logprob mismatch {error}")
    return x, error


def logits_delta(a, b):
    import torch

    if a.shape != b.shape or a.ndim != 2 or a.shape[1] < 5:
        raise ValueError("expected matched logit matrices")
    x, y = a.double(), b.double()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite logits")
    d = (x - y).abs()
    k1, k2 = [t.topk(5).indices for t in (x, y)]
    shared = (k1.unsqueeze(-1) == k2.unsqueeze(-2)).any(-1).sum().item()
    logp, logq = x.log_softmax(-1), y.log_softmax(-1)
    return dict(
        rows=x.shape[0],
        vocab=x.shape[1],
        different=d.count_nonzero().item(),
        rmse=d.square().mean().sqrt().item(),
        mae=d.mean().item(),
        maximum=d.max().item(),
        cosine=torch.nn.functional.cosine_similarity(x, y, dim=1).mean().item(),
        kl=(logp.exp() * (logp - logq)).sum(-1).mean().item(),
        top1=(x.argmax(1) == y.argmax(1)).sum().item(),
        top5_shared=shared,
    )


def compare_private(tmp, out):
    reports = {m: json.loads((out / (m + ".json")).read_bytes()) for m in MODES}
    values = {}
    gp = {}
    meta = {}
    for m in MODES:
        row = gp[m] = json.loads((tmp / (m + ".json")).read_bytes())
        data, error = read_logits(tmp, m, row)
        values[m] = data
        summary = reports[m]["gpqa"]
        if (
            row["gold"] != gp["bf16"]["gold"]
            or row["labels"] != gp["bf16"]["labels"]
            or row["prompt_hash"] != summary["prompt_hash"]
            or row["dataset"] != summary["dataset"]
            or sum(correct(row)) != summary["correct"]
            or digest(predictions(row)) != summary["choices"]
            or digest(row["scores"]) != summary["scores"]
        ):
            raise ValueError("mixed GPQA runs")
        meta[m] = dict(logits=hashlib.sha256(data.numpy()).hexdigest(), logprob_error=error)
    comparisons = []
    for left, right in (("bf16", "online"), ("bf16", "offline"), ("offline", "online")):
        a, b = gp[left], gp[right]
        changed = sum(i != j for i, j in zip(predictions(a), predictions(b), strict=True))
        lost = sum(i and not j for i, j in zip(correct(a), correct(b), strict=True))
        gained = sum(j and not i for i, j in zip(correct(a), correct(b), strict=True))
        item = dict(
            left=left,
            right=right,
            changed=changed,
            lost=lost,
            gained=gained,
            **logits_delta(values[left], values[right]),
        )
        comparisons.append(item)
        print("LOGITS", item, flush=True)
    with (out / "comparison.json").open("x") as f:
        json.dump(dict(meta=meta, comparisons=comparisons), f, allow_nan=False)


def run(root, data, topology, out):
    import fcntl

    from tools.profiling.bench_load_hif8 import seals
    from tools.profiling.export_glm5_hif8 import check_memory
    from tools.profiling.export_qwen35_hif8 import reference

    cards = check_cards(topology, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    check_memory(2 * sum(f.stat().st_size for f in root.glob("*.safetensors")))
    if shutil.disk_usage("/dev/shm").free < 7 * 1024**3:
        raise RuntimeError("need temporary space for export and logits")
    stamp = source_stamp(root)
    out.mkdir(mode=0o700)
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HCCL_OP_EXPANSION_MODE="AIV",
    )
    env.pop("VLLM_RELOAD_MODE", None)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES="-1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="oq-accuracy-") as temp, ExitStack() as stack:
        tmp = Path(temp)
        refs = []
        for _ in cards:
            fd = os.memfd_create("oq-bf16", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            stack.callback(os.close, fd)
            refs.append(fd)
        for mode in MODES:
            with ExitStack() as engine_stack:
                if mode != "bf16":
                    time.sleep(10)
                model = engine_stack.enter_context(reference(root, int8=True)) if mode == "offline" else root
                for card in cards:
                    status = subprocess.check_output(
                        ["npu-smi", "info", "-t", "proc-mem", "-i", card], text=True, timeout=15
                    )
                    if "No process in device" not in status:
                        raise RuntimeError(f"device {card} is in use")
                print("START", topology, mode, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "tools.profiling.eval_int8_accuracy",
                        str(model),
                        str(data),
                        topology,
                        mode,
                        str(tmp),
                        str(out / (mode + ".json")),
                        *(f"/proc/{os.getpid()}/fd/{fd}" for fd in refs),
                    ],
                    env=env,
                    check=True,
                )
            if mode == "bf16":
                for fd in refs:
                    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals())
            if source_stamp(root) != stamp:
                raise ValueError("BF16 source changed during comparison")
        compare_private(tmp, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("topology", choices=("tp2", "ep2"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.data, args.topology, args.out)
