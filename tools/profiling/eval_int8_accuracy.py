# SPDX-License-Identifier: Apache-2.0
"""Capture one Qwen3.5-35B-A3B engine for a matched INT8 accuracy comparison."""

import argparse
import hashlib
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from tools.profiling.bench_int8_parallel import Audit, digest
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_qwen3_mxfp8 import correct, predictions, score
from tools.profiling.eval_qwen35_hif8 import DATASET
from tools.profiling.run_int8_startup import check_cards
from tools.profiling.verify_qwen3_int8 import RECIPE, check_generation
from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids

VOCAB = 248320
N = 198
PROMPT_HASH = "ab70704da2a0f1dc2f3d9cd48982304afc70ff66a1c510c913096b8d69b92fee"
MODES = ("bf16", "offline", "online")


def logical(t):
    import torch_npu

    t = t.detach()
    if torch_npu.get_npu_format(t) not in (0, 2):
        t = torch_npu.npu_format_cast(t, 2)
    return t.cpu()


def reconstruction(ref, codes, scale):
    """Sum error energies over physical rank shards, without averaging layer ratios."""
    import torch

    if (
        ref.dtype != torch.bfloat16
        or codes.dtype != torch.int8
        or scale.dtype != torch.bfloat16
        or ref.shape != codes.shape
        or scale.shape != ref.shape[:-1]
    ):
        raise ValueError("bad projection shape or dtype")
    x = ref.view(-1, ref.shape[-1])
    q = codes.view_as(x)
    s = scale.view(-1, 1)
    if not torch.isfinite(s).all() or (s < 0).any():
        raise ValueError("invalid scale")
    norm = decoded = err = peak = 0.0
    step = max(1, 2**22 // x.shape[-1])
    for i in range(0, len(x), step):
        sl = slice(i, i + step)
        original = x[sl].float()
        y = q[sl].float() * s[sl].float()
        norm += original.square().sum(dtype=torch.float64).item()
        decoded += y.square().sum(dtype=torch.float64).item()
        diff = y.sub_(original)
        peak = max(peak, diff.abs().max().item())
        err += diff.square_().sum(dtype=torch.float64).item()
    if not all(math.isfinite(t) for t in (norm, decoded, err, peak)):
        raise ValueError("nonfinite reconstruction")
    return dict(elements=ref.numel(), norm=norm, decoded=decoded, error=err, peak=peak)


@contextmanager
def open_reference(path, write):
    import fcntl
    import stat

    from tools.profiling.bench_load_hif8 import seals

    # Only read sealed memory or populate a fresh, anonymous file. Never truncate paths.
    with open(path, "r+b" if write else "rb") as f:
        st = os.fstat(f.fileno())
        flags = fcntl.fcntl(f, fcntl.F_GET_SEALS)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.geteuid()
            or st.st_nlink
            or (write and (st.st_size or flags))
            or (not write and flags & seals() != seals())
        ):
            raise ValueError("expected private memory file")
        yield f


class AccuracyAudit(Audit):
    def compare_weights(self, topology, mode, paths):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank

        rank = get_tensor_model_parallel_rank()
        shapes = expected_shapes("moe", 2, topology == "ep2")
        model = self.model_runner.model
        bf16 = mode == "bf16"
        result = dict(rank=rank, experts={}, units={})
        with open_reference(paths[rank], bf16) as f:
            for name, shape in shapes.items():
                moe = len(shape) == 3
                if moe:
                    prefix, key = name.rsplit(".", 1)
                    prefix += ".routed_experts"
                else:
                    prefix, key = name, "weight"
                layer = model.get_submodule(prefix)
                if moe:
                    result["experts"][prefix] = expert_ids(layer)
                weight = logical(getattr(layer, key))
                if moe or not bf16:
                    weight = weight.transpose(-1, -2)
                weight = weight.contiguous()
                if list(weight.shape) != shape:
                    raise ValueError(f"{name} canonical shape {weight.shape}, expected {shape}")
                if bf16:
                    expected = "AscendUnquantizedFusedMoEMethod" if moe else "AscendUnquantizedLinearMethod"
                    if weight.dtype != torch.bfloat16 or type(layer.quant_method).__name__ != expected:
                        raise ValueError(f"not an unquantized BF16 source at {name}")
                    raw = weight.view(torch.uint8).numpy()
                    f.write(memoryview(raw))
                    row = {}
                else:
                    raw = bytearray(2 * math.prod(shape))
                    if f.readinto(raw) != len(raw):
                        raise ValueError("truncated reference")
                    ref = torch.frombuffer(raw, dtype=torch.bfloat16).view(shape)
                    scale = logical(getattr(layer, key + "_scale")).contiguous()
                    row = reconstruction(ref, weight, scale)
                    del ref, scale
                row["source"] = hashlib.sha256(raw).hexdigest()
                result["units"][name] = row
                del weight, raw
            if not bf16 and f.read(1):
                raise ValueError("unexpected reference tail")
        return json.dumps(result, allow_nan=False)

    def capture_vocab(self):
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != 0:
            return
        model = self.model_runner.model
        self._original_logits = model.compute_logits
        self._rows = []

        def record(*args, **kwargs):
            logits = self._original_logits(*args, **kwargs)
            if list(logits.shape) != [1, VOCAB]:
                raise ValueError(f"expected one full-vocab row, got {logits.shape}")
            self._rows.append(logits.detach().float().cpu().numpy())
            return logits

        model.compute_logits = record

    def save_vocab(self, path):
        import numpy as np
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != 0:
            return
        self.model_runner.model.compute_logits = self._original_logits
        if len(self._rows) != N:
            raise ValueError(f"wrong GPQA row count: {len(self._rows)}")
        with open(path, "xb") as output:
            for row in self._rows:
                np.save(output, row, allow_pickle=False)
        del self._rows, self._original_logits


def engine_config(topology, mode):
    cfg = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enable_expert_parallel=topology == "ep2",
        seed=42,
        max_model_len=8448,
        max_num_batched_tokens=8448,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=4 * 1024**3,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 3, 4]},
        worker_extension_cls="tools.profiling.eval_int8_accuracy.AccuracyAudit",
    )
    if mode == "online":
        cfg.update(
            load_format="ascend_online", quantization_config=dict(RECIPE, moe=RECIPE["linear"], ignore=["visual.*"])
        )
    elif mode == "offline":
        cfg.update(quantization="ascend")
    elif mode != "bf16":
        raise ValueError("unknown mode")
    return cfg


def run(args):
    from vllm import LLM

    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATASET:
        raise ValueError("unexpected dataset")
    cards = check_cards(args.topology, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    config = engine_config(args.topology, args.mode)
    llm = LLM(model=str(args.model), **config)
    try:
        answers = check_generation(llm)
        print("SHORT", args.mode, answers, flush=True)
        audit = []
        if args.mode != "bf16":
            audit = sorted(
                map(json.loads, llm.collective_rpc("int8_audit", args=(args.mode == "offline",))),
                key=lambda r: r["rank"],
            )
        weights = sorted(
            map(json.loads, llm.collective_rpc("compare_weights", args=(args.topology, args.mode, args.refs))),
            key=lambda r: r["rank"],
        )
        print("READBACK", args.mode, [len(r["units"]) for r in weights], flush=True)
        llm.collective_rpc("capture_vocab")
        gp = score(llm, data, batch_size=1)
        if gp["prompt_hash"] != PROMPT_HASH:
            raise ValueError("prompt token mismatch")
        llm.collective_rpc("save_vocab", args=(str(args.tmp / (args.mode + ".npy")),))
        stable = llm.collective_rpc("stable_int8") if audit else []
        # Scores and answer keys stay in the temporary directory until comparison.
        with (args.tmp / (args.mode + ".json")).open("x") as f:
            json.dump(gp, f, allow_nan=False)
        summary = dict(
            dataset=DATASET,
            prompt_hash=gp["prompt_hash"],
            correct=sum(correct(gp)),
            choices=digest(predictions(gp)),
            scores=digest(gp["scores"]),
        )
        return dict(
            topology=args.topology,
            mode=args.mode,
            cards=list(map(int, cards)),
            config=config,
            answers=answers,
            audits=audit,
            stable=stable,
            weights=weights,
            gpqa=summary,
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("topology", choices=("tp2", "ep2"))
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("tmp", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("refs", nargs=2)
    args = parser.parse_args()
    os.umask(0o077)
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("SAVED", args.output, flush=True)
