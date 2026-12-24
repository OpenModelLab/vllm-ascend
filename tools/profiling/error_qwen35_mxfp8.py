"""Measure MXFP8 reconstruction error against every selected BF16 source tensor on CPU."""

import argparse
import json
import math
from pathlib import Path

from tools.profiling.export_qwen35_mxfp8 import target


def measure(x, q, s):
    import torch

    if (
        x.dtype != torch.bfloat16
        or q.dtype != torch.float8_e4m3fn
        or s.dtype != torch.uint8
        or x.shape != q.shape
        or x.shape[-1] % 32
        or s.shape != (*x.shape[:-1], x.shape[-1] // 32)
    ):
        raise ValueError("Invalid checkpoint projection or scale")
    norms = []
    errors = []
    maxima = []
    # E8M0 is an unsigned exponent with bias 127. 0xff encodes NaN.
    # Decode in FP32 and bound the work space even for 1 GiB expert tensors.
    values = x.view(-1, 32)
    codes = q.view(-1, 32)
    scales = s.reshape(-1, 1)
    for start in range(0, len(values), 1 << 18):
        sl = slice(start, start + (1 << 18))
        ref = values[sl].float()
        if (scales[sl] == 255).any():
            raise ValueError("Non-finite E8M0 scale")
        multiplier = torch.exp2(scales[sl].float() - 127)
        diff = codes[sl].float().mul_(multiplier).sub_(ref)
        maxima.append(diff.abs().max().item())
        errors.append(diff.square_().sum(dtype=torch.float64).item())
        norms.append(ref.square_().sum(dtype=torch.float64).item())
    return summarize(x.numel(), math.fsum(norms), math.fsum(errors), max(maxima))


def summarize(count, norm, error, peak):
    if not all(math.isfinite(v) for v in (norm, error, peak)) or count <= 0:
        raise ValueError("Non-finite or empty comparison")
    return dict(
        elements=count,
        source_squared=norm,
        error_squared=error,
        abs_max=peak,
        rmse=math.sqrt(error / count),
        relative_l2=math.sqrt(error / norm) if norm else None,
    )


def aggregate(rows):
    return summarize(
        sum(r["elements"] for r in rows),
        math.fsum(r["source_squared"] for r in rows),
        math.fsum(r["error_squared"] for r in rows),
        max(r["abs_max"] for r in rows),
    )


def run(src, dst):
    from safetensors import safe_open

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    rows = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path: {shard}")
        with (
            safe_open(src / shard, framework="pt", device="cpu") as a,
            safe_open(dst / shard, framework="pt", device="cpu") as b,
        ):
            for key in sorted(a.keys()):
                kind = target(key)
                if not kind:
                    continue
                name = key + ".weight" if kind == "expert" else key
                rows[key] = measure(a.get_tensor(key), b.get_tensor(name), b.get_tensor(name + "_scale"))
        print("CHECKED", shard, len(rows), flush=True)
    if len(rows) != 390 or sum(target(k) == "expert" for k in rows) != 80:
        raise ValueError("Incomplete comparison")
    groups = {kind: aggregate([v for k, v in rows.items() if target(k) == kind]) for kind in ("linear", "expert")}
    layers = {
        str(i): aggregate([v for k, v in rows.items() if k.startswith(f"model.language_model.layers.{i}.")])
        for i in range(40)
    }
    return dict(total=aggregate(list(rows.values())), groups=groups, layers=layers, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model, args.offline)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print("PASS", result["total"])
