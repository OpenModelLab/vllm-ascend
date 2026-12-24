# SPDX-License-Identifier: Apache-2.0
"""Replay GLM layer-zero hyper-connections outside the model with fixed BF16 inputs."""

import argparse
import json
import math
from pathlib import Path

from tools.profiling.probe_glm5_drift import fingerprint


def mix_delta(local, foreign):
    if not local.isfinite().all() or not foreign.isfinite().all() or local.shape != foreign.shape:
        raise ValueError("Invalid mHC replay inputs")
    delta = (local.float() - foreign.float()).abs()
    return dict(changed=int((delta != 0).sum()), elements=delta.numel(), max_abs=delta.max().item())


def validate_replay(first, second):
    """Separate coefficient changes from HcPost execution on common inputs."""
    for key in ("hidden", "residual", "x", "weights", "mixing"):
        if first[key] != second[key]:
            raise ValueError(f"Different probe inputs at {key}")
    counts = {}
    for prefix in ("attn", "ffn"):
        for suffix in ("post", "comb", "mixed"):
            key = f"{prefix}_{suffix}"
            a = first[key]
            b = second[key]
            replay = second["replay_" + key]
            for value in (a, b, replay):
                if value[:2] != a[:2] or len(value[2]) != 64 or set(value[2]) - set("0123456789abcdef"):
                    raise ValueError(f"Invalid result at {key}")
            if suffix != "mixed" and a != replay:
                raise ValueError(f"Wrong replay coefficients at {key}")
            d = second["delta"][key]
            if (
                d["elements"] != math.prod(a[1])
                or not 0 <= d["changed"] <= d["elements"]
                or not 0 <= d["max_abs"] < math.inf
                or (d["changed"] == 0) != (d["max_abs"] == 0)
                or (b == replay and d["changed"] != 0)
            ):
                raise ValueError(f"Invalid mHC statistics at {key}")
            counts[key] = dict(**d, reproduces_first=a == replay, same_native=a == b)
    return dict(fixed_post_match=first["fixed_post"] == second["fixed_post"], rows=counts)


def sample(model, export=None, replay=None):
    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open

    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    if torch.npu.device_count() != 1:
        raise ValueError("Expose one idle NPU")
    torch.npu.set_device(0)
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]

    def read(name):
        key = "model.language_model." + name
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
            if name == "embed_tokens.weight":
                tensor = tensor[42:46].repeat_interleave(128, dim=0)
            return tensor.npu()

    def run_twice(op, *args):
        y = op(*args)
        result = [y] if torch.is_tensor(y) else list(y)
        other = op(*args)
        repeated = [other] if torch.is_tensor(other) else list(other)
        if any(not torch.equal(a, b) for a, b in zip(result, repeated, strict=True)):
            raise ValueError("Unstable mHC replay")
        return result

    def pre(data, name):
        tensors = [read("layers.0.hc_" + name + "_" + k).float() for k in ("fn", "scale", "base")]
        return run_twice(torch.ops._C_ascend.npu_hc_pre_v2, data, *tensors, 4, 20, 1e-5, 1e-6)

    def post(x, residual, weights, mixing):
        out = run_twice(torch.ops._C_ascend.npu_hc_post, x[None], residual[None], weights[None], mixing[None])[0]
        return out.squeeze(0)

    hidden = read("embed_tokens.weight").bfloat16()
    residual = hidden[:, None, :].expand(-1, 4, -1).contiguous()
    seed = torch.Generator().manual_seed(42)
    x = torch.randn((512, 4096), generator=seed).bfloat16().npu()
    weights = torch.rand((512, 4), generator=seed).npu()
    mixing = torch.rand((512, 4, 4), generator=seed).npu()
    result = dict(hidden=hidden, residual=residual, x=x, weights=weights, mixing=mixing)
    for name, source in (("attn", residual), ("ffn", x[:, None, :].expand(-1, 4, -1).contiguous())):
        layer, w, c = pre(source, name)
        result[name + "_layer"] = layer
        result[name + "_post"] = w
        result[name + "_comb"] = c
        result[name + "_mixed"] = post(x, residual, w, c)
    result["fixed_post"] = post(x, residual, weights, mixing)
    report = {name: fingerprint(t) for name, t in result.items()}
    if export is not None:
        data = {
            k: v.cpu().tolist() for k, v in result.items() if k in ("attn_post", "attn_comb", "ffn_post", "ffn_comb")
        }
        with export.open("x") as f:
            export.chmod(0o600)
            json.dump(data, f, allow_nan=False)
    if replay is not None:
        foreign = json.loads(replay.read_bytes())
        differences = {}
        for name in ("attn", "ffn"):
            w, c = (torch.tensor(foreign[name + k], dtype=torch.float32) for k in ("_post", "_comb"))
            for suffix, tensor in (("_post", w), ("_comb", c)):
                key = name + suffix
                differences[key] = mix_delta(result[key].cpu(), tensor)
                report["replay_" + key] = fingerprint(tensor)
            transplanted = post(x, residual, w.npu(), c.npu())
            key = name + "_mixed"
            differences[key] = mix_delta(result[key].cpu(), transplanted.cpu())
            report["replay_" + key] = fingerprint(transplanted)
        report["delta"] = differences
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--export", type=Path, help="Write private layer-zero mixing coefficients")
    options.add_argument("--replay", type=Path, help="Replay a private coefficient file from another node")
    args = p.parse_args()
    with args.output.open("x") as f:
        json.dump(sample(args.model, args.export, args.replay), f)
