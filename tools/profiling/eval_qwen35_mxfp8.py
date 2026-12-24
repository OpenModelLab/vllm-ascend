"""Compare offline and online Qwen3.5-35B-A3B MXFP8 checkpoints on one Ascend 950."""

import argparse
import json
from pathlib import Path

from tools.profiling.eval_qwen3_mxfp8 import compare, evaluate
from tools.profiling.mxfp8_audit import MxAudit, _digest

METHODS = {
    "online": ("AscendOnlineLinearMethod", "AscendOnlineFusedMoEMethod"),
    "offline": ("AscendLinearMethod", "AscendFusedMoEMethod"),
    "bf16": ("AscendUnquantizedLinearMethod", "AscendUnquantizedFusedMoEMethod"),
}


def expected_shapes():
    """Projection sizes (including the two fused expert tensors) after postprocessing."""
    shapes = {}
    for i in range(40):
        prefix = f"language_model.model.layers.{i}."
        shapes[prefix + "mlp.experts.routed_experts.w13_weight"] = [256, 2048, 1024]
        shapes[prefix + "mlp.experts.routed_experts.w2_weight"] = [256, 512, 2048]
        shapes[prefix + "mlp.shared_expert.gate_up_proj.weight"] = [2048, 1024]
        shapes[prefix + "mlp.shared_expert.down_proj.weight"] = [512, 2048]
        if (i + 1) % 4:
            shapes[prefix + "linear_attn.in_proj_qkvz.weight"] = [2048, 12288]
            shapes[prefix + "linear_attn.in_proj_ba.weight"] = [2048, 64]
            shapes[prefix + "linear_attn.out_proj.weight"] = [4096, 2048]
        else:
            shapes[prefix + "self_attn.qkv_proj.weight"] = [2048, 9216]
            shapes[prefix + "self_attn.o_proj.weight"] = [4096, 2048]
    return shapes


class MoeAudit(MxAudit):
    def mx_inspect(self):
        import torch
        import torch_npu

        if torch.npu.device_count() != 1:
            raise RuntimeError("Expose one NPU")
        model = self.model_runner.model
        manager = self.model_runner.cudagraph_manager
        modules = dict(model.named_modules())
        rows = {}
        self.mx_ptrs = {}
        expected = expected_shapes()
        for key in expected:
            module, attr = key.rsplit(".", 1)
            layer = modules[module]
            weight = getattr(layer, attr)
            scale = getattr(layer, attr + "_scale", None)
            if scale is not None:
                self.mx_ptrs[key] = (weight.data_ptr(), scale.data_ptr())
            logical = weight.detach()
            if torch_npu.get_npu_format(logical) not in (0, 2) and weight.dtype == torch.float8_e4m3fn:
                logical = torch_npu.npu_format_cast(logical, 2, customize_dtype=weight.dtype)
            rows[key] = dict(
                method=type(layer.quant_method).__name__,
                shape=list(weight.shape),
                dtype=str(weight.dtype),
                weight=_digest(logical),
                scale=_digest(scale) if scale is not None else None,
                scale_dtype=str(scale.dtype) if scale is not None else None,
                scale_shape=list(scale.shape) if scale is not None else None,
            )
        return json.dumps(
            dict(
                rows=rows,
                captured=manager.captured_token_counts(),
                device=torch.npu.get_device_name(0),
                total=sum(p.nbytes for p in model.parameters()),
                graph_mode=str(self.vllm_config.compilation_config.cudagraph_mode),
            )
        )

    def mx_check_stability(self):
        model = self.model_runner.model
        for key, ptrs in self.mx_ptrs.items():
            if (model.get_parameter(key).data_ptr(), model.get_parameter(key + "_scale").data_ptr()) != ptrs:
                raise RuntimeError(f"Storage changed: {key}")
        return len(self.mx_ptrs)


def check_model(report, sizes):
    audit = report["audit"]
    if report["mode"] != "graph" or audit["graph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("Expected FULL_DECODE_ONLY")
    if not set(sizes).issubset(audit["captured"]) or any(report["replays"].get(str(n), 0) < 1 for n in sizes):
        raise ValueError("Missing graph capture or replay")
    shapes = expected_shapes()
    mx = report["source"] != "bf16"
    if audit["rows"].keys() != shapes.keys() or report["stable"] != (len(shapes) if mx else 0):
        raise ValueError("Incomplete projection coverage or unstable storage")
    for key, shape in shapes.items():
        row = audit["rows"][key]
        if row["method"] != METHODS[report["source"]][int(len(shape) == 3)] or not row["weight"]:
            raise ValueError(f"Wrong dispatch at {key}")
        if mx:
            scale = [*shape[:-2], shape[-2] // 64, shape[-1], 2]
            if (
                row["dtype"] != "torch.float8_e4m3fn"
                or row["scale_dtype"] != "torch.uint8"
                or row["shape"] != shape
                or row["scale_shape"] != scale
                or not row["scale"]
            ):
                raise ValueError(f"Unexpected MXFP8 layout: {key} {row}")
        # Ascend transposes unquantized expert matrices, but retains Linear [N,K].
        elif (
            row["dtype"] != "torch.bfloat16"
            or row["scale"] is not None
            or row["shape"] != (shape if len(shape) == 3 else shape[::-1])
        ):
            raise ValueError(f"Unexpected BF16 layout: {key} {row}")


def compare_moe(ref, trial):
    if ref["source"] not in ("bf16", "offline") or trial["source"] != "online":
        raise ValueError("Compare BF16 or offline MXFP8 against online MXFP8")
    result = compare(ref, trial, check_model)
    if ref["source"] == "offline" and (
        result["changed_layers"] or result["max_delta"] != 0 or not all(r["same_ids"] for r in result["performance"])
    ):
        raise ValueError(f"Online/offline mismatch: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("model")
    run.add_argument("data", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--source", choices=tuple(METHODS), required=True)
    run.add_argument("--repeats", type=int, default=11)
    check = commands.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("online", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        kwargs = {}
        if args.source == "online":
            kwargs["quantization_config"] = {"moe": "mxfp8", "linear": "mxfp8", "ignore": ["visual.*"]}
        evaluate(
            args,
            "tools.profiling.eval_qwen35_mxfp8.MoeAudit",
            check_model,
            utilization=0.92,
            language_model_only=True,
            **kwargs,
        )
    else:
        print(
            json.dumps(
                compare_moe(json.loads(args.reference.read_text()), json.loads(args.online.read_text())), indent=2
            )
        )
