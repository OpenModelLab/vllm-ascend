"""CPU tests for the Qwen3.5 MXFP8 export and parity checks."""

import csv
import json

import pytest

from tools.profiling.error_qwen35_mxfp8 import aggregate, measure
from tools.profiling.eval_qwen3_mxfp8 import SIZES
from tools.profiling.eval_qwen35_mxfp8 import METHODS, check_model, compare_moe, expected_shapes
from tools.profiling.export_qwen35_mxfp8 import target
from tools.profiling.profile_qwen35_mxfp8 import compare_profiles, read_profile
from tools.tests.profiling.test_eval_qwen3_mxfp8 import extended


def test_export_scope():
    prefix = "model.language_model.layers.0."
    for suffix in (
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
        "linear_attn.conv1d.weight",
        "linear_attn.norm.weight",
    ):
        assert target(prefix + suffix) is None
    for suffix in ("mlp.shared_expert.gate_proj.weight", "self_attn.q_proj.weight", "linear_attn.in_proj_b.weight"):
        assert target(prefix + suffix) == "linear"
    for suffix in ("gate_up_proj", "down_proj"):
        assert target(prefix + "mlp.experts." + suffix) == "expert"
    for name in (
        "mtp.layers.0.self_attn.q_proj.weight",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "lm_head.weight",
    ):
        assert target(name) is None
    with pytest.raises(ValueError, match="Unexpected layer"):
        target("model.language_model.layers.40.mlp.experts.down_proj")


def moe_report(source):
    report = extended(source)
    rows = {}
    for name, shape in expected_shapes().items():
        expert = len(shape) == 3
        mx = source != "bf16"
        rows[name] = dict(
            method=METHODS[source][int(expert)],
            weight="abc",
            scale="def" if mx else None,
            dtype="torch.float8_e4m3fn" if mx else "torch.bfloat16",
            scale_dtype="torch.uint8" if mx else None,
            shape=shape if mx or expert else shape[::-1],
            scale_shape=[*shape[:-2], shape[-2] // 64, shape[-1], 2] if mx else None,
        )
    report["audit"]["rows"] = rows
    report["stable"] = 270 if source != "bf16" else 0
    return report


def test_packed_layout_and_protocol():
    shapes = expected_shapes()
    assert sum(len(s) == 2 for s in shapes.values()) == 190
    assert sum(len(s) == 3 for s in shapes.values()) == 80
    assert shapes["language_model.model.layers.3.self_attn.qkv_proj.weight"] == [2048, 9216]
    assert shapes["language_model.model.layers.0.mlp.experts.routed_experts.w2_weight"] == [256, 512, 2048]
    ref, online = moe_report("offline"), moe_report("online")
    check_model(moe_report("bf16"), SIZES)
    assert compare_moe(ref, online)["matched"] == 198
    with pytest.raises(ValueError, match="against online"):
        compare_moe(online, online)


@pytest.mark.parametrize("field", ["weight", "scale", "method", "scale_shape"])
def test_expert_mismatch(field):
    ref, online = moe_report("offline"), moe_report("online")
    online["audit"]["rows"]["language_model.model.layers.39.mlp.experts.routed_experts.w13_weight"][field] = "wrong"
    with pytest.raises(ValueError, match="mismatch|dispatch|layout"):
        compare_moe(ref, online)


def test_replay_and_address_gates():
    online = moe_report("online")
    online["stable"] = 269
    with pytest.raises(ValueError, match="unstable"):
        check_model(online, SIZES)
    online["stable"] = 270
    online["replays"]["32"] = 0
    with pytest.raises(ValueError, match="replay"):
        check_model(online, SIZES)


def test_offline_logit_and_sequence_must_match():
    ref, online = moe_report("offline"), moe_report("online")
    online["gpqa"]["scores"][0][2] = 0.1
    with pytest.raises(ValueError, match="mismatch"):
        compare_moe(ref, online)
    online["gpqa"]["scores"][0][2] = 0
    online["bench"][-1]["token_digest"] = "different"
    with pytest.raises(ValueError, match="mismatch"):
        compare_moe(ref, online)


def test_e8m0_scaling_and_error():
    torch = pytest.importorskip("torch")
    ref = torch.ones(1, 64, dtype=torch.bfloat16)
    codes = torch.ones(1, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[126, 128]], dtype=torch.uint8)
    result = measure(ref, codes, scale)
    assert result["abs_max"] == 1
    assert result["error_squared"] == 40 and result["source_squared"] == 64
    assert result["rmse"] == pytest.approx((40 / 64) ** 0.5)
    zero = measure(ref, codes, torch.full_like(scale, 127))
    assert aggregate([result, zero])["relative_l2"] == pytest.approx((40 / 128) ** 0.5)
    with pytest.raises(ValueError, match="scale"):
        measure(ref, codes, scale[:, :1])
    with pytest.raises(ValueError, match="Non-finite"):
        measure(ref, codes, torch.full_like(scale, 255))


def sample_trace(path, source):
    path.mkdir()
    (path / "probe.json").write_text(json.dumps(dict(source=source, replays={"8": 3}, digest="abc")))
    with (path / "kernel_details.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Model ID",
                "Type",
                "Accelerator Core",
                "Input Shapes",
                "Input Data Types",
                "Input Formats",
                "Output Shapes",
                "Output Data Types",
                "Output Formats",
            ]
        )
        for op, count in [("QuantBatchMatmulV3", 570), ("GroupedMatmul", 120), ("GroupedMatmulSwigluQuantV2", 120)]:
            writer.writerows([["63", op, "AIC", "8,2048", "BF16", "ND", "8,1024", "BF16", "ND"]] * count)


def test_trace_counts_and_input_shape(tmp_path):
    offline = tmp_path / "offline"
    online = tmp_path / "online"
    sample_trace(offline, "offline")
    sample_trace(online, "online")
    assert not compare_profiles(offline, online)["graph"]["extra_online"]
    p = online / "kernel_details.csv"
    p.write_text(p.read_text().replace("8,2048", "9,2048", 1))
    result = compare_profiles(offline, online)["graph"]
    assert result["online"] == result["offline"] == 810
    assert result["extra_online"][0][-1] == result["extra_offline"][0][-1] == 1
    p.write_text(p.read_text().replace("GroupedMatmul", "Invalid", 1))
    with pytest.raises(ValueError, match="Incomplete model trace"):
        read_profile(online)
