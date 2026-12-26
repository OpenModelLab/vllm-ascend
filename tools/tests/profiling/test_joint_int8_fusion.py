# SPDX-License-Identifier: Apache-2.0
"""Checks for controlled eager/compiled INT8 trials."""

import numpy as np
import pytest

from tools.profiling.compare_joint_int8_fusion import bf16_digest, row_metrics
from tools.profiling.probe_joint_int8_fusion import settings


def test_override_keeps_graph():
    graph = settings("graph")
    split = settings("split")
    assert split.pop("additional_config") == {"ascend_compilation_config": {"fuse_norm_quant": False}}
    assert graph.pop("additional_config") == {}
    assert graph == split and not graph["enforce_eager"]
    assert settings("eager")["enforce_eager"]
    with pytest.raises(ValueError):
        settings("other")


def test_bf16_digest():
    x = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    assert bf16_digest(x) == bf16_digest(x.copy())
    assert bf16_digest(x) != bf16_digest(x[::-1])
    for value in [0.1, np.nan, np.inf]:
        x[0, 0] = value
        with pytest.raises(ValueError):
            bf16_digest(x)


def test_error_rows():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    b = a.copy()
    b[1] += 1
    d = row_metrics(a, b)
    assert d["unequal_rows"] == 1 and d["different"] == 2 and d["max_abs"] == 1
    assert d["rmse"] == pytest.approx(2**-0.5)
    for bad in (a[:1], a * 0, np.full_like(a, np.nan)):
        with pytest.raises(ValueError):
            row_metrics(a, bad)


def test_schedule():
    from tools.profiling.compare_joint_int8_fusion import check_schedule

    steps = [[24], [1, 22, 22], [1, 1, 1], [1, 1], [1], [24], [1], [1], [22], [1], [1], [1], [22], [1], [1]]
    rec = dict(
        steps=steps, rows=list(map(len, steps)), hashes=[["0" * 64, "a" * 64]] * 15, calls={"1": 8, "2": 1, "4": 1}
    )
    check_schedule(rec, "graph")
    check_schedule(dict(rec, calls={}), "eager")
    for invalid in [
        dict(rec, rows=[1] * 15),
        dict(rec, hashes=[]),
        dict(rec, calls={"1": 10}),
        dict(rec, steps=steps[::-1]),
    ]:
        with pytest.raises(ValueError):
            check_schedule(invalid, "split")


@pytest.mark.parametrize("fault", ["none", "pid", "missing", "duplicate", "wrong_mode"])
def test_logs(tmp_path, fault):
    import json

    from tools.profiling.compare_joint_int8_fusion import extract_loads

    for i, mode in enumerate(("eager", "graph", "split"), 10):
        summary = f"(EngineCore pid={i}) OQ_SUMMARY {{}}\n"
        label = mode
        if mode == "graph":
            if fault == "missing":
                summary = ""
            elif fault == "duplicate":
                summary *= 2
            elif fault == "wrong_mode":
                label = "eager"
            elif fault == "pid":
                i += 1
        (tmp_path / f"{mode}.log").write_text(summary + f"CHECKED {label} ok\n")
        (tmp_path / f"{mode}.json").write_text(json.dumps({"pid": i}))
    if fault == "none":
        extract_loads(tmp_path)
        assert len(list(tmp_path.glob("*-load.json"))) == 3
    else:
        with pytest.raises(ValueError):
            extract_loads(tmp_path)


def test_inventory_without_executing():
    from tools.profiling.compare_joint_int8_fusion import graph_inventory

    data = b"""raise RuntimeError('do not execute this')
# torch.ops.npu.npu_dynamic_quant.default(x)
a = torch.ops.npu.npu_dynamic_quant.default(x)
b = torch.ops.npu.npu_add_rms_norm_dynamic_quant.default(y)
c = 'npu_quant_matmul'
"""
    assert graph_inventory(data)["sites"] == [dict(line=3, op="dynamic"), dict(line=4, op="fused")]


@pytest.mark.parametrize("mode", ["graph", "split"])
def test_required_calls(mode):
    from tools.profiling.compare_joint_int8_fusion import verify_inventory

    n = 71 if mode == "graph" else 0
    ops = ["dynamic"] * (144 - n) + ["add_norm"] * (72 - n) + ["matmul"] * 144 + ["fused"] * n
    inv = dict(sha256="1" * 64, sites=[dict(line=i, op=op) for i, op in enumerate(ops, 1)])
    verify_inventory(inv, mode)
    with pytest.raises(ValueError):
        verify_inventory(inv, "split" if mode == "graph" else "graph")
    inv["sites"].pop()
    with pytest.raises(ValueError):
        verify_inventory(inv, mode)


def test_expansion():
    from tools.profiling.compare_joint_int8_fusion import matches_settings

    cfg = settings("split")
    assert matches_settings(cfg, "split")
    switches = cfg["additional_config"]["ascend_compilation_config"]
    switches.update(
        enable_npugraph_ex=True,
        enable_static_kernel=False,
        enable_super_kernel=False,
        fuse_qknorm_rope=True,
        fuse_muls_add=True,
    )
    assert matches_settings(cfg, "split") and not matches_settings(cfg, "graph")
    for k in switches:
        switches[k] = not switches[k]
        assert not matches_settings(cfg, "split")
        switches[k] = not switches[k]
    switches["unknown"] = True
    assert not matches_settings(cfg, "split")
