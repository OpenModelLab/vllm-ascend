# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_hif8_parallel import compare, compare_pair, validate


def sample(ep):
    audits = []
    n, k = (128, 512) if ep else (256, 256)
    for rank in range(2):
        rows = []
        for i in range(40):
            row = dict(
                layer=i,
                ids=list(range(rank, 256, 2)) if ep else list(range(256)),
                use_ep=ep,
                tp=0 if ep else rank,
                ep=rank if ep else 0,
            )
            for key, shape in (("w13_weight", [n, 2048, 2 * k]), ("w2_weight", [n, k, 2048])):
                row[key] = dict(shape=shape, scale_shape=[n, shape[-1]], weight="a" * 64, scale="b" * 64, checked=n)
            rows.append(row)
        audits.append(dict(rank=rank, linear=190, graph_mode="FULL_DECODE_ONLY", captured=[1, 2, 3, 4], rows=rows))
    return dict(
        ep=ep,
        cards="0,5",
        audits=audits,
        stable=[80, 80],
        calls=[{"1": 248}, {"1": 248}],
        text=["Paris", "42", "北京"],
        tokens=[[[5] * 32 for _ in range(4)] for _ in range(2)],
    )


def test_modes_and_output_differences():
    tp, ep = sample(False), sample(True)
    ep["tokens"][0][0][31] = 7
    result = compare(tp, ep)
    assert [r["checked"] for r in result["runs"]] == [40960, 20480]
    assert not result["runs"][1]["stable_tokens"]
    assert result["matching_positions"] == [31, 32, 32, 32]
    ep["cards"] = "0,7"
    with pytest.raises(ValueError, match="same pair"):
        compare(tp, ep)


def test_full_k_scales_and_unquantized_mc2():
    tp, ep = sample(False), sample(True)
    rows = {
        f"language_model.model.layers.{i}.mlp.experts.routed_experts.w2_weight": {"scale": "b" * 64} for i in range(40)
    }
    single = dict(model="Qwen3.5-35B-A3B", source="online", audit=dict(rows=rows))
    ep["audits"][0]["mc2"] = dict(mode=0, has_scale=False, dtype="torch.bfloat16")
    assert compare(tp, ep, single)["matched_tp1_scales_per_rank"] == 40
    next(iter(rows.values()))["scale"] = "f" * 64
    with pytest.raises(ValueError, match="differs from TP1"):
        compare(tp, ep, single)
    ep["audits"][0]["mc2"]["mode"] = 2
    with pytest.raises(ValueError, match="MC2"):
        validate(ep)


def test_source_mismatch():
    tp, ep = sample(False), sample(True)
    tp["model"] = "Qwen3.5-35B-A3B-FP8"
    with pytest.raises(ValueError, match="source checkpoint mismatch"):
        compare(tp, ep)


def test_decode_fp8_then_slice():
    import torch

    from tools.profiling.verify_hif8_parallel import decode_projection
    from tools.profiling.verify_qwen35_mxfp8_moe import select_shard

    tensors = {}
    for idx in [3, 1]:
        for proj, value in (("gate_proj", 1), ("up_proj", 2), ("down_proj", 4)):
            key = f"e.{idx}.{proj}.weight"
            tensors[key] = torch.ones(256, 256).to(torch.float8_e4m3fn)
            tensors[key + "_scale_inv"] = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16) * value * idx
    decoded = decode_projection(tensors.__getitem__, "e", [3, 1], "gate_up_proj")
    shard = select_shard(decoded, [0, 1], "gate_up_proj", 1, 2)
    assert shard.shape == (2, 256, 256)
    assert shard[:, ::128, ::128].tolist() == [[[9, 12], [18, 24]], [[3, 4], [6, 8]]]
    down = decode_projection(tensors.__getitem__, "e", [3, 1], "down_proj")
    assert down[0, 128, 128] == 48
    tensors["e.3.down_proj.weight_scale_inv"][1, 1] = 0
    with pytest.raises(ValueError, match="invalid block"):
        decode_projection(tensors.__getitem__, "e", [3, 1], "down_proj")


@pytest.mark.parametrize("ep", [True, False])
def test_bad_shards(ep):
    ref = sample(ep)
    for key, value in [
        ("calls", [{"1": 247}] * 2),
        ("stable", [80, 79]),
        ("cards", "0,0"),
        ("tokens", []),
        ("audits", ref["audits"][:1]),
    ]:
        with pytest.raises(ValueError):
            validate(dict(ref, **{key: value}))
    for field, value in [("shape", []), ("scale_shape", []), ("checked", 0), ("weight", "")]:
        bad = deepcopy(ref)
        bad["audits"][1]["rows"][39]["w13_weight"][field] = value
        with pytest.raises(ValueError, match="projection"):
            validate(bad)
    row = ref["audits"][1]["rows"][0]
    if ep:
        row["ids"][0] = 0
    else:
        row["w2_weight"]["scale"] = "d" * 64
    with pytest.raises(ValueError, match="global expert|full-K"):
        validate(ref)


def extended(ep):
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    report = sample(ep)
    report.update(source="online", model="Qwen3.5-35B-A3B-FP8", stable=[270, 270])
    report["scores"] = [
        [[[5, -0.5], [6, -0.6], [7, -1.1], [8, -2], [9, -4]] for _ in ids] for ids in report["tokens"][0]
    ]
    for rank in report["audits"]:
        rank["total"] = 17969049536 if ep else 18031964096
        rank["linear_rows"] = {}
        for name, shape in expected_shapes().items():
            if name.endswith(".weight"):
                n, k = shape
                if name.endswith((".o_proj.weight", ".out_proj.weight", ".down_proj.weight")):
                    n //= 2
                else:
                    k //= 2
                rank["linear_rows"][name[:-7]] = dict(shape=[n, k], scale_shape=[k], weight="c" * 64, scale="d" * 64)
    return report


@pytest.mark.parametrize("ep", [True, False])
def test_reference_must_match(ep):
    run = extended(ep)
    ref = dict(deepcopy(run), source="offline")
    assert compare_pair(run, ref)["matching_top5_scores"] == 128
    with pytest.raises(ValueError, match="expected online"):
        compare_pair(run, run)
    with pytest.raises(ValueError, match="mode mismatch"):
        compare_pair(run, dict(ref, cards="0,1"))
    with pytest.raises(ValueError, match="unstable"):
        changed = deepcopy(ref)
        changed["tokens"][1][0][0] = 6
        compare_pair(run, changed)
    ref["scores"][1][5][1][1] = -0.7
    assert compare_pair(run, ref)["matching_top5_scores"] == 127
    ref["scores"][1][5][1][1] = float("nan")
    with pytest.raises(ValueError, match="top five"):
        validate(ref)
    ref["scores"] = run["scores"]
    rows = ref["audits"][1]["linear_rows"]
    name = next(iter(rows))
    rows[name]["scale"] = "e" * 64
    with pytest.raises(ValueError, match="linear_rows"):
        compare_pair(run, ref)
    rows.pop(name)
    with pytest.raises(ValueError, match="inventory"):
        validate(ref)


def test_first_difference_only():
    tp, ep = extended(False), extended(True)
    for pos in (5, 6):
        for tokens in ep["tokens"]:
            tokens[0][pos] = 6
        ep["scores"][0][pos][1][1] = -0.4
    result = compare(tp, ep)
    assert result["total"] == 126
    assert result["matching_linear_pairs"] == 380
    (diff,) = result["first_differences"]
    assert (diff["prompt"], diff["position"], diff["tp_token"], diff["ep_token"]) == (1, 6, 5, 6)
    assert diff["tp_margin"] == pytest.approx(0.1)
    assert diff["ep_margin"] == pytest.approx(0.1)
    ep["source"] = "offline"
    with pytest.raises(ValueError, match="loading paths"):
        compare(tp, ep)
    ep["source"] = "online"
    next(iter(ep["audits"][0]["linear_rows"].values()))["weight"] = "a" * 64
    with pytest.raises(ValueError, match="TP/EP Linear"):
        compare(tp, ep)


def test_reference_greedy_and_expert_mismatch():
    run = extended(False)
    ref = dict(deepcopy(run), source="offline")
    for ids in ref["tokens"]:
        ids[3][31] = 6
    ref["scores"][3][31][1][1] = -0.4
    with pytest.raises(ValueError, match="greedy output"):
        compare_pair(run, ref)
    ref["audits"][0]["rows"][13]["w13_weight"]["weight"] = "f" * 64
    with pytest.raises(ValueError, match="rank 0 differs at rows"):
        compare_pair(run, ref)


@pytest.mark.parametrize("busy", [False, True])
def test_private_reference_lifetime(monkeypatch, tmp_path, busy):
    import os
    import subprocess
    from contextlib import contextmanager
    from types import SimpleNamespace

    from tools.profiling import export_qwen35_hif8
    from tools.profiling.verify_hif8_parallel import export_pair

    args = SimpleNamespace(root=tmp_path / "model", output=tmp_path / "report")
    events = []

    @contextmanager
    def private_reference(root):
        assert root == args.root and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "3"
        events.append("open")
        try:
            yield tmp_path / "private"
        finally:
            events.append("close")

    def child(cmd, *, check, env):
        assert check and env["ASCEND_RT_VISIBLE_DEVICES"] == "3,7"
        assert cmd[cmd.index("--reference") + 1] == str(tmp_path / "private")
        mode = "ep" if "--ep" in cmd else "tp"
        assert str(args.output) + f"-{mode}.json" in cmd
        events.append(mode)

    def status(cmd, *, text):
        assert text and cmd[-1] == "7"
        return "occupied" if busy and "tp" in events else "No process in device"

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(export_qwen35_hif8, "reference", private_reference)
    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(subprocess, "check_output", status)
    if busy:
        with pytest.raises(RuntimeError, match="became busy"):
            export_pair(args)
        assert events == ["open", "tp", "close"]
    else:
        export_pair(args)
        assert events == ["open", "tp", "ep", "close"]
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "3,7"
