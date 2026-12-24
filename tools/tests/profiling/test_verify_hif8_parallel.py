# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_hif8_parallel import compare, validate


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
