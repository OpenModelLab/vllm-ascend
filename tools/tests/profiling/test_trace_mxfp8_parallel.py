# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.compare_mxfp8_parallel import (
    compare_layers,
    compare_qa,
    dequant,
    difference,
    reference,
    validate_effect,
    validate_result,
)
from tools.profiling.trace_mxfp8_parallel import restore_tp_rows, split_projection

torch = pytest.importorskip("torch")


def test_reference():
    q = torch.full((1, 64), 0x38, dtype=torch.uint8)
    s = torch.tensor([[127, 128]], dtype=torch.uint8)
    w = torch.full((64, 3), 0x40, dtype=torch.uint8)
    ws = torch.tensor([[[127, 126], [128, 127], [126, 128]]], dtype=torch.uint8)
    left, right = reference(q, s, w, ws)
    assert left.tolist() == [[64, 128, 32]]
    assert right.tolist() == [[64, 128, 256]]
    assert dequant(q, s * 0)[0, 0].item() == 2.0**-127
    for bad in (s[:, :1], torch.full_like(s, 255)):
        with pytest.raises(ValueError):
            dequant(q, bad)
    with pytest.raises(ValueError):
        dequant(q[:, :63], s)


def test_split():
    @dataclass
    class Input:
        layer: object

    x = torch.arange(512).view(1, 512)
    s = torch.arange(16).view(1, 8, 2)
    layer = SimpleNamespace(w2_weight=x.repeat(2, 1, 1).transpose(1, 2), w2_weight_scale=s.unsqueeze(2))
    layer.use_ep = True

    def forward(method, arg, h, scale):
        assert arg.layer is not layer
        assert torch.equal(h, arg.layer.w2_weight[0].T[:1])
        assert torch.equal(scale, arg.layer.w2_weight_scale.squeeze(2))
        return h

    method = SimpleNamespace(use_expert_weight_list=False)
    parts = split_projection(method, forward, Input(layer), x, s)
    assert torch.equal(torch.cat(parts, dim=1), x)
    assert layer.w2_weight.shape[1] == 512
    with pytest.raises(ValueError):
        split_projection(method, forward, Input(layer), x[:, :256], s)


@pytest.mark.parametrize("rank", [0, 1])
def test_restore_rows(rank):
    group = SimpleNamespace(world_size=2, device_group=None, rank_in_group=rank)
    chunks = torch.arange(12).view(4, 3, 1)
    with patch(
        "torch.distributed.all_gather_single", create=True, side_effect=lambda out, payload, group: out.copy_(chunks)
    ):
        actual = restore_tp_rows(list(chunks[:2]), 1, 3, group)
        assert actual.flatten().tolist() == [3 * rank, 6 + 3 * rank, 7 + 3 * rank]
        with pytest.raises(ValueError):
            restore_tp_rows(list(chunks[:2]), 4, 3, group)


def test_expert_permutations():
    def make(ids):
        rank = {
            f"{i}.{name}": torch.tensor(ids)
            for i in range(40)
            for name in ("norm", "residual", "gate", "ids", "weights", "mlp", "block", "routed")
        }
        return [rank, rank]

    a = make([[1, 2], [1, 3]])
    b = make([[2, 1], [2, 3]])
    rows = compare_layers(a, b)
    assert rows[0]["tokens_with_different_experts"] == 1
    assert rows[0]["tokens_with_different_order"] == 2
    with pytest.raises(ValueError):
        difference(torch.ones(1), torch.tensor([float("nan")]))
    result = dict(layers=compare_layers(a, a), partial0={"changed": 0}, partial1={"changed": 0}, output=1)
    validate_effect("tp_order", result, 1)
    result["layers"][1]["routed0"]["changed"] = 1
    validate_effect("first", result, 1)
    with pytest.raises(ValueError):
        validate_effect("tp_order", result, 1)
    result["partial1"]["changed"] = 1
    with pytest.raises(ValueError):
        validate_effect("split", result, 1)


def test_native_restoration():
    before = dict(prompt_ids=[42], token=1, scores=[[i, float(i < 2)] for i in range(5)])
    data = dict(before=before, traced=dict(before, token=0), after=before, mode="split")
    validate_result(data)
    for key, value in (
        ("mode", "native"),
        ("after", {}),
        ("traced", dict(before, token=4)),
        ("traced", dict(before, prompt_ids=[43])),
    ):
        with pytest.raises(ValueError):
            validate_result({**data, key: value})


def test_qa_comparison():
    tp = [dict(question=q, target=t, ids=[1, 2], text=t or "a") for q, t in questions()]
    ep = tp.copy()
    ep[0] = dict(tp[0], ids=[1, 2, 3], text="wrong")
    rows = compare_qa(tp, ep)
    assert rows[0]["tp_correct"] and not rows[0]["ep_correct"]
    assert not rows[0]["same_ids"] and rows[0]["common_prefix"] == 2
    assert rows[-1]["tp_correct"] is None
    with pytest.raises(ValueError):
        compare_qa(tp, ep[:-1])
