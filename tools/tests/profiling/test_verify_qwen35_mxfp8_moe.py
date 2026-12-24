"""CPU checks of the checkpoint reference sharding used for Ascend MoE evaluation."""

from types import SimpleNamespace

import pytest

from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids, select_shard, validate, validate_rank


def test_validate_rejects_partial_linear_dispatch():
    methods = {"AscendOnlineLinearMethod": 189, "AscendOnlineFusedMoEMethod": 40}
    with pytest.raises(ValueError, match="quantization dispatch"):
        validate_rank({"source": "mixed"}, {"methods": methods})


def test_tp_cuts_both_halves_of_w13_and_k_of_w2():
    torch = pytest.importorskip("torch")
    source = torch.arange(3 * 8 * 4).reshape(3, 8, 4)
    w13 = select_shard(source, [2, 0], "gate_up_proj", 1, 2)
    w2 = select_shard(source, [2, 0], "down_proj", 1, 2)
    torch.testing.assert_close(w13, source[[2, 0]][:, [2, 3, 6, 7]])
    torch.testing.assert_close(w2, source[[2, 0], :, 2:])
    torch.testing.assert_close(select_shard(source, [1, 2], "down_proj", 0, 1), source[1:])


def test_ep_uses_local_slot_order():
    mapping = SimpleNamespace(tolist=lambda: [1, -1, -1, 0])
    layer = SimpleNamespace(use_ep=True, expert_map=SimpleNamespace(cpu=lambda: mapping), local_num_experts=2)
    assert expert_ids(layer) == [3, 0]
    mapping.tolist = lambda: [0, -1, -1, 0]
    with pytest.raises(ValueError, match="expert mapping"):
        expert_ids(layer)


def test_validate_rejects_partial_or_duplicated_ep():
    attrs = {
        "w13_weight": [[128, 2048, 1024], "torch.bfloat16", 536870912],
        "w2_weight": [[128, 512, 2048], "torch.bfloat16", 268435456],
    }
    method = "AscendUnquantizedFusedMoEMethod"

    def audit(rank):
        rows = {
            f"language_model.model.layers.{i}.mlp.experts.routed_experts": dict(
                method=method, attrs=attrs, ids=list(range(rank, 256, 2)), ep_rank=rank
            )
            for i in range(40)
        }
        return dict(rows=rows, methods={method: 40})

    output = dict(
        audit=audit(0),
        source="bf16",
        world=2,
        ep=True,
        graph=False,
        answers=[dict(tokens=[1], text=t) for t in ["Paris", "42", "北京", "tree"]],
    )
    with pytest.raises(ValueError, match="worker report"):
        validate(output)
    output["other_ranks"] = [audit(1)]
    validate(output)
    ids = next(iter(output["other_ranks"][0]["rows"].values()))["ids"]
    next(iter(output["audit"]["rows"].values()))["ids"].append(ids.pop())
    with pytest.raises(ValueError, match="local expert count"):
        validate(output)
    output.update(audit=audit(0), other_ranks=[audit(1)])
    next(iter(output["other_ranks"][0]["rows"].values()))["ids"][0] = 0
    with pytest.raises(ValueError, match="repeated expert"):
        validate(output)


def test_validate_rejects_duplicated_tp_rank():
    method = "AscendUnquantizedFusedMoEMethod"
    attrs = {
        "w13_weight": [[256, 2048, 512], "torch.bfloat16", 536870912],
        "w2_weight": [[256, 256, 2048], "torch.bfloat16", 268435456],
    }
    rows = {
        f"language_model.model.layers.{i}.mlp.experts.routed_experts": dict(
            method=method, attrs=attrs, ids=list(range(256)), tp_rank=0
        )
        for i in range(40)
    }
    audit = dict(rows=rows, methods={method: 40})
    with pytest.raises(ValueError, match="tp_rank"):
        validate(dict(audit=audit, other_ranks=[audit], source="bf16", world=2, ep=False))
