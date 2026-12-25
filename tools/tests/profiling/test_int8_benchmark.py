# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_int8_benchmark import compare, divergence
from tools.profiling.compare_parallel_load_memory import expected_shapes


def sample(mode):
    size = int(mode[-1])
    ep = mode.startswith("ep")
    audits = []
    for rank in range(size):
        projections = {}
        experts = {}
        for k, shape in expected_shapes("moe", size, ep).items():
            *group, n, d = shape
            if group:
                key = k.rsplit(".", 1)[0] + ".routed_experts"
                experts[key] = list(range(group[0] * rank, group[0] * (rank + 1))) if ep else list(range(256))
                k = key + "." + k.rsplit(".", 1)[1]
            projections[k] = dict(weight_shape=[*group, d, n], scale_shape=[*group, n], weight="c" * 64, scale="b" * 64)
        audits.append(dict(rank=rank, captured=[1, 2, 3, 4], experts=experts, projections=projections))
    online = dict(
        offline=False,
        topology=mode,
        cards=list(range(size)),
        audits=audits,
        stable=[270] * size,
        answers=["Paris", "42", "北京"],
        gpqa=dict(
            dataset="514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f",
            correct=121,
            choices="a" * 64,
            scores="b" * 64,
            prompt_hash="c" * 64,
        ),
        measures=[
            dict(size=b, seconds=0.5, calls=[{str(b): 127} for _ in range(size)], tokens="a" * 64)
            for i in range(7)
            for b in ([1, 2, 4] if i % 2 == 0 else [4, 2, 1])
        ],
        probes=[dict(ids=[0] * 32, scores=[[[t, -t] for t in range(5)] for _ in range(32)]) for _ in range(4)],
    )
    return online, dict(deepcopy(online), offline=True)


@pytest.mark.parametrize("mode", ["ep2", "tp2", "ep4", "tp4"])
def test_throughput_and_scores(mode):
    on, off = sample(mode)
    off["measures"][0]["seconds"] = 1e4
    rows = compare(on, off)
    assert [r["offline_tps"] for r in rows] == [256, 512, 1024]
    assert all(r["ratio"] == 1 and r["tokens_equal"] and r["gpqa_scores_equal"] for r in rows)


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("offline",), False),
        (("measures", 0, "seconds"), 0),
        (("measures", 0, "calls", 1, "1"), 126),
        (("audits", 1, "rank"), 0),
        (("stable", 0), 269),
        (("gpqa", "prompt_hash"), "e" * 64),
        (("probes", 2, "scores", 3, 0, 1), float("nan")),
        (("audits", 1, "projections", "language_model.model.layers.0.mlp.shared_expert.down_proj", "weight"), "e" * 64),
    ],
)
def test_reject_incomparable_results(path, bad):
    on, off = sample("tp2")
    value = off
    for k in path[:-1]:
        value = value[k]
    value[path[-1]] = bad
    with pytest.raises(ValueError):
        compare(on, off)


def test_report_divergence_only_at_first_different_token():
    on, off = sample("ep2")
    off["probes"][3]["ids"][4:6] = [1, 2]
    off["probes"][3]["scores"][4] = [[1, 0], [0, -0.5], [2, -2], [3, -3], [4, -4]]
    off["gpqa"]["choices"] = "d" * 64
    off["measures"][2]["tokens"] = "b" * 64
    rows = compare(on, off)
    assert not rows[2]["tokens_equal"] and not rows[2]["gpqa_choices_equal"]
    assert divergence(on, off) == [
        dict(prompt=4, position=5, first_id=0, second_id=1, first_margin=1, second_margin=0.5)
    ]


def test_int8_uses_full_rows_and_zero_offsets():
    import torch

    from tools.profiling.export_qwen35_hif8 import convert_int8

    w = torch.tensor([[[0, 0], [2, -4]]], dtype=torch.bfloat16)
    q, s, z = convert_int8(w, None)
    assert s.shape == z.shape == (1, 2, 1) and s.dtype == z.dtype == w.dtype
    assert not z.count_nonzero() and not q[0, 0].count_nonzero()
    assert q[0, 1, 1] == -127
    with pytest.raises(ValueError):
        convert_int8(w, s)
