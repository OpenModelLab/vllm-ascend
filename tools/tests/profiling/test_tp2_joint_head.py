# SPDX-License-Identifier: Apache-2.0
"""Verify TP2 global statistics against explicit vocabulary concatenation."""

import math

import pytest
import torch

from tools.profiling.compare_joint_lm_head import expected
from tools.profiling.compare_tp2_joint_head import compare_calls, global_row, joint, load_reports
from tools.profiling.verify_online_lm_head import head_recipe, shard_stats
from tools.profiling.verify_qwen3_int8 import PACKED


def split_rows(x, y):
    return [shard_stats(x[:, :6], y[:, :6], 0), shard_stats(x[:, 6:], y[:, 6:], 6)]


@pytest.mark.parametrize("shift", [0.0, 1000.0, -1000.0])
def test_global_reference(shift):
    g = torch.Generator().manual_seed(27)
    a = torch.randn((5, 17), generator=g, dtype=torch.float64)
    b = a + torch.randn((5, 17), generator=g, dtype=torch.float64)
    a[:, 6:] += shift
    b[:, :6] -= 17
    for j, parts in enumerate(zip(*split_rows(a, b), strict=True)):
        row = global_row(parts, [(0, 6), (6, 17)])
        p = a[j].log_softmax(0)
        q = b[j].log_softmax(0)
        assert row["kl_nats"] == pytest.approx(float(p.exp() @ (p - q)), abs=1e-9)
        assert row["cosine"] == pytest.approx(float(torch.nn.functional.cosine_similarity(a[j], b[j], dim=0)))
        assert row["bf16_id"] == int(a[j].argmax())
        assert row["online_id"] == int(b[j].argmax())
        assert row["overlap5"] == len(set(a[j].topk(5).indices.tolist()) & set(b[j].topk(5).indices.tolist()))


def test_ties():
    x = torch.ones((1, 13))
    row = global_row([p[0] for p in split_rows(x, x)], [(0, 6), (6, 13)])
    assert row["bf16_id"] == row["online_id"] == 0
    assert row["overlap5"] == 5 and row["kl_nats"] == pytest.approx(0)


@pytest.mark.parametrize("case", ["range", "duplicate", "order", "nan", "norm", "numerator", "kl", "gap"])
def test_bad_row(case):
    a = torch.arange(13).reshape(1, 13)
    parts = [p[0] for p in split_rows(a, a)]
    x = parts[0]
    spans = [(0, 6), (6, 13)]
    if case == "range":
        x["bf16"][0] = (7, 5)
    elif case == "duplicate":
        x["bf16"][1] = x["bf16"][0]
    elif case == "order":
        x["online"].reverse()
    elif case == "nan":
        x["delta"] = math.nan
    elif case == "norm":
        x["qq"] = -1
    elif case == "numerator":
        x["pq"] = 1e7
    elif case == "kl":
        x["delta"] = -1
    else:
        spans[1] = (7, 13)
    with pytest.raises(ValueError):
        global_row(parts, spans)


def sample(scheme="int8", engine="graph"):
    a = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    n = 75968
    data = dict(
        model="Qwen3-8B",
        cards=["1", "3"],
        ranks=[],
        checked=n * 2,
        serial=False,
        text=["Paris", "42", "北京"],
        recipe=head_recipe(scheme, True),
    )
    method = "AscendOnlineInt8LinearMethod" if scheme == "int8" else "AscendOnlineLinearMethod"
    loads = []
    for rank in [0, 1]:
        storage, load = expected(scheme, world=2, rank=rank)
        loads.append(load)
        graph = engine != "eager"
        data["ranks"].append(
            dict(
                name="lm_head",
                rank=rank,
                norm_quant=engine != "split",
                scheme=scheme,
                graph=graph,
                replays={"1": 1} if graph else {},
                vocab=n * 2,
                partition=n,
                shape=[n, 4096],
                span=[rank * n, (rank + 1) * n],
                scale_shape=[n] if scheme == "int8" else [64, n, 2],
                storage=storage,
                bf16_bytes=n * 4096 * 2,
                logits=n * 16,
                generation_calls=1,
                generation_rows=1,
                generation_hashes=[["f" * 64, "1" * 64]],
                hidden=["f" * 64],
                local=[str(rank) * 64],
                gathered=[["0" * 64, "1" * 64]],
                generation_logits=n,
                offline_max_error=0,
                generation_bf16_top1=1,
                generation_bf16_top5=5,
                generation_bf16_cosine=0.99,
                backbone={f"model.layers.{i}.{k}": method for i in range(36) for k in PACKED},
                timing_ms=[dict(bf16=0.2, online=0.11) for _ in range(12)],
                parts=[shard_stats(a, a, rank * n)],
            )
        )
    return data, loads


@pytest.mark.parametrize("tag", ["int8-eager", "int8-graph", "int8-split", "mxfp8-graph", "mxfp8-eager"])
def test_joint_layout(tag):
    data, loads = sample(*tag.split("-"))
    summary, ranks, rows = joint(data, loads, tag)
    assert [r["card"] for r in ranks] == ["1", "3"]
    assert rows[0]["online_id"] == 11 and summary["top5"] == 5
    assert summary["head_bytes"] == 151936 * (4096 + (8 if tag.startswith("int8") else 128))
    assert summary["logits"] == 151936


@pytest.mark.parametrize(
    "case",
    [
        "rank",
        "pointer",
        "count",
        "gather",
        "shape",
        "world",
        "device",
        "status",
        "mode",
        "recipe",
        "local",
        "extra",
        "calls",
    ],
)
def test_joint_rejects(case):
    data, loads = sample()
    r = data["ranks"][1]
    if case == "rank":
        r["rank"] = 0
    elif case == "pointer":
        r["generation_hashes"][0][0] = "e" * 64
    elif case == "count":
        data["checked"] = 75968
    elif case == "gather":
        r["gathered"][0].reverse()
    elif case == "shape":
        r["shape"] = [151936, 4096]
    elif case == "world":
        data["cards"] = ["1", "1"]
    elif case == "device":
        loads[1]["device"] = "npu:0"
    elif case == "status":
        loads[0]["failed"] = 1
    elif case == "mode":
        r["norm_quant"] = False
    elif case == "recipe":
        data["recipe"].pop("linear")
    elif case == "local":
        r["local"] = ["x"]
    elif case == "extra":
        r["parts"][0] *= 2
    else:
        r["parts"] = []
    with pytest.raises(ValueError):
        joint(data, loads, "int8-graph")


def test_log_pair(tmp_path):
    log = tmp_path / "engine.log"
    data = 'OQ_SUMMARY {"rank":1}\nOQ_SUMMARY {"rank":0}\nPASS run\n'
    log.write_text(data)
    assert load_reports(log) == [dict(rank=0), dict(rank=1)]
    for bad in [data * 2, data.split("PASS")[0]]:
        log.write_text(bad)
        with pytest.raises(ValueError):
            load_reports(log)


def test_compare_calls():
    def record(layout, text="ok"):
        rank = dict(rank=0, parts=[[0] * n for n in layout], hidden=["a", "b"], gathered=["x", "y"])
        return dict(text=text, ranks=[rank])

    data = {"a": record([1, 2]), "b": record([1, 2])}
    data["a"]["ranks"][0]["gathered"][1] = "z"
    rows = compare_calls(data, "a", "b")
    assert len(rows) == 2 and all(r["same_layout"] and r["hidden_equal"] for r in rows)
    assert [r["gathered_equal"] for r in rows] == [True, False]
    data["b"] = record([3])
    (row,) = compare_calls(data, "a", "b")
    assert not row["same_layout"] and row["rows"] == 0 and row["call"] is None
    assert row["gathered_equal"] is None and row["hidden_equal"] is None
    for other in [record([2]), record([1, 2], "bad")]:
        data["b"] = other
        with pytest.raises(ValueError, match="workload"):
            compare_calls(data, "a", "b")
