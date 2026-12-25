# SPDX-License-Identifier: Apache-2.0
"""Exercise the multi-rank startup comparison without importing the NPU runtime."""

import pytest

from tools.profiling.bench_int8_startup import config
from tools.profiling.compare_int8_startup import expected_layout, summarize


def fixture(topo):
    world = int(topo[-1])
    status = dict(identity="0" * 64, pages=14, resident=14, checkpoint_bytes=57344)
    meta = dict(config="1" * 64, index="2" * 64, status=status, files={str(i): [4096, "3" * 64] for i in range(14)})
    trials = []
    for i in range(10):
        a, b = divmod(i, 2)
        start = 100 * (i + 1)
        mode = ("bf16", "int8")[(a + b + topo.startswith("ep")) % 2]
        loads = []
        for rank in range(world):
            count = 256 // world if topo.startswith("ep") else 256
            first = count * rank if topo.startswith("ep") else 0
            ids = list(range(first, first + count))
            owners = {f"language_model.model.layers.{j}.mlp.experts.routed_experts": ids for j in range(40)}
            seconds = 10 if mode == "bf16" else 12
            begin = start + 5 + rank
            loads.append(
                dict(
                    **status,
                    loader="DefaultModelLoader" if mode == "bf16" else "AscendOnlineLoader",
                    device=rank,
                    rank=rank,
                    layout=expected_layout(topo, mode),
                    ownership=owners,
                    start_s=begin,
                    end_s=begin + seconds,
                    seconds=seconds,
                    load_return_s=8,
                    before=10,
                    peak=20,
                    allocated=15,
                )
            )
        trials.append(
            dict(
                topology=topo,
                mode=mode,
                config=config(topo, mode),
                start=start,
                ready=start + 40,
                pid=i,
                pair=a,
                cards=list(range(world)),
                loads=loads,
                answers=["Paris", "42", "北京"],
                hashes=[meta["config"], meta["index"]],
            )
        )
    return trials, meta


@pytest.mark.parametrize("topo", ["tp2", "ep2", "tp4", "ep4"])
def test_intervals(topo):
    rows, meta = fixture(topo)
    detail, (load, engine) = summarize(rows[::-1], meta)
    skew = int(topo[-1]) - 1
    assert all(t["load_s"] == t["slowest_s"] + skew for t in detail)
    assert load["change_pct"] == pytest.approx(200 / (10 + skew))
    assert load["paired_change_pct"] == pytest.approx(load["change_pct"])
    assert engine["change_pct"] == 0
    assert engine["pairs"] == 5


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda r, m: r.pop(), "pairs"),
        (lambda r, m: r[0].update(pid=1), "fresh"),
        (lambda r, m: r[0].update(ready=205), "nonoverlapping"),
        (lambda r, m: r[0].update(mode="bf16"), "alternating"),
        (lambda r, m: r[0].update(pair=5), "pairing"),
        (lambda r, m: r[0]["cards"].reverse(), "assignment"),
        (lambda r, m: r[0]["hashes"].pop(), "metadata"),
        (lambda r, m: r[0]["config"].update(seed=0), "settings"),
        (lambda r, m: r[0]["answers"].__setitem__(1, "142"), "answers"),
        (lambda r, m: m["status"].update(resident=13), "sealed"),
        (lambda r, m: m["files"].pop("3"), "sealed"),
        (lambda r, m: r[0]["loads"].pop(), "ranks"),
        (lambda r, m: r[0]["loads"][1].update(resident=13), "evicted"),
        (lambda r, m: r[0]["loads"][1].update(identity="a" * 64), "checkpoint"),
        (lambda r, m: r[0]["loads"][1].update(loader="DefaultModelLoader"), "loader"),
        (lambda r, m: r[0]["loads"][1].update(end_s=float("nan")), "monotonic"),
        (lambda r, m: r[0]["loads"][1].update(seconds=10), "monotonic"),
        (lambda r, m: r[0]["loads"][1].update(peak=0), "memory"),
        (lambda r, m: r[0]["loads"][1]["layout"].popitem(), "unexpected"),
        (lambda r, m: r[0]["loads"][1]["ownership"].popitem(), "assignment"),
    ],
)
def test_reject(mutation, error):
    trials, meta = fixture("ep2")
    mutation(trials, meta)
    with pytest.raises(ValueError, match=error):
        summarize(trials, meta)


def test_card_sharing():
    rows, meta = fixture("tp2")
    more, _ = fixture("ep2")
    for row in more:
        row["pid"] += 10
    with pytest.raises(ValueError, match="overlapping card"):
        summarize(rows + more, meta)


@pytest.mark.parametrize(
    "topology,cards", [("tp4", "0,1"), ("ep2", "2,2"), ("ep2", "-1,1"), ("ep2", "0,00"), ("ep4", "1,3,5,")]
)
def test_wrong_visible_devices(topology, cards):
    from tools.profiling.run_int8_startup import check_cards

    with pytest.raises(ValueError, match="distinct physical"):
        check_cards(topology, cards)


def test_validate_before_staging(tmp_path, monkeypatch):
    from tools.profiling.run_int8_startup import check_cards, run

    assert check_cards("ep2", "4,2") == ["4", "2"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,2")
    with pytest.raises(ValueError, match="five pairs"):
        run(tmp_path, tmp_path / "out", "ep2", 4)
    assert not (tmp_path / "out").exists()
