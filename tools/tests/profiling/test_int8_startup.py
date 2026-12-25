# SPDX-License-Identifier: Apache-2.0
"""Exercise the multi-rank startup comparison without importing the NPU runtime."""

import os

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


def cold_fixture():
    rows, meta = fixture("ep2")
    meta["cache"] = "cold"
    meta["status"].update(pages=100, resident=0, checkpoint_bytes=409600)
    meta["files"]["0"][0] += 86 * 4096
    for row in rows:
        row["config"] = config("ep2", row["mode"], cold=True)
        for rank, load in enumerate(row["loads"]):
            load.update(meta["status"], resident=rank)
    return rows, meta


def test_cold_source():
    rows, meta = cold_fixture()
    detail, results = summarize(rows, meta)
    assert all(r["cache"] == "cold" for r in detail + results)
    assert all(r["config"]["worker_cls"].endswith(".ColdParallelStartupWorker") for r in rows)


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda rows, meta: meta.update(cache="unknown"), "policy"),
        (lambda rows, meta: meta["status"].update(resident=2), "1%"),
        (lambda rows, meta: rows[0]["loads"][1].update(resident=2), "1%"),
        (lambda rows, meta: rows[-1]["loads"][0].update(resident=-1), "counts"),
        (lambda rows, meta: rows[-1]["loads"][0].update(identity="b" * 64), "checkpoint"),
        (lambda rows, meta: rows[-1].update(config=config("ep2", rows[-1]["mode"])), "settings"),
    ],
)
def test_invalid_cold_source(mutation, error):
    rows, meta = cold_fixture()
    mutation(rows, meta)
    with pytest.raises(ValueError, match=error):
        summarize(rows, meta)


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="Linux private disk staging")
@pytest.mark.parametrize("busy", [False, True])
def test_cold_driver_only_evicts_private_files(tmp_path, monkeypatch, busy):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tools.profiling import bench_load_hif8 as staging
    from tools.profiling import run_int8_startup as driver

    src, disk, out = [tmp_path / name for name in ("weights", "scratch", "out")]
    src.mkdir()
    disk.mkdir()
    name = "test.safetensors"
    original = src / name
    original.write_bytes(b"x" * 4096)
    (src / "config.json").write_text("{}")
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": name}}))
    evictions = []
    launched = []

    def evict(fd, offset, size, flag):
        info = os.fstat(fd)
        assert (info.st_dev, info.st_ino) != (original.stat().st_dev, original.stat().st_ino)
        assert (offset, size, flag) == (0, 0, os.POSIX_FADV_DONTNEED)
        evictions.append(info.st_ino)

    def launch(argv, **kwargs):
        assert argv[-1] == "--cold"
        checkpoint = Path(argv[-6])
        assert checkpoint.is_relative_to(disk.resolve()) and checkpoint.name == "source"
        assert evictions[-1] == (checkpoint / name).stat().st_ino
        assert len(evictions) == len(launched) + 1
        launched.append(argv[-4])
        Path(argv[-2]).write_text("{}")

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(os, "posix_fadvise", evict)
    monkeypatch.setattr(staging, "check_memory", lambda _: None)
    monkeypatch.setattr(staging, "residency", lambda _: dict(pages=1, resident=0, checkpoint_bytes=4096))
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**32))
    monkeypatch.setattr(driver.time, "sleep", lambda _: None)
    monkeypatch.setattr(driver.subprocess, "run", launch)
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **kw: "busy" if busy else "No process in device")
    monkeypatch.setattr(driver, "interval", lambda row, meta: None)
    monkeypatch.setattr(driver, "summarize", lambda rows, meta: ([{"count": len(rows)}], [{"cache": meta["cache"]}]))
    if busy:
        with pytest.raises(RuntimeError, match="not idle"):
            driver.run(src, out, "tp2", 5, cold_dir=disk)
        assert not launched
    else:
        driver.run(src, out, "tp2", 5, cold_dir=disk)
        assert len(evictions) == len(launched) == 10 and len(set(evictions)) == 1
        assert (out / "results.csv").read_text().splitlines() == ["cache", "cold"]
    assert not list(disk.iterdir())
    assert original.read_bytes() == b"x" * 4096


def offline_fixture(topo, cold):
    from tools.profiling.compare_int8_startup import manifest_id

    rows, meta = fixture(topo)
    status = dict(identity="4" * 64, pages=41, resident=41, checkpoint_bytes=41 * 4096)
    other = dict(
        files={str(i): [4096, "5" * 64] for i in range(41)},
        index="6" * 64,
        config=meta["config"],
        source=manifest_id(meta),
        description="7" * 64,
        status=status,
    )
    meta["offline"] = other
    if cold:
        for record in (meta, other):
            record.update(cache="cold")
            record["status"].update(resident=0)
    for row in rows:
        if row["mode"] == "bf16":
            row.update(mode="offline", hashes=[other["config"], other["index"], other["description"]])
        row["config"] = config(topo, row["mode"], cold=cold)
        for rank in row["loads"]:
            if row["mode"] == "offline":
                rank.update(status, layout=expected_layout(topo, "offline"))
            else:
                rank.update(meta["status"])
    return rows, meta


@pytest.mark.parametrize("topo", ["tp2", "ep2", "tp4", "ep4"])
@pytest.mark.parametrize("cold", [False, True])
def test_offline_baseline(topo, cold):
    rows, meta = offline_fixture(topo, cold)
    detail, (load, engine) = summarize(rows[::-1], meta)
    assert {t["cache"] for t in detail + [load, engine]} == {"cold" if cold else "warm"}
    assert load["offline_s"] == 9 + int(topo[-1])
    assert load["delta_s"] == 2 and engine["delta_s"] == 0
    assert load["change_pct"] == pytest.approx(200 / load["offline_s"])
    assert "pairs_over_20pct" not in load
    assert config(topo, "offline")["quantization"] == "ascend"


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda rows, m: m["offline"].update(source="0" * 64), "unmatched"),
        (lambda rows, m: m["offline"]["files"].pop("1"), "invalid"),
        (lambda rows, m: m["offline"].update(description="0" * 64), "metadata"),
        (lambda rows, m: m["offline"]["status"].update(identity=m["status"]["identity"]), "unmatched"),
        (lambda rows, m: rows[0]["loads"][0].update(layout=expected_layout("tp2", "int8")), "unexpected"),
        (lambda rows, m: rows[0]["loads"][0].update(loader="AscendOnlineLoader"), "loader"),
        (lambda rows, m: rows[0]["loads"][0].update(resident=1), "1%"),
        (lambda rows, m: rows[0].update(hashes=rows[1]["hashes"]), "metadata"),
        (lambda rows, m: rows[0].update(mode="bf16"), "alternating"),
    ],
)
def test_reject_unmatched_offline(mutation, error):
    rows, meta = offline_fixture("tp2", True)
    mutation(rows, meta)
    with pytest.raises(ValueError, match=error):
        summarize(rows, meta)
