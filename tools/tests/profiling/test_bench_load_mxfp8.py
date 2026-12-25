# SPDX-License-Identifier: Apache-2.0
import json
import sys

import pytest

from tools.profiling.bench_load_mxfp8 import check_trial, residency, resume_trials, schedule, summarize


def suite(repeats=5):
    rows = []
    for pid, (i, cache, mode) in enumerate(schedule(repeats), 1):
        bf = mode == "bf16"
        seconds = {"bf16": 10, "online": 11, "offline": 7}[mode]
        layers = [
            dict(
                name=f"model.layers.{n}.{name}",
                weight="torch.bfloat16" if bf else "torch.float8_e4m3fn",
                scale=None if bf else "torch.uint8",
                online=mode == "online",
            )
            for n in range(36)
            for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
        ]
        rows.append(
            dict(
                mode=mode,
                cache=cache,
                round=i,
                card="2",
                pid=pid,
                resident=100 if cache == "warm" else 0,
                pages=100,
                checkpoint_bytes=500,
                loader="DefaultModelLoader",
                before=1,
                allocated=2,
                peak=3,
                load_return_s=1,
                seconds=seconds,
                init_s=50,
                layers=layers,
                tokens=[1] * 8,
            )
        )
    return rows


def test_stratified_medians():
    rows = suite()
    rows[1]["seconds"] = 38
    assert len(rows) == 30
    for stats in summarize(rows, 5).values():
        assert stats["online"] == 11
        assert stats["vs_bf16"] == pytest.approx(0.1)
        assert stats["vs_offline"] == pytest.approx(11 / 7 - 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("resident", 2),
        ("loader", "Other"),
        ("peak", 1),
        ("seconds", 0.5),
        ("init_s", float("inf")),
        ("tokens", []),
        ("layers", []),
    ],
)
def test_invalid_trial(field, value):
    row = suite(1)[0]
    row[field] = value
    with pytest.raises(ValueError):
        check_trial(row)


@pytest.mark.parametrize(
    "fault", ["repeat", "warm", "tokens", "scale", "format", "projection", "missing", "order", "card", "size"]
)
def test_invalid_suite(fault):
    rows = suite(1)
    if fault == "repeat":
        rows[-1]["pid"] = rows[0]["pid"]
    elif fault == "warm":
        rows[-1]["resident"] = 98
    elif fault == "tokens":
        rows[2]["tokens"][0] += 1
    elif fault == "scale":
        rows[1]["layers"][0]["scale"] = None
    elif fault == "format":
        rows[2]["layers"][0]["online"] = True
    elif fault == "projection":
        rows[1]["layers"][0] = rows[1]["layers"][1]
    elif fault == "missing":
        rows.pop()
    elif fault == "card":
        rows[1]["card"] = "5"
    elif fault == "size":
        rows[0]["checkpoint_bytes"] += 1
    else:
        rows.reverse()
    with pytest.raises(ValueError):
        summarize(rows, 1)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux mincore")
def test_residency_rounds_each_file(tmp_path):
    import mmap

    for i in range(2):
        (tmp_path / f"{i}.safetensors").write_bytes(b"x" * (mmap.PAGESIZE + 2))
    stats = residency(tmp_path)
    assert stats["pages"] == 4
    assert stats["checkpoint_bytes"] == 2 * (mmap.PAGESIZE + 2)
    assert 0 <= stats["resident"] <= 4


def test_preallocated_and_released_buffers():
    row = suite(1)[0]
    row["before"] = row["allocated"]
    check_trial(row)
    row["before"] = row["peak"]
    check_trial(row)
    row["before"] += 1
    with pytest.raises(ValueError, match="allocation counters"):
        check_trial(row)


def test_resume_checks_order_card_and_source(tmp_path):
    journal = tmp_path / "trial.jsonl"
    plan = list(schedule(5))
    rows = suite()[:17]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert resume_trials(journal, plan, "2", 500) == rows
    for card, size in [("3", 500), ("2", 501)]:
        with pytest.raises(ValueError, match="different card or source"):
            resume_trials(journal, plan, card, size)
    with pytest.raises(ValueError, match="prefix"):
        resume_trials(journal, plan[1:], "2", 500)


def moe_rows():
    from tools.profiling.bench_load_mxfp8 import moe_projections

    rows = suite(1)
    names = moe_projections()
    assert len(names) == 190
    assert "language_model.model.layers.3.self_attn.qkv_proj" in names
    assert "language_model.model.layers.38.linear_attn.in_proj_ba" in names
    for row in rows:
        bf = row["mode"] == "bf16"
        row["moe"] = True
        row["layers"] = [dict(row["layers"][0], name=name) for name in names]
        experts = {}
        for i in range(40):
            dtype = "torch.bfloat16" if bf else "torch.float8_e4m3fn"
            tensors = dict(w13_weight=[[256, 2048, 1024], dtype], w2_weight=[[256, 512, 2048], dtype])
            if not bf:
                tensors.update(
                    w13_weight_scale=[[256, 32, 1024, 2], "torch.uint8"],
                    w2_weight_scale=[[256, 8, 2048, 2], "torch.uint8"],
                )
            experts[f"language_model.model.layers.{i}.mlp.experts.routed_experts"] = dict(
                online=row["mode"] == "online", tensors=tensors
            )
        row["experts"] = experts
    return rows


@pytest.mark.parametrize("failure", ["missing", "dispatch", "type", "shape", "extra", "scale", "linear", "dense"])
def test_moe_startup(failure):
    rows = moe_rows()
    assert summarize(rows, 1)["warm"]["online"] == 11
    layers = rows[1]["experts"]
    entry = layers["language_model.model.layers.39.mlp.experts.routed_experts"]
    if failure == "missing":
        layers.popitem()
    elif failure == "dispatch":
        entry["online"] = False
    elif failure == "type":
        entry["tensors"]["w13_weight"][1] = "torch.bfloat16"
    elif failure == "shape":
        entry["tensors"]["w2_weight"][0][0] = 128
    elif failure == "extra":
        layers["mtp.experts"] = entry
    elif failure == "scale":
        del entry["tensors"]["w2_weight_scale"]
    elif failure == "linear":
        rows[1]["layers"].pop()
    else:
        rows[0] = suite(1)[0]
    with pytest.raises(ValueError):
        summarize(rows, 1)


def test_warm_refill_is_remeasured_before_timing(monkeypatch):
    from tools.profiling import bench_load_mxfp8 as bench

    fractions = iter([96, 96, 100])
    calls = []

    def sample(path, *, refill=False):
        calls.append(refill)
        return dict(pages=100, resident=next(fractions))

    monkeypatch.setattr(bench, "residency", sample)
    row = bench.cache_at_load(None, True)
    assert row["initial_resident"] == 96 and row["resident"] == 100 and row["refill_passes"] == 1
    assert calls == [False, True, False]


@pytest.mark.parametrize("warm", [True, False])
def test_wrong_cache_still_rejected(monkeypatch, warm):
    from tools.profiling import bench_load_mxfp8 as bench

    calls = []

    def sample(path, *, refill=False):
        calls.append(refill)
        return dict(pages=100, resident=96)

    monkeypatch.setattr(bench, "residency", sample)
    with pytest.raises(ValueError, match="cache fraction"):
        bench.cache_at_load(None, warm)
    assert calls.count(True) == (3 if warm else 0)


@pytest.mark.parametrize("available", [False, True])
def test_idle_gate_never_starts_on_busy_card(monkeypatch, available):
    from types import SimpleNamespace

    from tools.profiling import bench_load_mxfp8 as bench

    clock = [0]

    def query(command, **kwargs):
        assert command[-2:] == ["-i", "2"]
        return "No process in device." if available and clock[0] >= 30 else "Process id:123"

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda root: SimpleNamespace(free=50 * bench.GIB))
    monkeypatch.setattr(bench.subprocess, "check_output", query)
    monkeypatch.setattr(bench.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bench.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    if available:
        bench.guard(None, idle_timeout=40)
        assert clock[0] == 30
    else:
        with pytest.raises(RuntimeError, match="device in use"):
            bench.guard(None, idle_timeout=40)
        assert clock[0] == 40


def warm_trial(moe):
    from tools.profiling.bench_load_hif8 import ORDER, config
    from tools.profiling.compare_load_hif8 import expected_layout

    meta = {}
    for key, n in (("source", 14 if moe else 5), ("offline", 41 if moe else 5)):
        size = 100 if key == "source" else 20
        meta[key] = dict(
            files={f"{i}.safetensors": [size, "a" * 64] for i in range(n)}, config="b" * 64, index="a" * 64
        )
    rows = []
    for i, order in enumerate(ORDER, 1):
        for mode in order:
            seconds = {"online": 12, "bf16": 10, "offline": 8}[mode]
            files = meta["offline" if mode == "offline" else "source"]["files"]
            rows.append(
                dict(
                    mode=mode,
                    moe=moe,
                    round=i,
                    pid=len(rows) + 1,
                    card="1",
                    loader="AscendOnlineLoader" if mode == "online" else "DefaultModelLoader",
                    config=config(mode, moe),
                    layout=expected_layout(moe, mode),
                    tokens=[0 if mode == "bf16" else 1] * 8,
                    identity=("a" if mode == "offline" else "b") * 64,
                    checkpoint_bytes=sum(x[0] for x in files.values()),
                    pages=len(files),
                    resident=len(files),
                    seconds=seconds,
                    load_return_s=seconds - 1,
                    init_s=seconds + 2,
                    cache_check_s=0.001,
                    before=0,
                    allocated=29,
                    peak=40,
                )
            )
    return dict(rows=rows, meta=meta)


@pytest.mark.parametrize("moe", [False, True])
def test_hif8_warm_balanced_starts(moe):
    from tools.profiling.compare_load_hif8 import compare

    trial = warm_trial(moe)
    result = compare(trial)
    assert result["within_20pct"] and result["vs_bf16"] == pytest.approx(0.2)
    assert result["vs_offline"] == pytest.approx(0.5)
    assert result["paired_vs_bf16"] == pytest.approx([0.2] * 6)
    for row in trial["rows"]:
        if row["mode"] == "online":
            row["seconds"] += 0.001
    assert not compare(trial)["within_20pct"]


@pytest.mark.parametrize(
    "fault",
    ["card", "order", "file", "page", "process", "method", "size", "expert", "tokens", "loader", "nan", "offset"],
)
def test_hif8_warm_incomplete(fault):
    from tools.profiling.compare_load_hif8 import compare

    trial = warm_trial(True)
    rows = trial["rows"]
    ref, online, offline = rows[:3]
    expert = online["layout"]["language_model.model.layers.0.mlp.experts.routed_experts.w13_weight"]
    if fault == "card":
        online["card"] = "7"
    elif fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "file":
        online["identity"] = "c" * 64
    elif fault == "page":
        online["resident"] -= 1
    elif fault == "process":
        online["pid"] = offline["pid"]
    elif fault == "method":
        expert[0] = "AscendFusedMoEMethod"
    elif fault == "size":
        ref["checkpoint_bytes"] += 1
    elif fault == "expert":
        expert[1]["w13_weight_scale"][0][0] = 1
    elif fault == "tokens":
        offline["tokens"][0] += 1
    elif fault == "loader":
        online["loader"] = ref["loader"]
    elif fault == "nan":
        online["seconds"] = float("nan")
    else:
        del expert[1]["w13_weight_offset"]
    with pytest.raises(ValueError):
        compare(trial)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sealed memory files")
def test_hif8_stage_closed_and_immutable(tmp_path):
    from contextlib import ExitStack

    from tools.profiling.bench_load_hif8 import sealed_status, stage

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text("{}")
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "a.safetensors"}}))
    (src / "a.safetensors").write_bytes(b"a" * 4096)
    with ExitStack() as stack:
        stage(src, dst, stack)
        assert sealed_status(dst)["checkpoint_bytes"] == 4096
        with pytest.raises(PermissionError):
            (dst / "a.safetensors").write_bytes(b"b")
        with pytest.raises(ValueError):
            sealed_status(src)
    assert not (dst / "a.safetensors").exists()
    assert (src / "a.safetensors").read_bytes() == b"a" * 4096


def test_reject_inconsistent_hif8_page_totals():
    from tools.profiling.compare_load_hif8 import compare

    trial = warm_trial(False)
    for row in trial["rows"]:
        row["pages"] = row["resident"] = 1
    with pytest.raises(ValueError, match="file pages"):
        compare(trial)


@pytest.mark.parametrize("moe", [False, True])
def test_cold_hif8_reject_mixed_cache(moe):
    from tools.profiling.bench_load_hif8 import config
    from tools.profiling.compare_load_hif8 import compare

    data = warm_trial(moe)
    data["cache"] = "cold"
    with pytest.raises(ValueError, match="launch settings"):
        compare(data)
    for r in data["rows"]:
        r["config"] = config(r["mode"], moe, cold=True)
        r["resident"] = 0
    assert compare(data)["within_20pct"]
    for value in (-1, 1):
        data["rows"][0]["resident"] = value
        with pytest.raises(ValueError, match="file pages"):
            compare(data)
    data["cache"] = "unknown"
    with pytest.raises(ValueError, match="Unknown cache"):
        compare(data)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux file-page advice")
def test_hif8_cold_stage_only_evict_private_files(tmp_path, monkeypatch):
    import os
    from contextlib import ExitStack

    from tools.profiling import bench_load_hif8 as bench

    src = tmp_path / "shared"
    src.mkdir()
    (src / "config.json").write_text("{}")
    (src / bench.INDEX).write_text(json.dumps({"weight_map": {"w": "w.safetensors"}}))
    original = src / "w.safetensors"
    original.write_bytes(b"a" * 4096)
    root = tmp_path / "private"
    root.mkdir()
    dst = root / "source"
    calls = []

    def record(fd, start, size, advice):
        calls.append((os.fstat(fd).st_ino, start, size, advice))

    monkeypatch.setattr(os, "posix_fadvise", record)
    with ExitStack() as stack:
        bench.stage(src, dst, stack, disk=True)
        copy = dst / original.name
        assert copy.read_bytes() == original.read_bytes() and not copy.samefile(original)
        fingerprint = bench.disk_identity(root, dst, evict=True)
        assert calls == [(copy.stat().st_ino, 0, 0, os.POSIX_FADV_DONTNEED)]
        monkeypatch.setattr(bench, "residency", lambda path: dict(pages=100, resident=1))
        assert bench.cold_status(dst)["identity"] == fingerprint
        monkeypatch.setattr(bench, "residency", lambda path: dict(pages=100, resident=2))
        with pytest.raises(ValueError, match="at most 1%"):
            bench.cold_status(dst)
        for other in (src, tmp_path):
            with pytest.raises(ValueError, match="private checkpoint"):
                bench.disk_identity(root, other, evict=True)
        copy.chmod(0o600)
        with pytest.raises(ValueError, match="read-only"):
            bench.disk_identity(root, dst, evict=True)
        copy.unlink()
        copy.hardlink_to(original)
        original.chmod(0o400)
        with pytest.raises(ValueError, match="read-only"):
            bench.disk_identity(root, dst, evict=True)
        copy.unlink()
        copy.symlink_to(original)
        with pytest.raises(ValueError, match="regular checkpoint"):
            bench.disk_identity(root, dst, evict=True)
        assert len(calls) == 1


@pytest.mark.parametrize("legacy", [True, False])
def test_cold_resume_checks_manifest_prefix_and_device(tmp_path, legacy):
    from tools.profiling.bench_load_hif8 import config, resume_cold
    from tools.profiling.compare_load_hif8 import compare

    data = warm_trial(False)
    data["cache"] = "cold"
    for row in data["rows"]:
        row["config"] = config(row["mode"], False, cold=True)
        row["resident"] = 0
    boundary = 5
    identities = {"source": "b" * 64, "offline": "a" * 64}
    stages = [dict(start=0, identities=identities)]
    path = tmp_path / "interrupted.jsonl"

    def write(rows):
        header = data["meta"] if legacy else dict(meta=data["meta"], stages=stages)
        path.write_text("\n".join(map(json.dumps, [header, *rows])) + "\n")

    prefix = data["rows"][:boundary]
    write(prefix)
    for card, moe in (("2", False), ("1", True)):
        with pytest.raises(ValueError, match="device"):
            resume_cold(path, data["meta"], moe, card)
    with pytest.raises(ValueError, match="files changed"):
        resume_cold(path, {}, False, "1")
    rows, restored = resume_cold(path, data["meta"], False, "1")
    assert restored == stages and rows == prefix
    write(prefix[1:])
    with pytest.raises(ValueError, match="order"):
        resume_cold(path, data["meta"], False, "1")
    write(data["rows"])
    with pytest.raises(ValueError, match="incomplete"):
        resume_cold(path, data["meta"], False, "1")
    new = {"source": "c" * 64, "offline": "d" * 64}
    for row in data["rows"][boundary:]:
        row["identity"] = new["offline" if row["mode"] == "offline" else "source"]
    with pytest.raises(ValueError, match="file pages"):
        compare(data)
    data["stages"] = [*restored, dict(start=boundary, identities=new)]
    assert compare(data)["within_20pct"]
    data["stages"][-1]["start"] = boundary + 1
    with pytest.raises(ValueError, match="checkpoint for this stage"):
        compare(data)


@pytest.mark.parametrize("boundary", [1, 16, 17])
def test_hif8_restart_log_requires_matching_prefix_and_next_attempt(tmp_path, boundary):
    from tools.profiling.bench_load_hif8 import config
    from tools.profiling.compare_load_hif8 import resumed_log

    data = warm_trial(False)
    ids = {"source": "b" * 64, "offline": "a" * 64}
    new = {"source": "c" * 64, "offline": "d" * 64}
    stages = [dict(start=0, identities=ids), dict(start=boundary, identities=new)]
    data.update(cache="cold", stages=stages, prefetch=True)
    rows, groups = data["rows"], []
    for i, r in enumerate(rows):
        mode = r["mode"]
        identity = (ids if i < boundary else new)["offline" if mode == "offline" else "source"]
        r.update(config=config(mode, False, cold=True, prefetch=True), resident=0, identity=identity)
        groups.append(f"START {r['round']} {mode}\nTRIAL {r['round']} {mode} {r['seconds']} {r['peak']}\n")
    header = dict(meta=data["meta"], stages=stages[:1], prefetch=True)
    journal = tmp_path / "before.jsonl"
    journal.write_text("\n".join(map(json.dumps, [header, *rows[:boundary]])))
    previous, current = "".join(groups[:boundary]), "".join(groups[boundary:])
    partial = current.splitlines()[0] + "\nFailed to prefetch\n"
    for suffix in ("", partial):
        assert resumed_log(data, journal, previous + suffix, current) == previous + current
    for extra in ("START 1 bf16\n", groups[boundary], partial * 2):
        with pytest.raises(ValueError):
            resumed_log(data, journal, previous + extra, current)
    with pytest.raises(ValueError):
        resumed_log(data, journal, previous, previous + current)
    with pytest.raises(ValueError, match="differs from journal"):
        resumed_log(dict(data, rows=[dict(rows[0], pid=123456789), *rows[1:]]), journal, previous, current)
    header["prefetch"] = False
    journal.write_text("\n".join(map(json.dumps, [header, *rows[:boundary]])))
    with pytest.raises(ValueError, match="Changed prefetch"):
        resumed_log(data, journal, previous, current)


@pytest.mark.parametrize("moe", [False, True])
def test_verify_cold_prefetch_logs(moe):
    import math

    from tools.profiling.bench_load_hif8 import config
    from tools.profiling.compare_load_hif8 import compare, prefetch_timings

    trial = warm_trial(moe)
    trial.update(cache="cold", prefetch=True)
    lines = []
    for r in trial["rows"]:
        mode = r["mode"]
        r.update(config=config(mode, moe, cold=True, prefetch=True), resident=0)
        n = len(trial["meta"]["offline" if mode == "offline" else "source"]["files"])
        lines.append(f"START {r['round']} {mode}")
        lines.append("Prefetching checkpoint files into page cache started (num_threads=2, block_size=16777216 bytes)")
        threshold = 10
        for i in range(1, n + 1):
            if math.floor(i * 100 / n) >= threshold:
                lines.append(f"Prefetching checkpoint files: {threshold}% ({i}/{n})")
                threshold += 10
        lines.append("Prefetching checkpoint files into page cache finished in 4.50s")
        lines.append(f"TRIAL {r['round']} {mode} {r['seconds']} {r['peak']}")
    log = "\n".join(lines)
    assert compare(trial)["within_20pct"]
    assert prefetch_timings(trial, log) == [4.5] * 18
    check_policy_comparison(trial, log)
    for error in (
        "START 1 bf16",
        "num_threads=2",
        "finished in",
        "Prefetching checkpoint files: 10%",
        "TRIAL 1 online",
    ):
        with pytest.raises(ValueError):
            prefetch_timings(trial, log.replace(error, "oops", 1))
    with pytest.raises(ValueError):
        prefetch_timings(trial, log + "\nFailed to prefetch")
    trial["rows"][2]["config"]["safetensors_load_strategy"] = "lazy"
    with pytest.raises(ValueError, match="launch settings"):
        compare(trial)


def test_reexport_manifest_stable_for_nested_tensor_maps(tmp_path):
    import json

    from tools.profiling.export_qwen35_hif8 import write_manifest

    path = tmp_path / "index.json"
    data = {"weight_map": {"z": "2", "a": "1"}, "metadata": {"total_size": 8}}
    write_manifest(path, data)
    content = path.read_bytes()
    write_manifest(path, {"metadata": data["metadata"], "weight_map": {"a": "1", "z": "2"}})
    assert path.read_bytes() == content
    assert json.loads(content) == data
    data["weight_map"]["a"] = "2"
    write_manifest(path, data)
    assert path.read_bytes() != content


@pytest.mark.parametrize("boundary", [1, 10, 16, 17])
def test_incomplete_journal_never_returns_verdict(tmp_path, boundary):
    import json

    from tools.profiling.bench_load_hif8 import config, read_cold_prefix
    from tools.profiling.compare_load_hif8 import compare, partial_progress

    data = warm_trial(True)
    for row in data["rows"]:
        row.update(config=config(row["mode"], True, cold=True), resident=0)
    p = tmp_path / "trial.jsonl"
    p.write_text("\n".join(map(json.dumps, [data["meta"], *data["rows"][:boundary]])))
    trial = read_cold_prefix(p)
    status = partial_progress(trial)
    assert status["status"] == "incomplete" and status["completed"] == boundary
    assert status["complete_rounds"] == boundary // 3
    assert sum(status["counts"].values()) == boundary
    assert status["next_mode"] == data["rows"][boundary]["mode"]
    assert "within_20pct" not in status and "vs_bf16" not in status
    with pytest.raises(ValueError, match="order"):
        compare(trial)
    trial["rows"][-1]["resident"] = trial["rows"][-1]["pages"]
    with pytest.raises(ValueError, match="file pages"):
        partial_progress(trial)
    trial["rows"] = data["rows"]
    with pytest.raises(ValueError, match="incomplete"):
        partial_progress(trial)


def check_policy_comparison(trial, log):
    from copy import deepcopy

    from tools.profiling.bench_load_hif8 import config
    from tools.profiling.compare_load_hif8 import compare_io_policies

    lazy = deepcopy(trial)
    lazy["prefetch"] = False
    for row in lazy["rows"]:
        row.update(pid=row["pid"] + 100, config=config(row["mode"], row["moe"], cold=True))
        if row["mode"] == "online":
            row.update(seconds=15 if row["round"] < 4 else 13, init_s=19)
    result = compare_io_policies(lazy, trial, log)
    assert result["prefetch"]["within_20pct"] and not result["lazy"]["within_20pct"]
    assert result["lazy"]["ranges"]["online"] == [13, 15]
    assert result["lazy"]["omit_round_vs_bf16"] == pytest.approx([0.3] * 3 + [0.5] * 3)
    assert result["prefetch_vs_lazy"] == pytest.approx(dict(bf16=0, offline=0, online=12 / 14 - 1))
    assert result["prefetch"]["prefetch_seconds"] == [4.5] * 18
    with pytest.raises(ValueError, match="order"):
        compare_io_policies(trial, lazy, log)
    with pytest.raises(ValueError, match="prefetch"):
        compare_io_policies(lazy, trial, log.replace("finished in", "incomplete", 1))
    for reason in ["manifest", "card", "pid", "tokens", "order"]:
        bad = deepcopy(lazy)
        if reason == "manifest":
            bad["meta"]["offline"]["index"] = "f" * 64
        elif reason == "card":
            for r in bad["rows"]:
                r["card"] = "0"
        elif reason == "pid":
            bad["rows"][0]["pid"] = trial["rows"][0]["pid"]
        elif reason == "tokens":
            bad["rows"][0]["tokens"][0] = 77
        else:
            bad["rows"].pop()
        with pytest.raises(ValueError, match="processes" if reason == "pid" else reason):
            compare_io_policies(bad, trial, log)


@pytest.mark.parametrize("moe", [False, True])
def test_hif8_load_summary_matches_pid_shapes_and_bytes(moe):
    import json

    from tools.profiling.compare_load_hif8 import audit_conversions

    trial = warm_trial(moe)
    source, target = (67242557440, 33814027520) if moe else (13891534848, 6954172416)
    schemes = {"AscendW8A8HIF8LinearMethod": 190 if moe else 144}
    if moe:
        schemes["AscendW8A8HIF8FusedMoEMethod"] = 40
    event = dict(
        status="ok",
        phase="load",
        rank=0,
        device="npu:0",
        error_type=None,
        schemes=schemes,
        converted=230 if moe else 144,
        targets=230 if moe else 144,
        existing_repack=0,
        failed=0,
        stats_errors=0,
        source_bytes=source,
        target_bytes=target,
        recipes=[json.dumps({"weight": "hif8_per_channel_static", "activation": "hif8_per_tensor_dynamic"})],
    )
    lines = []
    for r in trial["rows"]:
        r.update(allocated=target + 100, peak=target + 120)
        lines.append(f"START {r['round']} {r['mode']}")
        if r["mode"] == "online":
            lines.append(f"(MainProcess pid={r['pid']}) INFO OQ_SUMMARY {json.dumps(event)}")
        lines.append(f"TRIAL {r['round']} {r['mode']} {r['seconds']} {r['peak']}")
    log = "\n".join(lines)
    summary = audit_conversions(trial, log)
    assert summary["source_bytes"] == source and summary["target_bytes"] == target
    assert summary["tensors"] == (270 if moe else 144)
    assert len(summary["records"]) == 6 and all(r["other_bytes"] == 100 for r in summary["records"])
    for key, bad in dict(
        source_bytes=source - 1,
        target_bytes=target - 1,
        failed=1,
        targets=0,
        phase="update",
        recipes=[],
        schemes={},
        existing_repack=1,
        stats_errors=1,
        converted=0,
    ).items():
        with pytest.raises(ValueError):
            audit_conversions(trial, log.replace(json.dumps(event), json.dumps({**event, key: bad}), 1))
    with pytest.raises(ValueError, match="process"):
        audit_conversions(trial, log.replace("pid=", "pid=9", 1))
    with pytest.raises(ValueError, match="summary"):
        audit_conversions(trial, log.replace("OQ_SUMMARY ", "", 1))
    moved = lines.copy()
    event_index = next(i for i, line in enumerate(moved) if "OQ_SUMMARY " in line)
    moved[event_index], moved[event_index + 1] = moved[event_index + 1], moved[event_index]
    with pytest.raises(ValueError, match="summary"):
        audit_conversions(trial, "\n".join(moved))
    trial["rows"][1]["allocated"] = target - 1
    with pytest.raises(ValueError, match="allocation"):
        audit_conversions(trial, log)


def service_trial(moe):
    import json

    from tools.profiling.bench_load_hif8 import SPEC
    from tools.profiling.bench_service_hif8 import command, schedule
    from tools.profiling.compare_load_hif8 import conversion_metrics

    base = warm_trial(moe)
    expected, metrics = conversion_metrics(moe)
    rows = []
    for i, (n, mode, cache) in enumerate(schedule()):
        it = next(r.copy() for r in base["rows"] if r["round"] == n and r["mode"] == mode)
        load = it["seconds"]
        it.update(before=0, allocated=100_000_000_000, peak=110_000_000_000)
        if cache == "cold":
            it["resident"] = 0
        start = 100 * (i + 1)
        pid = 2 * i + 1
        phases = dict(
            load_model=[start + 4, start + 5 + load],
            profile=[start + 6 + load, start + 9 + load],
            kv=[start + 10 + load, start + 11 + load],
            warmup=[start + 12 + load, start + 17 + load],
            capture=[start + 13 + load, start + 15 + load],
        )
        worker = dict(
            mode=mode,
            moe=moe,
            worker_pid=pid + 1,
            interval=it,
            phases=phases,
            captured=[1, 2],
            graph="FULL_DECODE_ONLY",
            compiled_s=2,
            projections=metrics["tensors"],
        )
        results = dict(
            previous_s=19.95 + load, ready_s=20 + load, send_s=21 + load, ttft_s=0.1, request_s=0.3, tokens=it["tokens"]
        )
        records = [dict(expected, recipes=[json.dumps(SPEC)])] if mode == "online" else []
        rows.append(
            dict(
                round=n,
                mode=mode,
                cache=cache,
                argv=command("MODEL", "SOCKET", mode, moe),
                server_pid=pid,
                worker=worker,
                start=start,
                response=results,
                replay=dict(worker_pid=pid + 1, tokens=1, at=start + 21.2 + load),
                shutdown=0,
                summaries=records,
            )
        )
    return dict(
        smoke=False,
        moe=moe,
        card="2",
        meta=base["meta"],
        identities={"source": "b" * 64, "offline": "a" * 64},
        rows=rows,
    )


@pytest.mark.parametrize("moe", [False, True])
def test_real_service_phases_and_bounds(moe):
    from copy import deepcopy

    from tools.profiling.compare_service_hif8 import compare, measurements

    data = service_trial(moe)
    result = compare(data)
    assert len(result["samples"]) == 36
    assert len(result["groups"]) == 6
    assert result["groups"][0]["within_20pct"]
    assert "within_20pct" not in result["groups"][1]
    assert result["groups"][1]["median"]["online"] == 32
    assert result["groups"][2]["median"]["online"] == pytest.approx(33.1)
    assert result["samples"][0]["warmup_ex_capture_s"] == 3
    assert result["samples"][0]["capture_s"] == 2
    assert len(measurements(dict(data, rows=data["rows"][:2]), prefix=True)) == 2
    for error in (
        "partial",
        "smoke",
        "warm",
        "cold",
        "worker",
        "mode",
        "order",
        "args",
        "time",
        "kv",
        "capture",
        "tokens",
        "finish",
        "summary",
        "replay",
        "card",
        "overlap",
        "pid",
        "compile",
        "layout",
        "allocation",
        "loader",
        "identity",
    ):
        bad = deepcopy(data)
        first, warm, online = bad["rows"][:3]
        if error == "partial":
            bad["rows"].pop()
        elif error == "smoke":
            bad["smoke"] = True
        elif error == "warm":
            warm["worker"]["interval"]["resident"] -= 1
        elif error == "cold":
            first["worker"]["interval"]["resident"] = 1
        elif error == "worker":
            first["worker"]["worker_pid"] = 2 + warm["worker"]["worker_pid"]
        elif error == "mode":
            first["worker"]["mode"] = "online"
        elif error == "order":
            first["round"] = 4
        elif error == "args":
            first["argv"].append("--enforce-eager")
        elif error == "time":
            first["response"]["ready_s"] = 1
        elif error == "kv":
            del first["worker"]["phases"]["kv"]
        elif error == "capture":
            first["worker"]["phases"]["capture"][0] = 1
        elif error == "tokens":
            online["response"]["tokens"] = [3] * 8
        elif error == "finish":
            first["response"]["request_s"] = 0.01
        elif error == "summary":
            online["summaries"][0]["failed"] = 1
        elif error == "replay":
            first["replay"]["at"] = first["start"]
        elif error == "card":
            bad["card"] = "0,1"
        elif error == "overlap":
            warm["start"] = first["start"] + 1
        elif error == "pid":
            warm["server_pid"] = first["server_pid"]
        elif error == "compile":
            first["worker"]["compiled_s"] = float("nan")
        elif error == "layout":
            first["worker"]["projections"] -= 1
        elif error == "allocation":
            online["worker"]["interval"]["allocated"] = 2
        elif error == "loader":
            online["worker"]["interval"]["loader"] = "DefaultModelLoader"
        elif error == "identity":
            first["worker"]["interval"]["identity"] = "c" * 64
        with pytest.raises(ValueError):
            compare(bad)


def test_stream_start_requires_usage_and_terminal_event():
    import asyncio
    import json
    import time

    from tools.profiling.bench_service_hif8 import completion

    async def lines(values):
        for line in values:
            yield line

    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    event = dict(choices=[dict(token_ids=tokens, finish_reason="length")])
    usage = dict(choices=[], usage={"completion_tokens": 8})
    events = [b"data: " + json.dumps(obj).encode() for obj in (event, usage)] + [b"data: [DONE]"]
    result = asyncio.run(completion(lines(events), time.perf_counter()))
    assert result["tokens"] == tokens and result["request_s"] >= result["ttft_s"] > 0
    for malformed in (events[:-1], events[::2], events[1:], [b"bad"], [b'data: {"error": "failed"}']):
        with pytest.raises(ValueError):
            asyncio.run(completion(lines(malformed), time.perf_counter()))


def test_process_start_uses_linux_boot_clock_and_final_parenthesis():
    from tools.profiling.bench_service_hif8 import process_start

    # comm can contain spaces and closing parentheses, shifting naive splits.
    stat = "123 (engine ) child) S " + "0 " * 18 + "1250 9999 1 2"
    assert process_start(stat, 100, 20.0, 17.0) == pytest.approx(9.5)
    with pytest.raises(ValueError, match="creation timestamp"):
        process_start(stat, 100, 12.0, 11.0)


@pytest.mark.parametrize("moe", [False, True])
def test_service_before_load_accounting(moe):
    from tools.profiling.compare_service_hif8 import compare

    data = service_trial(moe)
    legacy = compare(data)
    assert all("init_device_s" not in row for row in legacy["samples"])
    for row in data["rows"]:
        start = row["start"]
        row["worker"]["startup"] = dict(
            ticks_per_s=100,
            engine_start=start + 1,
            construct=[start + 1.5, start + 2],
            device=[start + 2.25, start + 3.75],
        )
    with pytest.raises(ValueError, match="legacy"):
        compare(data)
    data["startup_version"] = 2
    result = compare(data)
    assert result["groups"] == legacy["groups"]
    parts = (
        "launch_to_engine_s",
        "engine_to_worker_s",
        "worker_construct_s",
        "wait_for_device_s",
        "init_device_s",
        "device_to_load_s",
    )
    for entry in result["samples"]:
        assert [entry[k] for k in parts] == pytest.approx([1, 0.5, 0.5, 0.25, 1.5, 0.25])
        assert sum(entry[k] for k in parts) == pytest.approx(entry["before_load_s"])
        assert entry["engine_clock_tick_s"] == 0.01
    first = data["rows"][0]["worker"]
    original = first.pop("startup")
    with pytest.raises(ValueError, match="Missing pre-load"):
        compare(data)
    for patch in (
        dict(ticks_per_s=0),
        dict(engine_start=0),
        dict(construct=[101, 103]),
        dict(device=[101, 104]),
        dict(device=[103, 105]),
        dict(device=[102, float("nan")]),
    ):
        first["startup"] = {**original, **patch}
        with pytest.raises(ValueError, match="sequence"):
            compare(data)
    data["startup_version"] = 3
    with pytest.raises(ValueError, match="version"):
        compare(data)


@pytest.mark.parametrize("paired,prefetch", [(True, False), (False, True), (False, False)])
def test_cold_launch_schedule(tmp_path, monkeypatch, paired, prefetch):
    from pathlib import Path
    from types import SimpleNamespace

    from tools.profiling import bench_load_hif8 as bench

    model = tmp_path / "weights"
    model.mkdir()
    calls = []
    evicted = []

    def identity(root, path, *, evict=False):
        if evict:
            evicted.append(path.name)
        return path.name

    def launch(argv, *, check, timeout):
        assert check and timeout == 3600 and "--cold-trial" in argv
        path, output = (Path(p) for p in argv[5:7])
        assert len(evicted) == len(calls) + 1 and evicted[-1] == path.name
        calls.append((int(argv[argv.index("--round") + 1]), argv[argv.index("--mode") + 1], "--prefetch" in argv))
        with output.open("x") as f:
            json.dump({"identity": path.name, "seconds": 1, "peak": 2}, f)

    monkeypatch.setattr(
        bench, "shards", lambda _: [SimpleNamespace(stat=lambda: SimpleNamespace(st_size=15 * bench.GIB + 1))]
    )
    monkeypatch.setattr(bench, "check_memory", lambda *_: None)
    monkeypatch.setattr(bench, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(bench, "stage", lambda *a, **kw: {})
    monkeypatch.setattr(bench, "offline_copy", lambda *a, **kw: {})
    monkeypatch.setattr(bench, "disk_identity", identity)
    monkeypatch.setattr(bench.subprocess, "run", launch)
    record = bench.run(
        SimpleNamespace(
            model=model,
            moe=False,
            cold_scratch=tmp_path,
            idle_timeout=0,
            resume=None,
            output=tmp_path / "run.json",
            paired_io=paired,
            prefetch=prefetch,
        )
    )
    assert len(record["rows"]) == len(calls) == (36 if paired else 18)
    expected = [(n, m) for n, modes in enumerate(bench.ORDER, 1) for m in modes]
    if not paired:
        assert calls == [(n, m, prefetch) for n, m in expected]
        assert record["prefetch"] is prefetch and "paired_io" not in record
        return
    assert record["paired_io"] and "prefetch" not in record
    with pytest.raises(ValueError, match="paired I/O"):
        bench.read_cold_prefix(tmp_path / "run.jsonl")
    assert [(n, m) for n, m, _ in calls[::2]] == expected
    for (_, _, first), (i, m, second), key in zip(calls[::2], calls[1::2], expected, strict=True):
        assert (i, m) == key and first is not second
    for position in range(3):
        assert {(m, flag) for _, m, flag in calls[2 * position :: 6]} == {
            (m, f) for m in bench.MODES for f in [False, True]
        }


@pytest.mark.parametrize("moe", [False, True])
def test_paired_io_evidence(moe):
    import math
    from copy import deepcopy

    from tools.profiling.bench_load_hif8 import config, launch_plan
    from tools.profiling.compare_load_hif8 import compare_paired_io, conversion_metrics

    data = warm_trial(moe)
    event, stats = conversion_metrics(moe)
    event["recipes"] = [json.dumps(config("online", moe)["quantization_config"]["linear"])]
    ids = dict(offline="a" * 64, source="b" * 64)
    data.update(paired_io=True, cache="cold", stages=[dict(start=0, identities=ids)])
    originals = data["rows"]
    data["rows"] = []
    lines = []
    for i, (number, mode, ahead) in enumerate(launch_plan(paired_io=True)):
        r = deepcopy(originals[i // 2])
        cfg = config(mode, moe, cold=True, prefetch=ahead)
        r.update(
            config=cfg,
            pid=i + 1,
            resident=0,
            allocated=stats["target_bytes"],
            peak=stats["target_bytes"] + 3,
            start_ns=(20 * i + 1) * 10**9,
            end_ns=(20 * i + 20) * 10**9,
        )
        data["rows"].append(r)
        lines.extend([f"POLICY {cfg['safetensors_load_strategy']}", f"START {number} {mode}"])
        if ahead:
            n = len(data["meta"]["offline" if mode == "offline" else "source"]["files"])
            lines.append(
                "Prefetching checkpoint files into page cache started (num_threads=2, block_size=16777216 bytes)"
            )
            for j in range(1, min(n, 10) + 1):
                lines.append(f"Prefetching checkpoint files: {10 * j}% ({max(j, math.ceil(j * n / 10))}/{n})")
            lines.append("Prefetching checkpoint files into page cache finished in 3.0s")
        if mode == "online":
            lines.append(f"(MainProcess pid={i + 1}) INFO OQ_SUMMARY {json.dumps(event)}")
        lines.append(f"TRIAL {number} {mode} {r['seconds']} {r['peak']}")
    log = "\n".join(lines)
    report = compare_paired_io(data, log)
    assert len(report["pairs"]) == 18
    assert all(p["gap_s"] == 1 and p["prefetch_vs_lazy"] == 0 for p in report["pairs"])
    assert report["prefetch"]["prefetch_seconds"] == [3.0] * 18
    for name in ("lazy", "prefetch"):
        assert len(report[name]["conversions"]["records"]) == 6
    for wrong in (
        log.replace("POLICY lazy", "POLICY prefetch", 1),
        log.replace("START 1 bf16", "START 1 bf16\nPrefetching checkpoint files", 1),
        log.replace("TRIAL 1 bf16", "TRIAL 1 online", 1),
        log.replace("OQ_SUMMARY ", "missing ", 1),
        log.replace("POLICY lazy", "", 1),
        log.replace("finished in", "stopped in", 1),
    ):
        with pytest.raises(ValueError):
            compare_paired_io(data, wrong)
    for changed in [
        dict(pid=1),
        dict(start_ns=10),
        dict(end_ns=22 * 10**9),
        dict(identity="d" * 64),
        dict(tokens=[9] * 8),
    ]:
        bad = deepcopy(data)
        bad["rows"][1].update(changed)
        with pytest.raises(ValueError):
            compare_paired_io(bad, log)
    with pytest.raises(ValueError):
        compare_paired_io(dict(data, rows=data["rows"][:-1]), log)


@pytest.mark.parametrize("busy", [True, False])
def test_export_device_checked_before_first_allocation(tmp_path, monkeypatch, busy):
    import sys
    from types import SimpleNamespace

    from tools.profiling import bench_load_hif8 as bench

    calls = []

    def check(where, *, idle_timeout):
        calls.append((where, idle_timeout))
        if busy:
            raise RuntimeError("device in use")

    def allocation(size, *, device):
        calls.append((size, device))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(empty=allocation))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(bench, "guard", check)
    if busy:
        with pytest.raises(RuntimeError, match="device in use"):
            bench.prepare_export_device(tmp_path, 33)
        assert calls == [(tmp_path, 33)]
    else:
        bench.prepare_export_device(tmp_path, 33)
        assert calls == [(tmp_path, 33), (1, "npu:0")]


def test_combine_stream_suites():
    from tools.profiling.compare_stream_hif8 import compare_suites

    with pytest.raises(ValueError, match="at least one"):
        compare_suites([])


def test_stream_service_pairing():
    from copy import deepcopy

    from tools.profiling.bench_stream_hif8 import CASES, ORDER, SIZES, command
    from tools.profiling.bench_stream_mxfp8 import digest, make_body
    from tools.profiling.compare_stream_hif8 import compare_suites, paired_windows, summary

    trials = []
    for repeat in (1, 2, 3):
        for case, (p, o, width, _, n) in CASES.items():
            bodies = [make_body(repeat * 1000 + i, p, o) for i in range(n)]
            requests = [
                dict(
                    start=(i // width) * 0.1, ttft=0.01, tpot=0.0001, latency=0.09, output=o, prompt=p, tokens="a" * 64
                )
                for i in range(n)
            ]
            trials.append(
                dict(
                    case=case,
                    repeat=repeat,
                    duration=n / width * 0.1,
                    requests=requests,
                    inputs=digest([b["prompt"] for b in bodies]),
                )
            )
    data = service_trial(True)
    source = iter(data["rows"])
    rows = []
    for mode in ORDER:
        r = next(r for r in source if r["cache"] == "warm" and r["mode"] == mode)
        r.update(
            argv=command("MODEL", "SOCKET", mode, True),
            stop=r["start"] + 95,
            response=dict(trials=deepcopy(trials), end=r["start"] + 90),
        )
        r["worker"]["captured"] = SIZES.copy()
        rows.append(r)
    data["rows"] = rows
    # A slower first offline service must affect only forward comparisons.
    for trial in rows[1]["response"]["trials"]:
        trial["duration"] *= 2
    rows[3]["response"]["trials"][0]["requests"][0]["tokens"] = "b" * 64
    result = summary(paired_windows(data))
    assert len(result) == 4
    assert result[0]["same"] == 6 * CASES["low1"][-1] - 1
    assert result[0]["forward_ratio"] == 2
    assert result[0]["reverse_ratio"] == 1
    assert result[0]["median_ratio"] == 1.5
    assert result[0]["offline_range"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="Overlapping"):
        compare_suites([data, data])
    with pytest.raises(ValueError, match="device or checkpoint"):
        compare_suites([data, dict(data, card="4")])
    later = deepcopy(data)
    shift = rows[-1]["stop"]
    for r in later["rows"]:
        r["start"] += shift
        r["stop"] += shift
        for phase in r["worker"]["phases"].values():
            phase[0] += shift
            phase[1] += shift
        r["response"]["end"] += shift
        r["replay"]["at"] += shift
    merged = compare_suites([data, later])
    assert len(merged["windows"]) == 48 and merged["summary"][0]["pairs"] == 12
    assert merged["summary"][0]["requests"] == 12 * CASES["low1"][-1]
    assert merged["summary"][0]["median_ratio"] == 1.5
    for obj, k, bad in (
        (rows[1], "start", rows[0]["stop"]),
        (rows[2]["worker"], "captured", [1]),
        (rows[2]["worker"]["interval"], "resident", 0),
        (rows[3]["replay"], "worker_pid", rows[2]["worker"]["worker_pid"]),
        (rows[4]["response"]["trials"][0]["requests"][0], "tokens", ""),
        (rows[0], "summaries", []),
    ):
        saved = obj[k]
        obj[k] = bad
        with pytest.raises(ValueError):
            paired_windows(data)
        obj[k] = saved
    data["rows"].pop()
    with pytest.raises(ValueError, match="launches"):
        paired_windows(data)


def test_sealed_moe_export_waits_for_device(monkeypatch):
    import sys
    from types import SimpleNamespace

    from tools.profiling import bench_load_hif8 as bench

    def check(*, idle_timeout):
        assert idle_timeout == 9
        raise RuntimeError("device in use")

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(empty=lambda *a, **kw: pytest.fail("unexpected allocation"))
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(bench, "guard_device", check)
    with pytest.raises(RuntimeError, match="device in use"):
        bench.prepare_export_device(None, 9)
