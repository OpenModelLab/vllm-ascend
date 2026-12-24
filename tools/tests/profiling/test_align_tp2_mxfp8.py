# SPDX-License-Identifier: Apache-2.0
"""CPU tests for graph flow pairing and TP2 timing attribution."""

from decimal import Decimal

import pytest

from tools.profiling import align_tp2_mxfp8 as m


@pytest.fixture
def traces(monkeypatch):
    monkeypatch.setattr(m, "STEPS", 2)
    epoch = Decimal("1798127840969931.001")
    events = []
    rows = []

    def op(name, t, kind=None, model="1"):
        rows.append(
            {"Name": name, "Type": kind or name, "Model ID": model, m.START: str(epoch + t), m.DURATION: "1.000"}
        )

    def event(name, t, tid=1):
        events.append(dict(name=name, ts=str(epoch + t), ph="X", tid=tid))

    for step in range(3):
        t = step * 200
        if step:
            op("_compute_slot_mappings_kernel", t - 3, model=m.OUTSIDE)
            # Host can issue a replay before the previous device sample completes.
            event(m.LAUNCH, t - 100)
            event(m.EXECUTE, t - 1)
            for ph, offset in (("s", 100), ("f", 1)):
                events.append(dict(cat="HostToDevice(Graph)", id=step, ph=ph, ts=str(epoch + t - offset)))
        op(m.FIRST, t, "GreaterEqual", "1" if step else m.OUTSIDE)
        event(m.FIRST, t)
        for i in range(73):
            op(f"hcom_allReduce__{i}", t + 5 + i)
        op("hcom_allGather_1", t + 120, model=m.OUTSIDE)
        op(m.SAMPLE, t + 130, model=m.OUTSIDE)
        event(m.SAMPLE, t + 130)
        event(m.SYNC, t + 135, tid=2)
        events.append(dict(name=m.SAMPLE, cat="cpu_op", ph="X", ts=str(epoch + t + 10)))
    return events, rows


def test_clock_offset_and_early_launch(traces):
    events, rows = traces
    host = m.extract(events[::-1])
    assert host["sync_calls"] == 3 and not host["shared_thread"]
    assert host["markers"][0] == "1798127840969931.001"
    left, right = m.timeline(rows, host)
    left["graph"] += Decimal("0.001")
    r = m.align(left, right)
    assert r["r0_sample_end_to_launch_us"] == -31
    assert r["graph_delta_us"] == Decimal("-199.999")
    assert r["graph_from_gather_delta_us"] == Decimal("0.001")
    assert r["reduce_end_from_gather_delta_us"] == 0
    assert r["later_max_abs_end_delta_us"] == 200


@pytest.mark.parametrize("fault", ["duplicate", "missing", "reordered", "api", "invalid"])
def test_bad_flow(traces, fault):
    events, _ = traces
    x, y = [e for e in events if e.get("ph") == "s"]
    if fault == "duplicate":
        events.append(x)
    elif fault == "missing":
        events.remove(y)
    elif fault == "reordered":
        x["id"], y["id"] = y["id"], x["id"]
    elif fault == "api":
        next(e for e in events if e.get("name") == m.EXECUTE)["ts"] = "100"
    else:
        x["ts"] = "NaN"
    with pytest.raises(ValueError):
        m.extract(events)


@pytest.mark.parametrize("fault", ["sample", "marker", "late", "duplicate", "slots", "reduce", "gather"])
def test_bad_timeline(traces, fault):
    events, rows = traces
    h = m.extract(events)
    if fault == "sample":
        h["samples"].pop()
    elif fault == "marker":
        h["markers"][1] = str(Decimal(h["markers"][1]) + Decimal("0.001"))
    elif fault == "late":
        h["launches"][0][1] = h["samples"][1]
    elif fault == "duplicate":
        h["launches"][1] = h["launches"][0]
    else:
        name = {"slots": "_compute_slot_mappings_kernel", "reduce": "hcom_allReduce__", "gather": "hcom_allGather_"}[
            fault
        ]
        rows.remove(next(r for r in reversed(rows) if r["Name"].startswith(name)))
    with pytest.raises(ValueError):
        m.timeline(rows, h)


def test_reject_stale_export(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "compare", lambda *args: None)
    (tmp_path / "probe.json").write_text('{"batch":1}')
    folder = tmp_path / "test_rank0_export" / "ASCEND_PROFILER_OUTPUT"
    folder.mkdir(parents=True)
    (folder / "kernel_details.csv").write_text("wrong run")
    with pytest.raises(ValueError, match="another export"):
        m.run(tmp_path, tmp_path, {"offline-0": {"kernel_sha256": "wrong"}})
