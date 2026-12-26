# SPDX-License-Identifier: Apache-2.0
"""Check order balance, correctness of peak accounting and head coverage."""

import json

import pytest

from tools.profiling.bench_joint_head import BATCHES, BLOCKS, VARIANTS, order, settings
from tools.profiling.compare_head_interleaved import RUNS, check_engine, compare, timing
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.online_quant_memory import PROJECTIONS, expected_bf16


def fake_run(scheme, trace):
    times = []
    for b in BATCHES if trace else reversed(BATCHES):
        for i in range(BLOCKS):
            for p, v in enumerate(order(i, not trace)):
                times.append(
                    dict(
                        batch=b,
                        block=i,
                        position=p,
                        variant=v,
                        elapsed=1.0 if v == "graph" else 1.1,
                        ttft=[4.1] * b,
                        tpot=[1.2] * b,
                        output="b" * 64,
                    )
                )
    return dict(
        scheme=scheme,
        trace=trace,
        card="3",
        order=list(VARIANTS if trace else reversed(VARIANTS)),
        prompts={"1": "d" * 64, "8": "e" * 64},
        replay={v: {"1": 6, "8": 5} for v in VARIANTS},
        times=times,
    )


@pytest.mark.parametrize(
    "case", ["replay", "block", "position", "duplicate", "variant", "late", "time", "ttft", "hash", "order"]
)
def test_timing(case):
    r = fake_run("int8", True)
    assert all(x["ratio"] == pytest.approx(1.1) for x in timing(r, "int8", True))
    row = r["times"][2]
    if case == "replay":
        del r["replay"]["base"]["8"]
    elif case == "block":
        row["block"] += 1
    elif case == "position":
        row["position"] -= 1
    elif case == "duplicate":
        r["times"].append(row)
    elif case == "variant":
        row["variant"] = "base"
    elif case == "late":
        r["times"][-1]["batch"] = 1
    elif case == "time":
        row["elapsed"] = float("nan")
    elif case == "ttft":
        row["ttft"] = []
    elif case == "hash":
        r["prompts"]["8"] = "x"
    else:
        r["order"].reverse()
    with pytest.raises(ValueError):
        timing(r, "int8", True)


def fake_meta(scheme, v, trace, pid=1):
    storage, summary = expected(scheme)
    bf = expected_bf16()
    shapes = expected_shapes("dense", 1, False)
    fields = ["weight", "weight_scale"]
    if scheme == "int8":
        fields += ["weight_offset", "weight_scale_fp32"]
    backbone = {n: dict.fromkeys(fields, "a" * 64) for n in shapes}
    if v == "graph":
        del bf["lm_head.weight"]
        shapes["lm_head"] = [N, K]
        head = "AscendOnlineInt8LMHeadMethod" if scheme == "int8" else "AscendOnlineMXFP8LMHeadMethod"
    else:
        summary.update(converted=144, targets=144, schemes=dict.fromkeys(summary["schemes"], 144))
        summary["source_bytes"] -= 2 * K * N
        summary["derived_scale_bytes"] -= storage.get("weight_scale_fp32", 0)
        summary["total_target_bytes"] -= sum(storage.values())
        summary["target_bytes"] = summary["total_target_bytes"] - summary["derived_scale_bytes"]
        storage = dict(weight=N * K * 2)
        head = "UnquantizedEmbeddingMethod"
    units = {}
    for i, (key, shape) in enumerate(shapes.items()):
        n, k = shape
        if scheme == "int8":
            for field in ("weight_scale", "weight_offset"):
                bf[key + "." + field] = 2 * n
        fragments = {None: N} if key == "lm_head" else PROJECTIONS[key.split(".", 3)[3]][1]
        units[key] = dict(
            layer=key,
            shape=shape,
            size=n * k * 2,
            block_bytes=n * k * 2,
            alloc=i * 3,
            free=i * 3 + 2,
            conversion=50,
            shards=[[s, "cpu", "torch.bfloat16", count * k] for s, count in fragments.items()],
            prior_read_done=True,
        )
    load = dict(
        loader="AscendOnlineLoader",
        before=dict(allocated=1),
        after=dict(allocated=50, peak_allocated=80, peak_reserved=90),
        bf16=bf,
        converted=list(shapes),
        load_seconds=1.0,
        hif8=[],
    )
    if trace:
        load.update(units=units, trace_length=500, history_limit=500000)
    return dict(
        settings=settings(scheme, v, trace),
        fusion=True,
        pid=pid,
        head=head,
        storage=storage,
        backbone=backbone,
        load=load,
    ), summary


@pytest.mark.parametrize(
    "case", ["shard", "lifetime", "overlap", "read", "shape", "lost", "extra", "control", "source", "scale"]
)
def test_memory(case):
    d, summary = fake_meta("int8", "graph", True)
    load = d["load"]
    head = load["units"]["lm_head"]
    r = check_engine(d, summary, "int8", "graph", True)
    assert r["lifetime_pass"] and r["source_peak"] == N * K * 2 and r["source_count"] == 1
    if case == "overlap":
        head["alloc"] -= 2
    elif case == "read":
        head["prior_read_done"] = False
    elif case == "shard":
        head["shards"][0][-1] -= 1
    elif case == "lifetime":
        head["free"] = 500
    elif case == "shape":
        head["shape"].reverse()
    elif case == "lost":
        del load["units"]["lm_head"]
    elif case == "extra":
        load["bf16"]["lm_head.weight"] = N * K * 2
    elif case == "control":
        d["settings"] = settings("int8", "graph", False)
    elif case == "source":
        summary["source_bytes"] -= 1
    else:
        del d["storage"]["weight_scale_fp32"]
    if case in ("read", "overlap"):
        assert not check_engine(d, summary, "int8", "graph", True)["lifetime_pass"]
    else:
        with pytest.raises(ValueError):
            check_engine(d, summary, "int8", "graph", True)


def test_complete(tmp_path):
    pid = 0
    for name in RUNS:
        d = tmp_path / name
        d.mkdir()
        scheme, phase = name.split("-")
        trace = phase == "trace"
        run = fake_run(scheme, trace)
        (d / "run.json").write_text(json.dumps(run))
        lines = []
        for v in run["order"]:
            pid += 1
            meta, summary = fake_meta(scheme, v, trace, pid)
            (d / (v + ".json")).write_text(json.dumps(meta))
            lines.extend([f"ENGINE {scheme}-{v}", "OQ_SUMMARY " + json.dumps(summary)])
        lines.append(f"PASS {scheme} {trace}")
        (d / "load.log").write_text("\n".join(lines))
    tables = compare(tmp_path)
    assert len(tables["memory"]) == 8 and len(tables["blocks"]) == 64
    assert len(tables["results"]) == 12
    assert all(r["faster"] == r["blocks"] and r["median_ratio"] == pytest.approx(1.1) for r in tables["results"])
    meta["backbone"]["model.layers.0.self_attn.qkv_proj"]["weight"] = "f" * 64
    (d / (v + ".json")).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="backbone"):
        compare(tmp_path)
