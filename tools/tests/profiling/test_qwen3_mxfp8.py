"""CPU tests for MXFP8 comparison and graph replay checks."""

import sys
from types import SimpleNamespace

import pytest

from tools.profiling import bench_qwen3_mxfp8 as bench
from tools.profiling.bench_qwen3_mxfp8 import questions
from tools.profiling.compare_qwen3_mxfp8 import SHAPES, compare, compare_answers, validate
from tools.profiling.mxfp8_audit import MxAudit


def report(source="online"):
    rows = {}
    for key, (k, n) in SHAPES.items():
        rows[key] = dict(
            method="AscendOnlineLinearMethod" if source == "online" else "AscendLinearMethod",
            dtype="torch.float8_e4m3fn",
            weight="abc",
            shape=[k, n],
            scale_dtype="torch.uint8",
            scale="123",
            scale_shape=[k // 64, n, 2],
        )
    for name in ("model.embed_tokens", "lm_head"):
        rows[name] = dict(
            dtype="torch.bfloat16", weight="xyz", shape=[64, 64], scale_dtype=None, scale=None, scale_shape=None
        )
    audit = dict(rows=rows, device="test", captured=[1, 2, 4, 8], graph_mode="FULL_DECODE_ONLY")
    answers = [dict(question=q, target=t, text=t or "sample", ids=[4, 5], logits=[2.0, 3.0]) for q, t in questions()]
    bench = [
        dict(batch=b, input_len=128, output_len=64, elapsed=[1.0, 2.0, 5.0], ttft_ms=[], tpot_ms=[]) for b in (1, 8)
    ]
    return dict(
        benchmark_version=2,
        source=source,
        mode="graph",
        device="0",
        audit=audit,
        stable=144,
        replays={"1": 1, "2": 1, "4": 1, "8": 1},
        answers=answers,
        bench=bench,
    )


def test_compare_checks_real_path_and_reports_changed_scale():
    ref, online = report("offline"), report()
    online["audit"]["rows"]["model.layers.1.self_attn.o_proj"]["scale"] = "456"
    online["bench"][0]["elapsed"] = [1.0]
    result = compare(ref, online)
    assert result["equal_sequences"] == 60
    assert result["candidate"]["correct"] == 48
    assert result["different_layers"] == ["model.layers.1.self_attn.o_proj"]
    assert result["ratios"] == {1: 2.0, 8: 1.0}
    assert result["reference"]["perf"][8]["tps"] == 256
    online["audit"]["rows"]["model.layers.1.self_attn.o_proj"]["method"] = "AscendLinearMethod"
    with pytest.raises(ValueError, match="Wrong MXFP8"):
        validate(online)


def test_graph_capture_alone_is_insufficient():
    run = report()
    run["replays"]["2"] = 0
    with pytest.raises(ValueError, match="replay"):
        validate(run)


def test_reject_pointer_change_and_invalid_logit():
    run = report()
    run["stable"] = 143
    with pytest.raises(ValueError, match="unstable"):
        validate(run)
    run["stable"] = 144
    run["answers"][0]["logits"][0] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        validate(run)


def test_logit_comparison_stops_at_first_mismatch():
    ref = report()["answers"][:1]
    candidate = [dict(ref[0], ids=[4, 9, 5], logits=[1.5, 90.0, 2.0])]
    result = compare_answers(ref, candidate)
    assert result["equal_sequences"] == 0
    assert result["matching_positions"] == 1
    assert result["positions"] == 3
    assert result["shared_prefix_tokens"] == 1
    assert result["max_logit_delta"] == 0.5


def test_trace_counts_only_completed_replays_and_restores_method():
    def original(desc):
        if desc.num_tokens == 2:
            raise RuntimeError("aborted")
        return desc.num_tokens

    manager = SimpleNamespace(captured_token_counts=lambda: [1, 2], run_fullgraph=original)
    audit = MxAudit()
    audit.model_runner = SimpleNamespace(cudagraph_manager=manager)
    audit.mx_trace_start()
    assert manager.run_fullgraph(SimpleNamespace(num_tokens=1)) == 1
    with pytest.raises(RuntimeError, match="aborted"):
        manager.run_fullgraph(SimpleNamespace(num_tokens=2))
    assert audit.mx_trace_stop() == {1: 1}
    assert manager.run_fullgraph is original


def test_reject_invalid_scale_shape():
    run = report()
    run["audit"]["rows"]["model.layers.0.mlp.down_proj"]["scale_shape"] = [64, 4096, 2]
    with pytest.raises(ValueError, match="Wrong MXFP8"):
        validate(run)


def parallel(source="online"):
    data = report(source)
    data.update(benchmark_version=3, device="0,1", tp=2, workers=[])
    for key in ("audit", "stable", "replays"):
        del data[key]
    for rank in range(2):
        run = report(source)
        audit = run["audit"]
        audit["rank"] = rank
        for name in ("model.embed_tokens", "lm_head"):
            audit["rows"][name].update(weight=str(rank) * 64, shape=[75968, 4096])
        for key in SHAPES:
            row = audit["rows"][key]
            dim = 0 if key.endswith(("down_proj", "o_proj")) else 1
            row["shape"][dim] //= 2
            row["scale_shape"][dim] //= 2
            row["weight"] = str(rank) * 64
            row["scale"] = "b" * 64
        data["workers"].append(dict(audit=audit, stable=144, replays=run["replays"]))
    for case in data["bench"]:
        case["token_digest"] = "f" * 64
    return data


def test_tp2_comparison_tracks_rank_local_scales():
    ref, online = parallel("offline"), parallel()
    assert compare(ref, online)["different_layers"] == []
    key = "model.layers.1.mlp.down_proj"
    online["workers"][1]["audit"]["rows"][key]["scale"] = "c" * 64
    assert compare(ref, online)["different_layers"] == ["rank1:" + key]


@pytest.mark.parametrize(
    "fault",
    ["missing", "duplicate", "device", "hash", "vocab", "shape", "unstable", "replay", "counts", "tokens", "repeats"],
)
def test_tp2_rejects_incomplete_or_unmatched_runs(fault):
    online = parallel()
    rank = online["workers"][1]
    if fault == "missing":
        online["workers"].pop()
    elif fault == "duplicate":
        rank["audit"]["rank"] = 0
    elif fault == "device":
        online["device"] = "0,0"
    elif fault == "hash":
        rank["audit"]["rows"]["model.layers.0.self_attn.o_proj"]["weight"] = ""
    elif fault == "vocab":
        rank["audit"]["rows"]["lm_head"]["shape"] = [151936, 4096]
    elif fault == "shape":
        rank["audit"]["rows"]["model.layers.0.self_attn.qkv_proj"]["shape"] = [4096, 6144]
    elif fault == "unstable":
        rank["stable"] = 143
    elif fault == "replay":
        del rank["replays"]["4"]
    elif fault == "counts":
        rank["replays"]["4"] = 2
    elif fault == "tokens":
        online["bench"][1]["token_digest"] = "a" * 64
    elif fault == "repeats":
        online["bench"][0]["elapsed"].pop()
    with pytest.raises(ValueError):
        compare(parallel("offline"), online)


@pytest.mark.parametrize("failed", [False, True])
def test_explicit_shutdown_after_benchmark(monkeypatch, failed):
    events = []
    core = SimpleNamespace(shutdown=lambda *, timeout: events.append(("shutdown", timeout)))
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: llm))

    def measure(engine, args):
        assert engine is llm
        events.append(("measure", args.tp))
        if failed:
            raise RuntimeError("audit failed")

    monkeypatch.setattr(bench, "measure", measure)
    args = SimpleNamespace(tp=2, mode="graph", source="online", model="test")
    if failed:
        with pytest.raises(RuntimeError, match="audit failed"):
            bench.run(args)
    else:
        bench.run(args)
    assert events == [("measure", 2), ("shutdown", 30)]
