# SPDX-License-Identifier: Apache-2.0
"""Corruption and pairing regressions for the GLM-5.3-Flash block FP8 audit."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from tools.profiling import compare_glm5_block_fp8 as audit
from tools.profiling.compare_glm5_graph import analyze
from tools.profiling.eval_glm5_arithmetic import ARITHMETIC, problems
from tools.profiling.probe_glm5_graph import GlmGraphAudit
from tools.profiling.reference_block_fp8_parallel import shard


def make_trial(mode):
    ordered = mode == "ordered"
    data = dict(mode=mode, cards=list(range(4)), ready=1.0, labels=list(range(15, 25)), ranks=[])
    data["raw"] = [
        dict(prompt=q, expected=y, text=str(y), ids=[y + 15] * (12 if i == 0 else 6), inputs=[i])
        for i, (q, y) in enumerate([("2 + 2 =", 4), *ARITHMETIC])
    ]
    data["answers"] = [
        dict(
            question=q,
            expected=y,
            inputs=[i, 154828, 154841, 154842],
            token=15 + y,
            scores=[int(j == y) for j in range(10)],
        )
        for i, (q, y) in enumerate(problems())
    ]
    data["hashes"] = {
        k: "a" * 64
        for k in (
            "config.json",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }
    cfg = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        logprobs_mode="raw_logits",
        safetensors_load_strategy="lazy",
    )
    if ordered:
        cfg.update(
            load_format="ascend_online",
            quantization_config=dict(linear="mxfp8", moe="mxfp8", ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
        )
    data["config"] = cfg
    for i in range(4):
        inventory, layers = audit.expected()
        targets = {k: ["existing_repack", "mxfp8", None] for k in layers if ".mlp." in k}
        data["ranks"].append(
            dict(
                rank=i,
                tp_rank=i,
                ep_rank=i,
                ep_size=4,
                tp_size=4,
                online=[],
                peak=100,
                rows=layers,
                ordered_keys=76108 if ordered else 0,
                ordered_pairs=37338 if ordered else 0,
                targets=targets if ordered else {},
                digests={k: [*v, str(i) * 64] for k, v in inventory.items()},
            )
        )
    return data


@pytest.fixture
def trials():
    a, b = make_trial("default"), make_trial("ordered")
    ref = dict(
        pairs=36467, hashes=a["hashes"].copy(), ranks=[{k: v[2] for k, v in r["digests"].items()} for r in a["ranks"]]
    )
    return a, b, ref


def test_projection_contract(trials):
    a, b, ref = trials
    b["answers"][0]["scores"][9] = -1
    rows = audit.compare(a, b, ref)
    assert len(rows) == 8 and rows[0]["modules"] == 165 and rows[0]["parameters"] == 498
    assert rows[-1]["converted"] == 76824969216 and rows[1]["targets"] == 132
    assert rows[0]["changed_logits"] == 1 and rows[0]["same_digits"] == 110
    t = torch.arange(24).reshape(4, 6)
    assert torch.equal(shard(t, 0, 3, 4), t[3:])
    assert shard(t, None, 2, 4) is t


@pytest.mark.parametrize(
    "fields,value",
    [
        (("ranks", 1, "ep_rank"), 2),
        (("ranks", 2, "ordered_pairs"), 36467),
        (("ranks", 0, "targets"), {}),
        (("ranks", 2, "rows", "language_model.model.layers.3.mlp.experts", "converted"), 0),
        (("ranks", 3, "digests", "language_model.model.layers.3.self_attn.fused_qkv_a_proj.weight", 2), "f" * 64),
        (("ranks", 0, "digests", "language_model.model.layers.0.mlp.gate_up_proj.weight_scale", 1), [1, 1]),
        (("answers", 0, "inputs", 0), -1),
        (("config", "tensor_parallel_size"), 2),
        (("answers", 4, "scores", 2), float("nan")),
        (("hashes", "config.json"), "f" * 64),
    ],
)
def test_reject(trials, fields, value):
    node = trials[1]
    for f in fields[:-1]:
        node = node[f]
    node[fields[-1]] = value
    with pytest.raises(ValueError):
        audit.compare(*trials)


def test_common_corruption(trials):
    a, b, ref = trials
    for run in (a, b):
        run["ranks"][2]["digests"]["language_model.model.layers.3.mlp.experts.routed_experts.w2_weight"][2] = "f" * 64
    with pytest.raises(ValueError, match="reference"):
        audit.compare(*trials)


def test_scores_by_arrival(trials):
    a, b, _ = trials
    fixed = []
    for trial in (a, b):
        d = {k: trial[k] for k in ("raw", "labels", "answers")}
        fixed.append(dict(trial, runs={k: copy.deepcopy(d) for k in ("single", "paired", "repeat")}))
        fixed[-1]["runs"]["single"]["answers"][0]["scores"][2] = -1
    b["answers"][0]["scores"][2] = -1
    row = audit.arrival_rows(a, b, fixed)[0]
    assert row["free_changed"] and row["default_match"] == "paired" and row["ordered_match"] == "single"
    assert not row["single_changed"] and not row["ordered_repeat_changed"]
    fixed[0]["runs"]["single"]["answers"][0]["inputs"][0] = 1234
    with pytest.raises(ValueError, match="inputs"):
        audit.arrival_rows(a, b, fixed)


def test_timing():
    summaries = [
        dict(rank=i, status="ok", phase="load", existing_repack=132, targets=132, converted=0, failed=0, stats_errors=0)
        for i in range(4)
    ]
    log = "\n".join(f"Worker_TP{i}_EP{i} Model loading took 77.11 GiB memory and {i + 10} seconds" for i in range(4))
    assert audit.timing(log, False) == [10, 11, 12, 13]
    assert audit.timing(log + "\n" + "\n".join("OQ_SUMMARY " + json.dumps(s) for s in summaries), True) == [
        10,
        11,
        12,
        13,
    ]
    with pytest.raises(ValueError):
        audit.timing(log, True)
    assert audit.cache("4096 8192\n" * 62) == 0.5
    with pytest.raises(ValueError):
        audit.cache("4096 8192\n" * 61)


def extend_benchmark(record, graph):
    record["config"].update(enforce_eager=not graph, disable_log_stats=False, max_num_seqs=8)
    record["trials"] = []
    record["bench"] = {}
    if graph:
        record["config"]["compilation_config"] = dict(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8]
        )
        for r in record["ranks"]:
            r["captured"] = [1, 2, 4, 8]
    for key in ("before", "after"):
        record[key] = [dict(rank=i, count=498, peak=200) for i in range(4)]
    for batch in (1, 2, 4, 8):
        if graph:
            record["trials"].append(
                dict(
                    batch=batch,
                    prompt_length=128,
                    steps=[[[128] * batch] + [[1] * batch] * 15 for _ in range(4)],
                    replays=[{str(batch): 15} for _ in range(4)],
                    finish=["length"] * batch,
                    tokens=[[42] * 16] * batch,
                )
            )
        record["bench"][str(batch)] = dict(
            inputs=[[i] * 128 for i in range(batch)],
            samples=[
                dict(seconds=t, ttft=[100] * batch, tpot=[8] * batch, digest="a" * 64)
                for t in (10, 11, 1, 1, 1, 2, 3, 3, 3)
            ],
        )


@pytest.mark.parametrize("graph", [True, False])
def test_glm_benchmark_excludes_warmup(trials, graph):
    a, b, ref = trials
    for rec in (a, b):
        extend_benchmark(rec, graph)
    b["bench"]["8"]["samples"][4]["digest"] = "b" * 64
    b["bench"]["8"]["samples"][8]["ttft"] = [200] * 8
    rows = analyze(a, b, ref, "graph" if graph else "eager")
    row = rows[-1]
    assert len(rows) == 8 and row["median_tps"] == 512 and row["ratio_pct"] == 100
    assert row["ttft_ms"] == 100 and row["ttft_p95_ms"] == 200
    assert row["matching_samples"] == 8 and row["distinct_outputs"] == 2
    assert row["replays_per_rank"] == (15 if graph else 0)


@pytest.mark.parametrize(
    "path,value",
    [
        (("cards", 3), 4),
        (("after", 2, "count"), 497),
        (("ranks", 3, "captured"), [1, 2, 4]),
        (("trials", 0, "replays", 3), {"1": 14}),
        (("trials", 1, "steps", 1, 2), [1]),
        (("trials", 2, "finish", 0), "stop"),
        (("bench", "4", "inputs", 2, 0), 100),
        (("bench", "1", "samples", 1, "ttft"), []),
        (("bench", "2", "samples", 0, "digest"), "x" * 64),
        (("bench", "8", "samples", 5, "seconds"), float("inf")),
        (("config", "enforce_eager"), True),
    ],
)
def test_reject_glm_graph_mismatch(trials, path, value):
    a, b, ref = trials
    for rec in (a, b):
        extend_benchmark(rec, True)
    target = b
    for element in path[:-1]:
        target = target[element]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        analyze(a, b, ref)


def test_glm_address_check_rejects_replacement(monkeypatch):
    worker = GlmGraphAudit()
    worker.rank = 0
    model = torch.nn.Linear(4, 4, bias=False)
    worker.model_runner = SimpleNamespace(model=model)
    npu = SimpleNamespace(synchronize=lambda: None, max_memory_allocated=lambda: 64)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    worker.glm_addresses(["weight"])
    with torch.no_grad():
        model.weight.add_(1)
    assert worker.glm_addresses()["count"] == 1
    model.weight = torch.nn.Parameter(model.weight.detach().clone())
    with pytest.raises(RuntimeError, match="parameter moved"):
        worker.glm_addresses()


def test_glm_offline_capture():
    from tools.profiling.reference_block_fp8_parallel import capture, digest
    from tools.profiling.reference_glm5_block_fp8 import offline_pair

    weight = torch.arange(256, dtype=torch.uint8).reshape(2, 2, 64).view(torch.float8_e4m3fn)
    scale = torch.arange(8, dtype=torch.uint8).reshape(2, 2, 2)
    result = {}
    capture(result, "w", [offline_pair(weight, scale)], None, 0)
    assert result == {"w": digest(weight.transpose(-2, -1)), "w_scale": digest(scale.unsqueeze(1))}
    with pytest.raises(ValueError, match="shape"):
        offline_pair(weight, scale[..., :1])
    with pytest.raises(ValueError, match="dtype"):
        offline_pair(weight, scale.float())


def test_glm_offline_counts(trials):
    from tools.profiling.compare_glm5_gpqa import OFFLINE, offline_counts

    _, _, ref = trials
    ranks = [{k: v for k, v in r.items() if not k.endswith("_scale_inv")} for r in ref["ranks"]]
    offline = dict(ranks=ranks, hashes=OFFLINE, pairs=36467)
    ranks[1]["language_model.model.layers.1.mlp.gate_up_proj.weight_scale"] = "f" * 64
    rows = offline_counts(ref, offline)
    assert len(rows) == 1656
    assert [(r["rank"], r["group"], r["kind"]) for r in rows if not r["equal"]] == [(1, "mlp", "scale")]
    ranks[2].popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        offline_counts(ref, offline)


def test_glm_gpqa(trials, monkeypatch):
    import hashlib

    from tools.profiling import compare_glm5_gpqa as gpqa

    default, ordered, ref = trials
    for r in (default, ordered):
        extend_benchmark(r, True)
        r["config"].update(max_model_len=4096, max_num_batched_tokens=4096)
    assert len(gpqa.execution(default, ordered, ref)) == 8
    ordered["config"]["max_model_len"] = 1024
    with pytest.raises(ValueError, match="configuration"):
        gpqa.execution(default, ordered, ref)
    gold = [0] * 198
    monkeypatch.setattr(gpqa, "TARGETS", hashlib.sha256(json.dumps(gold).encode()).hexdigest())
    a = dict(
        dataset=gpqa.DATA,
        prompt_hash=gpqa.PROMPTS,
        labels=[32, 33, 34, 35],
        gold=gold,
        scores=[[1, 0, 0, 0] for _ in gold],
    )
    b = copy.deepcopy(a)
    b["scores"][0][1] = 2
    result = gpqa.assessment(a, b)
    assert result["paired"]["lost"] == 1 and result["ordered"]["correct"] == 197
    assert "gold" not in result["default"] and "scores" not in result["ordered"]
    b["gold"][1] = 3
    with pytest.raises(ValueError, match="targets"):
        gpqa.assessment(a, b)


def test_glm_modelslim_execution(trials):
    from tools.profiling.compare_glm5_gpqa import MODELSLIM, OFFLINE, modelslim_execution

    base, ordered, ref = trials
    for rec in (base, ordered):
        extend_benchmark(rec, True)
        rec["config"].update(max_model_len=4096, max_num_batched_tokens=4096)
    base["mode"] = "offline"
    base["hashes"]["offline"] = MODELSLIM
    base["config"]["quantization"] = "ascend"
    for key in ("before", "after"):
        for snap in base[key]:
            snap["count"] = 414
    for r in base["ranks"]:
        r["digests"] = {k: v for k, v in r["digests"].items() if not k.endswith("_scale_inv")}
    name = next(iter(base["ranks"][1]["digests"]))
    base["ranks"][1]["digests"][name][2] = "b" * 64
    offline = dict(
        hashes=OFFLINE, pairs=36467, ranks=[{k: v[2] for k, v in r["digests"].items()} for r in base["ranks"]]
    )
    assert len(modelslim_execution(base, ordered, ref, offline)) == 8
    base["ranks"][1]["digests"][name][2] = "c" * 64
    with pytest.raises(ValueError, match="Runtime tensors"):
        modelslim_execution(base, ordered, ref, offline)


def test_glm_mx_distance():
    from tools.profiling.sample_glm5_mxfp8 import distance

    q = torch.ones((1, 64)).to(torch.float8_e4m3fn).view(torch.uint8)
    q[0, 0] = 0
    r = q.clone()
    r[0, 0] = 128
    s = torch.tensor([[127, 127]], dtype=torch.uint8)
    t = torch.tensor([[127, 128]], dtype=torch.uint8)
    report = distance((q, s), (r, t))
    assert report["raw_changes"] == report["negative_zero_changes"] == 1
    assert report["same_scale_changes"] == report["subnormal_or_zero"] == 1
    assert report["online_zero"] == report["offline_zero"] == 1
    assert report["adjacent_code"] == 0
    assert report["numeric_changes"] == 32 and report["scale_changes"] == 1
    assert report["relative_l2"] == pytest.approx((32 / 63) ** 0.5)
    t[0, 1] = 255
    with pytest.raises(ValueError, match="E8M0"):
        distance((q, s), (r, t))


def test_glm_mx_rounding():
    from tools.profiling.sample_glm5_mxfp8 import rounding

    w = torch.ones((128, 128)).to(torch.float8_e4m3fn)
    s = torch.full((128, 4), 127, dtype=torch.uint8)
    inverse = torch.tensor([[1.063]])
    a = (w.view(torch.uint8), s)
    b = ((w.float() * 1.125).to(torch.float8_e4m3fn).view(torch.uint8), s)
    counts = rounding(w, inverse, a, b)
    assert counts == dict(
        online_fp32_mismatches=16384, online_bf16_mismatches=0, offline_fp32_mismatches=0, offline_bf16_mismatches=16384
    )


def make_prefill_trace(synthetic=False):
    from tools.profiling.compare_glm5_drift import expected_events

    lengths = [128] * 4 if synthetic else [121, 131, 131, 156]
    ranks = []
    for rank in range(4):
        events = [[label, "torch.bfloat16", [sum(lengths), 4096], "a" * 64] for label in expected_events()]
        assert len(events) == 217
        ranks.append(dict(rank=rank, steps=[lengths], events=events, detail=[{}] * 4))
    return dict(ranks=ranks)


def test_glm_prefill_delta():
    from tools.profiling.compare_glm5_drift import check_trace, compare_public

    a = dict(
        config={}, hashes={}, rest=[], traces=[make_prefill_trace(), make_prefill_trace(), make_prefill_trace(True)]
    )
    b = copy.deepcopy(a)
    for i, t in enumerate(a["traces"]):
        check_trace(t, i == 2)
    event = b["traces"][1]["ranks"][2]["events"][10]
    event[-1] = "f" * 64
    result = compare_public(a, b)
    assert [row["changed"] for row in result["probes"]] == [0, 1, 0]
    first = result["probes"][1]["first"]
    assert first[2]["label"] == "L00.attn.out" and first[0] is None
    event[2][-1] = 1
    with pytest.raises(ValueError, match="shape"):
        compare_public(a, b)


def test_glm_prefill_reject():
    from tools.profiling.compare_glm5_drift import check_trace

    t = make_prefill_trace()
    with pytest.raises(ValueError, match="prefill"):
        check_trace(t, True)
    t["ranks"][0]["events"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        check_trace(t, False)
    t = make_prefill_trace()
    t["ranks"][0]["events"][0][-1] = "bad"
    with pytest.raises(ValueError, match="digest"):
        check_trace(t, False)


def test_glm_prefill_fingerprint():
    from tools.profiling.probe_glm5_drift import fingerprint

    t = torch.arange(32).reshape(8, 4).bfloat16()
    assert fingerprint(t.T) == fingerprint(t.T.contiguous())
    assert fingerprint(t)[2] != fingerprint(t.T)[2]
    assert fingerprint(t[0, 0])[1] == []


def test_glm_mhc_trace():
    from tools.profiling.compare_glm5_drift import check_trace, expected_events

    trace = make_prefill_trace(True)
    for row in trace["ranks"]:
        row["events"] = [[k, "torch.float32", [1], "a" * 64] for k in expected_events(True)]
        row["norm"] = [
            dict(name=k, epsilon=1e-5, elements=512 * 4096, changed=2, max_abs=0.125) for k in ("attn", "ffn")
        ]
    check_trace(trace, True, True)
    assert len(trace["ranks"][0]["events"]) == 235
    trace["ranks"][2]["norm"][0]["max_abs"] = float("nan")
    with pytest.raises(ValueError, match="norm comparison"):
        check_trace(trace, True, True)


def test_glm_norm_reference():
    from tools.profiling.probe_glm5_drift import fp32_norm
    from tools.profiling.probe_glm5_norm import deviations

    x = torch.tensor([[0, 0], [3, 4]], dtype=torch.bfloat16)
    y = fp32_norm(x, torch.ones(2), 1e-5)
    assert y.dtype == x.dtype
    assert deviations(y, y)["changed"] == 0
    assert torch.equal(y[0], x[0])
    assert y[1, 0].float().item() == pytest.approx(3 / (12.5 + 1e-5) ** 0.5, abs=0.003)
    with pytest.raises(ValueError, match="Nonfinite"):
        deviations(y, y * float("nan"))


def test_glm_hc_replay():
    from tools.profiling.probe_glm5_mhc import mix_delta, validate_replay

    keys = ["hidden", "residual", "x", "weights", "mixing", "fixed_post"]
    outputs = [k + "_" + t for k in ("attn", "ffn") for t in ("post", "comb", "mixed")]
    a = {k: ["torch.float32", [2], "a" * 64] for k in keys + outputs}
    b = copy.deepcopy(a)
    b["delta"] = {}
    for k in outputs:
        b[k][-1] = "b" * 64
        b["replay_" + k] = a[k].copy()
        b["delta"][k] = mix_delta(torch.ones(2), torch.tensor([1.0, 1.5]))
    assert validate_replay(a, b)["rows"]["attn_mixed"]["reproduces_first"]
    b["replay_attn_post"][-1] = "c" * 64
    with pytest.raises(ValueError, match="Wrong replay"):
        validate_replay(a, b)
    with pytest.raises(ValueError, match="Invalid mHC"):
        mix_delta(torch.ones(2), torch.ones(3))
