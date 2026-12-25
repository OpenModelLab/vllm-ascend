# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the GLM arithmetic comparison."""

import math

import pytest

from tools.profiling.compare_glm5_arithmetic import compare, layout, leading_number
from tools.profiling.eval_glm5_arithmetic import ARITHMETIC, problems, prompt_ids


def example(online):
    ranks = []
    for i in range(8):
        rows = []
        for (name, key), (shape, scales) in layout(online).items():
            item = dict(name=name, key=key, shape=shape, bytes=math.prod(shape) * (1 if online else 2))
            if online:
                item["scales"] = scales
            rows.append(item)
        ranks.append(dict(rank=i, ep_rank=i, allocated=10, peak=15, rows=rows))
    raw = [
        dict(prompt=q, expected=y, ids=[19] * n, text=str(y), inputs=[i])
        for i, (q, y, n) in enumerate([("2 + 2 =", 4, 12), *((q, y, 6) for q, y in ARITHMETIC)])
    ]
    answers = [
        dict(
            question=q,
            expected=y,
            inputs=[i, 154828, 154841, 154842],
            scores=[int(j == y) for j in range(10)],
            token=15 + y,
        )
        for i, (q, y) in enumerate(problems())
    ]
    hashes = {
        name: "d" * 64
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
        )
    }
    return dict(
        source="online" if online else "bf16",
        cards=list("01234567"),
        hashes=hashes,
        ready=1,
        ranks=ranks,
        labels=list(range(15, 25)),
        answers=answers,
        raw=raw,
    )


def test_free_text_and_digit_scores_are_different_metrics():
    a, b = example(False), example(True)
    assert len(b["ranks"][0]["rows"]) == 174
    assert len(b["answers"]) == 110
    assert sum(x["expected"] == 0 for x in b["answers"]) == 11
    b["answers"][0]["token"] = 315
    b["answers"][1]["scores"][2] = 1
    b["raw"][0].update(text="5", ids=[20] * 12)
    r = compare(a, b)
    assert len(r) == 119
    assert r[0]["same_output"] == r[0]["online_correct"] == 0
    assert r[9]["online_correct"] == 0 and r[9]["online_winners"] == "0"
    assert r[10]["online_winners"] == "0/2" and r[10]["online_margin"] == 0
    assert r[10]["max_abs_logit_diff"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "cards",
        "source",
        "metadata",
        "rank",
        "scale",
        "projection",
        "shape",
        "bytes",
        "answers",
        "inputs",
        "prefix",
        "digits",
        "logits",
        "token",
        "raw",
        "continuation",
    ],
)
def test_reject_mismatched_runs(fault):
    a, b = example(False), example(True)
    row = b["ranks"][2]["rows"][-1]
    answer = b["answers"][0]
    if fault == "cards":
        b["cards"].reverse()
    elif fault == "source":
        b["source"] = "bf16"
    elif fault == "metadata":
        b["hashes"]["config.json"] = "1" * 64
    elif fault == "rank":
        b["ranks"][0]["ep_rank"] = 1
    elif fault == "scale":
        row["scales"] += 1
    elif fault == "projection":
        b["ranks"][2]["rows"].pop()
    elif fault == "shape":
        row["shape"][0] = 72
    elif fault == "bytes":
        a["ranks"][5]["rows"][1]["bytes"] += 1
    elif fault == "answers":
        b["answers"].pop()
    elif fault == "inputs":
        answer["inputs"][0] = 700
    elif fault == "prefix":
        answer["inputs"].pop()
    elif fault == "digits":
        b["labels"].reverse()
    elif fault == "logits":
        answer["scores"][2] = math.nan
    elif fault == "token":
        answer["token"] = 17
    elif fault == "raw":
        b["raw"].reverse()
    else:
        b["raw"][0]["ids"].pop()
    with pytest.raises(ValueError):
        compare(a, b)


def test_template_and_raw_control():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "<|assistant|><think>"

        def encode(self, s, add_special_tokens):
            assert not add_special_tokens
            return s

    assert prompt_ids(Tokenizer(), "2 + 2 =") == "<|assistant|><think></think>"
    assert leading_number(" 4.5") is None
    assert leading_number(" 4.") == 4


def make_hif8_reconstruction():
    rows = []
    for i in range(8):
        checks = {}
        for (name, key), (shape, scale) in layout(True).items():
            checks[name + "." + key] = dict(
                elements=math.prod(shape),
                scales=scale,
                matrices=36 if len(shape) == 3 else 1,
                changed=0,
                scale_changes=0,
                observed="b" * 64,
                reference="b" * 64,
            )
        placement = {str(layer): list(range(i * 36, (i + 1) * 36)) for layer in range(3, 45)}
        rows.append(dict(rank=i, source_count=4671, checks=checks, placement=placement))
    return rows


def test_hif8_tp8_reference():
    from tools.profiling.compare_glm5_hif8 import check_reference

    rows = make_hif8_reconstruction()
    assert not any(check_reference(rows).values())
    x = next(iter(rows[2]["checks"].values()))
    x["observed"] = "e" * 64
    with pytest.raises(ValueError, match="digest"):
        check_reference(rows)
    x["changed"] = 1
    assert check_reference(rows) == dict(changed=1, scale_changes=0)
    rows[2]["placement"]["16"][0] = 0
    with pytest.raises(ValueError, match="ownership"):
        check_reference(rows)


def test_hif8_tp8_normalization():
    import torch

    from tools.profiling.reference_glm5_hif8 import normalize

    x = torch.arange(1, 129).reshape(8, 16).bfloat16()
    expected = x[:, -1].float() / 16
    for rank in range(8):
        down, scale = normalize(x, rank, -1)
        assert torch.equal(scale, expected)
        assert torch.equal(down, (x[:, 2 * rank : 2 * rank + 2].float() / expected[:, None]).bfloat16())
        gate, scale = normalize(x, rank, -2)
        assert scale.item() == expected[rank].item() and gate.shape == (1, 16)
    _, scale = normalize(x.unsqueeze(0), 0, None)
    assert torch.equal(scale, expected.unsqueeze(0))
    with pytest.raises(ValueError, match="Uneven"):
        normalize(x[:, :15], 0, -1)
    with pytest.raises(ValueError, match="Invalid BF16"):
        normalize(x.float(), 0, None)


def test_hif8_tp8_graph():
    from tools.profiling.compare_glm5_graph import check_execution
    from tools.profiling.probe_glm5_hif8 import settings

    rec = example(True)
    assert settings("online")["tensor_parallel_size"] == 8
    assert "load_format" not in settings("bf16")
    for k in ("before", "after"):
        rec[k] = [dict(rank=i, count=348, peak=100) for i in range(8)]
    rec["trials"] = []
    rec["bench"] = {}
    for r in rec["ranks"]:
        r["captured"] = [1, 2, 4, 8]
    for b in (1, 2, 4, 8):
        rec["trials"].append(
            dict(
                batch=b,
                prompt_length=128,
                steps=[[[128] * b] + [[1] * b] * 15 for _ in range(8)],
                replays=[{str(b): 15} for _ in range(8)],
                finish=["length"] * b,
                tokens=[[1] * 16 for _ in range(b)],
            )
        )
        rec["bench"][str(b)] = {}
    check_execution(rec, True, world=8, parameters=348)
    rec["trials"][1]["replays"][-1]["2"] = 14
    with pytest.raises(ValueError, match="replay"):
        check_execution(rec, True, world=8, parameters=348)


def test_hif8_reference_counts_transposed_expert_errors(monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch

    from tools.profiling.reference_glm5_hif8 import compare_chunks, tensor_digest

    # The synthetic cast isolates chunk slicing and layout from NPU rounding.
    monkeypatch.setattr(torch.Tensor, "npu", lambda x: x, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            get_npu_format=lambda _: 2,
            hifloat8=torch.uint8,
            npu_dtype_cast=lambda x, dtype: x.to(dtype),
        ),
    )
    values = torch.arange(30).view(5, 2, 3).bfloat16()
    scales = torch.arange(1, 11).view(5, 2).float()
    chunks = [(values[:4], scales[:4]), (values[4:], scales[4:])]
    layer = SimpleNamespace(
        w=values.byte().transpose(-2, -1).contiguous(),
        w_scale=scales.clone().unsqueeze(-1),
        w_offset=torch.zeros_like(scales),
    )
    check = compare_chunks(layer, "w", chunks)
    assert check["observed"] == check["reference"] == tensor_digest(layer, "w")
    assert check["matrices"] == 5 and check["elements"] == 30 and check["scales"] == 10
    layer.w[0, 1, 1] += 1
    layer.w_scale[4, 0] += 1
    check = compare_chunks(layer, "w", chunks)
    assert check["observed"] != check["reference"]
    assert check["changed"] == check["scale_changes"] == 1
    with pytest.raises(ValueError, match="Missing HiF8 shard"):
        compare_chunks(layer, "w", chunks[:1])
    layer.w_offset[0, 0] = 1
    with pytest.raises(ValueError, match="offset"):
        compare_chunks(layer, "w", chunks)


def test_hif8_bf16_margin_includes_boundary_and_ties():
    from tools.profiling.compare_glm5_hif8 import by_bf16_margin

    gold = [0, 1, 2] + [0] * 195
    base = dict(gold=gold, scores=[[1, 0.5, 0, 0], [1, 1, 0, 0]] + [[1, 0, 0, 0]] * 196)
    online = dict(gold=gold, scores=[[0, 1, 0, 0]] * 3 + base["scores"][3:])
    groups = by_bf16_margin(base, online)
    assert groups["le_0.5"] == dict(total=2, flips=2, lost=1, gained=1)
    assert groups["gt_0.5"] == dict(total=196, flips=1, lost=0, gained=0)
    with pytest.raises(ValueError, match="targets"):
        by_bf16_margin(base, dict(online, gold=[1] * 198))


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("0.mlp.down_proj.weight", True),
        ("2.mlp.gate_proj.weight", True),
        ("3.mlp.shared_experts.up_proj.weight", True),
        ("44.mlp.experts.287.gate_proj.weight", True),
        ("45.mlp.experts.1.up_proj.weight", False),
        ("0.mlp.experts.0.down_proj.weight", False),
        ("3.mlp.experts.288.gate_proj.weight", False),
        ("3.mlp.down_proj.weight", False),
        ("38.self_attn.q_proj.weight", False),
        ("1.mlp.gate.weight", False),
    ],
)
def test_hif8_offline_selection(suffix, expected):
    from tools.profiling.export_glm5_hif8 import selected

    assert selected("model.language_model.layers." + suffix) == expected


def hif8_pair_fixture():
    from tools.profiling.export_glm5_hif8 import INDEX, TARGETS, TOTAL

    offline, online = example(True), example(True)
    offline["source"] = "offline"
    offline["checkpoint"] = {
        "config.json": offline["hashes"]["config.json"],
        INDEX: "f" * 64,
        "quant_model_description.json": "c" * 64,
        "file_bytes": TOTAL + 1024,
        "total": TOTAL,
        "projections": TARGETS,
        "shards": 120,
    }
    reference = make_hif8_reconstruction()
    for rec in (offline, online):
        for r in rec["ranks"]:
            r["source"] = rec["source"]
            r["placement"] = {}
            for row in r["rows"]:
                expert = row["key"] != "weight"
                if expert:
                    layer = row["name"].split(".")[3]
                    r["placement"][row["name"]] = reference[r["rank"]]["placement"][layer].copy()
                if rec is offline:
                    adapter = "AscendFusedMoEMethod" if expert else "AscendLinearMethod"
                else:
                    adapter = "AscendOnlineHiF8MoEMethod" if expert else "AscendOnlineHiF8LinearMethod"
                row.update(
                    digest="b" * 64,
                    scheme="AscendW8A8HIF8FusedMoEMethod" if expert else "AscendW8A8HIF8LinearMethod",
                    adapter=adapter,
                    activation="dynamic_pertensor",
                    maximum=16.0,
                )
    return offline, online, dict(source="online", hashes=online["hashes"].copy(), checks=reference)


def test_hif8_dual_reference():
    from tools.profiling.compare_glm5_hif8_pair import compare_weights

    a, b, anchor = hif8_pair_fixture()
    assert compare_weights(a, b, anchor) == dict(projections=1392, different=[], reference_differences=[])
    assert compare_weights(a, b)["reference_differences"] is None
    a["ranks"][5]["rows"][-1]["digest"] = "a" * 64
    result = compare_weights(a, b, anchor)
    assert len(result["different"]) == 1 and not result["reference_differences"]
    b["ranks"][5]["rows"][-1]["digest"] = "a" * 64
    result = compare_weights(a, b, anchor)
    assert len(result["reference_differences"]) == 1 and not result["different"]


@pytest.mark.parametrize(
    "field",
    ["adapter", "activation", "scheme", "maximum", "duplicate", "source", "inventory", "order", "missing", "anchor"],
)
def test_hif8_pair_rejects_wrong_recipe(field):
    from tools.profiling.compare_glm5_hif8_pair import compare_weights

    a, b, anchor = hif8_pair_fixture()
    rank = a["ranks"][1]
    if field == "inventory":
        a["checkpoint"]["total"] -= 1
    elif field == "order":
        next(iter(rank["placement"].values())).reverse()
    elif field == "duplicate":
        rank["rows"].append(rank["rows"][0])
    elif field == "missing":
        rank["rows"].pop()
    elif field == "anchor":
        anchor["hashes"]["config.json"] = "e" * 64
    elif field == "source":
        rank["source"] = "online"
    else:
        rank["rows"][0][field] = "wrong"
    with pytest.raises(ValueError):
        compare_weights(a, b, anchor)


@pytest.mark.parametrize("fail", ["allocate", "writer", "none"])
def test_hif8_memfd_lifetime(tmp_path, monkeypatch, fail):
    import json
    import os
    from types import SimpleNamespace

    from tools.profiling import export_glm5_hif8 as ex

    if not hasattr(os, "memfd_create"):
        pytest.skip("Linux memfd required")
    root = tmp_path / "offline"
    monkeypatch.setattr(ex, "check_memory", lambda _: None)
    names = ["shard", "missing"] if fail == "allocate" else ["shard"]
    monkeypatch.setattr(ex, "sources", lambda _: ({}, names))
    created = []
    allocate = os.memfd_create

    def create(name, flags):
        if created and fail == "allocate":
            raise OSError("allocation failed")
        created.append(allocate(name, flags))
        return created[-1]

    monkeypatch.setattr(ex.os, "memfd_create", create)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        (tmp_path / name).write_text("{}")

    def writer(args, *, pass_fds, input, check):
        assert list(pass_fds) == json.loads(input) and check
        os.write(pass_fds[0], b"abc")
        if fail == "writer":
            raise OSError("writer failed")
        for name in (ex.INDEX, "quant_model_description.json"):
            (root / name).write_text("{}")

    def verify(_):
        assert (root / "shard").read_bytes() == b"abc"
        with pytest.raises(OSError):
            (root / "shard").write_bytes(b"d")
        assert json.loads((root / "ready").read_bytes())["file_bytes"] == 3
        (root / "release").touch()

    monkeypatch.setattr(ex, "subprocess", SimpleNamespace(run=writer))
    monkeypatch.setattr(ex, "time", SimpleNamespace(sleep=verify, monotonic=lambda: 1))
    if fail == "none":
        ex.hold(tmp_path, root, 60)
    else:
        with pytest.raises(OSError, match="failed"):
            ex.hold(tmp_path, root, 60)
    assert len(created) == 1
    with pytest.raises(OSError):
        os.fstat(created[0])
    assert not root.exists()
    root.mkdir()
    with pytest.raises(FileExistsError):
        ex.hold(tmp_path, root, 60)
    assert root.is_dir()


def test_tp4_hif8_shape_and_capacity():
    from tools.profiling.compare_glm5_timing import capacity_bound
    from tools.profiling.probe_glm5_hif8 import settings

    expected = layout(True, 4)
    assert len(expected) == 174
    assert sum(math.prod(shape) for shape, _ in expected.values()) == 76478939136
    assert sum(n for _, n in expected.values()) == 25018368
    example_rank = dict(capacity_bytes=96 * 1024**3, rows=[dict(bytes=math.prod(s)) for s, _ in expected.values()])
    record = dict(ranks=[example_rank] * 4, config=settings("online", 4))
    bound = capacity_bound(record)
    assert bound["deficit_without_kv"] < 0
    example_rank["capacity_bytes"] = 98515812352
    assert capacity_bound(record)["deficit_without_kv"] == 10368319488
    assert bound["minimum"] == 4 and bound["deficit_three"] == 305915756544 - 3 * 94 * 1024**3
    with pytest.raises(ValueError, match="Expected TP8"):
        settings("bf16", 4)
    with pytest.raises(ValueError, match="TP4"):
        layout(True, 2)
    record["config"]["kv_cache_memory_bytes"] = 0
    with pytest.raises(ValueError, match="memory budget"):
        capacity_bound(record)


def test_tp4_glm_expert_coverage():
    from tools.profiling.compare_glm5_arithmetic import validate_weights
    from tools.profiling.compare_glm5_hif8_pair import compare_weights

    a, b, ref = hif8_pair_fixture()
    expected = layout(True, 4)
    for record in (a, b):
        record["cards"] = list("0246")
        record["ranks"] = record["ranks"][:4]
        for i, r in enumerate(record["ranks"]):
            r["placement"] = {k: list(range(i * 72, (i + 1) * 72)) for k in r["placement"]}
            for row in r["rows"]:
                shape, n = expected[row["name"], row["key"]]
                row.update(shape=shape, scales=n, bytes=math.prod(shape))
        validate_weights(record, record["source"], 4)
    assert compare_weights(a, b, world=4) == dict(projections=696, different=[], reference_differences=None)
    with pytest.raises(ValueError, match="eight ranks"):
        compare_weights(a, b, ref, 4)
    b["cards"].reverse()
    with pytest.raises(ValueError, match="card order"):
        compare_weights(a, b, world=4)
    b["cards"].reverse()
    for record in (a, b):
        next(iter(record["ranks"][1]["placement"].values()))[0] = 0
    with pytest.raises(ValueError, match="coverage"):
        compare_weights(a, b, world=4)


def timing_fixture():
    from tools.profiling.probe_glm5_graph import BATCHES, short_plan

    def sample(i, b, n):
        return dict(
            seconds=1.0,
            ttft=[100 if i < 2 else 8.0] * b,
            queued=[0.0] * b,
            prefill=[7.0] * b,
            tpot=[3.0] * b if n > 1 else [],
            digest="c" * 64,
        )

    bench = {str(b): dict(inputs=[[42] * 128] * b, samples=[sample(i, b, 128) for i in range(9)]) for b in BATCHES}
    short = dict(
        inputs={k: v["inputs"] for k, v in bench.items()},
        samples=[dict(cycle=i, batch=b, steps=n, **sample(i, b, n)) for i, b, n in short_plan()],
    )
    return dict(bench=bench, short=short)


def test_short_rotation_and_warmup():
    from tools.profiling.compare_glm5_timing import compare_trials

    a, b = timing_fixture(), timing_fixture()
    plan = a["short"]["samples"][16:]
    for pos in range(8):
        assert len({(x["batch"], x["steps"]) for x in plan[pos::8]}) == 8
    b["short"]["samples"][-1]["digest"] = "a" * 64
    pairs = compare_trials(a, b)
    assert len(pairs) == 12
    assert sum(p["matches"] for p in pairs) == 115
    assert all(p["ttft_offline"] == 8.0 and not p["ttft_delta"] for p in pairs)
    assert all(("tpot_online" not in p) == (p["steps"] == 1) for p in pairs)


@pytest.mark.parametrize("fault", ["tpot", "nan", "order", "prompt", "queue", "long", "start"])
def test_reject_incomplete_timing(fault):
    from tools.profiling.compare_glm5_timing import ORDER, public_timing, timing_rows

    r = timing_fixture()
    short = r["short"]["samples"]
    if fault == "tpot":
        next(s for s in short if s["steps"] == 1)["tpot"] = [1.0]
    elif fault == "nan":
        short[0]["prefill"][0] = float("nan")
    elif fault == "order":
        short.reverse()
    elif fault == "prompt":
        r["short"]["inputs"]["1"] = []
    elif fault == "queue":
        short[0]["queued"][0] = -0.01
    elif fault == "start":
        with pytest.raises(ValueError, match="overlapping"):
            public_timing([dict(cards=list("0123"), source=s, started_ns=1, finished_ns=2) for s in ORDER])
        return
    else:
        r["bench"]["1"]["samples"].pop()
    with pytest.raises(ValueError):
        list(timing_rows(r))


def load_pair():
    from copy import deepcopy

    from tools.profiling.compare_glm5_load_memory import source_shapes
    from tools.profiling.probe_glm5_hif8 import BATCHES, settings

    _, trace, _ = hif8_pair_fixture()
    trace.update(
        cards=list("0246"),
        ranks=trace["ranks"][:4],
        config=settings("online", 4),
        load_audit="trace",
        loads=[],
        trials=[],
    )
    for b in BATCHES:
        trace["trials"].append(
            dict(
                batch=b,
                prompt_length=128,
                steps=[[[128] * b] + [[1] * b] * 15] * 4,
                replays=[{str(b): 15}] * 4,
                finish=["length"] * b,
                tokens=[[1] * 16] * b,
            )
        )
    for key in ("before", "after"):
        trace[key] = [dict(rank=i, count=348, peak=100) for i in range(4)]
    shapes = source_shapes()
    targets = layout(True, 4)
    linear = [k for k, v in shapes.items() if len(v) == 2]
    for i, r in enumerate(trace["ranks"]):
        count = (i + 1) * 72
        r.update(capacity_bytes=96 * 2**30, captured=list(BATCHES))
        r["placement"] = {k: list(range(count - 72, count)) for k in r["placement"]}
        for row in r["rows"]:
            shape, n = targets[row["name"], row["key"]]
            row.update(shape=shape, scales=n, bytes=math.prod(shape))
        trace["loads"].append(
            dict(
                rank=i,
                device=i,
                loader="AscendOnlineLoader",
                world=4,
                load_seconds=1,
                before=dict(allocated=0, peak_allocated=0),
                after=dict(
                    allocated=80 * 2**30, reserved=84 * 2**30, peak_allocated=83 * 2**30, peak_reserved=85 * 2**30
                ),
                hif8=linear,
                converted=linear,
                bf16={
                    "lm_head.weight": 2048,
                    **{name + "." + key + "_offset": 2 * n for (name, key), (_, n) in targets.items()},
                },
            )
        )
    control = deepcopy(trace)
    control["load_audit"] = "control"
    for i, load in enumerate(trace["loads"]):
        units = {}
        for j, (key, shape) in enumerate(shapes.items()):
            expert = len(shape) == 3
            size = math.prod(shape) * 2
            unit = units[key] = dict(
                shape=shape,
                layer=key.rsplit(".", 1)[0] if expert else key,
                size=size,
                block_bytes=size,
                alloc=j * 4,
                free=j * 4 + 2,
                conversion=80 * 2**30,
                prior_read_done=True,
            )
            if expert:
                labels = ["w1", "w3"] if key.endswith("w13_weight") else ["w2"]
                unit["expert_ids"] = [idx for idx in range((i + 1) * 72) for _ in labels]
                unit["shards"] = [[label, "cpu", "torch.bfloat16", 4096 * 2048] for label in labels] * ((i + 1) * 72)
                if key.endswith("w13_weight"):
                    unit["free"] += 5
            else:
                labels = [0, 1] if key.endswith("gate_up_proj") else [None]
                unit["shards"] = [[slot, "cpu", "torch.bfloat16", size * 2 // len(labels)] for slot in labels]
        load.update(trace_length=600000, history_limit=2_000_000, units=units)
    return trace, control


def test_glm_load_live_sources():
    from tools.profiling.compare_glm5_load_memory import compare as audit

    trace, control = load_pair()
    rows = audit(trace, control)
    assert len(rows) == 4
    for r in rows:
        assert r["passed"] and r["modules"] == 132 and r["tensors"] == 174
        assert r["peak_layers"] == 1 and r["peak_tensors"] == 2 and r["peak_source_bytes"] == 3456 * 2**20
        assert r["target_bytes"] == 76629049344 and r["offset_bytes"] == 50036736
        assert r["source_bytes"] == 2 * r["code_bytes"] == 2 * 76478939136
    first, second, *_ = trace["loads"][0]["units"].values()
    first["free"] = second["alloc"] + 1
    second["prior_read_done"] = False
    row = audit(trace, control)[0]
    assert row["peak_layers"] == 2 and row["pending_reads"] == 1 and not row["passed"]
    assert row["peak_source_bytes"] == row["local_limit_bytes"]
    first["free"] = 2
    assert not audit(trace, control)[0]["passed"]


@pytest.mark.parametrize(
    "fault",
    [
        "free",
        "duplicate",
        "shard",
        "ep",
        "retained",
        "digest",
        "replay",
        "control",
        "truncated",
        "capacity",
        "partial",
        "offset",
    ],
)
def test_reject_glm_load_fault(fault):
    from tools.profiling.compare_glm5_load_memory import compare as audit

    trace, control = load_pair()
    load = trace["loads"][0]
    units = load["units"]
    first = next(iter(units.values()))
    if fault == "free":
        first["free"] = first["alloc"]
    elif fault == "duplicate":
        units["language_model.model.layers.3.mlp.experts.w13_weight"]["expert_ids"][0] = 1
    elif fault == "shard":
        first["shards"].pop()
    elif fault == "ep":
        for record in (trace, control):
            next(iter(record["ranks"][0]["placement"].values()))[0] = 72
    elif fault == "retained":
        for record in (trace, control):
            record["loads"][0]["bf16"]["language_model.model.layers.3.mlp.experts.routed_experts.w2_weight"] = 1
    elif fault == "digest":
        control["ranks"][0]["rows"][0]["digest"] = "c" * 64
    elif fault == "replay":
        trace["trials"][0]["replays"].pop()
    elif fault == "control":
        control["loads"][0]["units"] = {}
    elif fault == "offset":
        for rec in (trace, control):
            rec["loads"][0]["bf16"].popitem()
    elif fault == "capacity":
        load["after"]["allocated"] = 1
    elif fault == "partial":
        for name, u in units.items():
            if name.endswith("w13_weight"):
                u["free"] = u["alloc"] + 2
                break
    else:
        load["trace_length"] = 2_000_000
    with pytest.raises(ValueError):
        audit(trace, control)


def test_glm_disposed_sparse_attention():
    from tools.profiling.compare_glm5_load_memory import compare as audit

    trace, control = load_pair()
    for rec in (trace, control):
        rec["loads"][0]["bf16"].update(
            {f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight": 0 for i in range(3, 45, 4)}
        )
    assert audit(trace, control)[0]["passed"]
    for rec in (trace, control):
        rec["loads"][0]["bf16"]["language_model.model.layers.2.self_attn.kv_b_proj.weight"] = 0
    with pytest.raises(ValueError, match="retained"):
        audit(trace, control)
