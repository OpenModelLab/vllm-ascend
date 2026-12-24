# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch

from tools.profiling import compare_block_fp8_parallel as check
from tools.profiling import compare_mxfp8_tiny as scores
from tools.profiling import reference_block_fp8_parallel as ref
from tools.profiling.bench_qwen3_mxfp8 import questions


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_independent_ownership(axis):
    weight = torch.arange(4 * 256 * 256).reshape(4, 256, 256).to(torch.uint8)
    scales = torch.arange(4 * 256 * 8).reshape(4, 256, 8).to(torch.uint8)
    inv = torch.arange(16).reshape(4, 2, 2).float()
    out = {}
    ref.capture(out, "w", [(weight, scales, inv)], axis, 1)
    w, s, i = [v.narrow(axis, v.size(axis) // 2, v.size(axis) // 2) for v in (weight, scales, inv)]

    def sha(t):
        return hashlib.sha256(t.numpy().tobytes()).hexdigest()

    assert out == {
        "w": sha(w.permute(0, 2, 1)),
        "w_scale": sha(s.reshape(*s.shape[:2], -1, 2).permute(0, 2, 1, 3)),
        "w_scale_inv": sha(i),
    }


def test_fused_shards():
    a = torch.arange(256 * 128).view(256, 128).to(torch.uint8)
    b = 255 - a
    s = a[:, :4]
    out = {}
    ref.capture(out, "w", [(a, s, s), (b, s, s)], -2, 0)
    assert out["w"] == ref.digest(torch.cat((a[:128], b[:128])).T)
    with pytest.raises(ValueError):
        ref.shard(torch.zeros(3), 0, 1)


@pytest.fixture
def trials(monkeypatch):
    name = "layer.in_proj_qkvz"

    def build(explicit):
        cfg = check.service("moe", "regular", graph=True)
        cfg.update(
            max_model_len=8192,
            max_num_seqs=8,
            max_num_batched_tokens=4096,
            tensor_parallel_size=2,
            enable_expert_parallel=False,
            logprobs_mode="raw_logits",
        )
        cfg["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8]
        if explicit:
            cfg.update(
                load_format="ascend_online",
                quantization_config=dict(
                    linear="mxfp8",
                    moe="mxfp8",
                    ignore=[
                        "visual.*",
                        "*.gate",
                        "*.shared_expert_gate",
                        "*.conv1d",
                        "*.in_proj_ba",
                        "*.in_proj_a",
                        "*.in_proj_b",
                    ],
                ),
            )

        def rank(i):
            return dict(
                rank=i,
                tp_rank=i,
                tp_size=2,
                ep_rank=0,
                ep_size=1,
                peak=42,
                captured=[1, 2, 4, 8],
                online=[],
                ordered_keys=64196 if explicit else 0,
                ordered_pairs=31745 if explicit else 0,
                targets={name: ["existing_repack", "mxfp8", None]} if explicit else {},
                rows={name: dict(source=2048 * 6144, converted=2048 * 6144, kind="linear", native=False, mx=True)},
                digests={
                    name + ".weight": ["torch.float8_e4m3fn", [2048, 6144], str(i) * 64],
                    name + ".weight_scale": ["torch.uint8", [32, 6144, 2], "f" * 64],
                },
            )

        return dict(
            config=cfg,
            cards=[2, 4],
            mode="explicit" if explicit else "default",
            inventory={"elements": {name: 2048 * 12288}},
            ranks=[rank(0), rank(1)],
            calls=[{"8": 8}, {"8": 8}],
            answers=[dict(question=q, target=t, text=t or "abc", ids=[1], logits=[2]) for q, t in questions()],
            gpqa=dict(
                dataset=scores.DATASET,
                prompt_hash="a" * 64,
                labels=[1, 2, 3, 4],
                scores=[[1, 0, 0, 0] for _ in range(198)],
                gold=[0] * 198,
            ),
            bench={
                key: [dict(seconds=10 if i < 2 else (2 if explicit else 1), tokens="1" * 64) for i in range(9)]
                for key in ("1", "8")
            },
        )

    a, b = build(False), build(True)
    monkeypatch.setattr(
        check, "INVENTORY", hashlib.sha256(json.dumps(a["inventory"], sort_keys=True).encode()).hexdigest()
    )
    monkeypatch.setattr(scores, "PROMPTS", scores.prompt_digest(a["gpqa"]))
    return a, b


def test_metrics(trials):
    a, b = trials
    b["gpqa"]["scores"][0][1] = 2
    b["bench"]["1"][1]["tokens"] = "a" * 64
    rows = check.compare(a, b)
    assert rows[2]["changed_choices"] == 1 and rows[2]["benchmark_digests"] == 2
    assert rows[3]["ratio_pct"] == 50 and rows[3]["median_tps"] == 512


@pytest.mark.parametrize(
    "fields,value",
    [
        (("ranks", 1, "tp_rank"), 0),
        (("ranks", 1, "ordered_pairs"), 31744),
        (("ranks", 0, "rows", "layer.in_proj_qkvz", "converted"), 0),
        (("ranks", 1, "targets"), {}),
        (("calls", 1, "8"), 2),
        (("ranks", 1, "digests", "layer.in_proj_qkvz.weight", 2), "c" * 64),
        (("ranks", 0, "digests", "layer.in_proj_qkvz.weight_scale", 1), [6144, 32, 2]),
        (("bench", "8", 3, "seconds"), float("nan")),
        (("bench", "1"), []),
        (("cards",), [1, 3]),
        (("inventory", "elements"), {}),
        (("config", "enable_prefix_caching"), True),
    ],
)
def test_reject(trials, fields, value):
    a, b = trials
    p = b
    for field in fields[:-1]:
        p = p[field]
    p[fields[-1]] = value
    with pytest.raises(ValueError):
        check.compare(a, b)


def test_reference_binding(trials):
    a, b = trials
    assert not any(row["independent"] for row in check.compare(a, b))
    refs = {"tp": [{k: v[2] for k, v in r["digests"].items()} for r in a["ranks"]], "ep": []}
    assert all(row["independent"] for row in check.compare(a, b, refs))
    refs["tp"][1]["layer.in_proj_qkvz.weight"] = "0" * 64
    with pytest.raises(ValueError, match="Independent tp mismatch"):
        check.compare(a, b, refs)


def test_choices_tie_and_reversal(trials):
    from copy import deepcopy

    tp = trials[1]
    ep = deepcopy(tp)
    ep["config"]["enable_expert_parallel"] = True
    for i, r in enumerate(ep["ranks"]):
        r.update(ep_size=2, ep_rank=i)
    tp["gpqa"]["scores"][0] = [2, 2, 1, 0]
    ep["gpqa"]["scores"][0] = [2, 3, 1, 0]
    rows = check.compare_choices(tp, ep)
    assert len(rows) == 198 and rows[0]["changed"]
    assert rows[0]["tp_tied"] and not rows[0]["ep_tied"]
    assert rows[0]["correct_delta"] == -1 and rows[0]["changed_scores"] == 1
    with pytest.raises(ValueError):
        check.compare_choices(ep, tp)
