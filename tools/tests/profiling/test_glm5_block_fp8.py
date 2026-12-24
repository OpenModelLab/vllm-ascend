# SPDX-License-Identifier: Apache-2.0
"""Corruption and pairing regressions for the GLM-5.3-Flash block FP8 audit."""

import copy
import json

import pytest
import torch

from tools.profiling import compare_glm5_block_fp8 as audit
from tools.profiling.eval_glm5_arithmetic import ARITHMETIC, problems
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
