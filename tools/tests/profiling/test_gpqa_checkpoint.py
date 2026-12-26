# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.profiling.compare_gpqa_checkpoint import budget_counts, compare_rows, perf_summary, weights
from tools.profiling.compare_gpqa_quantized import HEADS
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_gpqa_checkpoint import config_for
from tools.profiling.eval_joint_head_gpqa import signature
from tools.profiling.export_qwen3_joint import PACKED, encode, targets
from tools.profiling.replay_gpqa_checkpoint import fixed_rows


def test_offline_selection():
    config = dict(
        model_type="qwen3", num_hidden_layers=36, hidden_size=4096, vocab_size=151936, tie_word_embeddings=False
    )
    names = {f"model.layers.{i}.{p}.weight" for i in range(36) for items in PACKED.values() for p in items}
    names.add("lm_head.weight")
    index = dict.fromkeys(names | {"model.embed_tokens.weight"}, "part.safetensors")
    assert targets(config, index) == names and len(names) == 253
    for bad in (dict(tie_word_embeddings=True), dict(quantization_config={"quant_method": "fp8"})):
        with pytest.raises(ValueError):
            targets(config | bad, index)
    index["lm_head.weight"] = "../other.safetensors"
    with pytest.raises(ValueError):
        targets(config, index)
    del index["lm_head.weight"]
    with pytest.raises(ValueError):
        targets(config, index)


def test_reference_rounding():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    x[1, :6] = torch.tensor([-127, 127, -1.5, -0.5, 0.5, 1.5])
    out = encode(x, "int8")
    assert out[""].dtype == torch.int8 and not out[""][0].any()
    assert out[""][1, :6].tolist() == [-127, 127, -2, 0, 0, 2]
    assert out["_scale"].tolist() == [[0], [1]] and not out["_offset"].any()
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        encode(x, "int8")


def audit(scheme, mode):
    shapes = expected_shapes("dense", 1, False)
    shapes["lm_head"] = [N, K]
    rows = {"model.embed_tokens": dict(dtype="torch.bfloat16", shape=[N, K], weight="5" * 64, scale=None)}
    for name, (n, k) in shapes.items():
        method = "AscendOnlineInt8LinearMethod" if scheme == "int8" else "AscendOnlineLinearMethod"
        if name == "lm_head":
            method = HEADS[scheme]
        if mode == "offline":
            method = "AscendEmbeddingMethod" if scheme == "int8" and name == "lm_head" else "AscendLinearMethod"
        row = dict(
            method=method,
            inner=next(iter(expected(scheme)[1]["schemes"])),
            shape=[k, n],
            weight="8" * 64,
            scale="a" * 64,
        )
        if scheme == "mxfp8":
            row.update(dtype="torch.float8_e4m3fn", scale_dtype="torch.uint8", scale_shape=[k // 64, n, 2])
        else:
            row.update(
                dtype="torch.int8",
                scale_dtype="torch.bfloat16",
                scale_shape=[n],
                weight_offset="c" * 64,
                weight_scale_fp32="d" * 64,
            )
        rows[name] = row
    return dict(rows=rows, rank=0)


@pytest.mark.parametrize("scheme", ["mxfp8", "int8"])
def test_loader_and_weights(scheme):
    a, b = (config_for(scheme, m) for m in ("online", "offline"))
    assert a.pop("load_format") == "ascend_online" and a.pop("quantization_config")
    assert b.pop("quantization", None) == ("ascend" if scheme == "int8" else None)
    assert a == b
    data = audit(scheme, "offline")
    ref = weights(audit(scheme, "online"), scheme, "online")
    assert weights(data, scheme, "offline") == ref
    head = data["rows"]["lm_head"]
    head["scale"] = "0" * 64
    assert weights(data, scheme, "offline") != ref
    head["method"] = HEADS[scheme]
    with pytest.raises(ValueError):
        weights(data, scheme, "offline")
    del data["rows"]["lm_head"]
    with pytest.raises(ValueError):
        weights(data, scheme, "offline")


def test_matched_score_scope():
    def item(idx, prefix, x):
        row = dict(
            index=idx,
            gold=0,
            prompt=[1],
            direct=[1, 2],
            prefix=prefix,
            prefix_hash=signature(prefix),
            meta=dict(finish="stop" if prefix else "length"),
            output_hash=signature([idx, x]),
            direct_scores=[1, 0, 0, 0],
        )
        if prefix:
            row["cue_scores"] = row["after_scores"] = [x, 0, 0, 0]
        return row

    a = [item(0, [9], 1), item(1, [8], -1), item(2, [], 1)]
    b = [item(0, [9], -1), item(1, [7], 1), item(2, [4], 1)]
    checks = compare_rows(a, b)
    cue = checks["scores"]["cue"]
    assert cue["matched"] == cue["disagreement"] == 1 and cue["shared"] == 2 and cue["max_delta"] == 2
    assert cue["lost"] == cue["gained"] == cue["missing_left"] == 1
    assert checks["scores"]["direct"]["exact"] == 3 and checks["same_finish"] == 2


def test_performance():
    data = [
        dict(batch=b, input_len=128, output_len=64, elapsed=[1.0] * 7, median_tps=b * 64, token_digest="c" * 64)
        for b in (1, 8)
    ]
    assert [v["median_tps"] for v in perf_summary(data)] == [64, 512]
    data[0]["elapsed"][0] = float("nan")
    with pytest.raises(ValueError):
        perf_summary(data)


def test_fixed_prefix():
    item = dict(index=0, prompt=[5], direct=[5, 9], gold=2)
    ref = dict(
        **item,
        prefix=[3, 9],
        prefix_hash=signature([3, 9]),
        meta=dict(finish="stop", closed=True, thought=2),
        direct_scores=[0, 1, 2, 3],
        cue_natural=True,
    )
    (row,) = fixed_rows([item], [ref], 9)
    assert "direct_scores" not in row and "cue_natural" not in row and "direct_scores" in ref
    with pytest.raises(ValueError):
        fixed_rows([item], [ref], 8)
    with pytest.raises(ValueError):
        fixed_rows([item], [ref | dict(prefix=[4, 9])], 9)
    with pytest.raises(ValueError):
        fixed_rows([item | dict(gold=1)], [ref], 9)
    ref["meta"]["finish"] = "length"
    with pytest.raises(ValueError):
        fixed_rows([item], [ref], 9)


def test_retrospective_budgets():
    def item(n, size, end):
        return dict(prompt=[0] * n, meta=dict(size=size, thought=end), gold=1, cue_scores=[0, 1, 0, 0])

    totals = budget_counts([item(256, 8192, 8191), item(512, 8192, 8000), item(100, 8193, 8111)])
    row = totals["8448/8192"]
    assert row["over_output"] == row["over_context"] == row["late_correct"] == 1
    assert row["over_either"] == 2 and totals["40960/8192"]["late_boundary"] == 0
    assert totals["40960/32768"]["over_either"] == 0
