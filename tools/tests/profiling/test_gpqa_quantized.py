# SPDX-License-Identifier: Apache-2.0
"""Guard the shared-prefix control against leakage, missing rows and mismatched weights."""

import pytest

from tools.profiling.audit_gpqa_thought import replay_rows, run_config
from tools.profiling.compare_gpqa_quantized import HEADS, check_direct, check_weights, lengths, paired
from tools.profiling.compare_joint_lm_head import expected
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_qwen35_hif8 import DATASET


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens and text == "</think>"
        return [9]


def row(option):
    base = dict(index=0, prompt=[1], direct=[1, 2], gold=2, final="B", prefix_hash="a" * 64, meta={})
    if option is not None:
        base["cue_scores"] = [int(i == option) for i in range(4)]
    return base


def test_paired_missing_and_flipped():
    a = [row(i) for i in (0, 2, 1, 2, 2)]
    b = [row(i) for i in (2, 3, 3, None, 2)]
    result = paired(a, b, "cue", fixed=False)
    assert result["shared"] == 4 and result["missing_right"] == 1
    assert result["lost"] == result["gained"] == result["wrong_to_wrong"] == 1
    assert result["changed"] == 3 and result["exact_p"] == 1


@pytest.mark.parametrize("field", ["prompt", "index", "direct", "gold", "meta", "prefix_hash", "final"])
def test_reject_changed_input(field):
    r = row(2)
    with pytest.raises(ValueError):
        paired([r], [dict(r, **{field: None})], "cue", fixed=True)


def test_bf16_prefix_boundary():
    current = dict(index=0, prompt=[1], direct=[1, 2], gold=2)
    old = dict(**current, prefix=[7, 8, 9], meta=dict(thought=3, finish="stop", closed=True), final="B")
    ref = dict(scheme="bf16", mode="own", dataset=DATASET, part=0, parts=2, rows=[old])
    assert replay_rows(Tokenizer(), [current], ref, 0, 2)[0]["prefix"] == [7, 8, 9]
    with pytest.raises(ValueError, match="matching BF16"):
        replay_rows(Tokenizer(), [current], ref, 1, 2)
    old["prefix"].append(10)
    with pytest.raises(ValueError, match="boundary"):
        replay_rows(Tokenizer(), [current], ref, 0, 2)


@pytest.mark.parametrize("scheme", ["int8", "mxfp8"])
def test_joint_weights(scheme):
    cfg = run_config(scheme)
    assert cfg["load_format"] == "ascend_online"
    assert cfg["quantization_config"]["linear"] == cfg["quantization_config"]["lm_head"]
    storage = expected(scheme)[0]
    backbone = {k: dict.fromkeys(storage, "0" * 64) for k in expected_shapes("dense", 1, False)}
    audit = dict(storage=storage, backbone=backbone, fusion=True, head=HEADS[scheme])
    check_weights(audit, scheme)
    del next(iter(backbone.values()))["weight_scale"]
    with pytest.raises(ValueError, match="digest"):
        check_weights(audit, scheme)


def test_length_distribution():
    rows = [dict(meta={"size": i}, prompt=[1, 2]) for i in range(1, 21)]
    assert lengths(rows) == dict(tokens=210, median=10.5, p95=19, maximum=20, max_total=22)
    rows[-1]["meta"]["size"] = 32769
    with pytest.raises(ValueError, match="sequence length"):
        lengths(rows)


def test_first_position_drift_is_a_failed_control():
    left = [dict(row(1), direct_scores=[1, 2, 0, 0])]
    right = [dict(row(1), direct_scores=[1, 0, 2, 0])]
    with pytest.raises(ValueError, match="score drift"):
        check_direct(left, right, diagnose=False)
    result = check_direct(left, right, diagnose=True)
    assert not result["passed"] and result["changed_rows"] == 1
    assert result["choices"]["gained"] == 1
    assert result["max_relative_logit_shift"] == 4
    assert check_direct(left, left, diagnose=False)["passed"]
