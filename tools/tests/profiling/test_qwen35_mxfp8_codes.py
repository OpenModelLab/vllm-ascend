# SPDX-License-Identifier: Apache-2.0
"""Negative tests for the TP1 scale-code investigation."""

import pytest

from tools.profiling.compare_qwen35_mxfp8_codes import compare_codes, source_manifest


def row():
    return dict(
        weight="1" * 64,
        scale="2" * 64,
        zero_mask="3" * 64,
        unmasked_values="4" * 64,
        numel=64,
        zero_groups=1,
        codes={"0": 17, "128": 15},
        src_zero=0,
        src_min_abs_bits=469,
        src_max_abs_bits=469,
    )


def test_same_masked_result_keeps_raw_difference():
    a = row()
    b = dict(a, weight="5" * 64, codes={"85": 17, "213": 15})
    [diff] = compare_codes({"x": a}, {"x": b})
    assert diff["different"] and diff["first_signed_zeros"] == 32 and not diff["second_signed_zeros"]
    assert 0 < diff["max_source_abs"] < 1e-35


@pytest.mark.parametrize(
    "field,value",
    [
        ("scale", "1" * 64),
        ("zero_mask", "5" * 64),
        ("unmasked_values", "6" * 64),
        ("codes", {"128": 31}),
        ("codes", {"777": 32}),
        ("codes", {"0": 33, "128": -1}),
        ("src_zero", 1),
        ("zero_groups", 2),
    ],
)
def test_reject_unexplained_difference(field, value):
    with pytest.raises(ValueError):
        compare_codes({"x": row()}, {"x": {**row(), field: value}})


def test_all_original_shards_required():
    text = "".join(f"{'0' * 64}  model.safetensors-{i:05d}-of-00014.safetensors\n" for i in range(1, 15))
    assert len(source_manifest(text)) == 14
    with pytest.raises(ValueError):
        source_manifest(text + text)
    with pytest.raises(ValueError):
        source_manifest(text.splitlines()[0])
