"""CPU checks for the independent cold/hot Qwen3 MXFP8 comparison."""

from copy import deepcopy

import pytest

from tools.profiling.reload_qwen3_mxfp8 import check_match


@pytest.mark.parametrize("field", ["weight", "weight_scale", "ids", "logits"])
def test_compare_detects_revision_drift(field):
    cold = {"rows": {"weight": "abc", "weight_scale": "def"}, "outputs": [{"ids": [1], "logits": [0.25]}]}
    hot = deepcopy(cold)
    check_match(cold, hot)
    if field in hot["rows"]:
        hot["rows"][field] = "changed"
    else:
        hot["outputs"][0][field] = [2]
    with pytest.raises(ValueError, match="cold load"):
        check_match(cold, hot)
