"""CPU checks for the independent cold/hot Qwen3 MXFP8 comparison."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.profiling.reload_qwen3_mxfp8 import ReloadAudit, check_match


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


def test_interruption_requires_quarantine_and_no_generation_change():
    pytest.importorskip("torch")
    worker = ReloadAudit()
    worker._online_reload = SimpleNamespace(generation=2)
    worker._weight_update_active = False
    worker._incomplete_weight_updates = {False}

    def reject(info):
        assert info["tensor_sizes"] == [7]
        raise ValueError("metadata says 7 bytes but requires 8 bytes")

    worker.update_weights = reject
    meta = {"tensor_sizes": [8]}
    assert "7 bytes" in worker.receive_packed_bytes(deepcopy(meta), {}, True)
    worker._incomplete_weight_updates.clear()
    with pytest.raises(ValueError, match="metadata says"):
        worker.receive_packed_bytes(deepcopy(meta), {}, True)
    worker._incomplete_weight_updates.add(False)

    def publish_bad_revision(info):
        worker._online_reload.generation += 1
        reject(info)

    worker.update_weights = publish_bad_revision
    with pytest.raises(RuntimeError, match="published"):
        worker.receive_packed_bytes(deepcopy(meta), {}, True)
