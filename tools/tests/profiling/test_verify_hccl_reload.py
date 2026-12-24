# SPDX-License-Identifier: Apache-2.0
import json
import math
import os
from contextlib import ExitStack
from copy import deepcopy

import pytest

from tools.profiling.stage_qwen3_revision import save_anonymous
from tools.profiling.verify_hccl_reload import check_round, inject_fault, validate_profile


def test_anonymous_revision(tmp_path):
    if not hasattr(os, "memfd_create") or not os.path.exists("/proc/self/fd"):
        pytest.skip("requires Linux anonymous files")
    import torch
    from safetensors.torch import load_file

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.LayerNorm(8)).bfloat16()
    with ExitStack() as stack:
        save_anonymous(model, tmp_path, stack)
        index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
        assert index["metadata"]["total_size"] == sum(p.nbytes for p in model.parameters())
        assert set(index["weight_map"]) == set(model.state_dict())
        for k, t in model.named_parameters():
            path = tmp_path / index["weight_map"][k]
            assert path.is_symlink()
            assert torch.equal(load_file(path)[k], t)
    assert not path.exists()


def test_faults_preserve_wire_size():
    payload = dict(names=["q", "model.layers.0.self_attn.k_proj.weight"], shapes=[[16, 8], [4, 8]])
    original = deepcopy(payload)
    for fault in ("shape", "duplicate"):
        bad = inject_fault(payload, fault)
        assert bad != payload and payload == original
        assert list(map(math.prod, bad["shapes"])) == [128, 32]
    assert inject_fault(payload, "shape")["shapes"][1] == [8, 4]
    assert inject_fault(payload, "duplicate")["names"] == ["q", "q"]
    assert inject_fault(payload, None) == payload


def sample():
    return dict(
        tag="A",
        ranks=[
            dict(rank=i, device=i, rows={"weight": "x", "scale": "s"}, generation=0, incomplete=False, active=False)
            for i in range(2)
        ],
        replays=[{"1": 28}] * 2,
        outputs=[dict(ids=[42], logits=[1.0])],
    )


@pytest.mark.parametrize(
    "field", ["rank", "active", "incomplete", "generation", "weight", "scale", "tag", "replays", "outputs", "missing"]
)
def test_bad_update(field):
    ref = sample()
    got = deepcopy(ref)
    for rank in got["ranks"]:
        rank["generation"] = 2
    check_round(ref, got, 2)
    if field in ("weight", "scale"):
        got["ranks"][1]["rows"][field] = "corrupt"
    elif field in ("tag", "replays", "outputs"):
        got[field] = None
    elif field == "missing":
        got["ranks"].pop()
    else:
        got["ranks"][1][field] = 3
    with pytest.raises(ValueError):
        check_round(ref, got, 2)


@pytest.mark.parametrize(
    "field", ["received", "broadcast", "quantize", "layout", "sync_calls", "sync_ms", "nan", "rank"]
)
def test_profile_coverage(field):
    sample = dict(
        received=4321,
        broadcast=dict(calls=64, ms=3.4),
        quantize=dict(calls=144, ms=2.1),
        layout=dict(calls=144, ms=2.5),
        sync_calls=1,
        sync_ms=0.1,
    )
    profiles = [sample, deepcopy(sample)]
    validate_profile(profiles, 2, 4321)
    if field == "nan":
        profiles[1]["layout"]["ms"] = math.nan
    elif field == "rank":
        profiles.pop()
    elif field in ("received", "sync_calls", "sync_ms"):
        profiles[1][field] = -1
    else:
        profiles[1][field]["calls"] = 0
    with pytest.raises(ValueError):
        validate_profile(profiles, 2, 4321)
