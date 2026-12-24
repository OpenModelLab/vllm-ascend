# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_qwen3_hif8 import PROJECTIONS, compare


def sample(online):
    rows = {}
    for i in range(36):
        for suffix, (k, parts) in PROJECTIONS.items():
            n = sum(parts.values())
            rows[f"model.layers.{i}.{suffix}"] = dict(
                method="AscendOnlineHiF8LinearMethod" if online else "AscendLinearMethod",
                shape=[k, n],
                dtype="torch.uint8",
                scale_shape=[n],
                scale_dtype="torch.float32",
                weight="w",
                scale="s",
                offset_dtype="torch.bfloat16",
                offset_size=n,
                offset_nonzero=0,
            )
    for key in ("lm_head", "model.embed_tokens"):
        rows[key] = dict(dtype="torch.bfloat16", scale=None)
    tokens = [[i] * 64 for i in range(4)]
    return dict(
        online=online,
        graph=True,
        stable=144,
        fixed=True,
        calls={"4": 378},
        tps=[1.0] * 5,
        text=["Paris", "42", "北京"],
        steps=([[7, 8, 8, 8]] + [[1] * 4] * 63) * 6,
        tokens=tokens,
        repeats=[deepcopy(tokens) for _ in range(5)],
        single=[[[i] * 16, [i] * 16] for i in range(4)],
        audit=dict(rows=rows, total=9444108288, device="A5", graph_mode="FULL_DECODE_ONLY", captured=[1, 2, 4]),
    )


def test_ratio_is_reported_separately():
    on, off = sample(True), sample(False)
    on["tps"] = [0.97, 0.97, 0.97, 1.0, 1.0]
    assert not compare(on, off)["at_least_98pct"]
    on["tps"] = [0.98] * 5
    assert compare(on, off)["at_least_98pct"]


@pytest.mark.parametrize(
    "fault", ["shape", "coverage", "scale", "offset", "repeat", "steps", "calls", "total", "single", "speed"]
)
def test_reject_differences(fault):
    on, off = sample(True), sample(False)
    rows = on["audit"]["rows"]
    row = rows["model.layers.2.mlp.down_proj"]
    if fault == "shape":
        row["shape"].reverse()
    elif fault == "coverage":
        del rows["model.layers.0.self_attn.o_proj"]
    elif fault == "scale":
        row["scale"] = "other"
    elif fault == "offset":
        row["offset_dtype"] = "torch.uint8"
    elif fault == "repeat":
        on["repeats"][1][0][2] = -1
    elif fault == "steps":
        on["steps"][1] = [1, 1]
    elif fault == "calls":
        on["calls"]["4"] = 377
    elif fault == "total":
        on["audit"]["total"] -= 1
    elif fault == "single":
        on["single"][0] = [[7] * 16] * 2
    elif fault == "speed":
        on["tps"][0] = float("nan")
    with pytest.raises(ValueError):
        compare(on, off)
