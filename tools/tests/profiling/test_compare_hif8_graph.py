# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_hif8_graph import compare


def sample(mode="sparse"):
    sizes = [1, 2, 4] if mode == "sparse" else [1, 2, 3, 4]
    return dict(
        mode=mode,
        card="7",
        model="test",
        sizes=sizes,
        text=["Paris", "42", "北京"],
        audit=dict(total=35894659456, linear=190, rows=[{}] * 80, graph_mode="FULL_DECODE_ONLY"),
        trials=[
            dict(
                round=i,
                warmup=i < 2,
                size=b,
                steps=[[12] * b] + [[1] * b] * 63,
                tokens=[[1] * 64 for _ in range(b)],
                calls={str(b): 63} if b in sizes else {},
                seconds=1,
                tps=b * 64,
            )
            for i in range(10)
            for b in (3, 4)
        ],
    )


def test_matched_and_different_tokens():
    x, y = sample(), sample("exact")
    y["trials"][-2]["tokens"][0][2] = 2
    rows = compare([x, y])
    assert [r["replays"] for r in rows] == [0, 504, 504, 504]
    assert rows[1]["matched_tokens"] == 1919 and rows[1]["stable_rounds"] == 9


def test_compare_serialized_to_online():
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    runs = [sample("exact"), sample("exact")]
    for offline, run in enumerate(runs):
        run["offline"] = bool(offline)
        run["audit"]["rows"] = {}
        for k, shape in expected_shapes().items():
            if k.endswith(".weight"):
                name = "AscendLinearMethod" if offline else "AscendOnlineHiF8LinearMethod"
            else:
                name = "AscendFusedMoEMethod" if offline else "AscendOnlineHiF8MoEMethod"
            run["audit"]["rows"][k] = dict(
                method=name,
                weight="a" * 64,
                scale="b" * 64,
                shape=shape,
                scale_shape=shape[:-2] + shape[-1:],
                dtype="torch.uint8",
                scale_dtype="torch.float32",
            )
    assert len(compare(runs)) == 4
    with pytest.raises(ValueError, match="mix"):
        compare([runs[0], sample()])
    row = next(iter(runs[1]["audit"]["rows"].values()))
    row["scale"] = "f" * 64
    with pytest.raises(ValueError, match="scale mismatch"):
        compare(runs)
    row["scale_shape"] = [1]
    with pytest.raises(ValueError, match="invalid HiFloat8"):
        compare(runs)


@pytest.mark.parametrize(
    "key,value",
    [
        ("seconds", 0),
        ("seconds", float("nan")),
        ("calls", {"4": 63}),
        ("warmup", False),
        ("tps", 42),
        ("tokens", [[1] * 64]),
        ("steps", [[1] * 3] * 64),
        ("round", 1),
    ],
)
def test_reject_bad_samples(key, value):
    x = sample()
    x["trials"][0][key] = value
    with pytest.raises(ValueError):
        compare([x])


def test_reject_device_or_schedule_change():
    x = sample()
    y = deepcopy(x)
    y["card"] = "1"
    with pytest.raises(ValueError, match="device"):
        compare([x, y])
    y["card"] = "7"
    for trial in y["trials"]:
        trial["steps"][0][0] = 5
    with pytest.raises(ValueError, match="prefill"):
        compare([x, y])
