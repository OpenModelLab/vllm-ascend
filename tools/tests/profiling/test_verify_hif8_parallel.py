# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_hif8_parallel import compare, validate


def sample(ep):
    audits = []
    n, k = (128, 512) if ep else (256, 256)
    for rank in range(2):
        rows = []
        for i in range(40):
            row = dict(
                layer=i,
                ids=list(range(rank, 256, 2)) if ep else list(range(256)),
                use_ep=ep,
                tp=0 if ep else rank,
                ep=rank if ep else 0,
            )
            for key, shape in (("w13_weight", [n, 2048, 2 * k]), ("w2_weight", [n, k, 2048])):
                row[key] = dict(shape=shape, scale_shape=[n, shape[-1]], weight="a" * 64, scale="b" * 64, checked=n)
            rows.append(row)
        audits.append(dict(rank=rank, linear=190, graph_mode="FULL_DECODE_ONLY", captured=[1, 2, 3, 4], rows=rows))
    return dict(
        ep=ep,
        cards="0,5",
        audits=audits,
        stable=[80, 80],
        calls=[{"1": 248}, {"1": 248}],
        text=["Paris", "42", "北京"],
        tokens=[[[5] * 32 for _ in range(4)] for _ in range(2)],
    )


def test_modes_and_output_differences():
    tp, ep = sample(False), sample(True)
    ep["tokens"][0][0][31] = 7
    result = compare(tp, ep)
    assert [r["checked"] for r in result["runs"]] == [40960, 20480]
    assert not result["runs"][1]["stable_tokens"]
    assert result["matching_positions"] == [31, 32, 32, 32]
    ep["cards"] = "0,7"
    with pytest.raises(ValueError, match="same pair"):
        compare(tp, ep)


@pytest.mark.parametrize("ep", [True, False])
def test_bad_shards(ep):
    ref = sample(ep)
    for key, value in [
        ("calls", [{"1": 247}] * 2),
        ("stable", [80, 79]),
        ("cards", "0,0"),
        ("tokens", []),
        ("audits", ref["audits"][:1]),
    ]:
        with pytest.raises(ValueError):
            validate(dict(ref, **{key: value}))
    for field, value in [("shape", []), ("scale_shape", []), ("checked", 0), ("weight", "")]:
        bad = deepcopy(ref)
        bad["audits"][1]["rows"][39]["w13_weight"][field] = value
        with pytest.raises(ValueError, match="projection"):
            validate(bad)
    row = ref["audits"][1]["rows"][0]
    if ep:
        row["ids"][0] = 0
    else:
        row["w2_weight"]["scale"] = "d" * 64
    with pytest.raises(ValueError, match="global expert|full-K"):
        validate(ref)
