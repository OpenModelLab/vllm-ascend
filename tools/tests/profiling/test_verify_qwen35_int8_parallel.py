# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_qwen35_int8_parallel import compare, validate


def sample(mode):
    ep = mode.startswith("ep")
    size = int(mode[-1])
    n, k = (256 // size, 512) if ep else (256, 512 // size)
    shapes = {
        "gate_up_proj": [n, 2 * k, 2048],
        "down_proj": [n, 2048, k],
        "shared_gate_up_proj": [1024 // size, 2048],
        "shared_down_proj": [2048, 512 // size],
    }
    parts = {name: dict(shape=shape, weight="a" * 64, scale="b" * 64) for name, shape in shapes.items()}
    refs = {mode: [[deepcopy(parts) for _ in range(40)] for _ in range(size)]}
    audits = []
    for rank in range(size):
        ids = list(range(rank * n, (rank + 1) * n)) if ep else list(range(256))
        rows = [
            dict(
                layer=i,
                ids=ids.copy(),
                tp=0 if ep else rank,
                ep=rank if ep else 0,
                tp_size=1 if ep else size,
                ep_size=size if ep else 1,
                use_ep=ep,
                values=deepcopy(parts),
            )
            for i in range(40)
        ]
        audits.append(dict(rank=rank, linear=190, total=100, captured=[1, 2, 3, 4], rows=rows))
    return refs, dict(
        topology=mode,
        cards=list(map(str, range(size))),
        audits=audits,
        stable=[270] * size,
        calls=[{"1": 248} for _ in range(size)],
        text=["Paris", "42", "北京"],
        tokens=[[[5] * 32 for _ in range(4)] for _ in range(2)],
    )


@pytest.mark.parametrize("mode", ["ep2", "tp2", "ep4", "tp4"])
def test_validate(mode):
    refs, run = sample(mode)
    assert len(compare(refs, [run])) == int(mode[-1]) * 40 * 4
    with pytest.raises(ValueError, match="duplicate"):
        compare(refs, [run, run])


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("audits", 1, "rank"), 0),
        (("cards", 1), "0"),
        (("audits", 0, "rows", 39, "ids", 0), 1),
        (("audits", 0, "rows", 39, "tp_size"), 2),
        (("audits", 1, "rows", 8, "values", "down_proj", "scale"), "c" * 64),
        (("audits", 1, "rows", 8, "values", "shared_gate_up_proj", "weight"), "d" * 64),
        (("audits", 1, "rows", 8, "values", "gate_up_proj", "shape"), [256, 1024, 2048]),
        (("audits", 0, "linear"), 189),
        (("calls", 0, "1"), 247),
        (("stable", 0), 269),
        (("tokens", 1, 3, 31), 99),
        (("text", 2), ""),
    ],
)
def test_corrupt_report(path, bad):
    refs, run = sample("ep2")
    obj = run
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = bad
    with pytest.raises(ValueError):
        validate(refs, run)


def test_reject_matching_but_local_only_down_scale():
    refs, run = sample("tp4")
    refs["tp4"][2][3]["down_proj"]["scale"] = "f" * 64
    run["audits"][2]["rows"][3]["values"]["down_proj"]["scale"] = "f" * 64
    with pytest.raises(ValueError, match="split-K"):
        validate(refs, run)


@pytest.mark.parametrize("size", [2, 4])
def test_full_row_reference_shards(size):
    import torch

    from tools.profiling.verify_qwen35_int8_parallel import encode, shard

    w = torch.arange(2 * 8 * 8, dtype=torch.bfloat16).view(2, 8, 8)
    w[0, 0].zero_()
    w[1, 2, -1] = -256
    q, s = encode(w)
    assert not torch.count_nonzero(q[0, 0]) and q[1, 2, -1] == -127
    assert s[1, 2] == torch.tensor(256 / 127, dtype=torch.bfloat16)
    for rank in range(size):
        sl = slice(rank * 4 // size, (rank + 1) * 4 // size)
        a, b = shard(q, s, True, rank, size)
        assert torch.equal(a, torch.cat([q[:, :4][:, sl], q[:, 4:][:, sl]], dim=1))
        assert torch.equal(b, torch.cat([s[:, :4][:, sl], s[:, 4:][:, sl]], dim=1))
        c, d = shard(q, s, False, rank, size)
        assert torch.equal(c, q[:, :, rank * 8 // size : (rank + 1) * 8 // size])
        assert torch.equal(d, s)
    with pytest.raises(ValueError, match="BF16"):
        encode(w.float())
