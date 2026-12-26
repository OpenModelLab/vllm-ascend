# SPDX-License-Identifier: Apache-2.0
import hashlib

import numpy as np
import pytest

from tools.profiling.compare_joint_int8_fusion import bf16_digest
from tools.profiling.compare_serial_tp2_head import PAIRS, TRIALS, pair_rows, positions, verify_arrays


def serial():
    rank = dict(
        generation_calls=4, graph=True, replays={"1": 1}, parts=[[dict(online=[[i, 5.0]])] for i in range(1, 5)]
    )
    return dict(
        serial=True,
        batches=[[dict(prompt=x * 64, tokens=t)] for x, t in zip("abc", [[1, 2], [3], [4]], strict=True)],
        cards=["0", "1"],
        text=["x", "y", "z"],
        ranks=[rank, dict(rank)],
    )


@pytest.mark.parametrize("case", ["batch", "duplicate", "token", "length", "row", "replay", "serial"])
def test_schedule(case):
    d = serial()
    assert [step for _, step, _ in positions(d)] == [0, 1, 0, 0]
    if case == "batch":
        d["batches"][0].append(d["batches"][0][0])
    elif case == "duplicate":
        d["batches"][0] = d["batches"][1]
    elif case == "token":
        d["batches"][0][0]["tokens"][1] = True
    elif case == "length":
        d["ranks"][0]["generation_calls"] = 5
    elif case == "row":
        d["ranks"][0]["parts"][2].append(3)
    elif case == "replay":
        d["ranks"][0]["replays"] = {"2": 1}
    else:
        d["serial"] = False
    with pytest.raises(ValueError):
        positions(d)


@pytest.mark.parametrize("case", ["hidden", "scores", "width", "order", "tie", "lossy"])
def test_rank_evidence(case):
    x = np.array([[1, 2]], dtype=np.float32)
    y = np.array([[1, 2, 3, 4, 5, 1]], dtype=np.float32)
    top = [[6 + i, i + 1] for i in reversed(range(5))]
    r = dict(
        generation_calls=1,
        span=[6, 12],
        hidden=[bf16_digest(x)],
        local=[hashlib.sha256(y.tobytes()).hexdigest()],
        parts=[[dict(online=top)]],
    )
    verify_arrays(r, x, y, 2, 6)
    if case == "hidden":
        x[0, 0] += 1
    elif case == "scores":
        y[0, 0] += 1
    elif case == "width":
        y = y[:, :-1]
    elif case == "order":
        top.reverse()
    elif case == "tie":
        top[-1][0] = 11
    else:
        x[0, 0] = 1.001
    with pytest.raises(ValueError):
        verify_arrays(r, x, y, 2, 6)


@pytest.mark.parametrize("case", ["prompt", "token", "card", "shape", "text"])
def test_pairing(case):
    data = {tag: serial() for tag in TRIALS}
    obs = {tag: dict(hidden=np.ones((4, 2)), scores=np.ones((4, 6))) for tag in TRIALS}
    obs["int8-graph"]["scores"][1, 4] += 3
    summary, details, returned = pair_rows(data, obs)
    assert returned == summary
    assert len(summary) == 2 * len(PAIRS) and len(details) == 4 * len(summary)
    assert summary[1]["different"] == 1 and summary[1]["max_abs"] == 3
    assert details[5]["step"] == 1 and details[5]["token"] == 2 and details[5]["different"] == 1
    r = data["mxfp8-graph"]
    if case == "prompt":
        r["batches"][0][0]["prompt"] = "d" * 64
    elif case == "token":
        r["batches"][0][0]["tokens"][0] = 7
    elif case == "card":
        r["cards"].reverse()
    elif case == "text":
        r["text"][2] = "q"
    else:
        obs["mxfp8-graph"]["scores"] = np.ones((5, 6))
    with pytest.raises(ValueError):
        pair_rows(data, obs)


def test_after_eos():
    d = serial()
    eos = 151645
    for b in d["batches"]:
        b[0]["tokens"].append(eos)
    ids = [1, 2, eos, 271, 3, eos, 271, 4, eos, 271]
    for r in d["ranks"]:
        r.update(generation_calls=10, replays={"1": 7}, parts=[[dict(online=[[i, 5.0]])] for i in ids])
    assert [t for _, _, t in positions(d)] == [1, 2, eos, None, 3, eos, None, 4, eos, None]
    obs = {tag: dict(hidden=np.ones((10, 2)), scores=np.ones((10, 6))) for tag in TRIALS}
    obs["int8-graph"]["scores"][3, 1] += 1
    all_rows, _, returned = pair_rows(dict.fromkeys(TRIALS, d), obs)
    assert all_rows[1]["different"] == 1 and returned[1]["different"] == 0 and returned[1]["elements"] == 42
    d["ranks"][0]["parts"][4][0]["online"] = [[2, 6.0]]
    with pytest.raises(ValueError, match="predict"):
        positions(d)
    d["ranks"][0]["parts"][4][0]["online"] = [[3, 6.0]]
    d["batches"][0][0]["tokens"][-1] = 7
    d["ranks"][0]["parts"][2][0]["online"] = [[7, 6.0]]
    with pytest.raises(ValueError, match="terminal"):
        positions(d)
