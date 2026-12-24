# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.profiling.verify_online_lm_head import validate_gather


def make_ranks():
    ranks = []
    for i in range(2):
        ranks.append(
            dict(
                rank=i,
                name="lm_head",
                graph=True,
                replays={"1": 2},
                scheme="mxfp8",
                vocab=7,
                partition=4,
                span=[[0, 4], [4, 7]][i],
                generation_calls=2,
                generation_rows=3,
                generation_logits=(4 - i) * 3,
                offline_max_error=0,
                hidden=["x", "y"],
                local=[["a", "c"], ["b", "d"]][i],
                gathered=[["a", "b"], ["c", "d"]],
            )
        )
    return ranks


def test_gather_and_all_gather():
    ranks = make_ranks()
    assert validate_gather(ranks[::-1]) == 21
    ranks[1]["gathered"] = [None, None]
    assert validate_gather(ranks) == 21
    ranks[0]["gathered"] = [None, None]
    with pytest.raises(ValueError, match="incorrect TP gather"):
        validate_gather(ranks)


@pytest.mark.parametrize(
    "key,value",
    [
        ("rank", 0),
        ("span", [3, 7]),
        ("partition", 3),
        ("generation_logits", 12),
        ("hidden", ["x", "z"]),
        ("graph", False),
        ("replays", {}),
        ("offline_max_error", 0.01),
        ("local", ["b", "c"]),
        ("gathered", [["b", "a"], ["c", "d"]]),
        ("scheme", "int8"),
        ("generation_calls", 3),
    ],
)
def test_bad_shard(key, value):
    ranks = make_ranks()
    ranks[1][key] = value
    with pytest.raises(ValueError):
        validate_gather(ranks)


def test_hidden_digest_tracks_layout_and_row_order():
    import torch

    from tools.profiling.verify_online_lm_head import fingerprint

    x = torch.arange(30).reshape(3, 10).bfloat16()[:, 2:6]
    assert fingerprint(x) == fingerprint(x.contiguous())
    assert fingerprint(x) != fingerprint(x.flip(0))
