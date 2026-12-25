# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.compare_int8_topologies import check_partitions
from tools.profiling.compare_parallel_load_memory import expected_shapes


def pair(size):
    keys = [k for k, v in expected_shapes("moe", size, False).items() if len(v) == 2]
    keys.extend(f"language_model.model.layers.{i}.mlp.experts.routed_experts.w2_weight" for i in range(40))
    tp = dict(
        cards=list(range(size)),
        ep=False,
        hashes={"config": "hash"},
        audits=[dict(rank=r, projections={k: dict(weight=str(r), scale="a") for k in keys}) for r in range(size)],
    )
    ep = deepcopy(tp)
    ep["ep"] = True
    for rank, a in enumerate(ep["audits"]):
        for k, v in a["projections"].items():
            if k.endswith("w2_weight"):
                v["scale"] = str(rank)
    return tp, ep


@pytest.mark.parametrize("size", [2, 4])
def test_allow_different_ep_scales(size):
    assert check_partitions(*pair(size)) == (190, 80, 40)


@pytest.mark.parametrize("case", ["rank", "hash", "linear", "shared", "expert", "world"])
def test_reject_wrong_pair(case):
    tp, ep = pair(4)
    prefix = "language_model.model.layers.39.mlp."
    if case == "rank":
        ep["audits"].reverse()
    if case == "world":
        ep["audits"].pop()
    if case == "hash":
        tp["hashes"]["config"] = "other"
    if case == "linear":
        ep["audits"][2]["projections"][prefix + "shared_expert.gate_up_proj"]["weight"] = "corrupt"
    if case == "shared":
        for run in [tp, ep]:
            run["audits"][3]["projections"][prefix + "shared_expert.down_proj"]["scale"] = "wrong"
    if case == "expert":
        tp["audits"][1]["projections"][prefix + "experts.routed_experts.w2_weight"]["scale"] = "wrong"
    with pytest.raises(ValueError):
        check_partitions(tp, ep)
