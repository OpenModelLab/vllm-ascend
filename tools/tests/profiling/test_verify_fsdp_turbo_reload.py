# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.verify_fsdp_turbo_reload import COUNT, FULL_BYTES, validate


def snapshot(tag, version, eager):
    rows = {f"{i}.weight_scale": tag for i in range(144)}
    rows.update({f"{i}.weight": tag for i in range(291)})
    worker = dict(
        rank=0,
        rows=rows,
        generation=version,
        active=False,
        incomplete=False,
        graph_mode="NONE" if eager else "FULL_DECODE_ONLY",
    )
    outputs = [dict(ids=[1 if tag == "A" else 2] * 8, logits=[1.0] * 8) for _ in range(4)]
    return dict(
        tag=tag,
        outputs=outputs,
        ranks=[worker],
        replays=[{} if eager else {"1": 28}],
        published=f"revision-{version}",
        metadata_count=COUNT if version == 1 else 0,
        before=[123],
        memory=[dict(peak=456, after=123)],
    )


def example(eager=False):
    trainers = []
    for rank in range(2):
        step = dict(rank=rank, params=COUNT, local_bytes=FULL_BYTES // 2, loss=0.2, norm=1.5, changed=81)
        tx = [
            dict(rank=rank, version=v, tag=t, tensors=COUNT, nbytes=FULL_BYTES, seconds=0.8)
            for v, t in enumerate("BA", 1)
        ]
        trainers.append(dict(training=step, transfers=tx))
    return dict(
        reject=False,
        trainers=trainers,
        cards=["0", "4", "5"],
        tp=1,
        eager=eager,
        cycles=1,
        cold=snapshot("B", 0, eager),
        rounds=[snapshot(t, v, eager) for v, t in enumerate("ABA")],
    )


@pytest.mark.parametrize("eager", [True, False])
def test_two_trainer_shards(eager):
    validate(example(eager))


@pytest.mark.parametrize(
    "path,value",
    [
        (("cards", 2), "4"),
        (("trainers", 1, "training", "changed"), 0),
        (("trainers", 0, "training", "local_bytes"), FULL_BYTES),
        (("trainers", 0, "training", "loss"), float("inf")),
        (("trainers", 1, "transfers", 0, "tensors"), COUNT - 1),
        (("trainers", 1, "transfers", 1, "nbytes"), FULL_BYTES // 2),
        (("trainers", 0, "transfers", 1, "version"), 1),
        (("trainers", 1, "transfers"), []),
        (("rounds", 1, "metadata_count"), 0),
        (("rounds", 2, "published"), "revision-1"),
        (("rounds", 2, "memory", 0, "after"), 124),
        (("rounds", 1, "ranks", 0, "rows", "1.weight_scale"), "A"),
        (("rounds", 2, "outputs", 0, "ids", 2), 2),
        (("rounds", 1, "replays"), [{}]),
        (("rounds", 0, "ranks", 0, "generation"), 1),
        (("cold", "ranks", 0, "graph_mode"), "NONE"),
        (("cold", "outputs", 2, "logits", 1), float("nan")),
    ],
)
def test_incomplete_or_mixed_version(path, value):
    data = example()
    node = data
    for field in path[:-1]:
        node = node[field]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        validate(data)


def test_reference_must_change_scale():
    data = example()
    rows = deepcopy(data["rounds"][0]["ranks"][0]["rows"])
    data["cold"]["ranks"][0]["rows"] = rows
    data["rounds"][1]["ranks"][0]["rows"] = rows
    with pytest.raises(ValueError, match="scale"):
        validate(data)


def test_partial_update_must_block_and_retry_full_metadata():
    data = example()
    data["reject"] = True
    for trainer in data["trainers"]:
        trainer["partial_count"] = COUNT - 1
    error = dict(rank=0, blocked=True, generation=1, reason="missing 1 tensors including lm_head.weight")
    data["trainers"][0]["rejection"] = dict(previous="revision-1", errors=[error])
    with pytest.raises(ValueError, match="metadata"):
        validate(data)
    data["rounds"][2]["metadata_count"] = COUNT
    validate(data)
    error["blocked"] = False
    with pytest.raises(ValueError, match="isolated"):
        validate(data)


def test_growth_between_rounds_is_an_error():
    data = example()
    data["rounds"][2]["before"][0] = 131
    data["rounds"][2]["memory"][0]["after"] = 131
    with pytest.raises(ValueError, match="drift"):
        validate(data)


def test_unlabelled_partial_attempt_is_not_a_clean_run():
    data = example()
    data.pop("reject")
    validate(data)
    data["trainers"][1]["partial_count"] = COUNT - 1
    with pytest.raises(ValueError, match="unexpected fault"):
        validate(data)
