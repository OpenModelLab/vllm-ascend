# SPDX-License-Identifier: Apache-2.0
import pytest

from tools.profiling.verify_async_train import check_devices, digest, round_timing, validate


def snapshot(step, generation):
    version = f"policy-{step}"
    ranks = [
        dict(rank=i, count=435, scales=144, generation=generation, manifest=f"w{i}-{step}", scale=f"s{i}-{step}")
        for i in range(2)
    ]
    probe = dict(
        version=version,
        tokens=16,
        spans=[[version, 0, 16]],
        prompt="same",
        scores=str(step),
        input_tokens=244,
        ids="same",
        cached=0,
    )
    return dict(
        tag=step,
        generation=generation,
        version=version,
        ranks=ranks,
        miss=probe,
        hit=dict(probe, cached=128),
        scale=digest([r["scale"] for r in ranks]),
        manifest=digest([r["manifest"] for r in ranks]),
    )


def example():
    changes = []
    for i in (1, 2, 3):
        old, new = f"policy-{i - 1}", f"policy-{i}"
        names = [f"stream-{old}-{k}" for k in (0, 1)]
        changes.append(
            dict(
                old=old,
                new=new,
                trace_ranks=2,
                replays={"2": 94},
                in_flight=dict.fromkeys(names, 1),
                at_refusal=dict.fromkeys(names, 3),
                drained=[dict(name=name, version=old, tokens=96, spans=[[old, 0, 96]]) for name in names],
                training=dict(
                    step=i,
                    temperature=2.0,
                    loss=0.3,
                    norm=1.1,
                    samples=[dict(action=k, reward=1, spans=[[old, 0, 1]], ids=[i, k]) for k in (0, 1)],
                ),
                retries=["draining-" + new, "drained-" + new, "received-" + new, "published-" + new],
                update=dict(
                    tensors=399,
                    nbytes=16_381_470_720,
                    metadata=399 if i < 3 else 0,
                    before=[12, 12],
                    memory=[dict(after=12, peak=14) for _ in (0, 1)],
                    seconds=1,
                ),
                window=3,
                drain_window=0.5,
            )
        )
        if i == 2:
            errors = [
                dict(rank=k, generation=1, blocked=True, reason="missing 1 tensors including lm_head.weight")
                for k in range(2)
            ]
            changes[-1].update(fault=dict(tensors=398, errors=errors), unpublished=old)
            changes[-1]["retries"][2:2] = ["received-failed-" + new, "failed-" + new]
    return dict(
        steps=3,
        cards=["0", "1", "3"],
        changes=changes,
        rounds=[snapshot(i, i) for i in range(4)],
        cold=[dict(cards=["0", "1"], result=snapshot(i, 0)) for i in (1, 2, 3)],
    )


def test_three_different_policies():
    validate(example())


@pytest.mark.parametrize(
    "path,value",
    [
        (("steps",), 2),
        (("changes", 1, "training", "temperature"), 1.0),
        (("changes", 0, "update", "nbytes"), 12),
        (("cards",), ["0", "1", "1"]),
        (("cold", 0, "cards"), ["1", "0"]),
        (("cold", 2, "result", "generation"), 3),
        (("cold", 0, "result", "ranks", 1, "manifest"), "different"),
        (("rounds", 2, "ranks", 1, "generation"), 1),
        (("rounds", 3, "ranks", 1, "scales"), 143),
        (("rounds", 1, "miss", "cached"), 128),
        (("rounds", 2, "hit", "scores"), "invalid"),
        (("changes", 1, "training", "samples", 0, "spans"), [["policy-0", 0, 1]]),
        (("changes", 2, "training", "samples", 0, "reward"), -1),
        (("changes", 0, "training", "norm"), 0),
        (("changes", 1, "training", "loss"), float("nan")),
        (("changes", 1, "unpublished"), "policy-2"),
        (("changes", 1, "fault", "errors", 1, "blocked"), False),
        (("changes", 1, "fault", "errors", 1, "reason"), "missing 1 tensors including another.weight"),
        (("changes", 2, "retries"), []),
        (("changes", 0, "trace_ranks"), 1),
        (("changes", 2, "update", "metadata"), 399),
        (("changes", 2, "update", "memory", 1, "after"), 13),
        (("changes", 2, "drained", 0, "spans"), [["policy-2", 0, 30], ["policy-3", 30, 96]]),
    ],
)
def test_invalid_chain(path, value):
    data = example()
    t = data
    for key in path[:-1]:
        t = t[key]
    t[path[-1]] = value
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("key", ["scores", "scale", "manifest"])
def test_internally_consistent_stale_data(key):
    data = example()
    for s in (data["rounds"][3], data["cold"][2]["result"]):
        if key == "scores":
            s["miss"]["scores"] = s["hit"]["scores"] = "1"
        else:
            s["ranks"][1][key] = data["rounds"][1]["ranks"][1][key]
            s[key] = digest([r[key] for r in s["ranks"]])
    if key == "manifest":
        # A plausible but wrong rank in the hot record must fail against the independent run.
        data["cold"][2]["result"] = snapshot(3, 0)
    with pytest.raises(ValueError):
        validate(data)


def test_device_order():
    assert check_devices("2,4,7", False) == ["2", "4", "7"]
    assert check_devices("2,4", True) == ["2", "4"]
    for bad in ("4,5,2", "0,0,3", "-1,0,1", "1,2"):
        with pytest.raises(ValueError):
            check_devices(bad, False)


def profiled():
    data = example()
    data["profile"] = True
    for row in data["changes"]:
        row["profiles"] = [
            dict(
                received=row["update"]["nbytes"],
                broadcast={"calls": 120, "ms": 7.0},
                quantize={"calls": 144, "ms": 2.0},
                layout={"calls": 144, "ms": 1.0},
                sync_calls=1,
                sync_ms=8.0,
            )
            for _ in (0, 1)
        ]
        clock = dict(begin=0.0, sampled=0.2, streams=2.0, pause=2.1, drained=2.4, resumed=4.6)
        row["timing"] = round_timing(clock, 0.7)
    return data


def test_profiled_steps():
    report = profiled()
    validate(report)
    t = report["changes"][0]["timing"]
    assert t["staging"] == pytest.approx(1.1)
    assert t["pause"] == pytest.approx(2.5)
    assert t["drain"] == pytest.approx(0.3)
    assert t["paused_after_drain"] == pytest.approx(2.2)
    assert t["total"] == pytest.approx(4.6)


@pytest.mark.parametrize(
    "path,value",
    [
        (("profiles",), []),
        (("profiles", 1, "quantize", "calls"), 143),
        (("profiles", 0, "layout", "calls"), 0),
        (("profiles", 1, "received"), 16_381_470_719),
        (("profiles", 0, "broadcast", "ms"), float("nan")),
        (("timing", "actions"), -1),
        (("timing", "pause"), 0.3),
        (("timing", "total"), 4.1),
        (("window",), 2.3),
        (("drain_window",), 0.2),
        (("update", "seconds"), 2.4),
    ],
)
def test_profile_rejects_inconsistent_measurements(path, value):
    data = profiled()
    item = data["changes"][1]
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(ValueError):
        validate(data)
