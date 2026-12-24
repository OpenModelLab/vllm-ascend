# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from tools.profiling.verify_async_mxfp8 import validate


def output(name, version, size):
    return dict(
        name=name,
        tokens=size,
        cached=0,
        input_tokens=244,
        spans=[[version, 0, size]],
        version=version,
        ids="id",
        scores=version[0],
        prompt="same",
    )


def snapshot(tag, generation=0):
    version = f"{tag}-{generation}" if generation else "cold-" + tag
    miss = dict(output("miss", version, 16), scores=tag)
    return dict(
        tag=tag, manifest=tag, scale=tag, version=version, generation=generation, miss=miss, hit=dict(miss, cached=128)
    )


def example():
    cold = dict(card="5", cycles=0, reject=False, rounds=[snapshot("B")], switches=[])
    rounds = [snapshot("A"), snapshot("B", 1), snapshot("A", 2)]
    changes = []
    for i in (1, 2):
        old = rounds[i - 1]["version"]
        new = rounds[i]["version"]
        names = [f"stream-{old}-{k}" for k in (0, 1)]
        failures = ["draining-" + new, "drained-" + new]
        change = dict(
            old=old,
            new=new,
            replays={"2": 94, "1": 1},
            retries=failures,
            in_flight=dict.fromkeys(names, 1),
            at_refusal=dict.fromkeys(names, 3),
            drained=[output(name, old, 96) for name in names],
            update=dict(peak=12, baseline=10, after=10, tensors=399, chunks=11, seconds=0.2),
        )
        if i == 1:
            change.update(fault=dict(tensors=398, rejection="missing 1 tensors"), unpublished=old)
            failures.extend(["partial-failed-" + new, "rejected-" + new])
        failures.extend(["partial-" + new, "published-" + new])
        changes.append(change)
    return dict(card="5", cycles=1, reject=True, rounds=rounds, switches=changes), cold


def test_full_cycle():
    report, cold = example()
    validate(cold)
    validate(report, cold)
    with pytest.raises(ValueError):
        validate(report)
    with pytest.raises(ValueError):
        validate(report, dict(cold, card="1"))


@pytest.mark.parametrize(
    "path,value",
    [
        (("switches", 0, "drained", 1, "spans"), [["cold-A", 0, 40], ["B-1", 40, 96]]),
        (("switches", 1, "drained", 0, "tokens"), 20),
        (("switches", 1, "replays"), {"1": 192}),
        (("switches", 0, "at_refusal", "stream-cold-A-0"), 96),
        (("switches", 0, "in_flight", "stream-cold-A-1"), 0),
        (("switches", 0, "unpublished"), "failed-B-1"),
        (("switches", 0, "retries"), []),
        (("switches", 1, "update", "after"), 11),
        (("switches", 0, "update", "tensors"), 398),
        (("rounds", 1, "hit", "cached"), 0),
        (("rounds", 2, "miss", "cached"), 128),
        (("rounds", 1, "miss", "scores"), "A"),
        (("rounds", 1, "scale"), "A"),
        (("rounds", 1, "generation"), 2),
        (("rounds", 2, "hit", "spans"), [["B-1", 0, 16]]),
    ],
)
def test_reject_incomplete_evidence(path, value):
    report, cold = example()
    item = report
    for k in path[:-1]:
        item = item[k]
    item[path[-1]] = deepcopy(value)
    with pytest.raises(ValueError):
        validate(report, cold)


def test_shutdown_retries_before_success():
    from tools.profiling.verify_async_mxfp8 import ShutdownOnce

    calls = []

    class Backend:
        def shutdown(self, timeout=None):
            calls.append(timeout)
            if len(calls) == 1:
                raise TimeoutError

    class Engine(ShutdownOnce, Backend):
        pass

    engine = Engine()
    with pytest.raises(TimeoutError):
        engine.shutdown(timeout=1)
    engine.shutdown(timeout=30)
    engine.shutdown()
    assert calls == [1, 30]
