# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from tools.profiling import diagnose_mxfp8_schedule as study


def sample(fixed, traced):
    row = dict(
        fixed=fixed, traced=traced, token_digest="digest", elapsed=5 if traced else 1, ttft_ms=[80] * 8, tpot_ms=[5] * 8
    )
    if traced:
        if fixed:
            steps = [[128] * 8] + [[1] * 8] * 63
            calls = {"8": 63}
        else:
            steps = [[128] * 4, [1] * 4 + [128] * 4] + [[1] * 8] * 62 + [[1] * 4]
            calls = {"8": 62, "4": 1}
        row.update(steps=[steps, steps], calls=[calls, calls])
    return row


def report(source):
    samples = [sample(f, t) for t in (False, True) for f in (False, True, True, False)]
    return dict(
        source=source,
        mode="graph",
        tp=2,
        bench=[{}, dict(elapsed=[1, 1], token_digest="digest")],
        schedule=dict(samples=samples, cpus=[1, 2], workers=[[1, 2], [1, 2]]),
    )


def test_two_prefills_and_exclusion_of_probes(monkeypatch):
    monkeypatch.setattr(study, "compare", lambda a, b: dict(different_layers=[], equal_sequences=60, max_logit_delta=0))
    offline = report("offline")
    online = report("online")
    result = study.compare_schedules(offline, online)
    assert result["default"]["online"] == dict(tps=512, prefill=[[4, 4], [4, 4]])
    assert result["fixed"]["offline"] == dict(tps=512, prefill=[[8], [8]])
    assert result["fixed"]["ratio"] == 1
    online["schedule"]["cpus"] = [0]
    with pytest.raises(ValueError, match="affinity mismatch"):
        study.compare_schedules(offline, online)


@pytest.mark.parametrize(
    "fault",
    [
        "rank",
        "step",
        "incomplete",
        "replay",
        "split",
        "worker",
        "metrics",
        "order",
        "digest",
        "instrumentation",
        "short",
    ],
)
def test_reject_inconsistent_trials(fault):
    run = report("online")
    rows = run["schedule"]["samples"]
    fixed = rows[5]
    if fault == "rank":
        fixed["steps"].pop()
    elif fault == "step":
        fixed["steps"][0][1][0] = 2
    elif fault == "incomplete":
        fixed["steps"][0].pop()
    elif fault == "replay":
        fixed["calls"][0]["8"] = 62
    elif fault == "split":
        rows[5] = dict(rows[4], fixed=True)
    elif fault == "worker":
        run["schedule"]["workers"][1] = [1]
    elif fault == "metrics":
        rows[0]["ttft_ms"][1] = float("nan")
    elif fault == "order":
        rows[2]["fixed"] = False
    elif fault == "digest":
        rows[1]["token_digest"] = "wrong"
    elif fault == "instrumentation":
        rows[0]["steps"] = []
    elif fault == "short":
        rows.pop()
    with pytest.raises(ValueError):
        study.validate(run)


def test_failed_enqueue_restores_scheduler_and_both_probes():
    events = []

    def failed(*args, **kwargs):
        raise RuntimeError("failed enqueue")

    core = SimpleNamespace(call_utility=lambda name, *args: events.append(name))
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core), enqueue=failed, collective_rpc=events.append)
    with pytest.raises(RuntimeError, match="failed enqueue"):
        study.trial(llm, [], None, True, True)
    assert events == [
        "start_batch_trace",
        "mx_trace_start",
        "pause_scheduler",
        "resume_scheduler",
        "mx_trace_stop",
        "finish_batch_trace",
    ]


def test_completion_order_does_not_change_digest():
    prompts = [dict(prompt_token_ids=[i] * 128) for i in range(8)]
    metrics = SimpleNamespace(first_token_latency=0.1, last_token_ts=2.0, first_token_ts=1.0)
    results = [
        SimpleNamespace(
            prompt_token_ids=p["prompt_token_ids"], outputs=[SimpleNamespace(token_ids=[i] * 64)], metrics=metrics
        )
        for i, p in enumerate(prompts)
    ]
    llm = SimpleNamespace(generate=lambda *args, **kwargs: results)
    first = study.trial(llm, prompts, None, False, False)
    results.reverse()
    assert study.trial(llm, prompts, None, False, False)["token_digest"] == first["token_digest"]
    results[-1] = results[0]
    with pytest.raises(ValueError, match="duplicate"):
        study.trial(llm, prompts, None, False, False)


def test_continuous_split_mixed_and_full_batches():
    steps = sample(False, True)["steps"][0] + sample(True, True)["steps"][0]
    events = [(i, len(s)) for i, s in enumerate(steps) if 128 not in s]
    batches = study.split_stream([steps, steps], [events, events], 2)
    assert batches[0][1] == {8: 62, 4: 1}
    assert batches[1][1] == {8: 63}


@pytest.mark.parametrize("fault", ["duplicate", "missing", "mixed", "size", "short", "rank", "boundary"])
def test_continuous_rejects_bad_boundaries_and_replays(fault):
    steps = sample(True, True)["steps"][0]
    events = [(i, 8) for i in range(1, 64)]
    if fault == "duplicate":
        events.append(events[1])
    if fault == "missing":
        events.clear()
    if fault == "mixed":
        events.append((0, 8))
    if fault == "size":
        events[1] = (2, 4)
    if fault == "short":
        steps.pop()
        events.pop()
    if fault == "boundary":
        steps[-1].append(1)
    with pytest.raises(ValueError):
        study.split_stream([steps, steps], [events, events if fault != "rank" else []], 1)
