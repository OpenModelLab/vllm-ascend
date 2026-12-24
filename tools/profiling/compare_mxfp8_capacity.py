# SPDX-License-Identifier: Apache-2.0
"""Find the smallest working TP size separately for online and offline MXFP8."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from tools.profiling.compare_parallel_load_memory import check_projections, expected_shapes
from tools.profiling.probe_mxfp8_capacity import GRAPH_MODE, GRAPH_SIZES, LENGTH, check_cards, rejection, service


def check_replays(out, tp, fixed):
    """Every controlled decode must replay on every rank, independent of warmup."""
    schedule = [(n, 32) for n in GRAPH_SIZES] + [(1, LENGTH - 4)]
    trials = out.get("graph_trials", [])
    if [(r["batch"], r["prompt_length"]) for r in trials] != schedule:
        raise ValueError("Wrong graph request schedule")
    for audit in out["audits"]:
        if sorted(audit.get("captured", [])) != list(GRAPH_SIZES):
            raise ValueError("Missing or unexpected ACL Graph capture")
    for r in trials:
        batch = r["batch"]
        if (
            len(r["tokens"]) != batch
            or r["finish"] != ["length"] * batch
            or any(len(ids) != 4 or any(type(i) is not int or i < 0 for i in ids) for ids in r["tokens"])
        ):
            raise ValueError("Incomplete graph decode")
        calls = r["replays"]
        if len(calls) != tp or any(c != calls[0] for c in calls):
            raise ValueError("Missing or inconsistent per-rank graph counters")
        counts = calls[0]
        # With continuous admission, a prefill can mix with decode and each
        # request can finish on a different step. Count actual calls, not
        # nominal decode iterations. The 4-token graph can pad 3 live tokens.
        if (
            str(batch) not in counts
            or any(
                k not in {str(n) for n in GRAPH_SIZES if n <= batch} or type(v) is not int or v <= 0
                for k, v in counts.items()
            )
            or sum(counts.values()) < 3
            or sum({"1": 1, "2": 2, "4": 3}[k] * v for k, v in counts.items()) > 3 * batch
        ):
            raise ValueError("Missing requested ACL Graph replay or incomplete decode")
        if fixed:
            if counts != {str(batch): 3} or len(r.get("steps", [])) != tp:
                raise ValueError("Expected all three full-batch replays")
            for steps in r["steps"]:
                if steps != r["steps"][0] or steps[-3:] != [[1] * batch] * 3:
                    raise ValueError("Incorrect per-rank decode schedule")
                prefill = steps[:-3]
                if r["prompt_length"] == 32:
                    if prefill != [[32] * batch]:
                        raise ValueError("Split prefill in fixed-batch trial")
                elif (
                    any(len(step) != 1 or not 0 < step[0] <= 2048 for step in prefill)
                    or sum(step[0] for step in prefill) != LENGTH - 4
                ):
                    raise ValueError("Incomplete long prefill")
        elif "steps" in r:
            raise ValueError("Unexpected fixed-batch trace")


def graph_metrics(row, rank):
    if row["service"]["enforce_eager"]:
        return {}
    trials = row["output"]["graph_trials"] if row["output"] else []
    counts = [r["replays"][rank][str(r["batch"])] for r in trials]
    return dict(
        graph_mode=GRAPH_MODE,
        fixed_batch=row.get("fixed_batch", False),
        full_batches=all(t["replays"][rank] == {str(t["batch"]): 3} for t in trials) if trials else None,
        actual_replays=sum(sum(t["replays"][rank].values()) for t in trials) if trials else None,
        **dict(zip(("replay_b1", "replay_b2", "replay_b4", "replay_32k"), counts or [None] * 4, strict=True)),
        b2_as_b1=trials[1]["replays"][rank].get("1", 0) if trials else None,
        b4_as_b1=trials[2]["replays"][rank].get("1", 0) if trials else None,
        b4_as_b2=trials[2]["replays"][rank].get("2", 0) if trials else None,
    )


def validate(row):
    kind, mode, profile = row["kind"], row["mode"], row["profile"]
    cards = row["cards"]
    tp = len(cards)
    check_cards(cards)
    if mode not in ("online", "offline") or len(row["plans"]) != tp:
        raise ValueError("Unexpected cards, rank count or mode")
    graph = row["service"]["enforce_eager"] is False
    fixed = row.get("fixed_batch", False)
    if type(fixed) is not bool or fixed and not graph:
        raise ValueError("Expected fixed batches only with graph mode")
    config = service(kind, profile, graph)
    if row["service"] != config:
        raise ValueError("Inconsistent service parameters")
    hashes = row["hashes"]
    if set(hashes) != {"config.json", "model.safetensors.index.json", "tokenizer.json"} or not all(
        re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()
    ):
        raise ValueError("Missing metadata fingerprints")
    shapes = expected_shapes(kind, tp, False)
    converted = {name for name, shape in shapes.items() if len(shape) == 2} if mode == "online" else set()
    for rank, p in enumerate(row["plans"]):
        if (p["rank"], p["device"], p["world"]) != (rank, rank, tp):
            raise ValueError("Wrong rank or device")
        if (p["max_len"], p["max_seqs"], p["max_batch"], p["eager"], p["prefix_cache"], p["utilization"]) != (
            LENGTH,
            4,
            2048,
            not graph,
            False,
            config["gpu_memory_utilization"],
        ):
            raise ValueError("Worker service parameters differ")
        if p.get("graph_mode") != (GRAPH_MODE if graph else None):
            raise ValueError("Unexpected worker graph mode")
        if p["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader") or sorted(
            p["converted"]
        ) != sorted(converted):
            raise ValueError("Wrong loader or online coverage")
        budget = p["budget_bytes"]
        a = p["after"]
        if not (
            0 < budget <= p["free_bytes"] <= p["total_bytes"]
            and budget == int(p["total_bytes"] * p["utilization"])
            and -p["total_bytes"] <= p["kv_bytes"] < budget
            and 0 < p["load_seconds"] < math.inf
            and 0
            <= p["before"]["allocated"]
            < a["allocated"]
            <= a["peak_allocated"]
            <= a["peak_reserved"]
            <= p["total_bytes"]
        ):
            raise ValueError("Invalid memory plan")
    available = min(p["kv_bytes"] for p in row["plans"])
    out = row["output"]
    if row["status"] != "ready":
        if (
            out is not None
            or tp != 1
            or not row["reason"]
            or rejection(row["reason"], row["code"]) != (row["status"], row["reason"])
        ):
            raise ValueError("Unverified capacity rejection")
        # vLLM checks admission after withholding one null block. The dense
        # TP1 cache has 36 layers, 8 KV heads, K and V, BF16, 128 tokens/block.
        # The limited MoE case must exhaust its budget before any block fits.
        usable = available - 128 * 36 * 8 * 128 * 2 * 2 if kind == "dense" else available
        if (usable <= 0) != (row["status"] == "no_blocks"):
            raise ValueError("KV rejection contradicts worker budget")
        if row["status"] == "short_cache":
            needed, reported = [float(v) for v in re.findall(r"([\d.]+) GiB", row["reason"])]
            if kind != "dense" or needed != 4.5 or needed <= reported or round(usable / 2**30, 2) != reported:
                raise ValueError("KV diagnostic differs from worker budget")
        return
    if available <= 0 or row["reason"] is not None or row["code"] != 0 or not out:
        raise ValueError("Missing successful startup")
    if (
        out["long_input"] != LENGTH - 1
        or len(out["long_tokens"]) != 1
        or out["finish"] != "length"
        or out["text"] != "42"
        or not out["short_tokens"]
        or not out["short_input"]
        or any(type(t) is not int or t < 0 for t in out["short_tokens"] + out["long_tokens"] + out["short_input"])
    ):
        raise ValueError("Missing short or full length generation")
    if len(out["audits"]) != tp:
        raise ValueError("Incomplete target audit")
    for rank, audit in enumerate(out["audits"]):
        if audit["rank"] != rank:
            raise ValueError("Target rank mismatch")
        check_projections(audit, shapes)
    if graph:
        check_replays(out, tp, fixed)
    elif "graph_trials" in out or any("captured" in r for r in out["audits"]):
        raise ValueError("Unexpected graph evidence for Eager")


def numerical_output(out):
    # Schedules may vary. Compare all input IDs, outputs and projections while
    # retaining separate replay evidence for both independently validated runs.
    data = out.copy()
    if "graph_trials" in data:
        data["graph_trials"] = [
            {k: v for k, v in t.items() if k not in ("steps", "replays")} for t in data["graph_trials"]
        ]
    return data


def compare(records):
    trials = {}
    hashes = {}
    cards = {}
    devices = set()
    for row in records:
        validate(row)
        mode = row["mode"]
        tp = len(row["cards"])
        key = (mode, tp)
        if key in trials:
            raise ValueError("Duplicate trial")
        trials[key] = row
        if hashes.setdefault(mode, row["hashes"]) != row["hashes"]:
            raise ValueError("Changing checkpoint")
        if cards.setdefault(tp, row["cards"]) != row["cards"]:
            raise ValueError("Unpaired physical cards")
        devices.update(p["total_bytes"] for p in row["plans"])
    if (
        not trials
        or len({(r["kind"], r["profile"], r["service"]["enforce_eager"]) for r in records}) != 1
        or len(devices) != 1
    ):
        raise ValueError("Expected one model, service budget, execution mode and device size")
    if set(hashes) != {"online", "offline"} or ("online", 1) not in trials or ("offline", 1) not in trials:
        raise ValueError("Need both TP1 attempts")
    for key in hashes["online"]:
        if (hashes["online"][key] == hashes["offline"][key]) != (key == "tokenizer.json"):
            raise ValueError("Expected shared tokenizer and distinct source configs and indices")
    if 2 in cards and cards[1][0] not in cards[2]:
        raise ValueError("TP2 must include the TP1 card")
    minima = {}
    for mode in hashes:
        ready = [tp for (m, tp), v in trials.items() if m == mode and v["status"] == "ready"]
        if not ready:
            raise ValueError(f"Missing successful {mode} trial")
        minima[mode] = min(ready)
    for tp in cards:
        if all((m, tp) in trials for m in hashes):
            online, offline = (trials[m, tp]["output"] for m in ("online", "offline"))
            if trials["online", tp].get("fixed_batch", False) != trials["offline", tp].get("fixed_batch", False):
                raise ValueError("Batch policy differs between paired runs")
            if online and offline and numerical_output(online) != numerical_output(offline):
                raise ValueError("Weights, scales or tokens differ at equal TP")
    results = []
    for (mode, tp), r in sorted(trials.items(), key=lambda pair: (pair[0][1], pair[0][0])):
        for p in r["plans"]:
            results.append(
                dict(
                    model=r["kind"],
                    profile=r["profile"],
                    mode=mode,
                    tp=tp,
                    rank=p["rank"],
                    card=r["cards"][p["rank"]],
                    utilization=p["utilization"],
                    budget_bytes=p["budget_bytes"],
                    load_peak_bytes=p["after"]["peak_allocated"],
                    loaded_bytes=p["after"]["allocated"],
                    kv_bytes=p["kv_bytes"],
                    status=r["status"],
                    full_context=LENGTH if r["output"] else 0,
                    minimum=minima[mode],
                    equal_minimum=minima["online"] == minima["offline"],
                    **graph_metrics(r, p["rank"]),
                )
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="result.json files for one model and budget")
    args = parser.parse_args()
    rows = compare([json.loads(f.read_text()) for f in args.trials])
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if not rows[0]["equal_minimum"]:
        raise SystemExit("Minimum TP sizes differ")
