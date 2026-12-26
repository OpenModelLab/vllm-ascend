# SPDX-License-Identifier: Apache-2.0
"""Check two-rank output projection and global agreement against BF16 heads."""

import argparse
import json
import math
import re
from pathlib import Path

from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_joint_lm_head import N, validate
from tools.profiling.verify_online_lm_head import validate_gather

TRIALS = ("int8-eager", "int8-graph", "int8-split", "mxfp8-graph", "mxfp8-eager")


def logadd(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def global_row(parts, spans):
    """Combine disjoint local top-k, dot products and partition functions."""
    if len(parts) != 2 or len(spans) != 2 or spans[0][0] != 0 or spans[0][1] != spans[1][0]:
        raise ValueError("expected two adjacent shards")
    tops = {}
    for label in ("bf16", "online"):
        choices = []
        for p, (start, end) in zip(parts, spans, strict=True):
            local = p[label]
            if (
                len(local) != 5
                or len({t for t, _ in local}) != 5
                or any(type(t) is not int or not start <= t < end or not math.isfinite(s) for t, s in local)
                or local != sorted(local, key=lambda x: (-x[1], x[0]))
            ):
                raise ValueError("invalid local candidates")
            choices.extend(local)
        tops[label] = [t for t, _ in sorted(choices, key=lambda x: (-x[1], x[0]))[:5]]
    for p in parts:
        if (
            not all(math.isfinite(p[k]) for k in ("pp", "qq", "pq", "log_p", "log_q", "delta"))
            or min(p["pp"], p["qq"]) < 0
            or abs(p["pq"]) > math.sqrt(p["pp"] * p["qq"]) + 1e-7
            or p["log_p"] < p["bf16"][0][1]
            or p["log_q"] < p["online"][0][1]
        ):
            raise ValueError("invalid score statistics")
    pp, qq, pq = (sum(p[key] for p in parts) for key in ("pp", "qq", "pq"))
    if min(pp, qq) <= 0:
        raise ValueError("empty global norm")
    logp = logadd([p["log_p"] for p in parts])
    logq = logadd([p["log_q"] for p in parts])
    # KL(P||Q): local expectations are weighted by the global BF16 mass.
    kl = sum(math.exp(p["log_p"] - logp) * p["delta"] for p in parts) + logq - logp
    if not math.isfinite(kl) or kl < -1e-8:
        raise ValueError("invalid KL divergence")
    a, b = tops["bf16"], tops["online"]
    return dict(
        bf16_id=a[0],
        online_id=b[0],
        same_top1=int(a[0] == b[0]),
        overlap5=len(set(a) & set(b)),
        cosine=pq / math.sqrt(pp * qq),
        kl_nats=max(0.0, kl),
    )


def load_reports(path):
    lines = path.read_text(encoding="utf8").splitlines()
    logs = [line for line in lines if "OQ_SUMMARY " in line]
    if len(logs) != 2 or sum(line.startswith("PASS ") for line in lines) != 1:
        raise ValueError("incomplete two-rank logs")
    return sorted([json.loads(line.split("OQ_SUMMARY ", 1)[1]) for line in logs], key=lambda item: item["rank"])


def joint(data, loads, tag, *, serial=False):
    if tag not in TRIALS:
        raise ValueError("unknown profile")
    scheme, engine = tag.split("-")
    ranks = sorted(data["ranks"], key=lambda r: r["rank"])
    count = validate_gather(ranks)
    if count != data["checked"] or len(loads) != 2:
        raise ValueError("inconsistent checked count")
    common = {k: data[k] for k in ("model", "serial", "cards", "text", "recipe")}
    result = []
    for rank, (r, load) in enumerate(zip(ranks, loads, strict=True)):
        row = validate(dict(r, **common), load, scheme, engine != "eager", world=2, rank=rank, serial=serial)
        if r["norm_quant"] is not (engine != "split") or len(r["parts"]) != r["generation_calls"]:
            raise ValueError("wrong fusion flag or missing projections")
        if (
            sum(map(len, r["parts"])) != r["generation_rows"]
            or any(not p for p in r["parts"])
            or r["hidden"] != [h[0] for h in r["generation_hashes"]]
            or not all(re.fullmatch("[a-f0-9]{64}", d) for d in r["local"])
        ):
            raise ValueError("wrong sampling partition")
        result.append(dict(trial=tag, rank=rank, **row))
    spans = [r["span"] for r in ranks]
    scores = []
    for call, entries in enumerate(zip(*(r["parts"] for r in ranks), strict=True), 1):
        for i, parts in enumerate(zip(*entries, strict=True)):
            scores.append(dict(trial=tag, call=call, row=i, **global_row(parts, spans)))
    if len(scores) * N != count:
        raise ValueError("wrong number of gathered logits")
    summary = dict(
        trial=tag,
        cards=",".join(data["cards"]),
        targets_per_rank=result[0]["targets"],
        replays_per_rank=result[0]["replays"],
        rows=len(scores),
        logits=count,
        top1=sum(s["same_top1"] for s in scores),
        top5=sum(s["overlap5"] for s in scores),
        cosine=sum(s["cosine"] for s in scores) / len(scores),
        kl_nats=sum(s["kl_nats"] for s in scores) / len(scores),
        max_kl_nats=max(s["kl_nats"] for s in scores),
        head_bytes=sum(r["head_bytes"] for r in result),
        target_bytes=sum(r["target_bytes"] for r in result),
    )
    return summary, result, scores


def compare_calls(data, a, b):
    """Keep unpaired schedules visible without comparing unrelated logits."""
    left, right = [min(data[k]["ranks"], key=lambda r: r["rank"]) for k in (a, b)]
    x, y = [list(map(len, rank["parts"])) for rank in (left, right)]
    if data[a]["text"] != data[b]["text"] or sum(x) != sum(y):
        raise ValueError("workload mismatch")
    pair = dict(left=a, right=b, same_layout=x == y, left_layout=str(x), right_layout=str(y))
    if x != y:
        return [dict(**pair, call=None, rows=0, hidden_equal=None, gathered_equal=None)]
    return [
        dict(
            **pair,
            call=i + 1,
            rows=rows,
            hidden_equal=left["hidden"][i] == right["hidden"][i],
            gathered_equal=left["gathered"][i] == right["gathered"][i],
        )
        for i, rows in enumerate(x)
    ]


def compare(root):
    summaries = []
    ranks = []
    scores = []
    calls = []
    data = {}
    for tag in TRIALS:
        d = data[tag] = json.loads((root / f"{tag}.json").read_bytes())
        row, workers, rows = joint(d, load_reports(root / f"{tag}.log"), tag)
        summaries.append(row)
        ranks.extend(workers)
        scores.extend(rows)
    if len({r["cards"] for r in summaries}) != 1:
        raise ValueError("different device pair")
    for a, b in [
        ("int8-eager", "int8-graph"),
        ("int8-eager", "int8-split"),
        ("int8-graph", "int8-split"),
        ("mxfp8-eager", "mxfp8-graph"),
    ]:
        calls.extend(compare_calls(data, a, b))
    return dict(results=summaries, ranks=ranks, scores=scores, calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    directory = parser.parse_args().root
    for key, table in compare(directory).items():
        write(directory / f"{key}.csv", table)
