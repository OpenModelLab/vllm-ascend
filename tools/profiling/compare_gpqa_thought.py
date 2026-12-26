# SPDX-License-Identifier: Apache-2.0
"""Aggregate private GPQA shards without publishing text, tokens or per-item choices."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.profiling.audit_gpqa_direct import last_choice
from tools.profiling.audit_gpqa_generation import REFERENCE, parse_final
from tools.profiling.eval_qwen3_mxfp8 import LABELS
from tools.profiling.eval_qwen35_hif8 import DATASET

THINK = "f180528ebba108a30b9a2b423c13d6b8b36a20e5168eeb4327dcd35698bde197"
ORDER = "b5a28173e7b4d8e4b05a5c785bce9568d33156caf3864c8b4d41a07be64e8695"
VARIANTS = ("direct", "after", "cue")


def validate_shards(shards):
    n = len(shards)
    if not n or {d["part"] for d in shards} != set(range(n)):
        raise ValueError("missing or duplicate shard")
    rows = []
    for d in shards:
        part = d["part"]
        if d["parts"] != n or d["dataset"] != DATASET:
            raise ValueError("inconsistent split")
        if any(d[k] != shards[0][k] for k in ("config", "options")):
            raise ValueError("inconsistent settings")
        if [r["index"] for r in d["rows"]] != list(range(part, 198, n)):
            raise ValueError("question order mismatch")
        rows.extend(d["rows"])
    rows.sort(key=lambda r: r["index"])
    for key, expected in (("direct", REFERENCE), ("prompt", THINK)):
        digest = hashlib.sha256()
        for r in rows:
            digest.update(json.dumps(r[key]).encode())
        if digest.hexdigest() != expected:
            raise ValueError("unexpected prompt digest")
    order = json.dumps([[32, 33, 34, 35], [r["gold"] for r in rows]], separators=(",", ":"))
    if hashlib.sha256(order.encode()).hexdigest() != ORDER:
        raise ValueError("reference choice order mismatch")
    return rows


def decision(scores):
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise ValueError("invalid option scores")
    return scores.index(max(scores)), scores.count(max(scores)) > 1


def summarize(rows):
    stats = {
        k: dict(scored=0, correct=0, ties=0, natural=0, wins=0, losses=0, changed=0, beyond=0)
        for k in VARIANTS + ("strict", "last")
    }
    closed = stopped = over = opened = 0
    sizes = []
    for r in rows:
        meta = r["meta"]
        complete = meta["finish"] == "stop" and meta["closed"]
        if meta["finish"] not in ("stop", "length") or r["gold"] not in range(4):
            raise ValueError("unexpected finish or target")
        if not complete and r["final"]:
            raise ValueError("incomplete output cannot supply a final answer")
        if meta["last"] != last_choice(r["final"]) or meta["strict"] != parse_final(r["final"]):
            raise ValueError("answer mismatch")
        if not 0 <= meta["thought"] <= meta["size"] <= 32768 or complete and not meta["thought"]:
            raise ValueError("invalid thinking length")
        closed += meta["closed"]
        opened += meta["opened"]
        stopped += meta["finish"] == "length"
        sizes.append(meta["thought"])
        beyond = len(r["prompt"]) + meta["size"] > 8448
        over += beyond
        base, _ = decision(r["direct_scores"])
        for k, stat in stats.items():
            if k in VARIANTS:
                if k != "direct" and not complete:
                    if k + "_scores" in r:
                        raise ValueError("scored an incomplete prefix")
                    continue
                option, tied = decision(r[k + "_scores"])
                stat["ties"] += tied
                stat["natural"] += r[k + "_natural"]
            elif meta[k] is not None:
                option = LABELS.index(meta[k])
            else:
                continue
            good = option == r["gold"]
            stat["scored"] += 1
            stat["correct"] += good
            stat["wins"] += good and base != r["gold"]
            stat["losses"] += not good and base == r["gold"]
            stat["changed"] += option != base
            stat["beyond"] += good and beyond
    return dict(n=len(rows), counts=stats, closed=closed, opened=opened, length=stopped, over=over, sizes=sorted(sizes))


def aggregate(shards):
    rows = validate_shards(shards)
    result = summarize(rows)
    parts = [dict(part=d["part"], card=d["card"], **summarize(d["rows"])) for d in shards]
    for p in parts:
        del p["sizes"]
    return dict(
        dataset=DATASET,
        prompt=THINK,
        direct=REFERENCE,
        order=ORDER,
        config=shards[0]["config"],
        options=shards[0]["options"],
        parts=parts,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    report = aggregate([json.loads(path.read_bytes()) for path in args.shards])
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
