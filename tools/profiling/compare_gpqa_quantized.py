# SPDX-License-Identifier: Apache-2.0
"""Compare independent GPQA generation and fixed BF16 reasoning on A5. Publish aggregate counts only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from tools.profiling.audit_gpqa_thought import run_config
from tools.profiling.compare_gpqa_thought import VARIANTS, decision, summarize, validate_shards
from tools.profiling.compare_joint_head_gpqa import is_hash
from tools.profiling.compare_joint_lm_head import K, N, expected
from tools.profiling.compare_parallel_load_memory import expected_shapes
from tools.profiling.eval_joint_head_gpqa import signature

HEADS = {
    "bf16": "UnquantizedEmbeddingMethod",
    "int8": "AscendOnlineInt8LMHeadMethod",
    "mxfp8": "AscendOnlineMXFP8LMHeadMethod",
}


def check_weights(audit, scheme):
    if audit["head"] != HEADS[scheme]:
        raise ValueError("wrong output head")
    if scheme == "bf16":
        if audit["backbone"] or audit["storage"] != {"weight": N * K * 2}:
            raise ValueError("wrong BF16 weights")
    else:
        if audit["storage"] != expected(scheme)[0] or audit["fusion"] is not True:
            raise ValueError("different head storage or fusion")
        if set(audit["backbone"]) != set(expected_shapes("dense", 1, False)):
            raise ValueError("unexpected backbone coverage")
        for fields in audit["backbone"].values():
            if set(fields) != set(audit["storage"]) or not all(is_hash(x) for x in fields.values()):
                raise ValueError("missing per-layer weight or scale digest")
    return signature(audit["backbone"])


def lengths(rows):
    sizes = sorted(r["meta"]["size"] for r in rows)
    totals = [len(r["prompt"]) + r["meta"]["size"] for r in rows]
    if not sizes or sizes[0] < 1 or sizes[-1] > 32768 or max(totals) > 40960:
        raise ValueError("invalid sequence length")
    return dict(
        tokens=sum(sizes),
        median=median(sizes),
        p95=sizes[math.ceil(len(rows) * 0.95) - 1],
        maximum=sizes[-1],
        max_total=max(totals),
    )


def check_run(shards, scheme, mode, reference):
    rows = validate_shards(shards)
    hashes = set()
    for d in shards:
        if d["scheme"] != scheme or d["mode"] != mode or d["config"] != run_config(scheme):
            raise ValueError("unexpected scheme, trial or engine arguments")
        if d["options"] != reference["options"] or d["parts"] != reference["parts"]:
            raise ValueError("different sampling or partitioning")
        hashes.add(check_weights(d["audit"], scheme))
    if len(hashes) != 1:
        raise ValueError("backbone changed between partitions")
    stats = summarize(rows)
    del stats["sizes"]
    for r in rows:
        complete = r["meta"]["closed"] and r["meta"]["finish"] == "stop"
        if scheme == "bf16" and hashlib.sha256(json.dumps(r["prefix"]).encode()).hexdigest() != r["prefix_hash"]:
            raise ValueError("BF16 prefix changed")
        if not is_hash(r["prefix_hash"]) or complete == (r["prefix_hash"] == signature([])):
            raise ValueError("missing or unexpected prefix")
    if mode == "replay":
        # Actual completions belong to BF16 and cannot count as quantized generation.
        for name in ("strict", "last"):
            del stats["counts"][name]
    return rows, dict(
        **stats,
        generation=lengths(rows) if mode == "own" else None,
        backbone=hashes.pop(),
        head=HEADS[scheme],
        cards=[d["card"] for d in sorted(shards, key=lambda d: d["part"])],
        scores={k: signature([r.get(k + "_scores") for r in rows]) for k in VARIANTS},
        prefixes=signature([r["prefix_hash"] for r in rows]),
    )


def paired(left, right, key, *, fixed):
    """Report paired changes on shared valid rows and missing outcomes separately."""
    wins = losses = changed = both = missing_left = missing_right = same_prefix = 0
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("index", "gold", "prompt", "direct")):
            raise ValueError("different task inputs")
        if fixed and any(a[t] != b[t] for t in ("prefix_hash", "meta", "final")):
            raise ValueError("different BF16 reasoning")
        same_prefix += a["prefix_hash"] == b["prefix_hash"] and a["prefix_hash"] != signature([])
        x, y = a.get(key + "_scores"), b.get(key + "_scores")
        missing_left += x is None
        missing_right += y is None
        if x is None or y is None:
            continue
        p, _ = decision(x)
        q, _ = decision(y)
        both += 1
        changed += p != q
        losses += p == a["gold"] and q != a["gold"]
        wins += q == a["gold"] and p != a["gold"]
    n = wins + losses
    prob = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return dict(
        shared=both,
        missing_left=missing_left,
        missing_right=missing_right,
        identical_reasoning=same_prefix,
        changed=changed,
        lost=losses,
        gained=wins,
        wrong_to_wrong=changed - n,
        exact_p=prob,
    )


def check_direct(own, replay, *, diagnose):
    changes = []
    for a, b in zip(own, replay, strict=True):
        if any(a[k] != b[k] for k in ("index", "direct", "gold")):
            raise ValueError("unmatched direct inputs")
        left, right = a["direct_scores"], b["direct_scores"]
        if left != right:
            delta = [i - j for i, j in zip(left, right, strict=True)]
            changes.append((max(map(abs, delta)), max(delta) - min(delta)))
    if changes and not diagnose:
        raise ValueError("first-position score drift between engines")
    return dict(
        passed=not changes,
        changed_rows=len(changes),
        max_abs=max((x[0] for x in changes), default=0),
        max_relative_logit_shift=max((x[1] for x in changes), default=0),
        choices=paired(own, replay, "direct", fixed=False),
    )


def aggregate(groups, *, diagnose=False):
    ref = groups["bf16"][0]
    if ref["options"] != dict(
        temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=32768, seed=42, repetition_penalty=1.0
    ):
        raise ValueError("different reference sampling")
    controls = {}
    results = {}
    pairs = {}
    baseline, results["bf16"] = check_run(groups["bf16"], "bf16", "own", ref)
    for scheme in ("int8", "mxfp8"):
        fixed = scheme + "_replay"
        own, results[scheme] = check_run(groups[scheme], scheme, "own", ref)
        replay, results[fixed] = check_run(groups[fixed], scheme, "replay", ref)
        if results[scheme]["backbone"] != results[fixed]["backbone"]:
            raise ValueError("weight digests changed during replay")
        controls[scheme] = check_direct(own, replay, diagnose=diagnose)
        pairs[scheme] = {k: paired(baseline, own, k, fixed=False) for k in VARIANTS}
        pairs[fixed] = {k: paired(baseline, replay, k, fixed=True) for k in VARIANTS}
        pairs[scheme + "_switch"] = {k: paired(replay, own, k, fixed=False) for k in ("after", "cue")}
    return dict(
        dataset=ref["dataset"],
        options=ref["options"],
        parts=ref["parts"],
        results=results,
        pairs=pairs,
        controls=controls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("bf16", "int8", "mxfp8", "int8_replay", "mxfp8_replay"):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path, nargs="+")
    parser.add_argument("--diagnose", action="store_true", help="Export failed first-position checks for diagnosis")
    args = parser.parse_args()
    groups = {
        name: [json.loads(path.read_bytes()) for path in files]
        for name, files in vars(args).items()
        if name not in ("output", "diagnose")
    }
    totals = aggregate(groups, diagnose=args.diagnose)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(totals, out, indent=2, allow_nan=False)
