# SPDX-License-Identifier: Apache-2.0
"""Pair repeated serial and grouped GPQA submissions without exporting raw answers."""

import argparse
import json
from pathlib import Path

from tools.profiling.audit_gpqa_thought import run_config
from tools.profiling.compare_gpqa_quantized import check_run
from tools.profiling.compare_gpqa_thought import VARIANTS, decision
from tools.profiling.eval_joint_head_gpqa import signature

ORDER = (99, 1, 1, 99)
PAIRS = ((0, 3), (1, 2), (0, 1), (3, 2))


def compare(a, b, gold):
    changed = different = won = lost = count = 0
    left = right = 0
    maximum = shift = 0.0
    for x, y, label in zip(a, b, gold, strict=True):
        if x is None and y is None:
            continue
        if x is None or y is None:
            raise ValueError("unmatched scored rows")
        i, _ = decision(x)
        j, _ = decision(y)
        count += 1
        different += x != y
        changed += i != j
        won += i != label and j == label
        lost += i == label and j != label
        left += i == label
        right += j == label
        delta = [u - v for u, v in zip(x, y, strict=True)]
        maximum = max(maximum, max(map(abs, delta)))
        shift = max(shift, max(delta) - min(delta))
    return dict(
        n=count,
        rows_changed=different,
        choices_changed=changed,
        gained=won,
        lost=lost,
        left_correct=left,
        right_correct=right,
        max_absolute=maximum,
        max_relative=shift,
    )


def collect(folder, scheme, variant, refs, backbone):
    values = [[] for _ in ORDER]
    cards = set()
    for part, ref in enumerate(refs):
        record = json.loads((folder / f"{variant}-{part}.json").read_bytes())
        if (
            record["part"] != part
            or record["scheme"] != scheme
            or record["config"] != run_config(scheme)
            or record["backbone"] != backbone
            or record["prefixes"] != signature([r["prefix_hash"] for r in ref["rows"]])
        ):
            raise ValueError("inconsistent worker or prefix")
        cards.add(record["card"])
        for batch, src, dst in zip(ORDER, record["scores"], values, strict=True):
            if src["batch"] != batch:
                raise ValueError("incorrect submission order")
            for item, row in zip(src["values"], ref["rows"], strict=True):
                if (item is None) != (variant + "_scores" not in row):
                    raise ValueError("coverage changed")
                if item is not None:
                    decision(item)
                dst.append(item)
    if len(cards) != 1:
        raise ValueError("workers changed between partitions")
    return cards.pop(), values


def aggregate(folder, ref_paths, trial_paths, own_paths):
    refs = sorted((json.loads(p.read_bytes()) for p in ref_paths), key=lambda d: d["part"])
    if len(refs) != 2:
        raise ValueError("expected two BF16 partitions")
    check_run(refs, "bf16", "own", refs[0])
    trials = sorted((json.loads(p.read_bytes()) for p in trial_paths), key=lambda d: d["part"])
    scheme = trials[0]["scheme"]
    _, meta = check_run(trials, scheme, "own" if scheme == "bf16" else "replay", refs[0])
    own = sorted((json.loads(p.read_bytes()) for p in own_paths), key=lambda d: d["part"])
    _, independent = check_run(own, scheme, "own", refs[0])
    if meta["backbone"] != independent["backbone"]:
        raise ValueError("unmatched backbone")
    flat = [row for d in trials for row in d["rows"]]
    ref_rows = [row for d in refs for row in d["rows"]]
    own_rows = [row for d in own for row in d["rows"]]
    if any(a["prefix_hash"] != b["prefix_hash"] for a, b in zip(flat, ref_rows, strict=True)):
        raise ValueError("different reasoning tokens")
    gold = [r["gold"] for r in ref_rows]
    variants = {}
    cards = set()
    for key in VARIANTS:
        card, values = collect(folder, scheme, key, refs, meta["backbone"])
        cards.add(card)
        prior = [r.get(key + "_scores") for r in flat]
        first = [r.get(key + "_scores") for r in own_rows]
        pairs = {f"{i}-{j}": compare(values[i], values[j], gold) for i, j in PAIRS}
        ordered = []
        for group in values:
            restored = [None] * len(group)
            for r, scores in zip(ref_rows, group, strict=True):
                restored[r["index"]] = scores
            ordered.append(signature(restored))
        variants[key] = dict(
            digests=ordered,
            pairs=pairs,
            prior=[compare(prior, scores, gold) for scores in values],
            independent=[compare(first, scores, gold) for scores in values] if key == "direct" else None,
        )
    if len(cards) != 1:
        raise ValueError("expected a single engine")
    return dict(
        scheme=scheme, card=cards.pop(), backbone=meta["backbone"], prefixes=meta["prefixes"], variants=variants
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    for name in ("bf16", "trial", "own"):
        parser.add_argument("--" + name, type=Path, nargs=2, required=True)
    args = parser.parse_args()
    totals = aggregate(args.folder, args.bf16, args.trial, args.own)
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(totals, handle, indent=2, allow_nan=False)
