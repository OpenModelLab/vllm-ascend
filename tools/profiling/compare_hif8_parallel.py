# SPDX-License-Identifier: Apache-2.0
"""Check both ranks of the Qwen3.5 HiFloat8 expert audit."""

import argparse
import json
import re
from pathlib import Path


def validate(report):
    ep = report["ep"]
    cards = report["cards"].split(",")
    if type(ep) is not bool or len(cards) != 2 or len(set(cards)) != 2 or not all(i.isdecimal() for i in cards):
        raise ValueError("expected two distinct physical cards")
    audits = sorted(report["audits"], key=lambda x: x["rank"])
    if [r["rank"] for r in audits] != [0, 1] or report["stable"] != [80, 80]:
        raise ValueError("missing rank or changed addresses")
    if report["calls"] != [{"1": 248}] * 2:
        raise ValueError("unexpected graph replay count")
    total = 0
    for rank, r in enumerate(audits):
        if r["linear"] != 190 or r["graph_mode"] != "FULL_DECODE_ONLY" or sorted(r["captured"]) != [1, 2, 3, 4]:
            raise ValueError("incorrect dispatch or graph mode")
        if len(r["rows"]) != 40:
            raise ValueError("missing experts")
        n, k = (128, 512) if ep else (256, 256)
        for i, row in enumerate(r["rows"]):
            if (
                row["layer"] != i
                or row["use_ep"] != ep
                or row["ep" if ep else "tp"] != rank
                or len(row["ids"]) != n
                or (not ep and row["ids"] != list(range(256)))
            ):
                raise ValueError("unexpected local expert order")
            for key, shape in (("w13_weight", [n, 2048, 2 * k]), ("w2_weight", [n, k, 2048])):
                rec = row[key]
                if (
                    rec["checked"] != n
                    or rec["shape"] != shape
                    or rec["scale_shape"] != [n, shape[-1]]
                    or not all(re.fullmatch("[a-f0-9]{64}", rec[t]) for t in ("weight", "scale"))
                ):
                    raise ValueError(f"invalid expert projection {key} at {i}")
                total += rec["checked"]
    for a, b in zip(audits[0]["rows"], audits[1]["rows"], strict=True):
        if ep:
            if sorted(a["ids"] + b["ids"]) != list(range(256)):
                raise ValueError("missing or repeated global expert")
        elif a["w2_weight"]["scale"] != b["w2_weight"]["scale"]:
            raise ValueError("inconsistent full-K scales")
    if report["text"] != ["Paris", "42", "北京"]:
        raise ValueError("unexpected short answers")
    tokens = report["tokens"]
    if len(tokens) != 2 or any(len(t) != 4 or any(len(ids) != 32 for ids in t) for t in tokens):
        raise ValueError("missing generation")
    return dict(ep=ep, checked=total, stable_tokens=tokens[0] == tokens[1], replays_per_rank=248)


def compare(tp, ep):
    results = [validate(tp), validate(ep)]
    if tp["ep"] or not ep["ep"] or tp["cards"] != ep["cards"]:
        raise ValueError("expected TP2 then EP2 on the same pair")
    counts = [
        sum(i == j for i, j in zip(a, b, strict=True)) for a, b in zip(tp["tokens"][0], ep["tokens"][0], strict=True)
    ]
    return dict(runs=results, matching_positions=counts, total=sum(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tp", type=Path)
    parser.add_argument("ep", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.tp.read_text()), json.loads(args.ep.read_text())), indent=2))
