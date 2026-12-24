# SPDX-License-Identifier: Apache-2.0
"""Check both ranks of the Qwen3.5 HiFloat8 expert audit."""

import argparse
import json
import math
import re
from pathlib import Path


def validate(report):
    ep = report["ep"]
    cards = report["cards"].split(",")
    if (
        type(ep) is not bool
        or len(cards) != 2
        or not all(i.isdecimal() for i in cards)
        or len(set(map(int, cards))) != 2
    ):
        raise ValueError("expected two distinct physical cards")
    audits = sorted(report["audits"], key=lambda x: x["rank"])
    extended = "source" in report
    if [r["rank"] for r in audits] != [0, 1] or report["stable"] != [270 if extended else 80] * 2:
        raise ValueError("missing rank or changed addresses")
    if report["calls"] != [{"1": 248}] * 2:
        raise ValueError("unexpected graph replay count")
    total = 0
    for rank, r in enumerate(audits):
        if extended:
            check_linear(r["linear_rows"])
        mc2 = r.get("mc2")
        if mc2 is not None and (not ep or mc2["mode"] != 0 or mc2["has_scale"] or mc2["dtype"] != "torch.bfloat16"):
            raise ValueError("expected floating-point MC2 dispatch")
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
    if extended:
        if report["source"] not in ("online", "offline") or tokens[0] != tokens[1]:
            raise ValueError("invalid source or unstable output")
        if report.get("model") not in ("Qwen3.5-35B-A3B-FP8", "Qwen3.5-35B-A3B"):
            raise ValueError("unexpected checkpoint")
        for ids, scores in zip(tokens[0], report["scores"], strict=True):
            for token, step in zip(ids, scores, strict=True):
                values = dict(step)
                if (
                    type(token) is not int
                    or token < 0
                    or any(type(idx) is not int or idx < 0 for idx in values)
                    or len(values) != 5
                    or len(step) != 5
                    or not all(map(math.isfinite, values.values()))
                    or values.get(token) != max(values.values())
                ):
                    raise ValueError("invalid greedy top five")
    return dict(ep=ep, checked=total, stable_tokens=tokens[0] == tokens[1], replays_per_rank=248)


def check_linear(rows):
    from tools.profiling.eval_qwen35_mxfp8 import expected_shapes

    expected = {
        name.removesuffix(".weight"): list(shape)
        for name, shape in expected_shapes().items()
        if name.endswith(".weight")
    }
    if set(rows) != set(expected):
        raise ValueError("unexpected Linear inventory")
    for name, shape in expected.items():
        axis = 0 if name.endswith(("out_proj", "o_proj", "down_proj")) else 1
        shape[axis] //= 2
        r = rows[name]
        if (
            r["shape"] != shape
            or r["scale_shape"] != shape[-1:]
            or not all(re.fullmatch("[a-f0-9]{64}", r[key]) for key in ("weight", "scale"))
        ):
            raise ValueError(f"invalid Linear projection {name}")


def first_differences(tp, ep):
    """Only compare scores at an identical prefix, never after a branch."""
    out = []
    for i, (a, b) in enumerate(zip(tp["tokens"][0], ep["tokens"][0], strict=True)):
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            if x == y:
                continue
            row = dict(prompt=i + 1, position=j + 1, tp_token=x, ep_token=y)
            for mode, report, top, other in (("tp", tp, x, y), ("ep", ep, y, x)):
                values = dict(report["scores"][i][j])
                row[mode + "_margin"] = values[top] - values[other] if other in values else None
                row[mode + "_second_gap"] = values[top] - sorted(values.values(), reverse=True)[1]
            out.append(row)
            break
    return out


def compare_pair(online, offline):
    for run, source in ((online, "online"), (offline, "offline")):
        if run.get("source") != source:
            raise ValueError("expected online then offline")
        validate(run)
    if any(online[k] != offline[k] for k in ("model", "cards", "ep")):
        raise ValueError("model, cards or parallel mode mismatch")
    left, right = [sorted(r["audits"], key=lambda a: a["rank"]) for r in (online, offline)]
    for a, b in zip(left, right, strict=True):
        for key in ("total", "linear_rows", "rows"):
            if a[key] != b[key]:
                raise ValueError(f"rank {a['rank']} differs at {key}")
    if online["tokens"] != offline["tokens"]:
        raise ValueError("online/offline greedy output differs")
    equal = sum(
        dict(a) == dict(b)
        for left_scores, right_scores in zip(online["scores"], offline["scores"], strict=True)
        for a, b in zip(left_scores, right_scores, strict=True)
    )
    return dict(ep=online["ep"], parameter_pairs=540, matching_positions=128, matching_top5_scores=equal)


def compare(tp, ep, single=None):
    results = [validate(tp), validate(ep)]
    if tp["ep"] or not ep["ep"] or tp["cards"] != ep["cards"]:
        raise ValueError("expected TP2 then EP2 on the same pair")
    if tp.get("model", "Qwen3.5-35B-A3B") != ep.get("model", "Qwen3.5-35B-A3B"):
        raise ValueError("source checkpoint mismatch")
    counts = [
        sum(i == j for i, j in zip(a, b, strict=True)) for a, b in zip(tp["tokens"][0], ep["tokens"][0], strict=True)
    ]
    result = dict(runs=results, matching_positions=counts, total=sum(counts))
    if tp.get("source") != ep.get("source"):
        raise ValueError("different loading paths")
    if "source" in tp:
        ranks = [sorted(r["audits"], key=lambda a: a["rank"]) for r in (tp, ep)]
        for a, b in zip(*ranks, strict=True):
            if a["linear_rows"] != b["linear_rows"]:
                raise ValueError(f"TP/EP Linear mismatch at rank {a['rank']}")
        result["matching_linear_pairs"] = sum(len(r["linear_rows"]) for r in ranks[0])
        result["first_differences"] = first_differences(tp, ep)
    if single is not None:
        if (
            tp.get("source", "online") != "online"
            or single["source"] != "online"
            or single["model"] != tp.get("model", "Qwen3.5-35B-A3B")
        ):
            raise ValueError("wrong TP1 reference")
        for rank in tp["audits"]:
            for row in rank["rows"]:
                name = f"language_model.model.layers.{row['layer']}.mlp.experts.routed_experts.w2_weight"
                if single["audit"]["rows"][name]["scale"] != row["w2_weight"]["scale"]:
                    raise ValueError(f"scale differs from TP1 at {name}")
        result["matched_tp1_scales_per_rank"] = 40
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tp", type=Path)
    parser.add_argument("ep", type=Path)
    parser.add_argument("--single", type=Path, help="Online TP1 report from eval_qwen35_hif8")
    parser.add_argument("--offline", type=Path, nargs=2, metavar=("TP", "EP"), help="Matching serialized references")
    args = parser.parse_args()
    single = json.loads(args.single.read_text()) if args.single else None
    tp, ep = [json.loads(p.read_text()) for p in (args.tp, args.ep)]
    result = compare(tp, ep, single)
    if args.offline:
        otp, oep = [json.loads(p.read_text()) for p in args.offline]
        result.update(offline=compare(otp, oep), pairs=[compare_pair(tp, otp), compare_pair(ep, oep)])
    print(json.dumps(result, indent=2))
