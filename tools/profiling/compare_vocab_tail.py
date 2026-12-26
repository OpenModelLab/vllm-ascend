# SPDX-License-Identifier: Apache-2.0
"""Validate TP2 vocabulary trimming and the real tied-model controls."""

import argparse
import json
from pathlib import Path

from tools.profiling.prepare_vocab_tail import ORIGINAL, TABLES, TRIMMED
from tools.profiling.verify_online_lm_head import head_recipe, validate_backbone, validate_gather
from tools.profiling.verify_tied_head import REFUSAL, recipe

SCHEMES = ("int8", "mxfp8")
MODES = ("tied-reject", "tied-target", "tied-keep")


def is_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def fixture(info):
    if (
        info["original"] != ORIGINAL
        or info["vocab"] != TRIMMED
        or info["padded"] != 151680
        or info["verified"] < 2
        or set(info["retained"]) != set(TABLES)
        or len(info["source"]) != 2
        or len(set(info["source"])) != 2
        or not all(is_digest(s) for s in (*info["source"], *info["retained"].values(), info["tokenizer"]))
    ):
        raise ValueError("missing tokenizer or retained tensor evidence")


def check_load(stats, n):
    if not (
        stats["converted"] == stats["targets"] == n
        and stats["status"] == "ok"
        and stats["error_type"] is None
        and stats["source_bytes"] > 0
        and stats["target_bytes"] > 0
        and stats["failed"] == stats["stats_errors"] == 0
    ):
        raise ValueError("incomplete quantization")


def padded(data, source):
    scheme = data["scheme"]
    graph = data["graph"]
    result = data["result"]
    ranks = sorted(result["ranks"], key=lambda r: r["rank"])
    checked = validate_gather(ranks)
    if (
        result["recipe"] != head_recipe(scheme, True)
        or result["serial"]
        or result["checked"] != checked
        or result["text"] != ["Paris", "42", "北京"]
        or len(set(result["cards"])) != 2
        or len(data["loads"]) != 2
    ):
        raise ValueError("bad execution or generation")
    rows = []
    stats = sorted(data["loads"], key=lambda x: x["rank"])
    for i, r in enumerate(ranks):
        check_load(stats[i], 145)
        validate_backbone(r["backbone"], scheme)
        pad = 11 * i
        width = 75840
        count = r["generation_rows"]
        if (
            stats[i]["rank"] != i
            or r["scheme"] != scheme
            or r["graph"] is not graph
            or r["vocab"] != TRIMMED
            or r["partition"] != width
            or r["shape"] != [width - pad, 4096]
            or r["padded_rows"] != pad
            or r["zero_scores"] != pad * count
            or r["bias_scores"] != width
            or r["source_digest"] != source[i]
            or (sum(r["replays"].values()) > 0) != graph
            or not all(is_digest(x) for x in (*r["hidden"], *r["local"]))
        ):
            raise ValueError("invalid padding, source, bias or replay evidence")
        rows.append(
            dict(
                scheme=scheme,
                graph=graph,
                rank=i,
                card=result["cards"][i],
                start=r["span"][0],
                end=r["span"][1],
                valid_rows=width - pad,
                padded_rows=pad,
                zero_scores=pad * count,
                bias_scores=width,
                generation_rows=count,
                valid_logits=r["generation_logits"],
                offline_max_error=r["offline_max_error"],
                replays=sum(r["replays"].values()),
                converted=stats[i]["converted"],
            )
        )
    return rows


def tied(data):
    scheme = data["scheme"]
    mode = data["mode"]
    if data["config"] != recipe(scheme, mode):
        raise ValueError("wrong explicit target")
    rejected = mode in ("tied-reject", "tied-target")
    selected = 0
    if rejected:
        (load,) = data["loads"]
        if (
            data.get("refusal") != REFUSAL
            or load["status"] != "error"
            or load["error_type"] != "ValueError"
            or load["converted"] != 0
            or load["source_bytes"] != 0
            or load["targets"] != 1
            or "ids" in data
        ):
            raise ValueError("tied head must fail before conversion")
    else:
        if (
            not data["shared"]
            or not is_digest(data["digest"])
            or data["method"] != "UnquantizedEmbeddingMethod"
            or data["shape"] != [248320, 2048]
            or len(data["ids"]) != 3
            or any(len(ids) != 8 or any(not 0 <= x < 248320 for x in ids) for ids in data["ids"])
        ):
            raise ValueError("missing shared BF16 weight or generation")
        if scheme == "bf16":
            if data["loads"] or data["selected"]:
                raise ValueError("unexpected BF16 conversion")
        else:
            (load,) = data["loads"]
            check_load(load, 24)
            method = "AscendOnlineInt8LinearMethod" if scheme == "int8" else "AscendOnlineLinearMethod"
            if data["selected"] != {f"language_model.model.layers.{i}.mlp.down_proj": method for i in range(24)}:
                raise ValueError("unexpected conversion outside the MLP targets")
            selected = 24
    return dict(
        scheme=scheme,
        mode=mode,
        card=data["card"],
        rejected=rejected,
        selected=selected,
        shared=data.get("shared"),
        tokens=sum(map(len, data.get("ids", []))),
    )


def compare(data):
    info = data["fixture"]
    fixture(info)
    if sorted((r["scheme"], r["graph"]) for r in data["padded"]) != [(s, g) for s in SCHEMES for g in (False, True)]:
        raise ValueError("expected both eager and graph runs per format")
    if sorted((r["scheme"], r["mode"]) for r in data["tied"]) != sorted(
        [("bf16", "tied-base")] + [(s, m) for s in SCHEMES for m in MODES]
    ):
        raise ValueError("missing tied controls")
    rows = [x for d in data["padded"] for x in padded(d, info["source"])]
    controls = [tied(x) for x in data["tied"]]
    (base,) = [x for x in data["tied"] if x["scheme"] == "bf16"]
    for d, c in zip(data["tied"], controls, strict=True):
        c["first_difference"] = None
        if not c["rejected"]:
            c["first_difference"] = ",".join(
                str(next((i for i, (u, v) in enumerate(zip(x, y, strict=True), 1) if u != v), 0))
                for x, y in zip(d["ids"], base["ids"], strict=True)
            )
            if d["digest"] != base["digest"]:
                raise ValueError("embedding differs from BF16 baseline")
            c["equal_prompts"] = sum(x == y for x, y in zip(d["ids"], base["ids"], strict=True))
        else:
            c["equal_prompts"] = None
    return rows, controls


def load_run(root, job):
    lines = (root / (job + ".log")).read_text(errors="replace").splitlines()
    if not any(line.startswith("PASS ") for line in lines) or any(
        "Failed to register custom ops" in line for line in lines
    ):
        raise ValueError(f"{job}: incomplete run or disabled custom operators")
    result = json.loads((root / job / "result.json").read_bytes())
    loads = [json.loads(line.split(" OQ_SUMMARY ")[1]) for line in lines if " OQ_SUMMARY " in line]
    return result, loads


def collect(root, original):
    """Compare retained vocabulary bytes to the original source, independently of the fixture."""
    import hashlib

    from safetensors import safe_open

    from tools.profiling.prepare_vocab_tail import INDEX
    from tools.profiling.verify_online_lm_head import fingerprint

    info = json.loads((root / "fixture.json").read_bytes())
    index = json.loads((original / INDEX).read_bytes())["weight_map"]
    if info["tokenizer"] != hashlib.sha256((original / "tokenizer.json").read_bytes()).hexdigest():
        raise ValueError("wrong tokenizer")
    for key in TABLES:
        with safe_open(original / index[key], framework="pt", device="cpu") as f:
            t = f.get_tensor(key)[:TRIMMED]
            if info["retained"][key] != fingerprint(t):
                raise ValueError("vocabulary source mismatch")
            if key == "lm_head.weight":
                info["source"] = [fingerprint(x) for x in t.split(75840)]
    result = dict(fixture=info, padded=[], tied=[])
    for job, scheme, graph in (
        ("ie", "int8", False),
        ("ig", "int8", True),
        ("me2", "mxfp8", False),
        ("mg", "mxfp8", True),
    ):
        trial, stats = load_run(root, job)
        result["padded"].append(dict(scheme=scheme, graph=graph, result=trial, loads=stats))
    for job in ("tb", "ti", "tm", "xi", "xm", "ki", "km"):
        trial, stats = load_run(root, job)
        result["tied"].append(dict(**trial, loads=stats))
    compare(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--collect", type=Path, help="collect run directory against the original Qwen3-8B source")
    args = p.parse_args()
    if args.collect:
        result = collect(args.data, args.collect)
        with args.report.open("x") as f:
            json.dump(result, f, allow_nan=False, ensure_ascii=False)
        raise SystemExit(0)
    rows, controls = compare(json.loads(args.data.read_bytes()))
    with args.report.open("x") as f:
        json.dump(dict(rows=rows, controls=controls), f, allow_nan=False)
