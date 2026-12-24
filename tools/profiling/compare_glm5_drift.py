# SPDX-License-Identifier: Apache-2.0
"""Validate repeated GLM GPQA runs and compare TP4 prefill checkpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.profiling.compare_glm5_block_fp8 import validate_metadata
from tools.profiling.compare_glm5_gpqa import assessment
from tools.profiling.compare_glm5_graph import check_replays

SCHEDULE = "3456f6417388dac3c3e9592ca86ec08d5e1e0ce999557e5ec06421483806ab27"


def check_hash(value):
    if len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("Invalid parameter or activation digest")


def mixing_events(side):
    yield "hc_pre.input"
    for key in ("pre_norm", "gamma", "post_norm", "cpu_norm"):
        yield f"{side}.{key}"
    for i in range(3):
        yield f"hc_pre.output.{i}"


def check_mixing(row, length):
    if [x["name"] for x in row["norm"]] != ["attn", "ffn"]:
        raise ValueError("Incomplete RMSNorm audit")
    for x in row["norm"]:
        if (
            x["epsilon"] != 1e-5
            or x["elements"] != length * 4096
            or not 0 <= x["changed"] <= x["elements"]
            or not 0 <= x["max_abs"] < math.inf
        ):
            raise ValueError("Invalid norm comparison")


def expected_events(mixing=False):
    yield "embedding.out"
    if mixing:
        yield from mixing_events("attn")
    for i in range(45):
        tag = f"L{i:02}."
        yield tag + "attn.in"
        if i < 3:
            for name in ("in_proj_qkvbfg_a.out.0", "f_b_proj.out.0", "g_b_proj.out.0", "o_norm.in", "o_norm.out"):
                yield tag + name
        if i < 4:
            for name in ("o_proj.in", "local_o", "o_proj.out.0"):
                yield tag + name
        yield tag + "attn.out"
        if mixing and i == 0:
            yield "hc_post.input"
            yield "hc_post.output"
            yield from mixing_events("ffn")
        yield tag + "mlp.in"
        if i < 3:
            for name in ("gate_up.out.0", "local_down", "down.out.0"):
                yield tag + name
        yield tag + "mlp.out"


def check_trace(trace, synthetic, mixing=False):
    if [r["rank"] for r in trace["ranks"]] != list(range(4)):
        raise ValueError("Missing trace ranks")
    lengths = [128] * 4 if synthetic else [121, 131, 131, 156]
    for row in trace["ranks"]:
        if row["steps"] != [lengths] or len(row["detail"]) != 4:
            raise ValueError("Missing or split trace prefill")
        if mixing:
            check_mixing(row, sum(lengths))
        if [e[0] for e in row["events"]] != list(expected_events(mixing)):
            raise ValueError("Incomplete GLM layer trace")
        for _, dtype, shape, digest in row["events"]:
            if not dtype.startswith("torch.") or not shape or min(shape) < 1:
                raise ValueError("Invalid boundary")
            check_hash(digest)


def validate_public(record, reference):
    validate_metadata(record, "ordered", benchmark="graph", gpqa=True)
    check_replays(record, True)
    if (
        reference["pairs"] != 36467
        or len(reference["ranks"]) != 4
        or any(reference["hashes"][f] != record["hashes"][f] for f in ("config.json", "model.safetensors.index.json"))
    ):
        raise ValueError("Wrong source reference")
    for i, (r, rem) in enumerate(zip(record["ranks"], record["rest"], strict=True)):
        if {k: v[2] for k, v in r["digests"].items()} != reference["ranks"][i]:
            raise ValueError("Unexpected MXFP8 runtime parameters")
        if rem["rank"] != i or len(rem["tensors"]) != 807 or rem["tensors"].keys() & r["digests"].keys():
            raise ValueError("Missing rank or duplicate parameters")
        for dtype, shape, digest in rem["tensors"].values():
            if not dtype.startswith("torch.") or math.prod(shape) <= 0:
                raise ValueError("Invalid extra parameter")
            check_hash(digest)
    if len(record["runs"]) != 2 or len(record["traces"]) != 3:
        raise ValueError("Missing repeats")
    for run in record["runs"]:
        if len(run["steps"]) != 4 or any(
            hashlib.sha256(json.dumps(t).encode()).hexdigest() != SCHEDULE for t in run["steps"]
        ):
            raise ValueError("Changed GPQA batch schedule")
    control = record.get("control")
    if control is not None and control["calls"] != [4500] * 4:
        raise ValueError("Expected 90 normalization calls for each of 50 batches")
    for i, trace in enumerate(record["traces"]):
        check_trace(trace, i == 2, control is not None)


def trace_delta(a, b):
    rows = []
    for x, y in zip(a["ranks"], b["ranks"], strict=True):
        if x["rank"] != y["rank"] or x["steps"] != y["steps"] or x["detail"] != y["detail"]:
            raise ValueError("Different trace setup")
        for idx, (p, q) in enumerate(zip(x["events"], y["events"], strict=True)):
            if p[:3] != q[:3]:
                raise ValueError("Different activation name, dtype or shape")
            rows.append(dict(rank=x["rank"], index=idx, label=p[0], equal=p[3] == q[3]))
    return rows


def compare_public(a, b):
    if a["config"] != b["config"] or a["hashes"] != b["hashes"]:
        raise ValueError("Different service or checkpoint")
    mismatches = []
    for x, y in zip(a["rest"], b["rest"], strict=True):
        if x["tensors"].keys() != y["tensors"].keys():
            raise ValueError("Different remaining parameter names")
        mismatches.extend([x["rank"], k] for k, v in x["tensors"].items() if v != y["tensors"][k])
    probes = []
    for t, u in zip(a["traces"], b["traces"], strict=True):
        rows = trace_delta(t, u)
        probes.append(
            dict(
                total=len(rows),
                changed=sum(not r["equal"] for r in rows),
                first=[next((r for r in rows if r["rank"] == i and not r["equal"]), None) for i in range(4)],
            )
        )
    return dict(changed_parameters=mismatches, probes=probes)


def scores(first, second):
    result = assessment(first, second)
    return dict(left=result["default"], right=result["ordered"], paired=result["paired"])


def within(record):
    a, b = [r["gpqa"] for r in record["runs"]]
    repeat = scores(a, b)
    final = scores(a, record["final"])
    changed = trace_delta(*record["traces"][:2])
    matches = []
    for trace in record["traces"]:
        rows = trace["scores"]
        if len(rows) != 4 or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in rows):
            raise ValueError("Invalid trace scores")
        matches.append(rows == a["scores"][:4])
    return dict(
        repeat=repeat, final=final, matching_first_batch=matches[:2], trace_changes=sum(not r["equal"] for r in changed)
    )


def analyze(a, b, ref):
    for record in (a, b):
        validate_public(record, ref)
    if bool(a.get("control")) != bool(b.get("control")):
        raise ValueError("Incompatible trace modes")
    pairs = {}
    if a.get("control"):
        x, y = a["control"], b["control"]
        pairs = dict(
            intervention=scores(x["gpqa"], y["gpqa"]),
            left_effect=scores(a["final"], x["gpqa"]),
            right_effect=scores(b["final"], y["gpqa"]),
            left_restore=scores(a["final"], x["restored"]),
            right_restore=scores(b["final"], y["restored"]),
        )
    return dict(
        controls=pairs,
        left=within(a),
        right=within(b),
        comparison=scores(a["runs"][0]["gpqa"], b["runs"][0]["gpqa"]),
        **compare_public(a, b),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "reference"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(*(json.loads(f.read_bytes()) for f in vars(args).values())), indent=2, allow_nan=False))
