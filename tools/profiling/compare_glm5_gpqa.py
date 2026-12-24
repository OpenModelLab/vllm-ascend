# SPDX-License-Identifier: Apache-2.0
"""Check GLM GPQA and graph trials, reporting aggregates without publishing questions or answers."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.profiling.compare_glm5_block_fp8 import validate
from tools.profiling.compare_glm5_graph import BATCHES, check_execution, stats
from tools.profiling.compare_mxfp8_gpqa import describe, paired
from tools.profiling.probe_glm5_gpqa import DATA, PROMPTS, TARGETS

OFFLINE = {
    "config.json": "33e63ec7fe607658be712bd6dd3c16c6549960d8e7f0483d34b939881b55f943",
    "quant_model_weights.safetensors.index.json": "8533141d951ca43288e55d27ca6a7fcd806c7a38dc8af8e584274b4bb664832a",
}


MODELSLIM = {
    **OFFLINE,
    "quant_model_description.json": "ef62847940bb221c153e3a31a73da8a5bda0f3302b96f9404cabf7a698164f02",
    "chat_template.jinja": "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
}


def offline_counts(reference, offline):
    """Keep serialized ModelSlim equivalence distinct from running a ModelSlim engine."""
    if offline["hashes"] != OFFLINE or any(r["pairs"] != 36467 or len(r["ranks"]) != 4 for r in (reference, offline)):
        raise ValueError("Unexpected GLM checkpoint metadata")
    counts = []
    for rank, (src, dst) in enumerate(zip(reference["ranks"], offline["ranks"], strict=True)):
        active = {k for k in src if not k.endswith("_scale_inv")}
        if len(active) != 414 or dst.keys() != active:
            raise ValueError("Incomplete offline projection set")
        for key in sorted(active):
            digest = dst[key]
            if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
                raise ValueError("Invalid offline digest")
            group = "experts" if ".routed_experts." in key else ("attention" if ".self_attn." in key else "mlp")
            kind = "scale" if key.endswith("_scale") else "weight"
            counts.append(dict(rank=rank, key=key, group=group, kind=kind, equal=src[key] == digest))
    return counts


def execution(default, ordered, reference):
    if default["cards"] != ordered["cards"] or default["hashes"] != ordered["hashes"]:
        raise ValueError("Hardware or source mismatch")
    if (
        reference["pairs"] != 36467
        or len(reference["ranks"]) != 4
        or any(reference["hashes"][f] != default["hashes"][f] for f in ("config.json", "model.safetensors.index.json"))
    ):
        raise ValueError("Reference mismatch")
    for mode, record in (("default", default), ("ordered", ordered)):
        validate(record, mode, benchmark="graph", gpqa=True)
        check_execution(record, True)
        for rank, src in enumerate(reference["ranks"]):
            if {k: v[2] for k, v in record["ranks"][rank]["digests"].items()} != src:
                raise ValueError("Different runtime parameters")
    return benchmarks(default, ordered)


def modelslim_execution(modelslim, ordered, reference, offline):
    validate(ordered, "ordered", benchmark="graph", gpqa=True)
    check_execution(ordered, True)
    check_execution(modelslim, True, parameters=414)
    if modelslim["mode"] != "offline" or modelslim["cards"] != ordered["cards"]:
        raise ValueError("Unmatched offline trial")
    cfg = dict(ordered["config"], quantization="ascend")
    del cfg["quantization_config"], cfg["load_format"]
    if cfg != modelslim["config"]:
        raise ValueError("Mismatched offline configuration")
    if modelslim["hashes"] != dict(ordered["hashes"], offline=MODELSLIM):
        raise ValueError("Unexpected offline metadata or tokenizer")
    offline_counts(reference, offline)
    if any(ordered["hashes"][k] != reference["hashes"][k] for k in ("config.json", "model.safetensors.index.json")):
        raise ValueError("Different source metadata")
    for i, (a, b) in enumerate(zip(modelslim["ranks"], ordered["ranks"], strict=True)):
        if (a["rank"], a["tp_rank"], a["ep_rank"], a["tp_size"], a["ep_size"]) != (i, i, i, 4, 4):
            raise ValueError("Invalid offline TP4/EP4 mapping")
        for r, ref in ((a, offline), (b, reference)):
            if {k: v[2] for k, v in r["digests"].items()} != ref["ranks"][i]:
                raise ValueError("Runtime tensors do not match checkpoint reconstruction")
        if any(v[:2] != b["digests"][k][:2] for k, v in a["digests"].items()):
            raise ValueError("Offline layout mismatch")
    return benchmarks(modelslim, ordered)


def benchmarks(base, ordered):
    rows = []
    for record in (base, ordered):
        for batch in BATCHES:
            bench = record["bench"][str(batch)]
            if bench["inputs"] != base["bench"][str(batch)]["inputs"]:
                raise ValueError("Unmatched benchmark prompts")
            rows.append(dict(mode=record["mode"], batch=batch, **stats(bench, batch)))
    return rows


def assessment(default, ordered, *, baseline="default"):
    result = {}
    for key, data in ((baseline, default), ("ordered", ordered)):
        if (data["dataset"], data["prompt_hash"], data["labels"]) != (DATA, PROMPTS, [32, 33, 34, 35]):
            raise ValueError("Unexpected GPQA inputs")
        if hashlib.sha256(json.dumps(data["gold"]).encode()).hexdigest() != TARGETS:
            raise ValueError("Unexpected GPQA targets")
        result[key] = describe(data)
    result["paired"] = paired(default, ordered)
    return result


def analyze(default, ordered, reference, offline):
    baseline = default["mode"]
    if baseline == "offline":
        rows = modelslim_execution(default, ordered, reference, offline)
    else:
        rows = execution(default, ordered, reference)
    counts = offline_counts(reference, offline)
    return dict(
        gpqa=assessment(default["gpqa"], ordered["gpqa"], baseline=baseline),
        benchmark=rows,
        offline_identical=sum(r["equal"] for r in counts),
        offline_total=len(counts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "ordered", "reference", "offline"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(*(json.loads(f.read_bytes()) for f in vars(args).values())), indent=2, allow_nan=False))
