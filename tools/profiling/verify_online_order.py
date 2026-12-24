# SPDX-License-Identifier: Apache-2.0
"""Stress the strict Qwen3 loader with a temporary, interleaved checkpoint index."""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


def group(key):
    """Track only main-model projections consumed by a fused loading unit."""
    if not key.startswith(("model.layers.", "model.language_model.layers.")):
        return None
    prefix, _, name = key.removesuffix(".weight").rpartition(".")
    for kind, parts in (
        ("qkv", ("q_proj", "k_proj", "v_proj")),
        ("gate_up", ("gate_proj", "up_proj")),
        ("qkvz", ("in_proj_qkv", "in_proj_z")),
        ("ba", ("in_proj_b", "in_proj_a")),
        ("experts", ("gate_up_proj", "down_proj")),
    ):
        if name in parts and (kind != "experts" or prefix.endswith(".experts")):
            return (prefix, kind), parts.index(name), len(parts)
    return None


def open_groups(keys):
    """Peak incomplete projection groups if the input order were followed."""
    pending = Counter()
    peak = 0
    for key in keys:
        part = group(key)
        if part is None:
            continue
        prefix, _, total = part
        pending[prefix] += 1
        if pending[prefix] == total:
            del pending[prefix]
        peak = max(peak, len(pending))
    assert not pending
    return peak


def check_index(root, tmp):
    from vllm_ascend.model_loader.online_source import ordered_weights

    idx = "model.safetensors.index.json"
    config = json.loads((root / "config.json").read_text(), object_hook=lambda obj: SimpleNamespace(**obj))
    moe = config.model_type == "qwen3_5_moe"
    if moe:
        # Match the runtime's nested defaults (e.g. tie_word_embeddings).
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(root, local_files_only=True)
    for f in root.iterdir():
        if f.name != idx and f.is_file() and f.suffix in (".safetensors", ".json", ".txt", ".jinja"):
            (tmp / f.name).symlink_to(f)
    index = tmp / idx
    meta = json.loads((root / idx).read_text())
    mapping = meta["weight_map"]
    # Put every first fragment before any second fragment, across all layers.
    keys = sorted(mapping, key=lambda k: ((g[1] if (g := group(k)) else 3), k))
    bad = {}

    def reject(case, raw, expected):
        index.write_text(raw)
        try:
            next(ordered_weights(tmp, config))
        except ValueError as e:
            if expected not in str(e):
                raise
            bad[case] = str(e)
        else:
            raise AssertionError(f"Accepted {case}")

    name = "model.language_model.layers.39.mlp.experts.down_proj" if moe else "model.layers.35.self_attn.v_proj.weight"
    missing = dict(mapping)
    del missing[name]
    reject("missing", json.dumps({"weight_map": missing}), "missing")
    duplicate = json.dumps({"weight_map": mapping}).replace(
        '{"weight_map": {', '{"weight_map": {' + json.dumps(name) + ':"duplicate",', 1
    )
    reject("duplicate", duplicate, "Duplicate checkpoint index entry")
    wrong = dict(mapping)
    wrong[name] = next(f for f in mapping.values() if f != mapping[name])
    reject("wrong_file", json.dumps({"weight_map": wrong}), "wrong shard")

    meta["weight_map"] = {k: mapping[k] for k in keys}
    index.write_text(json.dumps(meta))
    delivered = [name for name, _ in ordered_weights(tmp, config)]
    assert len(delivered) == len(keys) == (1811 if moe else 399) and set(delivered) == set(keys)
    before, after = open_groups(keys), open_groups(delivered)
    assert before == (150 if moe else 72) and after == 1
    return dict(fields=len(keys), manifest_open_groups=before, stream_open_groups=after, rejected=bad)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--graph", action="store_true", help="Also check decode replay on Qwen3.5 MoE")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        stats = check_index(args.model.resolve(), tmp)
        print("AUDIT", stats, flush=True)
        result = {}
        if not args.check_only:
            moe = stats["fields"] == 1811
            if args.graph and not moe:
                p.error("--graph requires Qwen3.5 MoE")
            tool = "verify_qwen35_mxfp8_moe" if moe else "online_quant_memory"
            extra = ["--source", "mixed", "--trace"] if moe else []
            if args.graph:
                extra.append("--graph")
            trace = tmp / "result.json"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "tools.profiling." + tool,
                    str(tmp),
                    *extra,
                    "--ordered",
                    "--output",
                    str(trace),
                ],
                check=True,
            )
            result = json.loads(trace.read_text())
            if moe:
                args.output.with_suffix(".trace.json").write_bytes(trace.with_suffix(".trace.json").read_bytes())
            result["model"] = str(args.model)
        result["order_check"] = stats
        args.output.write_text(json.dumps(result))
    print("PASS", args.output)


if __name__ == "__main__":
    main()
