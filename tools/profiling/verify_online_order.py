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


def open_groups(keys):
    """Peak incomplete QKV and gate/up groups if the input order were followed."""
    pending = Counter()
    peak = 0
    for key in keys:
        if not key.startswith("model.layers."):
            continue
        prefix, part, suffix = key.rsplit(".", 2)
        if suffix != "weight":
            continue
        if part in ("q_proj", "k_proj", "v_proj"):
            total = 3
        elif part in ("gate_proj", "up_proj"):
            total = 2
        else:
            continue
        pending[prefix] += 1
        if pending[prefix] == total:
            del pending[prefix]
        peak = max(peak, len(pending))
    assert not pending
    return peak


def check_index(root, tmp):
    from vllm_ascend.model_loader.online_source import ordered_weights

    idx = "model.safetensors.index.json"
    config = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    for f in root.iterdir():
        if f.name != idx and f.is_file() and f.suffix in (".safetensors", ".json", ".txt", ".jinja"):
            (tmp / f.name).symlink_to(f)
    index = tmp / idx
    meta = json.loads((root / idx).read_text())
    mapping = meta["weight_map"]
    keys = sorted(mapping, key=lambda k: (k.rsplit(".", 2)[-2], k))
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

    name = "model.layers.35.self_attn.v_proj.weight"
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
    assert len(delivered) == len(keys) == 399 and set(delivered) == set(keys)
    before, after = open_groups(keys), open_groups(delivered)
    assert before == 72 and after == 1
    return dict(fields=len(keys), manifest_open_groups=before, stream_open_groups=after, rejected=bad)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        stats = check_index(args.model.resolve(), tmp)
        print("AUDIT", stats, flush=True)
        result = {}
        if not args.check_only:
            trace = tmp / "trace.json"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "tools.profiling.online_quant_memory",
                    str(tmp),
                    "--ordered",
                    "--output",
                    str(trace),
                ],
                check=True,
            )
            result = json.loads(trace.read_text())
            result["model"] = str(args.model)
        result["order_check"] = stats
        args.output.write_text(json.dumps(result))
    print("PASS", args.output)


if __name__ == "__main__":
    main()
