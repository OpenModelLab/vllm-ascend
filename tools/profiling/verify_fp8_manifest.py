# SPDX-License-Identifier: Apache-2.0
"""Check Qwen3.5 and GLM-5.3-Flash block FP8 manifest integrity without materializing a model."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path


def audit(root):
    import torch
    from transformers import AutoConfig

    from vllm_ascend.model_loader.online_source import ordered_weights

    config = AutoConfig.from_pretrained(root, local_files_only=True)
    idx = "model.safetensors.index.json"
    source = json.loads((root / idx).read_text())["weight_map"]
    scales = sorted(k for k in source if k.endswith(".weight_scale_inv"))
    glm = config.model_type == "glm5_next"
    assert len(scales) == (37338 if glm else 31745)
    broken = "model.language_model.layers.39.mlp.experts.255.down_proj.weight_scale_inv"
    if glm:
        broken = "model.language_model.layers.44.mlp.experts.287.down_proj.weight_scale_inv"
    assert broken in scales
    rejected = {}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for name in set(source.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Unexpected shard {name}")
            (tmp / name).symlink_to(root / name)
        index = tmp / idx

        def reject(case, mapping, reason):
            index.write_text(json.dumps({"weight_map": mapping}))
            try:
                next(ordered_weights(tmp, config))
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                rejected[case] = str(exc)
            else:
                raise AssertionError(f"Accepted {case}")

        missing = dict(source)
        del missing[broken]
        reject("missing_scale", missing, "missing")
        del missing[broken.removesuffix("_scale_inv")]
        reject("missing_pair", missing, "missing")
        wrong = dict(source)
        wrong[broken] = next(f for f in source.values() if f != source[broken])
        reject("wrong_scale_shard", wrong, "wrong shard")
        # All scale keys precede all weights. A valid stream must still pair
        # the actual E4M3 weight with its scale before yielding another key.
        order = sorted(source, key=lambda k: (not k.endswith("_scale_inv"), k))
        index.write_text(json.dumps({"weight_map": {k: source[k] for k in order}}))
        pending = None
        pairs = Counter()
        seen = set()
        for key, value in ordered_weights(tmp, config):
            assert key not in seen and value.device.type == "cpu"
            seen.add(key)
            if pending is not None:
                assert key == pending + "_scale_inv"
                assert value.dtype in (torch.float32, torch.bfloat16)
                if glm:
                    assert value.dtype == torch.float32
                pairs["mtp" if key.startswith(("mtp.", "model.language_model.layers.45.")) else "language"] += 1
                pending = None
            elif value.dtype == torch.float8_e4m3fn:
                pending = key
            else:
                assert not key.endswith("_scale_inv")
        assert pending is None and seen == source.keys() and sum(pairs.values()) == len(scales)
    return dict(keys=len(seen), pairs=dict(pairs), rejected=rejected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stats = audit(args.model.resolve())
    print("AUDIT", stats, flush=True)
    args.output.write_text(json.dumps(stats))
    print("PASS", args.output)
