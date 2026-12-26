# SPDX-License-Identifier: Apache-2.0
"""Make a private Qwen3-8B vocabulary boundary fixture without changing tokenizer IDs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

TABLES = ("model.embed_tokens.weight", "lm_head.weight")
INDEX = "model.safetensors.index.json"
ORIGINAL = 151936
TRIMMED = 151669


def boundary(config, tokenizer, special):
    if (
        config["model_type"] != "qwen3"
        or config["vocab_size"] != ORIGINAL
        or config["hidden_size"] != 4096
        or config["num_hidden_layers"] != 36
        or config.get("tie_word_embeddings")
        or config.get("quantization_config")
    ):
        raise ValueError("expected untied BF16 Qwen3-8B")
    ids = set(tokenizer["model"]["vocab"].values())
    ids.update(item["id"] for item in tokenizer["added_tokens"])
    if min(ids) < 0 or max(ids) + 1 != TRIMMED:
        raise ValueError("unexpected tokenizer ID range")
    for source in (config, special):
        for k, v in source.items():
            if k.endswith("_token_id") and v is not None:
                if any(not 0 <= x < TRIMMED for x in (v if isinstance(v, list) else [v])):
                    raise ValueError("cannot trim a special token")
    return TRIMMED


def prepare(root, dest):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = root.resolve()
    if dest.resolve().is_relative_to(root):
        raise ValueError("choose a private directory outside the source")
    config = json.loads((root / "config.json").read_bytes())
    tokenizer = (root / "tokenizer.json").read_bytes()
    n = boundary(config, json.loads(tokenizer), json.loads((root / "generation_config.json").read_bytes()))
    index = json.loads((root / INDEX).read_bytes())
    mapping = index["weight_map"]
    changed = {mapping[k] for k in TABLES}
    dest.mkdir(mode=0o700)
    for f in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "generation_config.json"):
        (dest / f).symlink_to(root / f)
    digests = {}
    verified = 0
    for name in sorted(set(mapping.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid shard")
        if name not in changed:
            (dest / name).symlink_to(root / name)
            continue
        with safe_open(root / name, framework="pt", device="cpu") as handle:
            keys = handle.keys()
            tensors = {k: handle.get_tensor(k) for k in keys}
            for k in TABLES:
                if k not in tensors:
                    continue
                t = tensors[k]
                if list(t.shape) != [ORIGINAL, 4096] or t.dtype != torch.bfloat16:
                    raise ValueError("wrong vocabulary tensor")
                tensors[k] = t[:n]
                digests[k] = hashlib.sha256(tensors[k].view(torch.uint8).numpy()).hexdigest()
            save_file(tensors, dest / name, metadata=handle.metadata())
            with safe_open(dest / name, framework="pt", device="cpu") as check:
                for k, v in tensors.items():
                    if not torch.equal(check.get_tensor(k).view(torch.uint8), v.view(torch.uint8)):
                        raise ValueError("modified retained bytes")
                    verified += 1
            del tensors
    if set(digests) != set(TABLES):
        raise ValueError("missing vocabulary tensors")
    index["metadata"]["total_size"] -= 2 * (ORIGINAL - n) * 4096 * 2
    config["vocab_size"] = n
    (dest / "config.json").write_text(json.dumps(config))
    (dest / INDEX).write_text(json.dumps(index))
    return dict(
        original=ORIGINAL,
        vocab=n,
        padded=(n + 63) // 64 * 64,
        verified=verified,
        retained=digests,
        tokenizer=hashlib.sha256(tokenizer).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    result = prepare(args.root, args.dest)
    with args.report.open("x") as f:
        json.dump(result, f)
    print("PASS", result["vocab"], result["padded"], result["verified"])
