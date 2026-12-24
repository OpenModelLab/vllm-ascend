# SPDX-License-Identifier: Apache-2.0
"""Check Qwen3.5 MoE trainer and target names without loading weight data."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def check(model_path):
    import torch
    from fsdp_turbo.models.qwen import Qwen3_5MoeForConditionalGeneration as Trainer
    from transformers import AutoConfig
    from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration as Target

    from vllm_ascend.quantization.online_reload import OnlineReload

    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        trainer = Trainer(cfg).to(dtype=torch.bfloat16)
    params = dict(trainer.named_parameters())
    if not all(t.is_meta for t in params.values()):
        raise RuntimeError("expected metadata only")
    # Only the model's name mapping is under test, not its execution or layout.
    target = torch.nn.Module()
    target.hf_to_vllm_mapper = Target.hf_to_vllm_mapper
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(model_path), revision=None),
        weight_transfer_config=SimpleNamespace(backend="hccl"),
    )
    guard = OnlineReload(target, config)
    src = set(json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"])
    missing = src - params.keys()
    if not missing or src != guard.expected.keys() or any(not n.startswith("mtp.") for n in missing):
        raise ValueError("expected a combined target and MTP checkpoint")
    if guard.optional != missing or params.keys() - src:
        raise ValueError("unexpected difference in target and trainer manifests")
    guard.begin(target)
    if not guard.accept(params.items()) or guard.incomplete():
        raise ValueError(guard.incomplete())
    guard.begin(target)
    absent = "lm_head.weight"
    if not guard.accept((n, t) for n, t in params.items() if n != absent) or absent not in (guard.incomplete() or ""):
        raise ValueError("omitted head did not fail closed")
    return dict(
        checkpoint=len(src),
        trainer=len(params),
        optional_mtp=len(missing),
        expert_tensors=sum(".experts." in n for n in params),
        missing_head=guard.incomplete(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.model)
    args.output.write_text(json.dumps(result))
    print("MANIFEST", result)
    print("PASS", args.output)
