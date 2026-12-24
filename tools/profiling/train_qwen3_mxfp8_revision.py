"""Create revision B with one BF16 policy-gradient step on a local Qwen3-8B."""

import argparse
import json
import shutil
from pathlib import Path


def train(src, dst, *, save_model=None):
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose one NPU")
    torch.npu.set_device(0)
    torch.manual_seed(42)
    cfg = json.loads((src / "config.json").read_text())
    if cfg["model_type"] != "qwen3" or cfg["num_hidden_layers"] != 36 or cfg.get("quantization_config"):
        raise ValueError("Expected BF16 Qwen3-8B")
    dst.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
    )
    model.to("npu:0").train()
    optim = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Expected BF16 trainer parameters")
    # Sample from the two-action policy. Reward is +1 for selecting the
    # correct next integer and -1 otherwise. This tests transfer, not convergence.
    questions = ["Next after 41? A: 42. B: 40. Answer:", "Next after 17? A: 16. B: 18. Answer:"]
    batch = tok(questions, padding=True, return_tensors="pt").to("npu:0")
    ids = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Need single-token actions")
    labels = torch.tensor([x[0] for x in ids], device="npu:0")
    logits = model(**batch, use_cache=False).logits[:, -1].index_select(1, labels).float()
    logps = torch.log_softmax(logits, dim=-1)
    actions = torch.multinomial(logps.detach().cpu().exp(), 1)
    rewards = 2 * (actions.flatten() == torch.tensor([0, 1])).float() - 1
    loss = -(logps.gather(1, actions.npu()).flatten() * rewards.npu()).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
    if not norm.item() > 0:
        raise ValueError("Expected nonzero gradients")
    optim.step()
    torch.npu.synchronize()
    optim.zero_grad(set_to_none=True)
    result = dict(
        loss=loss.item(),
        gradient_norm=norm.item(),
        actions=actions.flatten().tolist(),
        rewards=rewards.tolist(),
        params=len(list(model.parameters())),
    )
    print("TRAIN", result, flush=True)
    model.cpu()
    if save_model is None:
        model.save_pretrained(dst, max_shard_size="4GB", safe_serialization=True)
    else:
        save_model(model, dst)
    # Keep model and tokenizer configuration exactly equal to A.
    for name in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
        "chat_template.jinja",
    ):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    (dst / "training.json").write_text(json.dumps(result, allow_nan=False))
    print("PASS", dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train(args.model, args.output)
