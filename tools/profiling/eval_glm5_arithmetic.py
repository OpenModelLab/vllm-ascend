# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 Flash same-topology arithmetic controls for BF16 and online HiF8."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tools.profiling.verify_glm5_online import ARITHMETIC, SPEC


def problems():
    for a in range(10):
        for b in range(10):
            if a + b < 10:
                yield f"{a} + {b} =", a + b
            if a >= b:
                yield f"{a} - {b} =", a - b


def prompt_ids(tokenizer, question):
    message = "Calculate the expression and reply with just one digit.\n" + question
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
    )
    if not template.endswith("<|assistant|><think>"):
        raise ValueError("Unexpected assistant prefix")
    # Use the empty reasoning block from the template's completed-assistant branch.
    return tokenizer.encode(template + "</think>", add_special_tokens=False)


class ArithmeticAudit:
    def arithmetic_weights(self, source):
        import torch
        from vllm.distributed import get_ep_group, get_tp_group

        from tools.profiling.verify_glm5_online import GlmAudit

        if source == "online":
            return GlmAudit.inspect_glm(self)
        rows = []
        for name, layer in self.get_model().named_modules():
            if not name.startswith("language_model.model.layers.") or ".mlp." not in name:
                continue
            if name.endswith((".gate_up_proj", ".down_proj")):
                keys = ["weight"]
            elif name.endswith(".experts.routed_experts"):
                keys = ["w13_weight", "w2_weight"]
            else:
                continue
            for key in keys:
                w = getattr(layer, key)
                if w.dtype != torch.bfloat16 or w.device.type != "npu":
                    raise ValueError(f"Expected BF16 on NPU for {name}")
                rows.append(dict(name=name, key=key, shape=list(w.shape), bytes=w.nbytes))
        return json.dumps(
            dict(
                rank=get_tp_group().rank_in_group,
                ep_rank=get_ep_group().rank_in_group,
                allocated=torch.npu.memory_allocated(),
                peak=torch.npu.max_memory_allocated(),
                rows=rows,
            )
        )


def evaluate(llm):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(d) != 1 for d in digits) or len({d[0] for d in digits}) != 10:
        raise ValueError("Expected ten distinct digits")
    labels = [d[0] for d in digits]
    raw = []
    for prompt, expected in [("2 + 2 =", 4), *ARITHMETIC]:
        length = 12 if not raw else 6
        request = llm.generate(
            [prompt], SamplingParams(temperature=0, seed=42, max_tokens=length, ignore_eos=not raw), use_tqdm=False
        )[0]
        out = request.outputs[0]
        raw.append(
            dict(
                prompt=prompt,
                expected=expected,
                text=out.text,
                ids=list(out.token_ids),
                inputs=list(request.prompt_token_ids),
            )
        )
    print("RAW_DONE", len(raw), flush=True)
    tasks = list(problems())
    inputs = [prompt_ids(tokenizer, q) for q, _ in tasks]
    params = SamplingParams(temperature=0, max_tokens=1, seed=42, logprob_token_ids=labels)
    answers = []
    for i in range(0, len(inputs), 2):
        prompts = [dict(prompt_token_ids=x) for x in inputs[i : i + 2]]
        outputs = llm.generate(prompts, params, use_tqdm=False)
        for j, (ref, row) in enumerate(zip(inputs[i : i + 2], outputs, strict=True), i):
            if list(row.prompt_token_ids) != ref:
                raise ValueError("Prompt order changed")
            out = row.outputs[0]
            scores = [out.logprobs[0][x].logprob for x in labels]
            question, expected = tasks[j]
            answers.append(
                dict(question=question, expected=expected, inputs=ref, token=out.token_ids[0], scores=scores)
            )
    return dict(raw=raw, labels=labels, answers=answers)


def run(args):
    from vllm import LLM

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if len(cards) != 8 or sorted(cards) != list("01234567"):
        raise ValueError("Expected eight distinct devices")
    options = {}
    if args.source == "online":
        options.update(
            quantization_config=dict(linear=SPEC, moe=SPEC, ignore=["*.self_attn.*", "visual.*", "*.visual.*"]),
            load_format="ascend_online",
        )
    hashes = {
        f: hashlib.sha256((args.model / f).read_bytes()).hexdigest()
        for f in (
            "config.json",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    }
    start = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        enforce_eager=True,
        seed=42,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=2 * 1024**3,
        gpu_memory_utilization=0.94,
        worker_extension_cls="tools.profiling.eval_glm5_arithmetic.ArithmeticAudit",
        logprobs_mode="raw_logits",
        **options,
    )
    try:
        ready = time.perf_counter() - start
        ranks = sorted(
            map(json.loads, llm.collective_rpc("arithmetic_weights", args=(args.source,))), key=lambda r: r["rank"]
        )
        print("RANKS", [(r["rank"], r["ep_rank"], r["allocated"], len(r["rows"])) for r in ranks], flush=True)
        return dict(source=args.source, cards=cards, ranks=ranks, ready=ready, hashes=hashes, **evaluate(llm))
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", choices=("bf16", "online"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False)
    print("PASS", args.source, len(report["answers"]), flush=True)
