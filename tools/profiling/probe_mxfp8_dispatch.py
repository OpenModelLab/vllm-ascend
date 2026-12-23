"""Isolate the online method's forwarding cost on already loaded weights.

This eager-only diagnostic is separate from the real offline comparison.
Run as python -m tools.profiling.probe_mxfp8_dispatch /path/to/Qwen3-8B --output dispatch.json.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from tools.profiling.bench_qwen3_mxfp8 import workload
from tools.profiling.mxfp8_audit import MxAudit


class DispatchProbe(MxAudit):
    def mx_dispatch(self, direct):
        from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod

        if not self.vllm_config.model_config.enforce_eager:
            raise RuntimeError("Dispatch probe requires eager execution")
        if not hasattr(self, "mx_originals"):
            methods = [
                (layer, layer.quant_method)
                for layer in self.model_runner.model.modules()
                if isinstance(getattr(layer, "quant_method", None), AscendOnlineLinearMethod)
            ]
            if len(methods) != 144:
                raise RuntimeError("Expected 144 online projections")
            # CustomLinearOp can cache the method when the layer is created.
            holders = list(methods)
            for layer, method in methods:
                op = getattr(layer, "custom_op", None)
                if getattr(op, "quant_method", None) is method:
                    holders.append((op, method))
            self.mx_originals = holders
        for layer, method in self.mx_originals:
            layer.quant_method = method.adapter if direct else method
        return self.mx_check_stability()


def probe(llm, batch):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, seed=42)
    prompts = workload(llm.get_tokenizer(), batch, 128)
    expected = None
    samples = []
    # Warm up both paths. RPC and output validation stay outside the timer.
    for step, path in enumerate("ABBA" * 5):
        checked = llm.collective_rpc("mx_dispatch", args=(path == "B",))
        if len(checked) != 1 or checked[0] != 144:
            raise RuntimeError("Unstable projection storage")
        start = perf_counter()
        results = llm.generate(prompts, params, use_tqdm=False)
        elapsed = perf_counter() - start
        ids = [list(r.outputs[0].token_ids) for r in results]
        if expected is None:
            expected = ids
        if len(ids) != batch or any(len(x) != 64 for x in ids) or ids != expected:
            raise RuntimeError("Changing dispatch changed generated tokens")
        if step >= 4:
            samples.append({"path": path, "seconds": elapsed})
    medians = [median(x["seconds"] for x in samples if x["path"] == p) for p in "AB"]
    print("DISPATCH", batch, medians[1] / medians[0], flush=True)
    return {"batch": batch, "online_over_direct": medians[1] / medians[0], "samples": samples}


def run(model, output):
    from vllm import LLM

    llm = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        quantization_config={"linear": "mxfp8"},
        worker_extension_cls="tools.profiling.probe_mxfp8_dispatch.DispatchProbe",
        enforce_eager=True,
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        enable_prefix_caching=False,
        disable_log_stats=False,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.35,
        seed=42,
    )
    llm.collective_rpc("mx_inspect")
    try:
        data = [probe(llm, batch) for batch in (1, 8)]
    finally:
        llm.collective_rpc("mx_dispatch", args=(False,))
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.output)
