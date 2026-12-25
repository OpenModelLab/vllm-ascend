# SPDX-License-Identifier: Apache-2.0
"""Cross-check Qwen3.5-35B-A3B INT8 scale storage after generation.

This probe is for the default W8A8_DYNAMIC layout with fused MC2 disabled.
Run with a fresh output file and capture the engine log for compare_storage.
"""

import argparse
import json
import math
import os
from pathlib import Path

from tools.profiling.bench_int8_startup import config
from tools.profiling.compare_int8_startup import expected_layout
from tools.profiling.compare_parallel_load_memory import (
    check_scale_summary,
    expected_shapes,
    int8_derived_scales,
    int8_storage,
)
from tools.profiling.run_int8_startup import check_cards
from tools.profiling.verify_qwen3_int8 import check_generation


class ScaleAudit:
    def inspect_int8_scales(self):
        import torch

        from tools.profiling.bench_load_hif8 import inspect_layout

        model = self.model_runner.model
        modules = dict(model.named_modules())
        layout = inspect_layout(model)
        # Independently check storage across the whole model. For this model
        # all covered buffers, including derived scales, must be distinct.
        seen = set()

        def size(t):
            storage = t.untyped_storage()
            addr = storage.data_ptr()
            if t.device != torch.device("npu", torch.npu.current_device()) or not addr or addr in seen:
                raise ValueError("unexpected device or shared allocation")
            seen.add(addr)
            return storage.nbytes()

        measured = {}
        for name, (_, tensors) in layout.items():
            path, attr = name.rsplit(".", 1)
            layer = modules[path]
            if hasattr(layer, "fused_w1_scale") or hasattr(layer, "fused_w2_scale"):
                raise ValueError("expected fused MC2 disabled")
            base = {k: size(getattr(layer, k)) for k in tensors}
            scale = getattr(layer, attr + "_scale")
            derived = getattr(layer, attr + "_scale_fp32", None)
            extra = 0
            if derived is not None:
                if derived.dtype != torch.float32 or not torch.equal(derived.cpu(), scale.cpu().float()):
                    raise ValueError(f"wrong FP32 scale at {name}")
                extra = size(derived)
            measured[name] = dict(base=base, derived=extra)
        return json.dumps(dict(rank=self.rank, device=torch.npu.current_device(), layout=layout, measured=measured))


def compare_storage(data, log):
    topology = data["topology"]
    cards = check_cards(topology, data["cards"])
    if [s.strip() for s in data["answers"]] != ["Paris", "42", "北京"]:
        raise ValueError("invalid short answers")
    world = len(cards)
    shapes = expected_shapes("moe", world, topology.startswith("ep"))
    layout = expected_layout(topology, "int8")
    logical, pad = int8_storage(shapes)
    source = 2 * sum(math.prod(shape) for shape in shapes.values())
    derived = int8_derived_scales(shapes)
    expected = sorted(range(world))
    summaries = [json.loads(s.split("OQ_SUMMARY ", 1)[1]) for s in log.splitlines() if "OQ_SUMMARY " in s]
    summaries.sort(key=lambda r: r["rank"])
    if [s["rank"] for s in summaries] != expected or [a["rank"] for a in data["audits"]] != expected:
        raise ValueError("missing or duplicate rank")
    rows = []
    for rank, (s, a) in enumerate(zip(summaries, data["audits"], strict=True)):
        if (
            a["device"] != rank
            or a["layout"] != layout
            or a["measured"].keys() != layout.keys()
            or s["status"] != "ok"
            or s["stats_errors"]
            or s["failed"]
            or s["phase"] != "load"
            or s["targets"] != 230
            or s["converted"] != 230
            or s["source_bytes"] != source
            or s["target_bytes"] != logical + pad
        ):
            raise ValueError("unexpected coverage, source or base storage")
        check_scale_summary(s, derived)
        base = linear = w13 = 0
        for name, (_, tensors) in layout.items():
            attr = name.rsplit(".", 1)[1]
            item = a["measured"][name]
            *group, k, n = tensors[attr][0]
            count = math.prod(group) * n
            expected_base = {
                attr: math.prod(group) * k * (n + (-n % 32)),
                attr + "_scale": count * 2,
                attr + "_offset": count * 2,
            }
            extra = 0 if attr == "w2_weight" else 4 * count
            if item["base"] != expected_base or item["derived"] != extra:
                raise ValueError(f"unexpected resident storage at {name}")
            base += sum(item["base"].values())
            if attr == "weight":
                linear += item["derived"]
            else:
                w13 += item["derived"]
        if (base, linear + w13) != (s["target_bytes"], s["derived_scale_bytes"]):
            raise ValueError("summary differs from actual storage")
        rows.append(
            dict(
                topology=topology,
                rank=rank,
                card=int(cards[rank]),
                source_bytes=source,
                target_bytes=base,
                nz_padding_bytes=pad,
                linear_fp32_bytes=linear,
                w13_fp32_bytes=w13,
                derived_scale_bytes=linear + w13,
                total_target_bytes=base + linear + w13,
            )
        )
    return rows


def run(root, topology):
    from vllm import LLM

    cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    check_cards(topology, cards)
    opts = config(topology, "int8")
    del opts["worker_cls"]
    llm = LLM(model=str(root), worker_extension_cls="tools.profiling.verify_int8_scale_storage.ScaleAudit", **opts)
    try:
        answers = check_generation(llm)
        audits = sorted(map(json.loads, llm.collective_rpc("inspect_int8_scales")), key=lambda a: a["rank"])
        return dict(topology=topology, cards=cards, answers=answers, audits=audits)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("topology", choices=("tp2", "ep2", "tp4", "ep4"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("expected a fresh output")
    data = run(args.root, args.topology)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
    print("CHECKED", args.topology, data["answers"], flush=True)
