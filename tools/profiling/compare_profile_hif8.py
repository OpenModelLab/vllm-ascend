# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen3.5 kernel traces on CPU, keeping profiler gaps separate from device work."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from tools.profiling.bench_load_hif8 import config
from tools.profiling.bench_stream_hif8 import SIZES
from tools.profiling.bench_stream_mxfp8 import digest
from tools.profiling.compare_load_hif8 import check_meta, expected_layout
from tools.profiling.compare_tp2_mxfp8 import DURATION, FIELDS, OUTSIDE, START, time_us
from tools.profiling.profile_qwen35_hif8 import CASES, REPEATS, STEPS, TIMED_STEPS, prompts

MODES = ("bf16", "online", "offline")
SAMPLE = "_categorical_sample_kernel"


def phase_times(times, batch):
    """Reduce each simultaneous batch first to avoid treating its requests as independent trials."""
    samples = {"prefill_ms": [], "tpot_ms": []}
    if len(times) != REPEATS:
        raise ValueError("Missing timed batch")
    for t in times:
        metrics = t["metrics"]
        if len(metrics) != batch or any(
            not (
                m["prefill_ms"] > 0
                and m["tpot_ms"] > 0
                and m["prefill_ms"] + TIMED_STEPS * m["tpot_ms"] <= t["seconds"] * 1000 < math.inf
            )
            for m in metrics
        ):
            raise ValueError("Invalid request timings")
        for key in samples:
            samples[key].append(median(m[key] for m in metrics))
    return {key: median(values) for key, values in samples.items()}


def verify_probe(probe, mode, *, pilot=False):
    cfg = probe["config"]
    expected = config(mode, True)
    expected.update(
        enforce_eager=False,
        max_num_seqs=32,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=8 * 1024**3,
        worker_extension_cls="tools.profiling.mxfp8_audit.MxAudit",
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=SIZES),
        profiler_config=dict(profiler="torch", torch_profiler_dir="TRACE", torch_profiler_with_stack=False),
    )
    if not pilot:
        expected.update(disable_log_stats=False)
    report = probe["interval"]
    if (
        cfg != expected
        or probe["mode"] != mode
        or not probe["card"].isdecimal()
        or report["layout"] != expected_layout(True, mode)
        or report["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader")
        or not report["pages"] == report["resident"] > 0
        or report["checkpoint_bytes"] != sum(v[0] for v in probe["meta"]["files"].values())
    ):
        raise ValueError("Wrong device, checkpoint, method, layout or engine configuration")
    if [r["case"] for r in probe["rows"]] != list(CASES):
        raise ValueError("Incomplete or reordered profile suite")
    for r in probe["rows"]:
        batch, length = CASES[r["case"]]
        times = r["timings"]
        if (
            r["inputs"] != digest(prompts(r["case"]))
            or r["steps"] != [[length] * batch] + [[1] * batch] * STEPS
            or r["replays"] != {str(batch): STEPS}
            or len(times) != (3 if pilot else REPEATS)
            or len({t["digest"] for t in times}) != 1
            or not all(0 < t["seconds"] < math.inf for t in times)
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in [r["digest"], times[0]["digest"]])
        ):
            raise ValueError("Unexpected prompts, schedule, replay count or output")


def backbones(rows, card):
    """Retain untagged Triton work on the same stream between the model boundaries."""
    if {r["Device_id"] for r in rows} != {card}:
        raise ValueError("Unexpected NPU")
    stops = [i for i, r in enumerate(rows) if r["Type"] == SAMPLE]
    if len(stops) != STEPS + 1 or any(r["Model ID"] != OUTSIDE for r in rows[stops[-1] + 1 :]):
        raise ValueError("Incomplete sampling timeline")
    begin = 0
    models = set()
    last_end = 0
    for step, stop in enumerate(stops):
        window = rows[begin:stop]
        begin = stop + 1
        kinds = [r["Type"] for r in window]
        if kinds.count("RmsNorm") != 1 or kinds.count("AddRmsNorm") != 80:
            raise ValueError("Incomplete backbone")
        part = window[kinds.index("RmsNorm") : len(kinds) - kinds[::-1].index("AddRmsNorm")]
        if (
            not part
            or part[0]["Type"] != "RmsNorm"
            or part[-1]["Type"] != "AddRmsNorm"
            or len({r["Stream ID"] for r in part}) != 1
        ):
            raise ValueError("Ambiguous backbone stream")
        ids = {r["Model ID"] for r in part} - {OUTSIDE}
        models.update(ids)
        if len(ids) != int(step > 0) or len(models) > 1:
            raise ValueError("Unexpected ACL graph boundary")
        for r in part:
            start = time_us(r, START)
            duration = time_us(r, DURATION)
            if start < last_end or duration <= 0:
                raise ValueError("Overlapping or invalid kernel timestamps")
            last_end = start + duration
        yield step, part


GROUPS = ("dynamic", "broadcast", "rescale", "linear", "gmm", "gate", "other")


def category(r, tokens):
    kind = r["Type"]
    shape = r["Output Shapes"].strip('"')
    types = r["Input Data Types"]
    if kind == "DynamicQuantV2":
        return "dynamic"
    if kind == "BroadcastTo" and types == "FLOAT;INT64" and shape == str(tokens):
        return "broadcast"
    if kind == "Mul" and types == "FLOAT;FLOAT" and shape in ("256,1024", "256,2048"):
        return "rescale"
    if kind == "GroupedMatmul":
        return "gmm"
    if kind == "MatMulV3" and shape in (f"{tokens},1", f"{tokens},256"):
        return "gate"
    if kind in ("MatMulV3", "QuantBatchMatmulV3"):
        return "linear"
    return "other"


def check_layout(part, counts, tokens, mode):
    quantized = mode != "bf16"
    required = dict(
        linear=190,
        gmm=80,
        gate=80,
        dynamic=270 if quantized else 0,
        rescale=80 if quantized else 0,
        broadcast=190 if quantized and tokens > 1 else 0,
    )
    if any(counts[k] != v for k, v in required.items()):
        raise ValueError(f"Unexpected projection or scale counts: {counts}")
    if quantized and Counter(r["Output Shapes"].strip('"') for r in part if category(r, tokens) == "rescale") != {
        "256,1024": 40,
        "256,2048": 40,
    }:
        raise ValueError("Wrong expert scale shapes")
    dtype = "DT_HIFLOAT8" if quantized else "DT_BF16"
    for r in part:
        key = category(r, tokens)
        if key == "dynamic" and (
            r["Input Data Types"] != "DT_BF16" or r["Output Data Types"] != "DT_HIFLOAT8;FLOAT;FLOAT"
        ):
            raise ValueError("Unexpected activation conversion")
        if key not in ("linear", "gmm", "gate"):
            continue
        expected = "DT_BF16" if key == "gate" else dtype
        rows = tokens * 8 if key == "gmm" else tokens
        if r["Input Data Types"].split(";")[:2] != [expected, expected] or not r["Output Shapes"].strip('"').startswith(
            f"{rows},"
        ):
            raise ValueError(f"Unexpected operand type or row count for {key}")


def activation_costs(part, categories):
    """Associate dynamic quantization with the next projection on this single stream."""
    pending = None
    costs = Counter()
    for r, key in zip(part, categories, strict=True):
        if key == "dynamic":
            if pending is not None:
                raise ValueError("Ambiguous activation order")
            pending = r
        elif key in ("linear", "gmm"):
            shape = r["Input Shapes"].strip('"').split(";")[0]
            if pending is None or not shape or pending["Input Shapes"].strip('"') != shape:
                raise ValueError("Unmatched activation shape or projection")
            costs[key] += time_us(pending, DURATION)
            pending = None
    if pending is not None:
        raise ValueError("Unused activation")
    return costs


def measure(rows, case, mode, card):
    batch, length = CASES[case]
    stats = []
    signatures = []
    for step, part in backbones(rows, card):
        count = batch if step else batch * length
        categories = [category(r, count) for r in part]
        counts = Counter(categories)
        check_layout(part, counts, count, mode)
        signature = digest([[r[k].strip().strip('"') for k in FIELDS] for r in part])
        if step > 1 and signatures[-1] != signature:
            raise ValueError("Graph kernel signature changed across replay steps")
        signatures.append(signature)
        start = time_us(part[0], START)
        span = time_us(part[-1], START) + time_us(part[-1], DURATION) - start
        sums = Counter()
        for key, r in zip(categories, part, strict=True):
            sums[key] += time_us(r, DURATION)
        total = sum(sums.values())
        dynamic = activation_costs(part, categories) if mode != "bf16" else Counter()
        stats.append(
            dict(
                mode=mode,
                case=case,
                step=step,
                tokens=count,
                signature=signature,
                span_us=float(span),
                busy_us=float(total),
                gap_us=float(span - total),
                dynamic_linear_us=float(dynamic["linear"]),
                dynamic_gmm_us=float(dynamic["gmm"]),
                **{key + "_us": float(sums[key]) for key in GROUPS},
                **{key + "_count": counts[key] for key in GROUPS},
            )
        )
    return stats


def compare(roots, *, pilot=False):
    probes = {m: json.loads((roots[m] / "probe.json").read_bytes()) for m in MODES}
    card = probes["online"]["card"]
    for m, p in probes.items():
        verify_probe(p, m, pilot=pilot)
        if p["card"] != card:
            raise ValueError("Changed physical device")
    if probes["online"]["meta"] != probes["bf16"]["meta"]:
        raise ValueError("BF16 and online profiles require the same source checkpoint")
    check_meta(dict(source=probes["online"]["meta"], offline=probes["offline"]["meta"]), True)
    stats = []
    summary = []
    for i, case in enumerate(CASES):
        cases = {m: p["rows"][i] for m, p in probes.items()}
        if any(cases["online"][key] != cases["offline"][key] for key in ("digest", "inputs")) or (
            cases["online"]["timings"][0]["digest"] != cases["offline"]["timings"][0]["digest"]
        ):
            raise ValueError("Online and offline outputs differ")
        by_mode = {}
        for m in MODES:
            with gzip.open(roots[m] / (case + ".csv.gz"), "rt", encoding="utf-8-sig", newline="") as f:
                parts = measure(list(csv.DictReader(f)), case, m, card)
            stats.extend(parts)
            by_mode[m] = parts
        if [r["signature"] for r in by_mode["online"]] != [r["signature"] for r in by_mode["offline"]]:
            raise ValueError("Online/offline kernel sequence mismatch")
        for m, parts in by_mode.items():
            durations = [t["seconds"] for t in cases[m]["timings"]]
            rate = CASES[case][0] * (TIMED_STEPS + 1) / median(durations)
            timing = {} if pilot else phase_times(cases[m]["timings"], CASES[case][0])
            for phase, block in (("prefill", parts[:1]), ("decode", parts[1:])):
                values = {key: mean(r[key] for r in block) for key in block[0] if key.endswith("_us")}
                summary.append(
                    dict(
                        case=case,
                        mode=m,
                        phase=phase,
                        steps=len(block),
                        tokens=block[0]["tokens"],
                        **values,
                        throughput=rate,
                        **timing,
                    )
                )
            print(case, m, "unprofiled tok/s", round(rate, 2))
    return dict(summary=summary, steps=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        p.add_argument("--" + mode, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = compare({mode: getattr(args, mode) for mode in MODES})
    with args.output.open("x") as out:
        json.dump(data, out, allow_nan=False)
