# SPDX-License-Identifier: Apache-2.0
"""Review balanced, independent BF16 and HiF8 startup measurements offline."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from tools.profiling.bench_load_hif8 import METHODS, MODES, ORDER, config, launch_plan, read_cold_prefix, shapes


def expected_layout(moe, mode):
    result = {}
    for name, shape in shapes(moe).items():
        expert = len(shape) == 3
        attr = name.rsplit(".", 1)[-1]
        if mode == "bf16":
            tensors = {attr: [shape if expert else shape[::-1], "torch.bfloat16"]}
        else:
            scale = shape[:-2] + shape[-1:]
            tensors = {
                attr: [shape, "torch.uint8"],
                attr + "_scale": [scale, "torch.float32"],
                attr + "_offset": [scale, "torch.bfloat16"],
            }
        result[name] = [METHODS[mode][int(expert)], tensors]
    return result


def check_meta(meta, moe):
    if set(meta) != {"source", "offline"}:
        raise ValueError("Missing checkpoint")
    totals = {}
    for name, item in meta.items():
        files = item["files"]
        count = (14 if name == "source" else 41) if moe else 5
        if len(files) != count or any(
            Path(k).name != k or not k.endswith(".safetensors") or n <= 0 for k, (n, _) in files.items()
        ):
            raise ValueError("Unexpected shard inventory")
        for s in [item["index"], item["config"], *(h for _, h in files.values())]:
            if not re.fullmatch("[0-9a-f]{64}", s):
                raise ValueError("Invalid checkpoint hash")
        totals[name] = sum(n for n, _ in files.values())
    if not 0 < totals["offline"] < totals["source"]:
        raise ValueError("Expected smaller serialized HiF8 weights")
    return totals


def validate(trial, *, prefix=False):
    # The original sealed-file records predate the explicit cache field.
    cache = trial.get("cache", "warm")
    if cache not in ("warm", "cold"):
        raise ValueError("Unknown cache condition")
    cold = cache == "cold"
    prefetch = trial.get("prefetch", False)
    if type(prefetch) is not bool or (prefetch and not cold):
        raise ValueError("Invalid prefetch condition")
    rows = trial["rows"]
    schedule = [(i, m) for i, order in enumerate(ORDER, 1) for m in order]
    if prefix and not 0 < len(rows) < len(schedule):
        raise ValueError("Expected an incomplete nonempty journal")
    if [(r["round"], r["mode"]) for r in rows] != (schedule[: len(rows)] if prefix else schedule):
        raise ValueError("Unexpected startup order")
    moe = rows[0]["moe"]
    if type(moe) is not bool or len({r["card"] for r in rows}) != 1 or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("Require fresh processes on one card")
    totals = check_meta(trial["meta"], moe)
    # mincore counts whole pages per file. The analysis host may have
    # a different page size from the A5 server.
    page_sizes = {4096, 16384, 65536}
    identities = {}
    segments = trial.get("stages", [])
    starts = [seg["start"] for seg in segments]
    if segments and (not cold or starts != sorted(set(starts)) or starts[0] != 0 or starts[-1] >= len(rows)):
        raise ValueError("Invalid cold stage boundaries")
    for seg in segments:
        if (
            set(seg["identities"]) != {"offline", "source"}
            or seg["identities"]["source"] == seg["identities"]["offline"]
        ):
            raise ValueError("Invalid staged file identities")
    for index, row in enumerate(rows):
        mode = row["mode"]
        key = "offline" if mode == "offline" else "source"
        if index in starts:
            identities = {}
            recorded = segments[starts.index(index)]["identities"]
        if segments and recorded[key] != row["identity"]:
            raise ValueError("Unexpected checkpoint for this stage")
        files = trial["meta"][key]["files"]
        page_sizes = {p for p in page_sizes if sum((size + p - 1) // p for size, _ in files.values()) == row["pages"]}
        if row["moe"] != moe or row["config"] != config(mode, moe, cold=cold, prefetch=prefetch):
            raise ValueError("Inconsistent launch settings")
        if row["loader"] != ("AscendOnlineLoader" if mode == "online" else "DefaultModelLoader"):
            raise ValueError("Unexpected loader")
        if row["layout"] != expected_layout(moe, mode):
            raise ValueError(f"Unexpected {mode} dispatch or weight, scale or offset layout")
        if (
            not page_sizes
            or row["checkpoint_bytes"] != totals[key]
            or not 0 <= row["resident"] <= row["pages"]
            or (row["resident"] * 100 > row["pages"] if cold else row["resident"] != row["pages"])
            or not re.fullmatch("[0-9a-f]{64}", row["identity"])
            or identities.setdefault(key, (row["identity"], row["pages"])) != (row["identity"], row["pages"])
        ):
            raise ValueError("Changed checkpoint or missing file pages")
        if not (
            0 < row["load_return_s"] <= row["seconds"] <= row["init_s"] < math.inf
            and 0 <= row["cache_check_s"] < row["init_s"]
            and 0 <= row["before"] <= row["peak"]
            and 0 < row["allocated"] <= row["peak"]
            and len(row["tokens"]) == 8
            and all(type(t) is int and t >= 0 for t in row["tokens"])
        ):
            raise ValueError("Missing or invalid measurement")
    if len(identities) == 2 and identities["offline"][0] == identities["source"][0]:
        raise ValueError("Unexpected file alias")
    if len({tuple(r["tokens"]) for r in rows if r["mode"] != "bf16"}) > 1:
        raise ValueError("HiF8 generation mismatch")


def partial_progress(trial):
    """Report completed launches without a verdict for unbalanced schedules."""
    if trial.get("cache") != "cold":
        raise ValueError("Expected a cold journal")
    validate(trial, prefix=True)
    rows = trial["rows"]
    schedule = [(i, m) for i, order in enumerate(ORDER, 1) for m in order]
    next_round, next_mode = schedule[len(rows)]
    return dict(
        status="incomplete",
        completed=len(rows),
        planned=len(schedule),
        complete_rounds=len(rows) // len(MODES),
        counts={m: sum(r["mode"] == m for r in rows) for m in MODES},
        next_round=next_round,
        next_mode=next_mode,
    )


def compare(trial):
    validate(trial)
    rows = trial["rows"]
    times = {m: [r["seconds"] for r in rows if r["mode"] == m] for m in MODES}
    mid = {k: median(v) for k, v in times.items()}
    pairs = [t / b - 1 for t, b in zip(times["online"], times["bf16"], strict=True)]
    return dict(
        medians=mid,
        vs_bf16=mid["online"] / mid["bf16"] - 1,
        vs_offline=mid["online"] / mid["offline"] - 1,
        within_20pct=mid["online"] <= 1.2 * mid["bf16"],
        paired_vs_bf16=pairs,
    )


def trial_logs(trial, log):
    # The runner prints START before launching each child, and TRIAL only
    # after the child exits. That includes work finishing after load_weights.
    groups = re.split(r"(?m)^START (\d+) (bf16|online|offline)\s*$", log)[1:]
    if len(groups) != 3 * len(trial["rows"]):
        raise ValueError("Missing trial log")
    for i, row in enumerate(trial["rows"]):
        number, mode, lines = groups[3 * i : 3 * i + 3]
        end = re.findall(r"(?m)^TRIAL (\d+) (\w+) ([\d.]+) (\d+)\s*$", lines)
        if (int(number), mode) != (row["round"], row["mode"]) or end != [
            (number, mode, str(row["seconds"]), str(row["peak"]))
        ]:
            raise ValueError("Mismatched trial log")
        # The child is already gone at TRIAL. Trailing messages cannot
        # prove model conversion or a completed background read.
        yield row, re.split(r"(?m)^TRIAL ", lines, maxsplit=1)[0]


def resumed_log(trial, journal, previous, current):
    """Join one cold restart at the verified journal boundary."""
    from tools.profiling.bench_load_hif8 import resume_cold

    validate(trial)
    rows, stages = trial["rows"], trial.get("stages", [])
    if len(stages) != 2:
        raise ValueError("Expected a single cold restart")
    first = rows[0]
    prefix, old = resume_cold(
        journal, trial["meta"], first["moe"], first["card"], prefetch=trial.get("prefetch", False)
    )
    n = len(prefix)
    if n != stages[1]["start"] or old != stages[:1] or prefix != rows[:n]:
        raise ValueError("Resumed record differs from journal")
    # A killed child can leave an extra START without a successful TRIAL.
    # Only discard that specific next attempt. Keep all completed launches.
    starts = list(re.finditer(r"(?m)^START (\d+) (bf16|online|offline)\s*$", previous))
    if len(starts) == n + 1:
        tail = starts[-1]
        if tail.groups() != (str(rows[n]["round"]), rows[n]["mode"]) or re.search(
            r"(?m)^TRIAL ", previous[tail.end() :]
        ):
            raise ValueError("Unexpected interrupted attempt")
        previous = previous[: tail.start()]
    for part, text in ((prefix, previous), (rows[n:], current)):
        if len(re.findall(r"(?m)^TRIAL ", text)) != len(part):
            raise ValueError("Wrong number of completed launches in stage")
        list(trial_logs({"rows": part}, text))
    return previous.rstrip() + "\n" + current


def conversion_metrics(moe):
    # Each fused expert module owns a pair of 3-D weights. Count the
    # pair once for dispatch, but include both tensors in the byte totals.
    weights = shapes(moe)
    experts = {k.rsplit(".", 1)[0] for k, v in weights.items() if len(v) == 3}
    linear = sum(len(v) == 2 for v in weights.values())
    schemes = {"AscendW8A8HIF8LinearMethod": linear}
    if experts:
        schemes["AscendW8A8HIF8FusedMoEMethod"] = len(experts)
    elements = sum(math.prod(v) for v in weights.values())
    channels = sum(math.prod(v[:-2]) * v[-1] for v in weights.values())
    source = 2 * elements
    target = elements + 6 * channels
    expected = dict(
        status="ok",
        phase="load",
        rank=0,
        device="npu:0",
        error_type=None,
        converted=sum(schemes.values()),
        targets=sum(schemes.values()),
        schemes=schemes,
        existing_repack=0,
        failed=0,
        stats_errors=0,
        source_bytes=source,
        target_bytes=target,
    )
    return expected, dict(
        linear=linear,
        expert_modules=len(experts),
        tensors=len(weights),
        source_bytes=source,
        code_bytes=elements,
        scale_bytes=4 * channels,
        offset_bytes=2 * channels,
        target_bytes=target,
    )


def check_conversion(event, expected, recipe, number):
    for key, value in expected.items():
        if key not in event or event[key] != value or type(event[key]) is not type(value):
            raise ValueError(f"Unexpected {key} in round {number}")
    if [json.loads(entry) for entry in event["recipes"]] != [recipe]:
        raise ValueError("Unexpected conversion recipe")


def audit_conversions(trial, log):
    """Cross-check HiF8 load events against independent projection sizes."""
    validate(trial)
    moe = trial["rows"][0]["moe"]
    expected, metrics = conversion_metrics(moe)
    target = metrics["target_bytes"]
    if log.count("OQ_SUMMARY ") != len(ORDER):
        raise ValueError("Expected one summary per online launch")
    records = []
    for row, lines in trial_logs(trial, log):
        events = [line for line in lines.splitlines() if "OQ_SUMMARY " in line]
        if len(events) != int(row["mode"] == "online"):
            raise ValueError("Unexpected summary count for load mode")
        if not events:
            continue
        prefix, payload = events[0].split("OQ_SUMMARY ", 1)
        if f"(MainProcess pid={row['pid']})" not in prefix:
            raise ValueError("Mismatched summary process")
        event = json.loads(payload)
        check_conversion(event, expected, row["config"]["quantization_config"]["linear"], row["round"])
        if not target <= row["allocated"] <= row["peak"]:
            raise ValueError("Final allocation does not cover the target tensors")
        records.append(
            dict(
                round=row["round"],
                pid=row["pid"],
                final_bytes=row["allocated"],
                other_bytes=row["allocated"] - target,
                peak_bytes=row["peak"],
            )
        )
    return dict(**metrics, records=records)


def prefetch_timings(trial, log):
    """Check the actual background reads for each launch, including short shard lists."""
    if not trial.get("prefetch") or "Failed to prefetch" in log:
        raise ValueError("Expected a successful prefetch suite")
    elapsed = []
    for row, lines in trial_logs(trial, log):
        mode = row["mode"]
        starts = re.findall(r"into page cache started .*num_threads=(\d+), block_size=(\d+) bytes", lines)
        finishes = re.findall(r"into page cache finished in ([\d.]+)s", lines)
        files = trial["meta"]["offline" if mode == "offline" else "source"]["files"]
        completed = re.findall(r"Prefetching checkpoint files: \d+% \((\d+)/(\d+)\)", lines)
        # vLLM logs at most one milestone per shard, even for fewer than ten files.
        n = len(files)
        expected = [(str(max(i, math.ceil(i * n / 10))), str(n)) for i in range(1, min(10, n) + 1)]
        if (
            starts != [("2", "16777216")]
            or len(finishes) != 1
            or not 0 < float(finishes[0]) < math.inf
            or completed != expected
        ):
            raise ValueError("Incomplete or incorrect background prefetch")
        elapsed.append(float(finishes[0]))
    return elapsed


def policy_summary(trial):
    result = compare(trial)
    rows = trial["rows"]
    result["ranges"] = {}
    for mode in MODES:
        times = [row["seconds"] for row in rows if row["mode"] == mode]
        result["ranges"][mode] = [min(times), max(times)]
    # Drop the same complete round from each arm. This is a sensitivity
    # diagnostic only. The verdict above always includes all six rounds.
    omitted = []
    for skip in range(1, len(ORDER) + 1):
        mid = {
            m: median(r["seconds"] for r in rows if r["mode"] == m and r["round"] != skip) for m in ("bf16", "online")
        }
        omitted.append(mid["online"] / mid["bf16"] - 1)
    result["omit_round_vs_bf16"] = omitted
    return result


def compare_io_policies(lazy, prefetched, log):
    """Compare two complete, independent cold suites measured on one device."""
    if (
        lazy.get("cache") != "cold"
        or prefetched.get("cache") != "cold"
        or lazy.get("prefetch", False)
        or not prefetched.get("prefetch")
    ):
        raise ValueError("Expected cold lazy and prefetch suites, in that order")
    baseline = policy_summary(lazy)
    other = policy_summary(prefetched)
    if lazy["meta"] != prefetched["meta"]:
        raise ValueError("Checkpoint manifests differ between policies")
    rows = lazy["rows"] + prefetched["rows"]
    if len({r["card"] for r in rows}) != 1 or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("Both policies require independent processes on the same card")
    for mode in MODES:
        samples = [r for r in rows if r["mode"] == mode]
        if len({(r["pages"], tuple(r["tokens"])) for r in samples}) != 1:
            raise ValueError(f"Changed page count or generated tokens for {mode}")
    other["prefetch_seconds"] = prefetch_timings(prefetched, log)
    return dict(
        lazy=baseline,
        prefetch=other,
        prefetch_vs_lazy={m: other["medians"][m] / baseline["medians"][m] - 1 for m in MODES},
    )


def compare_paired_io(trial, log):
    """Check adjacent lazy/prefetch loads against one private cold checkpoint."""
    if (
        trial.get("paired_io") is not True
        or trial.get("cache") != "cold"
        or "prefetch" in trial
        or len(trial.get("stages", [])) != 1
    ):
        raise ValueError("Expected one paired cold stage")
    rows = trial["rows"]
    plan = list(launch_plan(paired_io=True))
    parts = re.split(r"(?m)^POLICY (lazy|prefetch)\s*$", log)
    if len(rows) != len(plan) or len(parts) != 1 + 2 * len(plan):
        raise ValueError("Incomplete paired I/O run")
    if re.search(r"(?m)^(?:START|TRIAL|POLICY) |OQ_SUMMARY |Failed to prefetch", parts[0]):
        raise ValueError("Unexpected log before first policy")
    suites = {
        name: dict(meta=trial["meta"], stages=trial["stages"], rows=[], cache="cold", prefetch=name == "prefetch")
        for name in ("lazy", "prefetch")
    }
    logs = {name: [] for name in suites}
    last = 0
    for index, (row, (number, mode, ahead)) in enumerate(zip(rows, plan, strict=True)):
        label, lines = parts[1 + 2 * index : 3 + 2 * index]
        if (
            label != ("prefetch" if ahead else "lazy")
            or (row["round"], row["mode"]) != (number, mode)
            or row["config"]["safetensors_load_strategy"] != label
        ):
            raise ValueError("Invalid paired policy or launch order")
        start, end = row["start_ns"], row["end_ns"]
        if (
            type(start) is not int
            or type(end) is not int
            or not last < start < end
            or end - start < row["init_s"] * 1e9
        ):
            raise ValueError("Overlapping or truncated paired launch")
        last = end
        if not ahead and ("Prefetching checkpoint files" in lines or "Failed to prefetch" in lines):
            raise ValueError("Unexpected prefetch event in lazy run")
        if len(re.findall(r"(?m)^START ", lines)) != 1 or len(re.findall(r"(?m)^TRIAL ", lines)) != 1:
            raise ValueError("Expected one launch per policy section")
        suites[label]["rows"].append(row)
        logs[label].append(lines)
    joined = {name: "\n".join(sections) for name, sections in logs.items()}
    result = compare_io_policies(suites["lazy"], suites["prefetch"], joined["prefetch"])
    for name, suite in suites.items():
        result[name]["conversions"] = audit_conversions(suite, joined[name])
    pairs = []
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        policy = first["config"]["safetensors_load_strategy"]
        lazy, prefetched = (first, second) if policy == "lazy" else (second, first)
        pairs.append(
            dict(
                round=first["round"],
                mode=first["mode"],
                first=policy,
                gap_s=(second["start_ns"] - first["end_ns"]) / 1e9,
                lazy_s=lazy["seconds"],
                prefetch_s=prefetched["seconds"],
                prefetch_vs_lazy=prefetched["seconds"] / lazy["seconds"] - 1,
            )
        )
    result["pairs"] = pairs
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    cli.add_argument("--prefetch-log", type=Path, help="Complete benchmark stdout and stderr for prefetch runs")
    cli.add_argument(
        "--incomplete-journal",
        action="store_true",
        help="Check an interrupted cold JSONL prefix without a timing verdict",
    )
    cli.add_argument("--lazy-record", type=Path, help="Compare a complete prefetched run with a cold lazy run")
    cli.add_argument(
        "--audit-log", type=Path, help="Audit conversion totals for one complete run using its benchmark log"
    )
    cli.add_argument("--prior-journal", type=Path, help="Original interrupted cold journal for a single restart")
    cli.add_argument("--prior-log", type=Path, help="Original benchmark log for that journal")
    cli.add_argument("--paired-log", type=Path, help="Combined benchmark log from one --paired-io run")
    args = cli.parse_args()
    if args.paired_log:
        if any(
            (
                args.lazy_record,
                args.audit_log,
                args.prefetch_log,
                args.prior_journal,
                args.prior_log,
                args.incomplete_journal,
            )
        ):
            cli.error("Use --paired-log alone with a complete paired record")
        paired = compare_paired_io(json.loads(args.record.read_bytes()), args.paired_log.read_text())
        print(json.dumps(paired, indent=2, allow_nan=False))
        cli.exit()
    log_path = args.audit_log or args.prefetch_log
    if args.prior_journal or args.prior_log:
        if not (args.prior_journal and args.prior_log and log_path) or args.incomplete_journal:
            cli.error("Supply --prior-journal and --prior-log with a completed run and --audit-log or --prefetch-log")
    if args.audit_log and (args.lazy_record or args.incomplete_journal or args.prefetch_log):
        cli.error("Use --audit-log alone with one complete record")
    if args.lazy_record and (args.incomplete_journal or not args.prefetch_log):
        cli.error("--lazy-record requires a complete run and --prefetch-log")
    if args.incomplete_journal:
        trial = read_cold_prefix(args.record)
    else:
        trial = json.loads(args.record.read_bytes())
    log = log_path.read_text() if log_path else ""
    if args.prior_journal:
        log = resumed_log(trial, args.prior_journal, args.prior_log.read_text(), log)
    if args.lazy_record:
        result = compare_io_policies(json.loads(args.lazy_record.read_bytes()), trial, log)
    else:
        result = partial_progress(trial) if args.incomplete_journal else compare(trial)
        if args.audit_log:
            result["conversions"] = audit_conversions(trial, log)
        elif bool(args.prefetch_log) != bool(trial.get("prefetch")):
            cli.error("Supply --prefetch-log only and always for prefetch suites")
        if trial.get("prefetch"):
            result["prefetch_seconds"] = prefetch_timings(trial, log)
    print(json.dumps(result, indent=2, allow_nan=False))
