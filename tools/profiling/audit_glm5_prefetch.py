# SPDX-License-Identifier: Apache-2.0
"""Audit one GLM-5.3-Flash TP4/EP4 prefetch run against a lazy run."""

import argparse
import json
import re
from pathlib import Path

from tools.profiling.audit_hif8_tp4 import validate
from tools.profiling.verify_glm5_online import ARITHMETIC


def timings(log, prefetch):
    if "Failed to prefetch" in log:
        raise ValueError("checkpoint prefetch failed")
    if not prefetch and "Prefetching checkpoint files" in log:
        raise ValueError("expected a lazy baseline")
    durations = []
    for rank in range(4):
        lines = "\n".join(line for line in log.splitlines() if f"Worker_TP{rank}_EP{rank} " in line)
        seconds = re.findall(r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds", lines)
        if len(seconds) != 1 or float(seconds[0]) <= 0:
            raise ValueError(f"rank {rank} missing or repeated load time")
        record = dict(rank=rank, load_s=float(seconds[0]))
        if prefetch:
            starts = re.findall(r"into page cache started .*num_threads=(\d+), block_size=(\d+) bytes", lines)
            progress = re.findall(r"Prefetching checkpoint files: (\d+)% \((\d+)/(\d+)\)", lines)
            finishes = re.findall(r"into page cache finished in ([\d.]+)s", lines)
            if starts != [("2", "16777216")] or len(finishes) != 1 or float(finishes[0]) <= 0:
                raise ValueError(f"unexpected prefetch configuration or timing on rank {rank}")
            if progress != [(str(i * 10), str(i * 3), "30") for i in range(1, 11)]:
                raise ValueError(f"rank {rank} incomplete prefetch")
            record["prefetch_s"] = float(finishes[0])
        durations.append(record)
    return durations


def compare(lazy, prefetched, lazy_log, prefetch_log):
    for data in (lazy, prefetched):
        validate(data, "glm")
        if [(r["prompt"], r["expected"]) for r in data["controls"]] != ARITHMETIC or any(
            not 1 <= len(r["ids"]) <= 6 for r in data["controls"]
        ):
            raise ValueError("incomplete arithmetic controls")
    if lazy["cards"] != prefetched["cards"]:
        raise ValueError("physical card order differs")
    for group in ("results", "controls"):
        for a, b in zip(lazy[group], prefetched[group], strict=True):
            if a["ids"] != b["ids"] or a["text"] != b["text"]:
                raise ValueError(f"changed {group} generation for {a['prompt']!r}")
    scores = [
        abs(x - y)
        for a, b in zip(lazy["results"], prefetched["results"], strict=True)
        for x, y in zip(a["scores"], b["scores"], strict=True)
    ]
    left = timings(lazy_log, False)
    right = timings(prefetch_log, True)
    return dict(
        lazy=left,
        prefetch=right,
        max_logit_delta=max(scores),
        change=max(x["load_s"] for x in right) / max(x["load_s"] for x in left) - 1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lazy", "prefetched", "lazy_log", "prefetch_log"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = compare(
        *(json.loads(path.read_text(encoding="utf-8")) for path in (args.lazy, args.prefetched)),
        *(path.read_text(encoding="utf-8", errors="replace") for path in (args.lazy_log, args.prefetch_log)),
    )
    print(json.dumps(result, allow_nan=False))
