# SPDX-License-Identifier: Apache-2.0
"""Sample the four private crossover workers, including controls receiving no requests."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, sleep

from tools.profiling.bench_stream_crossover import MODES, cpu


def sample(directory):
    workers = {}
    for slot, mode in MODES.items():
        try:
            pid = json.loads((directory / slot / mode / "worker.json").read_bytes())["pid"]
            workers[slot] = dict(pid=pid, cores=sorted(os.sched_getaffinity(pid)), **cpu(pid))
        except (FileNotFoundError, ProcessLookupError, json.JSONDecodeError):
            continue
    return workers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    begin = perf_counter()
    with args.output.open("x") as f:
        while not (args.directory / "run.json").exists():
            start = perf_counter()
            if start - begin > 1800:
                raise TimeoutError("crossover still incomplete")
            workers = sample(args.directory)
            f.write(json.dumps(dict(start=start, end=perf_counter(), workers=workers)) + "\n")
            f.flush()
            sleep(0.4)
