# SPDX-License-Identifier: Apache-2.0
import pytest

from tools.profiling.audit_glm5_prefetch import timings


def log():
    lines = []
    for i in range(4):
        worker = f"(Worker_TP{i}_EP{i} pid=100) INFO "
        lines.append(
            worker + "Prefetching checkpoint files into page cache started "
            "(in background, num_threads=2, block_size=16777216 bytes)"
        )
        lines.extend(worker + f"Prefetching checkpoint files: {n * 10}% ({n * 3}/30)" for n in range(1, 11))
        lines.append(worker + "Prefetching checkpoint files into page cache finished in 98.11s")
        lines.append(worker + f"Model loading took 75.32 GiB memory and 10{i}.75 seconds")
    return "\n".join(lines)


def test_slowest_rank_and_lazy_baseline():
    records = timings(log(), True)
    assert len(records) == 4 and max(x["load_s"] for x in records) == 103.75
    assert records[2]["prefetch_s"] == 98.11
    lazy = "\n".join(line for line in log().splitlines() if "Model loading" in line)
    assert timings(lazy, False)[0] == {"rank": 0, "load_s": 100.75}
    with pytest.raises(ValueError):
        timings(log(), False)


@pytest.mark.parametrize(
    "before,after",
    [
        ("num_threads=2", "num_threads=1"),
        ("30/30", "29/30"),
        ("10% (3/30)", ""),
        ("finished in", "not finished"),
        ("Worker_TP2_EP2", "Worker_TP2_EP1"),
        ("Model loading took", ""),
        ("INFO", "Failed to prefetch"),
    ],
)
def test_reject_partial_or_invalid_log(before, after):
    with pytest.raises(ValueError):
        timings(log().replace(before, after, 1), True)
