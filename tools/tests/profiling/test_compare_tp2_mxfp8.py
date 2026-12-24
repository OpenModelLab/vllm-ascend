# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for paired worker traces and CANN communication aliases."""

import pytest

from tools.profiling.compare_tp2_mxfp8 import DURATION, START, deduplicate, signature
from tools.profiling.profile_tp2_mxfp8 import check_batch


def records():
    t = "1798127840969931.270"
    op = {
        "Name": "hcom_allReduce__503_74_1",
        "Type": "hcom_allReduce_",
        "Accelerator Core": "COMMUNICATION",
        "Model ID": "63",
        START: t,
        DURATION: "34.126",
    }
    info = {"Communication Time Info": {"Start Timestamp(us)": 1798127840969931.0, "Elapse Time(ms)": 0.034126}}
    return [dict(op, Name="AivKernel"), op], {"step": {"p2p": {}, "collective": {op["Name"] + "@group": info}}}


def test_count_aiv_once_even_when_task_precedes_logical_record():
    rows, comm = records()
    assert deduplicate(rows, comm) == [rows[1]]
    assert deduplicate(rows[::-1], comm) == [rows[1]]


@pytest.mark.parametrize("fault", ["unmatched", "missing", "duplicate", "start", "duration", "graph"])
def test_corrupt_collective(fault):
    rows, comm = records()
    if fault == "unmatched":
        comm["step"]["collective"].clear()
    elif fault == "missing":
        rows.pop(0)
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "start":
        for r in rows:
            r[START] = "1798127840969935.000"
    elif fault == "duration":
        rows[1][DURATION] = "34.127"
    elif fault == "graph":
        rows[0]["Model ID"] = "4294967295"
    with pytest.raises(ValueError):
        deduplicate(rows, comm)


def test_reject_wrong_second_rank_and_prefill_split():
    steps = [[128] * 8] + [[1] * 8] * 16
    check_batch(8, [steps, steps], [{"8": 16}, {8: 16}])
    with pytest.raises(ValueError, match="replays"):
        check_batch(8, [steps, steps], [{8: 16}, {8: 15}])
    with pytest.raises(ValueError, match="prefill"):
        check_batch(8, [steps, [[128], [128] * 7] + steps[1:]], [{8: 16}] * 2)


def test_match_kernel_multiplicity_and_layout():
    row = {
        "Type": "QuantBatchMatmulV3",
        "Accelerator Core": "AI_CORE",
        "Input Shapes": "8,4096",
        "Input Data Types": "DT_FLOAT8_E4M3FN",
        "Input Formats": "FRACTAL_NZ",
        "Output Shapes": "8,3072",
        "Output Data Types": "DT_BF16",
        "Output Formats": "ND",
    }
    assert signature([row]) != signature([row, row])
    assert signature([row]) != signature([{**row, "Input Formats": "ND"}])
