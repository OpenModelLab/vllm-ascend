# SPDX-License-Identifier: Apache-2.0
"""Rotate the online HTTP service while two independent offline controls remain loaded."""

import argparse
import asyncio
import json
import os
import subprocess
from contextlib import AsyncExitStack
from itertools import permutations
from pathlib import Path
from time import perf_counter

from tools.profiling import bench_joint_stream as joint
from tools.profiling import bench_stream_mxfp8 as stream
from tools.profiling.compare_gpqa_checkpoint import weights

CONTROLS = ("a", "b")
ONLINE = ("first", "last")
CASES = {"mxfp8": ("low1", "high32", "long_output"), "int8": ("long_output",)}
MODES = {"first": "online", "a": "offline", "b": "offline", "last": "online"}


def schedule(scheme, phase):
    """One window in each position twice per service, replaying identical requests across phases."""
    orders = list(permutations(("online", *CONTROLS)))
    for index, order in enumerate(orders):
        cases = CASES[scheme]
        for case in cases if index % 2 == 0 else reversed(cases):
            for slot in order if phase == "first" else reversed(order):
                yield index + 1, case, phase if slot == "online" else slot


def cpu(pid):
    """Process-wide CPU ticks, main-thread switches and CPU, sampled at window boundaries."""
    root = Path("/proc") / str(pid)
    fields = (root / "stat").read_text().rsplit(") ", 1)[1].split()
    status = dict(line.split(":", 1) for line in (root / "status").read_text().splitlines() if ":" in line)
    return dict(
        born=int(fields[19]),
        ticks=int(fields[11]) + int(fields[12]),
        core=int(fields[36]),
        voluntary=int(status["voluntary_ctxt_switches"]),
        involuntary=int(status["nonvoluntary_ctxt_switches"]),
    )


def host(report):
    return {"client": cpu(os.getpid()), "api": cpu(report["pid"]), "worker": cpu(report["worker"]["pid"])}


def sensors(card):
    # Outside the timed interval. These samples do not represent average kernel power.
    result = {}
    for key, name in (("power", "Power(W)"), ("temp", "Temperature (C)")):
        lines = subprocess.check_output(["npu-smi", "info", "-t", key, "-i", card], text=True, timeout=15)
        (value,) = (line.split(":")[-1] for line in lines.splitlines() if name in line)
        result[key] = float(value)
    return result


async def run(args):
    import aiohttp

    card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if not card.isdecimal() or os.getenv("VLLM_WORKER_MULTIPROC_METHOD") != "spawn" or args.model.name != "Qwen3-8B":
        raise ValueError("expected Qwen3-8B on one idle card with spawn")
    args.directory.mkdir(mode=0o700)
    services = {}
    reports = {}
    rows = []

    async def launch(owner, slot):
        mode = MODES[slot]
        root = args.directory / slot
        root.mkdir(mode=0o700)
        child_stack = await owner.enter_async_context(AsyncExitStack())
        params = argparse.Namespace(**{**vars(args), "directory": root})
        child, socket, report = await joint.start(child_stack, params, mode)
        connector = aiohttp.UnixConnector(path=str(socket), force_close=True, limit=0)
        session = await child_stack.enter_async_context(
            aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=120))
        )
        reports[slot] = report
        services[slot] = child_stack, child, session

    async def close(slot):
        stack, child, _ = services.pop(slot)
        if child.poll() is not None:
            raise RuntimeError("service stopped early")
        await stack.aclose()
        report = reports[slot]
        report.update(end=perf_counter(), shutdown=child.returncode)
        path = args.directory / slot / report["mode"] / "server.log"
        lines = path.read_text(errors="replace").splitlines()
        posts = [line for line in lines if "POST /v1/completions " in line]
        report.update(
            posts=len(posts),
            success=sum(" 200 OK" in line for line in posts),
            preemptions=sum("preempted" in line.lower() and "WARNING" in line for line in lines),
            loads=[json.loads(line.split(" OQ_SUMMARY ")[1]) for line in lines if " OQ_SUMMARY " in line],
        )

    async with AsyncExitStack() as owner:
        for phase in ONLINE:
            await launch(owner, phase)
            if phase == "first":
                for slot in CONTROLS:
                    await launch(owner, slot)
            for slot, (_, _, session) in services.items():
                report = reports[slot]
                if weights(report["worker"]["audit"], args.scheme, report["mode"]) != weights(
                    reports["a"]["worker"]["audit"], args.scheme, "offline"
                ):
                    raise ValueError("inconsistent reference")
                await stream.measure(session, "low1", 0, warm=True, cases=joint.CASES)
            for repeat, case, slot in schedule(args.scheme, phase):
                report = reports[slot]
                before = host(report)
                start = perf_counter()
                trial = await stream.measure(services[slot][2], case, repeat, cases=joint.CASES)
                end = perf_counter()
                after = host(report)
                stream.summarize(trial, cases=joint.CASES)
                rows.append(
                    dict(
                        phase=phase,
                        slot=slot,
                        start=start,
                        end=end,
                        before=before,
                        after=after,
                        trial=trial,
                        device=sensors(card),
                    )
                )
                print("WINDOW", phase, repeat, case, slot, round(trial["duration"], 3), flush=True)
            await close(phase)
        for slot in CONTROLS:
            await close(slot)
    data = dict(scheme=args.scheme, card=card, reports=reports, rows=rows, hz=os.sysconf("SC_CLK_TCK"))
    with (args.directory / "run.json").open("x") as f:
        json.dump(data, f, allow_nan=False)
    print("PASS", args.scheme, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("scheme", choices=tuple(CASES))
    p.add_argument("directory", type=Path)
    os.umask(0o077)
    asyncio.run(run(p.parse_args()))
