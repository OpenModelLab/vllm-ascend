# SPDX-License-Identifier: Apache-2.0
"""Compare two-rank INT8 routes and kernel traces at the first mixed decode step."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tools.profiling.bench_int8_parallel import Audit
from tools.profiling.diagnose_mxfp8_schedule import generate
from tools.profiling.probe_int8_schedule import TARGETS, config, digest, prompts
from tools.profiling.run_int8_schedule import check_idle, checkpoint_pair

SELECTED = (TARGETS[2], TARGETS[4])
BASE = ("full", "retire", "mixed")
SWITCH = ("full_ag", "retire_ag")
ENGINES = ("graph", "eager")


def schedule(case):
    if case not in BASE + SWITCH:
        raise ValueError("unknown case")
    shape = case.removesuffix("_ag")
    if shape == "full":
        return [4] * 32
    return [4, 1, 2, 3] + [4] * 28 + ([2, 1] if shape == "mixed" else [])


def inputs(target, case):
    return prompts(target, case.removesuffix("_ag"))[: len(schedule(case))]


def settings(mode, engine):
    cfg = config("ep2", mode)
    if engine == "eager":
        cfg.pop("compilation_config")
        cfg["enforce_eager"] = True
    elif engine != "graph":
        raise ValueError("unknown execution mode")
    cfg["worker_extension_cls"] = "tools.profiling.profile_int8_routes.RouteAudit"
    return cfg


class RouteAudit(Audit):
    """Instrument this worker for one request group and restore it in route_end."""

    def route_begin(self, force):
        import vllm_ascend.ascend_forward_context as ctx

        if force and not self.vllm_config.model_config.enforce_eager:
            raise ValueError("route intervention requires eager execution")
        if hasattr(self, "_route_state"):
            raise RuntimeError("trace already active")
        runner = self.model_runner
        manager = runner.cudagraph_manager
        original = ctx.select_moe_comm_method
        run = runner.execute_model
        graph = manager.run_fullgraph
        samples = []
        self._route_state = (original, run, graph, samples)

        def trace(scheduler_output, *args, **kwargs):
            if scheduler_output.total_num_scheduled_tokens:
                samples.append(
                    dict(tokens=sorted(scheduler_output.num_scheduled_tokens.values()), routes=[], graphs=[])
                )
            return run(scheduler_output, *args, **kwargs)

        def select(num_tokens, vllm_config, *args, **kwargs):
            selected = original(num_tokens, vllm_config, *args, **kwargs)
            if not samples or selected is None:
                return selected
            actual = selected
            if force and len(samples) in (3, 4) and selected == ctx.MoECommType.MC2:
                actual = ctx.MoECommType.ALLGATHER
            samples[-1]["routes"].append(
                dict(
                    tokens=num_tokens,
                    default=selected.name,
                    used=actual.name,
                    capacity=ctx.get_standard_mc2_capacity(2),
                )
            )
            return actual

        def replay(desc):
            result = graph(desc)
            samples[-1]["graphs"].append(desc.num_tokens)
            return result

        runner.execute_model = trace
        manager.run_fullgraph = replay
        ctx.select_moe_comm_method = select

    def route_end(self):
        import vllm_ascend.ascend_forward_context as ctx

        original, run, graph, samples = self._route_state
        ctx.select_moe_comm_method = original
        self.model_runner.execute_model = run
        self.model_runner.cudagraph_manager.run_fullgraph = graph
        del self._route_state
        return json.dumps(dict(rank=self.rank, pid=os.getpid(), steps=samples), allow_nan=False)


def trial(llm, target, case):
    from vllm import SamplingParams

    ids = inputs(target, case)
    lengths = schedule(case)
    params = [
        SamplingParams(temperature=0, ignore_eos=True, max_tokens=n, logprobs=5 if i == 0 else None)
        for i, n in enumerate(lengths)
    ]
    llm.collective_rpc("route_begin", args=(case in SWITCH,))
    try:
        outputs = generate(llm, [dict(prompt_token_ids=p) for p in ids], params, True)
    finally:
        traces = sorted(map(json.loads, llm.collective_rpc("route_end")), key=lambda r: r["rank"])
    results = {tuple(r.prompt_token_ids): r.outputs[0] for r in outputs}
    ordered = [results[tuple(p)] for p in ids]
    if (
        len(outputs) != len(ids)
        or len(results) != len(ids)
        or any(len(r.token_ids) != n or r.finish_reason != "length" for r, n in zip(ordered, lengths, strict=True))
    ):
        raise ValueError("incomplete batch")
    out = ordered[0]
    scores = [sorted([(k, v.logprob) for k, v in row.items()], key=lambda p: (-p[1], p[0])) for row in out.logprobs]
    return dict(
        target=target,
        case=case,
        inputs=digest(ids),
        lengths=lengths,
        traces=traces,
        tokens=list(out.token_ids),
        scores=scores,
        peers=digest([list(r.token_ids) for r in ordered[1:]]),
    )


def export(trace, out, case):
    for rank in (0, 1):
        folders = list(trace.glob(f"*_rank{rank}_*/ASCEND_PROFILER_OUTPUT"))
        if len(folders) != 1:
            raise ValueError(f"unexpected profiler exports: {list(trace.iterdir())}")
        src = folders[0]
        for key in ("kernel_details.csv", "communication.json"):
            if key == "communication.json" and not (src / key).is_file():
                continue
            dest = out / f"{case}-{rank}-{key}.gz"
            with (src / key).open("rb") as f, gzip.open(dest, "xb", compresslevel=2) as z:
                shutil.copyfileobj(f, z)
            print("EXPORTED_TRACE", dest.name, dest.stat().st_size, flush=True)


def parse_run(out):
    from torch_npu.profiler.profiler import analyse

    for raw in sorted(out.glob("raw-*")):
        case = raw.name.removeprefix("raw-")
        if case not in BASE + SWITCH or not raw.is_dir():
            raise ValueError("unexpected trace folder")
        if len(list(raw.glob("*_rank*_*/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))) != 2:
            analyse(str(raw.resolve()), max_process_number=2)
        export(raw, out, case)


def engine_run(model, out, engine, mode):
    from vllm import LLM

    out.mkdir(mode=0o700)
    cases = BASE if engine == "graph" else BASE + SWITCH
    with tempfile.TemporaryDirectory(prefix="oq-route-") as tmp:
        trace = Path(tmp) / "trace"
        trace.mkdir()
        cfg = settings(mode, engine)
        llm = LLM(
            model=str(model),
            profiler_config=dict(
                profiler="torch", torch_profiler_dir=str(trace.resolve()), torch_profiler_with_stack=False
            ),
            **cfg,
        )
        try:
            audits = sorted(
                map(json.loads, llm.collective_rpc("int8_audit", args=(mode == "offline",))), key=lambda r: r["rank"]
            )
            print("AUDITED", engine, mode, len(audits), flush=True)
            rows = []
            for target in SELECTED:
                for case in cases:
                    a = trial(llm, target, case)
                    print("WARM", target, case, a["tokens"], a["traces"][0]["steps"][2], flush=True)
                    profile = target == SELECTED[0]
                    if profile:
                        if shutil.disk_usage(tmp).free < 6 * 1024**3:
                            raise RuntimeError("insufficient profiler space")
                        llm.start_profile(profile_prefix=case, profiler_kwargs={"with_stack": False})
                    try:
                        b = trial(llm, target, case)
                    finally:
                        if profile:
                            llm.stop_profile()
                    if a != b:
                        raise ValueError(f"result or trace changed on repeat {target} {case}")
                    if profile:
                        # torch_npu cannot parse traces in daemon workers. Keep raw files
                        # until the independent CPU-side parser has exported both ranks.
                        shutil.copytree(trace, out / ("raw-" + case))
                        shutil.rmtree(trace)
                        trace.mkdir()
                    rows.append(dict(profiled=profile, **b))
                    print("PROBED", engine, mode, target, case, b["tokens"], flush=True)
            stable = llm.collective_rpc("stable_int8")
        finally:
            llm.llm_engine.engine_core.shutdown(timeout=30)
    with (out / "probe.json").open("x") as f:
        json.dump(
            dict(
                engine=engine,
                mode=mode,
                pid=os.getpid(),
                cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","),
                config=cfg,
                audits=audits,
                stable=stable,
                rows=rows,
            ),
            f,
            allow_nan=False,
        )


def run(model, out):
    with checkpoint_pair(model, out, ["ep2"]) as (paths, cards, env):
        for engine in ENGINES:
            for mode, path in paths.items():
                check_idle(cards)
                print("START", engine, mode, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "tools.profiling.profile_int8_routes",
                        str(path),
                        str(out / f"{engine}-{mode}"),
                        "--worker",
                        engine,
                        mode,
                    ],
                    env=env,
                    check=True,
                )
                print("DONE", engine, mode, flush=True)
                time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="BF16 checkpoint or a saved engine directory for --parse")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--parse", action="store_true", help="Parse a saved engine directory without loading a model")
    p.add_argument("--worker", nargs=2, metavar=("ENGINE", "MODE"))
    args = p.parse_args()
    os.umask(0o077)
    if args.parse:
        if args.worker or args.output or not list(args.model.glob("raw-*")):
            p.error("--parse expects one engine directory with raw captures")
        parse_run(args.model)
    elif not args.output:
        p.error("missing output directory")
    elif args.worker:
        engine_run(args.model, args.output, *args.worker)
    else:
        run(args.model, args.output)
