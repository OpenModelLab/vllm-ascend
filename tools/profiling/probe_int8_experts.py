# SPDX-License-Identifier: Apache-2.0
"""Capture layer-zero EP2 W8A8 boundaries at step three on two idle A5s.

Use a private scratch directory. Tensor snapshots are diagnostic intermediates,
not a distributable report. Run compare_int8_experts before removing them.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tools.profiling.profile_int8_routes import SELECTED, RouteAudit, settings, trial
from tools.profiling.run_int8_schedule import check_idle, checkpoint_pair

VARIANTS = ("full", "full_ag", "rounded")


class ExpertAudit(RouteAudit):
    """Scope eager-only observers to the first MoE and next block's input."""

    def expert_begin(self, rounded):
        import torch_npu

        from vllm_ascend.ops.fused_moe import moe_comm_method as comm
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithMC2
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

        if not self.vllm_config.model_config.enforce_eager or hasattr(self, "_snapshot"):
            raise ValueError("need a fresh eager probe")
        stack = ExitStack()
        values = {}
        meta = dict(rank=self.rank, rounded=rounded)
        layer = -1
        names = {id(m): n for n, m in self.model_runner.model.named_modules()}

        def third():
            state = getattr(self, "_route_state", None)
            return bool(state and len(state[3]) == 3)

        def active():
            return layer == 0 and third()

        def save(name, x):
            if x is not None:
                if name in values:
                    raise ValueError(f"duplicate snapshot {name}")
                values[name] = x.detach().clone()

        prepare = comm.MoECommMethod.prepare

        def before(obj, hidden_states, router_logits, *args, **kwargs):
            nonlocal layer
            if third():
                layer += 1
                if layer == 0:
                    meta["route"] = type(obj).__name__
                    save("input", hidden_states)
                    save("logits", router_logits)
                elif layer == 1:
                    save("next_input", hidden_states)
            return prepare(obj, hidden_states, router_logits, *args, **kwargs)

        dispatch = comm.build_token_dispatch_input

        def route(*args, **kwargs):
            data = dispatch(*args, **kwargs)
            if active():
                save("local_x", data.hidden_states)
                save("ids", data.topk_ids)
                save("weights", data.topk_weights)
            return data

        mlp = comm.apply_moe_mlp

        def first(mlp_compute_input, quant_method):
            item = mlp_compute_input
            if active():
                meta.update(
                    layer=names.get(id(item.layer)),
                    group_type=int(item.group_list_type),
                    scheme=type(quant_method).__name__,
                )
                save("groups", item.group_list)
                save("x", item.hidden_states)
                save("scale", item.dynamic_scale)
            result = mlp(item, quant_method)
            if active():
                save("down", result[0])
            return result

        gmm2 = AscendW8A8DynamicFusedMoEMethod.apply_gmm2

        def second(obj, mlp_compute_input, hidden_states, act_out_scale):
            if active():
                save("act", hidden_states)
                save("act_scale", act_out_scale)
            return gmm2(obj, mlp_compute_input, hidden_states, act_out_scale)

        combine = TokenDispatcherWithMC2.get_combine_mc_kwargs

        def mc2(obj, *args, **kwargs):
            options = combine(obj, *args, **kwargs)
            if active():
                if rounded:
                    options["expert_scales"] = options["expert_scales"].bfloat16().float()
                save("used", options["expert_scales"])
            return options

        unpermute = torch_npu.npu_moe_token_unpermute

        def ag(*args, **kwargs):
            if active():
                save("used", kwargs.get("probs"))
            return unpermute(*args, **kwargs)

        finalize = comm.MoECommMethod.finalize

        def after(obj, hidden_states, *args, **kwargs):
            if active():
                save("combined", hidden_states)
            result = finalize(obj, hidden_states, *args, **kwargs)
            if active():
                save("finalized", result)
            return result

        add = AscendMoERunner._maybe_fused_muls_add

        def branches(obj, shared_output, fused_output, *args, **kwargs):
            if active():
                save("shared", shared_output)
                save("routed", fused_output)
            return add(obj, shared_output, fused_output, *args, **kwargs)

        finish = AscendMoERunner._maybe_reduce_final_output

        def reduce(obj, states, *args, **kwargs):
            if active():
                save("sum", states)
            result = finish(obj, states, *args, **kwargs)
            if active():
                save("output", result)
            return result

        with stack:
            for owner, key, fn in [
                (comm.MoECommMethod, "prepare", before),
                (comm, "build_token_dispatch_input", route),
                (comm, "apply_moe_mlp", first),
                (AscendW8A8DynamicFusedMoEMethod, "apply_gmm2", second),
                (TokenDispatcherWithMC2, "get_combine_mc_kwargs", mc2),
                (torch_npu, "npu_moe_token_unpermute", ag),
                (comm.MoECommMethod, "finalize", after),
                (AscendMoERunner, "_maybe_fused_muls_add", branches),
                (AscendMoERunner, "_maybe_reduce_final_output", reduce),
            ]:
                stack.enter_context(patch.object(owner, key, fn))
            self._snapshot = (stack.pop_all(), values, meta)

    def expert_end(self, output):
        import numpy as np
        import torch

        stack, values, meta = self._snapshot
        del self._snapshot
        stack.close()
        if output is not None:
            meta["dtypes"] = {k: str(v.dtype) for k, v in values.items()}
            meta["shapes"] = {k: list(v.shape) for k, v in values.items()}
            arrays = {}
            for key, v in values.items():
                x = v.detach().cpu()
                arrays[key] = (x.float() if x.dtype == torch.bfloat16 else x).numpy()
            with open(f"{output}-{self.rank}.npz", "xb") as f:
                np.savez(f, **arrays)
        return json.dumps(meta, allow_nan=False)


def engine_run(model, out, mode):
    from vllm import LLM

    out.mkdir(mode=0o700)
    cfg = settings(mode, "eager")
    cfg["worker_extension_cls"] = "tools.profiling.probe_int8_experts.ExpertAudit"
    llm = LLM(model=str(model), **cfg)
    try:
        audits = sorted(
            map(json.loads, llm.collective_rpc("int8_audit", args=(mode == "offline",))), key=lambda r: r["rank"]
        )
        print("AUDITED", mode, len(audits), flush=True)
        rows = []
        for t in SELECTED:
            for variant in VARIANTS:
                case = "full" if variant == "rounded" else variant
                stem = out / f"{t[2]}-{variant}"
                llm.collective_rpc("expert_begin", args=(variant == "rounded",))
                path = None
                try:
                    row = trial(llm, t, case)
                    path = str(stem.resolve())
                finally:
                    snapshots = sorted(
                        map(json.loads, llm.collective_rpc("expert_end", args=(path,))), key=lambda r: r["rank"]
                    )
                if not rows or variant == "full_ag":
                    print("SNAPSHOT", mode, variant, json.dumps(snapshots[0]), flush=True)
                print("PROBED", mode, t, variant, row["tokens"], flush=True)
                rows.append(dict(variant=variant, snapshots=snapshots, **row))
        stable = llm.collective_rpc("stable_int8")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    with (out / "probe.json").open("x") as f:
        json.dump(
            dict(
                mode=mode,
                cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","),
                config=cfg,
                pid=os.getpid(),
                audits=audits,
                stable=stable,
                rows=rows,
            ),
            f,
            allow_nan=False,
        )


def wait_idle(cards, timeout):
    """Bound the wait for the original pair, including after CPU export."""
    if timeout < 0:
        raise ValueError("negative timeout")
    deadline = time.monotonic() + timeout
    while True:
        try:
            check_idle(cards)
            return
        except RuntimeError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            print("BUSY", str(exc), flush=True)
            time.sleep(min(15, remaining))


def run(model, out, wait_seconds=0):
    wait_idle(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","), wait_seconds)
    if shutil.disk_usage(out.parent).free < 3 * 1024**3:
        raise RuntimeError("reserve at least 3 GiB in a private scratch directory")
    with checkpoint_pair(model, out, ["ep2"]) as (paths, cards, env):
        for mode, path in paths.items():
            wait_idle(cards, wait_seconds)
            print("START", mode, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "tools.profiling.probe_int8_experts",
                    str(path),
                    str(out / mode),
                    "--worker",
                    mode,
                ],
                check=True,
                env=env,
            )
            print("DONE", mode, flush=True)
            time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worker", choices=("online", "offline"))
    p.add_argument("--wait-idle", type=int, default=0, help="seconds to wait for the same two cards at each idle check")
    args = p.parse_args()
    os.umask(0o077)
    if args.worker:
        engine_run(args.model, args.output, args.worker)
    else:
        run(args.model, args.output, args.wait_idle)
