# SPDX-License-Identifier: Apache-2.0
"""Check async request draining, retry, prefix invalidation and version spans during IPC reload."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from tools.profiling.reload_qwen3_mxfp8 import send

PROBE = "Remember this number: 41. " * 28 + "Next after 41? A: 42. B: 40. Answer:"


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


async def request(engine, name, prompt, n, version, progress=None):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, seed=42, max_tokens=n, ignore_eos=True, logprobs=1)
    result = None
    async for response in engine.generate(prompt, params, name):
        result = response
        if getattr(response, "error", None):
            raise response.error.to_exception()
        out = response.outputs[0]
        if progress is not None:
            progress[name] = len(out.token_ids)
    if result is None or not result.finished:
        raise ValueError("request did not finish")
    out = result.outputs[0]
    ids = list(out.token_ids)
    spans = [(s.version, s.start, s.end) for s in out.weight_versions or []]
    if len(ids) != n or spans != [(version, 0, n)]:
        raise ValueError(f"bad output length or mixed versions for {name}: {len(ids)} {spans}")
    raw = [v[t].logprob for t, v in zip(ids, out.logprobs, strict=True)]
    return dict(
        name=name,
        version=version,
        spans=[list(s) for s in spans],
        tokens=n,
        cached=result.num_cached_tokens,
        input_tokens=len(result.prompt_token_ids),
        prompt=digest(list(result.prompt_token_ids)),
        ids=digest(ids),
        scores=digest(raw),
    )


async def probe(engine, tag, generation):
    version = await engine.get_weight_version()
    a = await request(engine, f"first-{generation}", PROBE, 16, version)
    b = await request(engine, f"cached-{generation}", PROBE, 16, version)
    state = json.loads((await engine.collective_rpc("snapshot_revision"))[0])
    if state["generation"] != generation or len(state["rows"]) != 435:
        raise ValueError("wrong generation or parameter manifest")
    print("PROBE", tag, generation, version, a["input_tokens"], a["cached"], b["cached"], a["ids"][:12], flush=True)
    return dict(
        tag=tag,
        generation=generation,
        version=version,
        miss=a,
        hit=b,
        manifest=digest(state["rows"]),
        scale=digest({k: v for k, v in state["rows"].items() if k.endswith(".weight_scale")}),
    )


async def rejected(engine, name):
    from vllm.exceptions import RetryableRequestError

    if not await engine.is_paused():
        raise ValueError("expected paused scheduler")
    try:
        await asyncio.wait_for(request(engine, name, "What is 1+2?", 1, "forbidden"), timeout=15)
    except RetryableRequestError as exc:
        if "paused" not in str(exc).lower():
            raise
        print("REFUSED", name, flush=True)
        return name
    raise ValueError("request ran during pause")


class Bridge:
    """The synchronous IPC sender runs on a thread. All RPCs stay on the engine loop."""

    def __init__(self, engine, version):
        self.engine = engine
        self.loop = asyncio.get_running_loop()
        self.version = version
        self.checked = []

    def call(self, task):
        return asyncio.run_coroutine_threadsafe(task, self.loop).result(180)

    def init_weight_transfer_engine(self, req):
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        return self.call(self.engine.init_weight_transfer_engine(WeightTransferInitRequest(**req)))

    def shutdown_weight_transfer_engine(self):
        return self.call(self.engine.shutdown_weight_transfer_engine())

    def start_weight_update(self):
        if not self.call(self.engine.is_paused()):
            raise ValueError("cannot mutate a running rollout")
        return self.call(self.engine.start_weight_update())

    def finish_weight_update(self, weight_version=None):
        return self.call(self.engine.finish_weight_update(self.version))

    def collective_rpc(self, method, args=()):
        result = self.call(self.engine.collective_rpc(method, args=args))
        if method == "receive_packed_bytes" and not self.checked:
            self.checked.append(self.call(rejected(self.engine, "partial-" + self.version)))
        return result


async def drain(engine, old, new, *, clock=None):
    progress = {}
    names = [f"stream-{old}-{i}" for i in (0, 1)]
    await engine.collective_rpc("mx_trace_start")
    tasks = [
        asyncio.create_task(
            request(engine, name, f"Write a numbered list of 100 places in city {i}.", 96, old, progress)
        )
        for i, name in enumerate(names)
    ]
    try:
        async with asyncio.timeout(60):
            while len(progress) < 2:
                for task in tasks:
                    if task.done():
                        task.result()
                await asyncio.sleep(0.001)
        started = dict(progress)
        if any(n <= 0 or n >= 96 for n in started.values()):
            raise ValueError("two streams must be running before pause")
        if clock is not None:
            clock["pause"] = perf_counter()
        pause = asyncio.create_task(engine.pause_generation(mode="wait", clear_cache=True))
        try:
            async with asyncio.timeout(30):
                while not await engine.is_paused():
                    if pause.done():
                        pause.result()
                        raise ValueError("pause did not take effect")
                    await asyncio.sleep(0)
            during = await rejected(engine, "draining-" + new)
            at_refusal = dict(progress)
            if max(at_refusal.values()) >= 96:
                raise ValueError("missed in-flight rejection window")
        finally:
            await pause
        if clock is not None:
            clock["drained"] = perf_counter()
        drained = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    calls = await engine.collective_rpc("mx_trace_stop")
    if not calls or any(peer != calls[0] for peer in calls):
        raise ValueError("inconsistent graph replay across ranks")
    replays = {str(k): v for k, v in calls[0].items()}
    if not replays.get("2"):
        raise ValueError(f"no two-stream graph replay {replays}")
    print("DRAIN", old, new, started, replays, flush=True)
    failures = [during, await rejected(engine, "drained-" + new)]
    row = dict(
        at_refusal=at_refusal, replays=replays, in_flight=started, drained=drained, retries=failures, old=old, new=new
    )
    row["trace_ranks"] = len(calls)
    return row


async def switch(engine, source, old, new, fault):
    row = await drain(engine, old, new)
    failures = row["retries"]
    if fault:
        bad = Bridge(engine, "failed-" + new)
        row["fault"] = await asyncio.to_thread(send, bad, source, "bad", "missing")
        row["unpublished"] = await engine.get_weight_version()
        if row["unpublished"] != old or not bad.checked:
            raise ValueError("faulty revision was published")
        failures.extend(bad.checked)
        failures.append(await rejected(engine, "rejected-" + new))
    bridge = Bridge(engine, new)
    row["update"] = await asyncio.to_thread(send, bridge, source, new)
    failures.extend(bridge.checked)
    if not bridge.checked or await engine.get_weight_version() != new:
        raise ValueError("new revision not published")
    failures.append(await rejected(engine, "published-" + new))
    await engine.resume_generation()
    if await engine.is_paused():
        raise ValueError("scheduler failed to resume")
    return row


def check_probe(row, ref):
    if row["tag"] != ref["tag"] or row["manifest"] != ref["manifest"] or row["scale"] != ref["scale"]:
        raise ValueError("weights differ from cold reference")
    for key in ("miss", "hit"):
        result = row[key]
        if (
            result["version"] != row["version"]
            or result["tokens"] != 16
            or result["spans"] != [[row["version"], 0, 16]]
        ):
            raise ValueError("invalid probe version")
        cached = result["cached"]
        if (key == "miss" and cached != 0) or (key == "hit" and not 0 < cached < result["input_tokens"]):
            raise ValueError(f"unexpected prefix reuse {key} {result['cached']}")
        if any(result[k] != ref[key][k] for k in ("prompt", "ids", "scores", "cached", "input_tokens")):
            raise ValueError(f"probe differs from cold reference for {key}")


def validate(report, reference=None):
    rounds = report["rounds"]
    changes = report["switches"]
    cycles = report["cycles"]
    if len(rounds) != len(changes) + 1 or len(changes) != 2 * cycles or cycles < 0:
        raise ValueError("missing switches")
    if reference is None:
        if (
            cycles
            or rounds[0]["tag"] != "B"
            or report["reject"]
            or rounds[0]["version"] != "cold-B"
            or rounds[0]["generation"] != 0
        ):
            raise ValueError("expected standalone cold B")
        check_probe(rounds[0], rounds[0])
        return
    validate(reference)
    a, b = rounds[0], reference["rounds"][0]
    if (
        not cycles
        or a["tag"] != "A"
        or a["version"] != "cold-A"
        or a["generation"] != 0
        or a["scale"] == b["scale"]
        or a["miss"]["scores"] == b["miss"]["scores"]
        or reference["card"] != report["card"]
    ):
        raise ValueError("invalid revision baseline")
    check_probe(a, a)
    for i, s in enumerate(changes, 1):
        row = rounds[i]
        tag = "B" if i % 2 else "A"
        old, new = rounds[i - 1]["version"], f"{tag}-{i}"
        if s["old"] != old or s["new"] != new or row["generation"] != i or row["version"] != new:
            raise ValueError("unexpected version")
        check_probe(row, b if i % 2 else a)
        fault = report["reject"] and i == 1
        expected = ["draining-" + new, "drained-" + new]
        if fault:
            if (
                s["fault"]["tensors"] != 398
                or "missing 1 tensors" not in s["fault"]["rejection"]
                or s["unpublished"] != old
            ):
                raise ValueError("incomplete version was not isolated")
            expected += ["partial-failed-" + new, "rejected-" + new]
        if ("fault" in s) != fault or s["retries"] != expected + ["partial-" + new, "published-" + new]:
            raise ValueError("incomplete pause coverage")
        u = s["update"]
        if not (
            u["tensors"] == 399
            and u["chunks"] == 11
            and u["baseline"] == u["after"] == changes[0]["update"]["baseline"]
            and u["peak"] >= u["after"]
            and u["seconds"] > 0
        ):
            raise ValueError("unexpected IPC allocation or transfer")
        check_drain(s, old)


def check_drain(s, old):
    if len(s["drained"]) != 2 or s["replays"].get("2", 0) <= 0:
        raise ValueError("missing concurrent streams")
    for k, out in enumerate(s["drained"]):
        name = f"stream-{old}-{k}"
        if (
            out["name"] != name
            or out["version"] != old
            or out["tokens"] != 96
            or out["spans"] != [[old, 0, 96]]
            or not 0 < s["in_flight"][name] <= s["at_refusal"][name] < 96
        ):
            raise ValueError("mixed or already completed stream")


class ShutdownOnce:
    """AsyncLLM also calls shutdown from its destructor at interpreter exit."""

    _closed_successfully = False

    def shutdown(self, timeout=None):
        if not self._closed_successfully:
            super().shutdown(timeout=timeout)
            self._closed_successfully = True


async def run(args):
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    config = AsyncEngineArgs(
        model=str(args.model),
        dtype="bfloat16",
        seed=42,
        quantization_config={"linear": "mxfp8"},
        weight_transfer_config={"backend": "npu_ipc"},
        additional_config={"rl_config": {"enabled": True}},
        worker_extension_cls="tools.profiling.reload_qwen3_mxfp8.ReloadAudit",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        enable_prefix_caching=True,
        logprobs_mode="raw_logits",
        kv_cache_memory_bytes=1024**3,
        gpu_memory_utilization=0.45,
    )

    class RolloutEngine(ShutdownOnce, AsyncLLM):
        pass

    engine = RolloutEngine.from_engine_args(config)
    try:
        card = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
        report = dict(card=card, rounds=[], switches=[], reject=args.reject, cycles=args.cycles if args.revision else 0)
        tag = "A" if args.revision else "B"
        await engine.update_weight_version("cold-" + tag)
        original = await probe(engine, tag, 0)
        check_probe(original, original)
        report["rounds"].append(original)
        if args.revision:
            ref = json.loads(args.reference.read_text())
            cold = ref["rounds"][0]
            if (
                ref["card"] != card
                or cold["tag"] != "B"
                or cold["scale"] == original["scale"]
                or cold["miss"]["scores"] == original["miss"]["scores"]
            ):
                raise ValueError("expected a changed cold B on this device")
            for i in range(1, 2 * args.cycles + 1):
                tag = "B" if i % 2 else "A"
                source = args.revision if i % 2 else args.model
                old = report["rounds"][-1]["version"]
                step = await switch(engine, str(source), old, f"{tag}-{i}", args.reject and i == 1)
                result = await probe(engine, tag, i)
                check_probe(result, cold if i % 2 else original)
                report["rounds"].append(result)
                report["switches"].append(step)
        validate(report, ref if args.revision else None)
        return report
    finally:
        engine.shutdown(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--revision", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--reject", action="store_true")
    args = p.parse_args()
    if (
        bool(args.revision) != bool(args.reference)
        or args.cycles < 1
        or (not args.revision and (args.cycles != 1 or args.reject))
        or "," in os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    ):
        p.error("expected a single NPU, paired revision/reference and positive cycles")
    report = asyncio.run(run(args))
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("PASS", args.output, flush=True)
