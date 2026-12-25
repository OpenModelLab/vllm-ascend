# SPDX-License-Identifier: Apache-2.0
"""Rank-local timing probe for the load_weights through final layout interval."""

import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from vllm.model_executor.model_loader import base_loader, default_loader

from tools.profiling.bench_load_mxfp8 import cache_at_load, moe_projections
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.quantization.methods.online.moe import AscendOnlineFusedMoEMethod
from vllm_ascend.worker.worker import NPUWorker


class LoadIntervalWorker(NPUWorker):
    warm_cache = False
    parallel_interval = False

    def cache_status(self, model):
        return cache_at_load(model, self.warm_cache)

    def load_model(self):
        world = self.vllm_config.parallel_config.tensor_parallel_size if self.parallel_interval else 1
        if torch.npu.device_count() != world:
            raise ValueError(f"expose {world} NPU(s) for the measurement")
        loader = default_loader.DefaultModelLoader
        load = loader.load_weights
        process = base_loader.process_weights_after_loading
        report = {}
        started = None

        def begin(instance, model, model_config):
            nonlocal started
            if started is not None:
                raise RuntimeError("unexpected repeated weight load")
            torch.npu.synchronize()
            report.update(self.cache_status(Path(model_config.model)))
            report["loader"] = type(instance).__name__
            torch.npu.reset_peak_memory_stats()
            report["before"] = torch.npu.memory_allocated()
            started = perf_counter()
            result = load(instance, model, model_config)
            report["load_return_s"] = perf_counter() - started
            return result

        def finish(model, *args, **kwargs):
            if started is None or "seconds" in report:
                raise RuntimeError("unexpected postprocessing order")
            result = process(model, *args, **kwargs)
            torch.npu.synchronize()
            end = perf_counter()
            report["seconds"] = end - started
            if self.parallel_interval:
                # perf_counter shares one monotonic time base for all local
                # processes. The slowest duration need not end last.
                report.update(start_s=started, end_s=end, rank=self.rank, device=torch.npu.current_device())
            report["allocated"] = torch.npu.memory_allocated()
            report["peak"] = torch.npu.max_memory_allocated()
            # Inspect only after the timed device synchronization.
            self.inspect_layout(model, report)
            return result

        with (
            patch.object(loader, "load_weights", begin),
            patch.object(base_loader, "process_weights_after_loading", finish),
        ):
            super().load_model()
        if "seconds" not in report:
            raise RuntimeError("weight processing hooks were bypassed")
        self._interval = json.dumps(report, allow_nan=False)

    def inspect_layout(self, model, report):
        layers = []
        moe_names = moe_projections()
        experts = {}
        for name, module in model.named_modules():
            if name.endswith(".mlp.experts.routed_experts"):
                tensors = {}
                for k in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                    t = getattr(module, k, None)
                    if t is not None:
                        if t.device.type != "npu":
                            raise ValueError(f"{name}.{k} off device")
                        tensors[k] = [list(t.shape), str(t.dtype)]
                experts[name] = dict(
                    online=isinstance(module.quant_method, AscendOnlineFusedMoEMethod), tensors=tensors
                )
            if name not in moe_names and not (
                name.startswith("model.layers.")
                and name.endswith((".qkv_proj", ".o_proj", ".gate_up_proj", ".down_proj"))
            ):
                continue
            w = module.weight
            scale = getattr(module, "weight_scale", None)
            if w.device.type != "npu" or (scale is not None and scale.device.type != "npu"):
                raise ValueError(f"{name} is not fully on the NPU")
            layers.append(
                dict(
                    name=name,
                    weight=str(w.dtype),
                    scale=str(scale.dtype) if scale is not None else None,
                    online=isinstance(module.quant_method, AscendOnlineLinearMethod),
                )
            )
        report["experts"] = experts
        report["layers"] = layers

    def load_interval_report(self):
        return self._interval


class WarmLoadIntervalWorker(LoadIntervalWorker):
    warm_cache = True


class WarmHiF8Worker(LoadIntervalWorker):
    def cache_status(self, model):
        from tools.profiling.bench_load_hif8 import sealed_status

        return sealed_status(model)

    def inspect_layout(self, model, report):
        from tools.profiling.bench_load_hif8 import inspect_layout

        report["layout"] = inspect_layout(model)


class ParallelStartupWorker(WarmHiF8Worker):
    """Measure local TP/EP ranks using the same immutable BF16 checkpoint."""

    parallel_interval = True

    def inspect_layout(self, model, report):
        from tools.profiling.verify_qwen35_mxfp8_moe import expert_ids

        super().inspect_layout(model, report)
        report["ownership"] = {
            name: expert_ids(layer)
            for name, layer in model.named_modules()
            if name.endswith(".mlp.experts.routed_experts")
        }


class ColdParallelStartupWorker(ParallelStartupWorker):
    """Check all local ranks before any rank can warm the shared checkpoint."""

    def cache_status(self, model):
        from vllm.distributed import get_tp_group

        from tools.profiling.bench_load_hif8 import cold_status

        try:
            status = cold_status(model)
            error = None
        except Exception as exc:
            status = {}
            error = str(exc)
        group = get_tp_group().cpu_group
        errors = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(errors, error, group=group)
        if any(e is not None for e in errors):
            raise ValueError(f"Cold checkpoint verification failed: {errors}")
        return status


class ColdHiF8Worker(WarmHiF8Worker):
    def cache_status(self, model):
        from tools.profiling.bench_load_hif8 import cold_status

        return cold_status(model)


class ServiceHiF8Worker(WarmHiF8Worker):
    """Report startup phases without exposing any RPC endpoints to the client."""

    def __init__(self, *args, **kwargs):
        import os
        import time

        from tools.profiling.bench_service_hif8 import process_start

        ticks = os.sysconf("SC_CLK_TCK")
        stat = Path("/proc/self/stat").read_text()
        boot_time = time.clock_gettime(time.CLOCK_BOOTTIME)
        birth = process_start(stat, ticks, boot_time, perf_counter())
        start = perf_counter()
        super().__init__(*args, **kwargs)
        self._startup = dict(engine_start=birth, ticks_per_s=ticks, construct=[start, perf_counter()])

    def init_device(self):
        start = perf_counter()
        result = super().init_device()
        self._startup["device"] = [start, perf_counter()]
        return result

    def cache_status(self, model):
        from tools.profiling.bench_load_hif8 import disk_identity
        from tools.profiling.bench_load_mxfp8 import residency

        start = perf_counter()
        identity = disk_identity(model.parent, model)
        pages = residency(model)
        return dict(pages, identity=identity, cache_check_s=perf_counter() - start)

    def load_model(self):
        self._times = {}
        start = perf_counter()
        super().load_model()
        self._times["load_model"] = [start, perf_counter()]

    def _phase(self, name, fn, *args, **kwargs):
        if name in self._times:
            raise RuntimeError(f"Repeated startup phase {name}")
        start = perf_counter()
        out = fn(*args, **kwargs)
        torch.npu.synchronize()
        self._times[name] = [start, perf_counter()]
        return out

    def determine_available_memory(self):
        return self._phase("profile", super().determine_available_memory)

    def initialize_from_config(self, kv_cache_config):
        return self._phase("kv", super().initialize_from_config, kv_cache_config)

    def compile_or_warm_up_model(self):
        import os

        from tools.profiling.bench_load_mxfp8 import MODES
        from tools.profiling.compare_load_hif8 import expected_layout

        runner = self.model_runner
        original = runner.capture_model

        def capture(*args, **kwargs):
            return self._phase("capture", original, *args, **kwargs)

        with patch.object(runner, "capture_model", capture):
            compilation = self._phase("warmup", super().compile_or_warm_up_model)
        manager = runner.cudagraph_manager
        interval = json.loads(self._interval)
        layout = interval.pop("layout")
        moe = "language_model" in next(iter(layout))
        (mode,) = [m for m in MODES if layout == expected_layout(moe, m)]
        report = dict(
            worker_pid=os.getpid(),
            startup=self._startup,
            mode=mode,
            moe=moe,
            projections=len(layout),
            interval=interval,
            phases=self._times,
            compiled_s=compilation.language_model,
            captured=sorted(manager.captured_token_counts()),
            graph=str(self.vllm_config.compilation_config.cudagraph_mode),
        )
        print("OQ_HTTP_WORKER", json.dumps(report, allow_nan=False), flush=True)
        replay = manager.run_fullgraph

        def first_replay(desc):
            result = replay(desc)
            manager.run_fullgraph = replay
            print(
                "OQ_HTTP_REPLAY",
                json.dumps(dict(worker_pid=os.getpid(), tokens=desc.num_tokens, at=perf_counter())),
                flush=True,
            )
            return result

        manager.run_fullgraph = first_replay
        return compilation


class StreamHiF8Worker(ServiceHiF8Worker):
    """Serve sealed checkpoints with the same layout and replay checks."""

    cache_status = WarmHiF8Worker.cache_status


class StreamInt8Worker(ParallelStartupWorker):
    """Record per-rank startup and the first real decode, then remove the hook."""

    def compile_or_warm_up_model(self):
        import os

        compilation = super().compile_or_warm_up_model()
        manager = self.model_runner.cudagraph_manager
        folder = Path(os.environ["OQ_STREAM_EVIDENCE"])
        pid = os.getpid()
        report = dict(
            pid=pid,
            rank=self.rank,
            interval=json.loads(self._interval),
            captured=sorted(manager.captured_token_counts()),
            graph=str(self.vllm_config.compilation_config.cudagraph_mode),
            tp=self.vllm_config.parallel_config.tensor_parallel_size,
            ep=self.vllm_config.parallel_config.enable_expert_parallel,
            cards=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            at=perf_counter(),
        )
        with (folder / f"rank-{self.rank}.json").open("x") as f:
            json.dump(report, f, allow_nan=False)
        replay = manager.run_fullgraph

        def first(desc):
            result = replay(desc)
            manager.run_fullgraph = replay
            with (folder / f"decode-{self.rank}.json").open("x") as f:
                json.dump(dict(pid=pid, rank=self.rank, tokens=desc.num_tokens, at=perf_counter()), f, allow_nan=False)
            return result

        manager.run_fullgraph = first
        return compilation
