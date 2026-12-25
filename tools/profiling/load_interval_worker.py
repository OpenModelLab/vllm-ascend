# SPDX-License-Identifier: Apache-2.0
"""One-process timing probe for the load_weights through final layout interval."""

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

    def cache_status(self, model):
        return cache_at_load(model, self.warm_cache)

    def load_model(self):
        if torch.npu.device_count() != 1:
            raise ValueError("expose a single NPU")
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
            report["seconds"] = perf_counter() - started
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


class ColdHiF8Worker(WarmHiF8Worker):
    def cache_status(self, model):
        from tools.profiling.bench_load_hif8 import cold_status

        return cold_status(model)
