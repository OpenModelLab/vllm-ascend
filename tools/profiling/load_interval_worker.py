# SPDX-License-Identifier: Apache-2.0
"""One-process timing probe for the load_weights through final layout interval."""

import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from vllm.model_executor.model_loader import base_loader, default_loader

from tools.profiling.bench_load_mxfp8 import residency
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod
from vllm_ascend.worker.worker import NPUWorker


class LoadIntervalWorker(NPUWorker):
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
            report.update(residency(Path(model_config.model)))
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
            layers = []
            for name, module in model.named_modules():
                if not name.endswith((".qkv_proj", ".o_proj", ".gate_up_proj", ".down_proj")):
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
            report["layers"] = layers
            return result

        with (
            patch.object(loader, "load_weights", begin),
            patch.object(base_loader, "process_weights_after_loading", finish),
        ):
            super().load_model()
        if "seconds" not in report:
            raise RuntimeError("weight processing hooks were bypassed")
        self._interval = json.dumps(report, allow_nan=False)

    def load_interval_report(self):
        return self._interval
