"""One-shot NPU load observer. Used only by tools.profiling.online_quant_memory."""

import json
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import torch
from vllm.model_executor.model_loader import default_loader
from vllm.model_executor.model_loader.reload import layerwise

from tools.profiling.online_quant_memory import match_allocations
from vllm_ascend.quantization.methods.online import hif8_linear, hif8_moe, int8, int8_moe, linear, moe
from vllm_ascend.worker.worker import NPUWorker


def _stats():
    return {
        "allocated": torch.npu.memory_allocated(),
        "reserved": torch.npu.memory_reserved(),
        "peak_allocated": torch.npu.max_memory_allocated(),
        "peak_reserved": torch.npu.max_memory_reserved(),
    }


class SourceTrace:
    """Tag only meta-to-BF16 allocations. Never keep a tensor alive in the probe."""

    def __init__(self):
        self.units = {}
        self.last_read = None
        self.current = None
        self.materialize = layerwise.materialize_layer
        self.quantize = linear._mx_quantize

    def materialize_source(self, layer, info):
        method = getattr(layer, "quant_method", None)
        if isinstance(
            method,
            (
                linear.AscendOnlineLinearMethod,
                hif8_linear.AscendOnlineHiF8LinearMethod,
                int8.AscendOnlineInt8LinearMethod,
            ),
        ):
            name, keys = layer.prefix, ("weight",)
        elif isinstance(
            method,
            (moe.AscendOnlineFusedMoEMethod, hif8_moe.AscendOnlineHiF8MoEMethod, int8_moe.AscendOnlineInt8MoEMethod),
        ):
            name, keys = layer.layer_name, ("w13_weight", "w2_weight")
        else:
            return self.materialize(layer, info)
        if not all(getattr(layer, key).is_meta for key in keys):
            raise RuntimeError(f"{name}: repeated or non-meta source")
        shards = []
        experts = {}
        for param, bound in info.loaded_weights:
            args = bound.arguments
            if "expert_id" in args:
                experts.setdefault(param, []).append(args["expert_id"])
            w = args["loaded_weight"]
            shards.append(
                [param, args.get("loaded_shard_id", args.get("shard_id")), str(w.device), str(w.dtype), w.numel()]
            )
        memory = torch.npu.memory
        previous = memory._get_memory_metadata()
        self.current = {}
        # A logical free alone does not prove the last asynchronous read has finished.
        # Query without waiting, so an overlap cannot be hidden by a per-layer sync.
        prior_read_done = self.last_read is None or self.last_read.query()
        memory._set_memory_metadata("online:" + name)
        try:
            self.materialize(layer, info)
        finally:
            memory._set_memory_metadata(previous)
        for key in keys:
            w = getattr(layer, key)
            unit = name if key == "weight" else f"{name}.{key}"
            if unit in self.units or w.device.type != "npu" or w.dtype != torch.bfloat16 or not w.is_contiguous():
                raise RuntimeError(f"{unit}: expected a unique contiguous BF16 NPU source")
            self.current[w.data_ptr()] = unit
            self.units[unit] = dict(
                layer=name,
                address=w.data_ptr(),
                size=w.untyped_storage().nbytes(),
                shape=list(w.shape),
                shards=[s[1:] for s in shards if s[0] == key],
                prior_read_done=prior_read_done,
            )
            if key in experts:
                self.units[unit]["expert_ids"] = experts[key]

    def observe_quantize(self, weight, scale_alg):
        return self.record_conversion(self.quantize, weight, scale_alg)

    def record_conversion(self, fn, weight, *args, **kwargs):
        key = self.current.get(weight.data_ptr())
        if key is None or "conversion" in self.units[key]:
            raise RuntimeError(f"{self.current}: extra BF16 copy or repeated conversion")
        unit = self.units[key]
        result = fn(weight, *args, **kwargs)
        self.last_read = torch.npu.Event()
        self.last_read.record()
        unit["conversion"] = torch.npu.memory_allocated()
        return result

    def observe(self, stack, history_limit=500000):
        memory = torch.npu.memory
        memory._record_memory_history(
            enabled="all", context=None, stacks="python", max_entries=history_limit, clear_history=True
        )
        stack.callback(memory._record_memory_history, enabled=None)
        stack.enter_context(patch.object(layerwise, "materialize_layer", self.materialize_source))
        stack.enter_context(patch.object(linear, "_mx_quantize", self.observe_quantize))
        stack.enter_context(patch.object(moe, "_mx_quantize", self.observe_quantize))
        # Both INT8 users import the same encoder, but the expert path
        # has a separate module binding and takes a flattened view.
        quantize = int8.quantize_with_maxima

        def track_int8(*args, **kwargs):
            return self.record_conversion(quantize, *args, **kwargs)

        stack.enter_context(patch.object(int8, "quantize_with_maxima", track_int8))
        stack.enter_context(patch.object(int8_moe, "quantize_with_maxima", track_int8))
        encode = hif8_linear.encode_linear
        stack.enter_context(
            patch.object(
                hif8_linear, "encode_linear", lambda *args, **kwargs: self.record_conversion(encode, *args, **kwargs)
            )
        )
        # Expert preparation flattens [E,N,K] to [E*N,K]. A copy would
        # change the data pointer and fail the source-identity check.
        expert_encode = hif8_moe.encode_with_maxima
        stack.enter_context(
            patch.object(hif8_moe, "encode_with_maxima", lambda *args: self.record_conversion(expert_encode, *args))
        )

    def finish(self):
        events = torch.npu.memory._snapshot()["device_traces"][torch.npu.current_device()]
        match_allocations(self.units, events)
        return {"trace_length": len(events), "units": self.units}


class LoadPeakWorker(NPUWorker):
    """Measure only DefaultModelLoader.load_model, before KV cache and warmup."""

    trace_sources = False
    parallel_load = False
    history_limit = 500000

    def load_model(self):
        loader = default_loader.DefaultModelLoader
        original = loader.load_model
        self.report = None

        def measure(instance, *args, **kwargs):
            world = self.vllm_config.parallel_config.tensor_parallel_size if self.parallel_load else 1
            if self.report is not None or torch.npu.device_count() != world:
                raise RuntimeError("Expected one cold load with exactly one visible NPU per TP rank")
            observer = SourceTrace() if self.trace_sources else None
            with ExitStack() as stack:
                if observer:
                    observer.observe(stack, self.history_limit)
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                before = _stats()
                start = perf_counter()
                model = original(instance, *args, **kwargs)
                torch.npu.synchronize()
                elapsed = perf_counter() - start
                after = _stats()
                self.report = {
                    "before": before,
                    "after": after,
                    "load_seconds": elapsed,
                    "loader": type(instance).__name__,
                }
                if self.parallel_load:
                    self.report.update(rank=self.rank, device=torch.npu.current_device(), world=world)
                if observer:
                    self.report.update(observer.finish(), history_limit=self.history_limit)
            self.report["bf16"] = {name: p.nbytes for name, p in model.named_parameters() if p.dtype == torch.bfloat16}
            self.report["hif8"] = [
                name
                for name, module in model.named_modules()
                if isinstance(getattr(module, "quant_method", None), hif8_linear.AscendOnlineHiF8LinearMethod)
                and module.weight.dtype == torch.uint8
                and module.weight_scale.dtype == torch.float32
                and module.weight.device.type == module.weight_scale.device.type == "npu"
            ]
            self.report["converted"] = self.report["hif8"] + [
                name
                for name, module in model.named_modules()
                if isinstance(getattr(module, "quant_method", None), linear.AscendOnlineLinearMethod)
                and module.weight.dtype == torch.float8_e4m3fn
                and module.weight_scale.dtype == torch.uint8
                and module.weight.device.type == module.weight_scale.device.type == "npu"
            ]
            self.report["converted"].extend(
                name
                for name, module in model.named_modules()
                if isinstance(getattr(module, "quant_method", None), int8.AscendOnlineInt8LinearMethod)
                and module.weight.dtype == torch.int8
                and module.weight_scale.dtype == torch.bfloat16
                and module.weight.device.type == module.weight_scale.device.type == "npu"
            )
            return model

        with patch.object(loader, "load_model", measure):
            super().load_model()
        if self.report is None:
            raise RuntimeError("DefaultModelLoader was not used")

    def online_load_report(self):
        return json.dumps(self.report)


class LayerwiseTraceWorker(LoadPeakWorker):
    trace_sources = True


class ParallelLoadWorker(LoadPeakWorker):
    parallel_load = True


class ParallelTraceWorker(ParallelLoadWorker):
    trace_sources = True


class GlmTraceWorker(ParallelTraceWorker):
    # Chunked HiF8 encoding generates many temporary allocations on TP4.
    history_limit = 2_000_000
