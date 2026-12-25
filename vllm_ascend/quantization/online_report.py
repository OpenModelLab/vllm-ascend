# SPDX-License-Identifier: Apache-2.0
"""Conversion coverage per worker, scoped to a cold load or one weight update."""

import json
import time
from collections import Counter
from contextvars import ContextVar
from functools import lru_cache, wraps
from importlib.metadata import PackageNotFoundError, version

import torch
from vllm.logger import logger

# Independent workers/tasks must not share an in-flight conversion. The worker
# retains the report between RPCs, never a tensor or a received weight chunk.
_ACTIVE: ContextVar["OnlineReport | None"] = ContextVar("ascend_online_report", default=None)


@lru_cache
def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _weights(layer, source):
    """Count local weight storages once, including packed views but not bias or routing state."""
    seen = set()
    size = 0
    shapes = {}
    dtypes = set()

    def add(key, value):
        nonlocal size
        if isinstance(value, (tuple, list)):
            for t in value:
                add(key, t)
        elif isinstance(value, torch.Tensor) and not value.is_meta:
            storage = value.untyped_storage()
            identity = (value.device, storage.data_ptr())
            if identity not in seen:
                seen.add(identity)
                size += storage.nbytes()
            if "scale" in key:
                shapes[key] = list(value.shape)
            elif key.endswith("weight"):
                dtypes.add(str(value.dtype))

    names = ("w13_weight", "w2_weight") if hasattr(layer, "w13_weight") else ("weight",)
    for name in names:
        weight = getattr(layer, name, None)
        add(name, weight)
        if source and getattr(weight, "dtype", None) in (torch.bfloat16, torch.float16):
            # A reload can still expose the previous packed scales on the module.
            continue
        for suffix in ("_scale", "_scale_inv", "_offset"):
            add(name + suffix, getattr(layer, name + suffix, None))
    if not source:
        for key in ("agmm_v3_weight", "agmm_v3_scale", "_mxfp8_scale_buf", "_mxfp8_weight_buf"):
            add(key, getattr(layer, key, None))
        for key, pair in getattr(layer, "_mxfp8_moe_buffers", {}).items():
            add(key, pair)
    # Preserve target_bytes for existing layout comparisons. W8A8 can
    # additionally keep FP32 and MC2 scales, some of which are views.
    # Share the storage set so aliases of the base scale add no bytes.
    base = size
    if not source:
        for key in ("weight_scale_fp32", "w13_weight_scale_fp32", "fused_w1_scale", "fused_w2_scale"):
            add(key, getattr(layer, key, None))
    return base, sorted(dtypes), shapes, size - base


class OnlineReport:
    def __init__(self, config, rank, device, phase):
        self.config = config
        self.rank = rank
        self.device = device
        self.phase = phase
        self.start = time.perf_counter()
        self.completed = set()
        self.failed = set()
        self.schemes = Counter()
        self.source_bytes = 0
        self.target_bytes = 0
        self.derived_scale_bytes = 0
        self.sampled_peak = 0
        self.stats_errors = 0
        self.sample()

    def sample(self):
        if self.device.type == "npu":
            try:
                self.sampled_peak = max(self.sampled_peak, torch.npu.memory_allocated(self.device))
            except Exception:
                self.stats_errors += 1

    def emit(self, error=None):
        self.sample()
        layers = self.config.quantized_layers
        reused = sum(source == "existing_repack" for source, _, _ in layers.values())
        record = dict(
            phase=self.phase,
            rank=self.rank,
            device=str(self.device),
            vllm=_version("vllm"),
            ascend=_version("vllm-ascend"),
            recipes=sorted({recipe for _, recipe, _ in layers.values()}),
            schemes=dict(self.schemes),
            targets=len(layers),
            converted=len(self.completed),
            existing_repack=reused,
            ignored=len(self.config.ignored_prefixes),
            stats_errors=self.stats_errors,
            failed=len(self.failed),
            source_bytes=self.source_bytes,
            target_bytes=self.target_bytes,
            derived_scale_bytes=self.derived_scale_bytes,
            total_target_bytes=self.target_bytes + self.derived_scale_bytes,
            sampled_peak_allocated_bytes=self.sampled_peak,
            elapsed_ms=round((time.perf_counter() - self.start) * 1000, 3),
            status="error" if error is not None else "ok",
            error_type=type(error).__name__ if error is not None else None,
        )
        logger.info("OQ_SUMMARY %s", json.dumps(record, sort_keys=True, separators=(",", ":")))


def report_conversion(process):
    """Measure inside layerwise processing, before the floating-point source is released."""

    @wraps(process)
    def measure(method, layer):
        report = _ACTIVE.get()
        if report is None or getattr(layer, "_already_called_process_weights_after_loading", False):
            return process(method, layer)
        key = id(layer)
        try:
            source_bytes, source, _, _ = _weights(layer, True)
            report.sample()
        except Exception:
            report.stats_errors += 1
            source_bytes, source = 0, []
        try:
            result = process(method, layer)
        except Exception:
            report.failed.add(key)
            raise
        if key not in report.completed:
            report.completed.add(key)
            try:
                target_bytes, target, scales, derived = _weights(layer, False)
                report.sample()
                scheme = method.quant_method
                name = type(scheme).__name__
                report.schemes[name] += 1
                report.source_bytes += source_bytes
                report.target_bytes += target_bytes
                report.derived_scale_bytes += derived
                logger.debug(
                    "OQ_LAYER name=%s source=%s target=%s group_size=%s scales=%s scheme=%s",
                    getattr(layer, "prefix", None) or getattr(layer, "layer_name", None),
                    source,
                    target,
                    getattr(scheme, "group_size", None),
                    scales,
                    name,
                )
            except Exception:
                report.stats_errors += 1
        return result

    return measure


def report_operation(phase):
    """Share a report across update RPCs and finalize it once on success or exception."""

    def decorate(fn):
        @wraps(fn)
        def run(worker, *args, **kwargs):
            report = getattr(worker, "_online_report", None)
            if phase in ("load", "start"):
                if phase == "start" and (
                    getattr(worker, "_online_reload", None) is None or worker._weight_update_active
                ):
                    return fn(worker, *args, **kwargs)
                config = getattr(getattr(worker, "vllm_config", None), "quant_config", None)
                config = getattr(config, "online_quantization_config", None) or config
                if not isinstance(getattr(config, "quantized_layers", None), dict):
                    return fn(worker, *args, **kwargs)
                from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig

                if not isinstance(config, AscendOnlineQuantizationConfig):
                    return fn(worker, *args, **kwargs)
                report = OnlineReport(config, worker.rank, worker.device, "load" if phase == "load" else "reload")
                if phase == "start":
                    worker._online_report = report
            if report is None:
                return fn(worker, *args, **kwargs)
            token = _ACTIVE.set(report)
            error = None
            try:
                return fn(worker, *args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                _ACTIVE.reset(token)
                if phase in ("load", "finish") or error is not None:
                    if phase != "load":
                        worker._online_report = None
                    try:
                        report.emit(error)
                    except Exception:
                        logger.warning("Online quantization summary unavailable")

        return run

    return decorate
