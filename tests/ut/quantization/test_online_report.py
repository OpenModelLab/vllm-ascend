# SPDX-License-Identifier: Apache-2.0
"""Check conversion telemetry without an NPU or a live transport."""

import json
import weakref
from types import SimpleNamespace

import pytest
import torch
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import LinearBase

from vllm_ascend.quantization import online_report as reports
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig


class Converter:
    quant_method = SimpleNamespace(group_size=32)

    @reports.report_conversion
    def process(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if layer.prefix == "bad":
            raise ValueError("sensitive data")
        layer.weight = layer.weight.to(torch.uint8)
        layer.weight_scale = torch.ones(2, dtype=torch.float32)
        layer.weight_offset = torch.ones(2, dtype=torch.bfloat16)
        layer._mxfp8_weight_buf = layer.weight.view(-1)
        layer._mxfp8_scale_buf = layer.weight_scale
        layer._already_called_process_weights_after_loading = True


class Worker:
    rank = 3
    device = torch.device("cpu")
    _online_reload = True
    _weight_update_active = False

    def __init__(self):
        cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8", ignore=["skip.*"]))
        cfg.quantized_layers = {"q": ("linear", "mxfp8", None), "k": ("existing_repack", "mxfp8", None)}
        self.vllm_config = SimpleNamespace(quant_config=cfg)

    @reports.report_operation("load")
    def load(self, layer):
        Converter().process(layer)
        Converter().process(layer)
        return "ready"

    @reports.report_operation("start")
    def start(self):
        self._weight_update_active = True

    @reports.report_operation("update")
    def update(self, layer):
        try:
            Converter().process(layer)
        except Exception:
            self._weight_update_active = False
            raise

    @reports.report_operation("finish")
    def finish(self, fail=False):
        self._weight_update_active = False
        if fail:
            raise RuntimeError("incomplete transfer")


@pytest.fixture
def events(monkeypatch):
    rows = []

    def save(fmt, *args):
        if fmt.startswith("OQ_SUMMARY"):
            rows.append(json.loads(args[0]))

    monkeypatch.setattr(reports.logger, "info", save)
    return rows


def layer(name="q"):
    return SimpleNamespace(prefix=name, weight=torch.ones(2, 32, dtype=torch.bfloat16))


def test_load_composed_config_counts_once(events):
    worker = Worker()
    cfg = worker.vllm_config.quant_config
    for prefix in ("skip.q", "skip.q", "other"):
        cfg.resolve_quant_method_cls(LinearBase, prefix)
    worker.vllm_config.quant_config = SimpleNamespace(online_quantization_config=cfg)
    assert worker.load(layer()) == "ready"
    (row,) = events
    assert (row["targets"], row["existing_repack"], row["converted"], row["ignored"]) == (2, 1, 1, 1)
    assert (row["source_bytes"], row["target_bytes"]) == (128, 76)
    assert (row["derived_scale_bytes"], row["total_target_bytes"]) == (0, 76)
    assert row["rank"] == 3 and row["phase"] == "load" and row["stats_errors"] == 0
    assert reports._ACTIVE.get() is None


def test_failed_update_retries_without_stale_counts(events):
    worker = Worker()
    worker.start()
    with pytest.raises(ValueError, match="sensitive data"):
        worker.update(layer("bad"))
    assert len(events) == 1 and "sensitive data" not in json.dumps(events)
    assert events[0]["failed"] == 1 and events[0]["converted"] == 0
    worker.start()
    x = layer()
    weight = weakref.ref(x.weight)
    worker.update(x)
    assert weight() is None
    assert len(events) == 1 and reports._ACTIVE.get() is None
    worker.finish()
    assert [e["status"] for e in events] == ["error", "ok"]
    assert events[-1]["source_bytes"] == 128 and events[-1]["failed"] == 0
    assert worker._online_report is None


def test_finish_failure_and_interleaved_workers(events):
    a, b = Worker(), Worker()
    b.rank = 7
    a.start()
    b.start()
    x, y = layer(), layer()
    a.update(x)
    b.update(y)
    a.update(y)
    b.finish()
    with pytest.raises(RuntimeError, match="incomplete transfer"):
        a.finish(True)
    assert [(e["rank"], e["status"], e["error_type"]) for e in events] == [
        (7, "ok", None),
        (3, "error", "RuntimeError"),
    ]


def test_expert_and_block_source_storage():
    x = torch.ones(4, 32, dtype=torch.uint8)
    scales = torch.ones(4)
    moe = SimpleNamespace(
        w13_weight=x,
        w2_weight=x.clone(),
        w13_weight_scale_inv=scales,
        w2_weight_scale_inv=scales.clone(),
        bias=torch.ones(50),
        _mxfp8_moe_buffers={"w13": (x, scales)},
    )
    assert reports._weights(moe, True)[0] == 288
    assert reports._weights(moe, False)[0] == 288
    dense = layer()
    dense.weight_scale = scales
    assert reports._weights(dense, True)[0] == 128


def test_no_online_config_or_broken_counters(events, monkeypatch):
    worker = Worker()
    worker.vllm_config.quant_config = None
    assert worker.load(layer()) == "ready"
    assert not events

    def unavailable(*args):
        raise RuntimeError("no storage")

    monkeypatch.setattr(reports, "_weights", unavailable)
    assert Worker().load(layer()) == "ready"
    assert events[0]["stats_errors"] == 2
    monkeypatch.setattr(reports.OnlineReport, "emit", unavailable)
    with pytest.raises(ValueError, match="sensitive data"):
        Worker().load(layer("bad"))


def test_derived_scale_storage_is_local_to_a_conversion(events):
    worker = Worker()
    x = layer()
    x.weight_scale_fp32 = torch.ones(2, dtype=torch.float32)
    # This attribute can already exist on an incoming reload.
    assert reports._weights(x, True)[3] == 0
    worker.start()
    worker.update(x)
    worker.update(x)
    worker.finish()
    worker.start()
    worker.update(layer())
    worker.finish()
    assert [
        (r["source_bytes"], r["target_bytes"], r["derived_scale_bytes"], r["total_target_bytes"]) for r in events
    ] == [
        (128, 76, 8, 84),
        (128, 76, 0, 76),
    ]


def test_fused_and_fp32_scales_count_storages_once():
    w = torch.ones(4, 8, dtype=torch.int8)
    scales = torch.ones(4, dtype=torch.float32)
    packed = torch.ones(8, dtype=torch.int64)
    moe = SimpleNamespace(
        w13_weight=w,
        w2_weight=w.clone(),
        w13_weight_scale=scales,
        w13_weight_scale_fp32=scales.view(2, 2),
        fused_w1_scale=packed[:4],
        fused_w2_scale=packed[4:],
        bias=scales.clone(),
    )
    # The packed scale views start at different offsets in one allocation.
    base, _, _, extra = reports._weights(moe, False)
    assert (base, extra) == (80, 64)
    moe.w13_weight_scale_fp32 = scales.clone()
    assert reports._weights(moe, False)[3] == 80
    assert reports._weights(moe, True)[3] == 0
