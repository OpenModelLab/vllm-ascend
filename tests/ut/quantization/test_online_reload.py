# SPDX-License-Identifier: Apache-2.0
"""Online-only transfer validation and failed update quarantine."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.models.utils import WeightsMapper

from vllm_ascend.quantization.online_reload import OnlineReload, checkpoint_loader
from vllm_ascend.worker.worker import NPUWorker


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr("torch_npu.get_npu_format", lambda t: 2)
    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_safetensors_params_metadata",
        lambda *a, **kw: {"__metadata__": {}, "q": {"shape": [3, 2]}, "k": {"shape": [1, 2]}},
    )
    model = torch.nn.Linear(2, 4, bias=False)
    model._mxfp8_weight_buf = model.weight.detach()
    model.load_weights = MagicMock()
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="test", revision=None),
        parallel_config=SimpleNamespace(data_parallel_index=0, world_size=1),
        weight_transfer_config=SimpleNamespace(backend="npu_ipc"),
        speculative_config=None,
    )
    w = NPUWorker.__new__(NPUWorker)
    w.vllm_config = cfg
    w.rank = 0
    w.device = torch.device("cpu")
    w.model_runner = MagicMock()
    w.model_runner.get_model.return_value = model
    w._weight_update_active = True
    w._weight_update_is_draft = False
    w._weight_update_kv_cache_loan = ExitStack()
    w._incomplete_weight_updates = {False}
    w.weight_transfer_engine = MagicMock(model=model)
    w._online_reload = OnlineReload(model, cfg)
    w.weight_transfer_engine.online_reload = w._online_reload
    w.synchronize_device = MagicMock()
    w._refresh_after_weight_update = MagicMock()
    w._online_reload.begin(model)
    return w


def inputs():
    return [("q", torch.ones(3, 2, dtype=torch.bfloat16)), ("k", torch.ones(1, 2, dtype=torch.bfloat16))]


def test_passthrough():
    model = MagicMock()
    engine = SimpleNamespace(model=model)
    assert checkpoint_loader(engine) is model.load_weights


@pytest.mark.parametrize(
    "bad,reason",
    [
        (inputs()[:1], "missing"),
        (inputs() + inputs()[:1], "duplicate"),
        ([("unknown", inputs()[0][1])], "unexpected"),
        ([("q", torch.ones(3, 2))], "BF16"),
        ([("q", torch.ones(2, 3, dtype=torch.bfloat16))], "expected"),
    ],
)
def test_invalid_chunks_cannot_commit(worker, bad, reason):
    load = checkpoint_loader(worker.weight_transfer_engine)
    for item in bad:
        load([item])
    with pytest.raises(ValueError, match=reason):
        worker.finish_weight_update()
    assert not worker._weight_update_active and worker._incomplete_weight_updates == {False}
    assert worker._online_reload.generation == 0
    worker._refresh_after_weight_update.assert_not_called()
    worker.weight_transfer_engine.finish_weight_update.assert_called_once()
    with pytest.raises(RuntimeError, match="cannot serve"):
        worker.execute_model(None)


def test_full_retry_resets_receipts_and_keeps_graph_storage(worker):
    guard = worker._online_reload
    load = checkpoint_loader(worker.weight_transfer_engine)
    load(inputs()[:1])
    with pytest.raises(ValueError, match="missing"):
        worker.finish_weight_update()
    guard.begin(worker.get_model())
    worker._weight_update_active = True
    for pair in reversed(inputs()):
        load([pair])
    worker.finish_weight_update()
    assert guard.generation == 1 and not worker._incomplete_weight_updates
    worker.synchronize_device.assert_called_once()
    worker._refresh_after_weight_update.assert_called_once()


def test_invalidated_alias_fails_after_refresh(worker):
    checkpoint_loader(worker.weight_transfer_engine)(inputs())
    model = worker.get_model()

    def replace():
        model._mxfp8_weight_buf = model.weight.detach().clone()

    worker._refresh_after_weight_update.side_effect = replace
    with pytest.raises(RuntimeError, match="layout changed"):
        worker.finish_weight_update()
    assert worker._incomplete_weight_updates == {False} and worker._online_reload.generation == 0


def test_abort_drops_unfinished_fused_input(worker):
    info = get_layerwise_info(worker.get_model())
    info.kernel_tensors = ({}, {})
    info.load_numel_total = 8
    info.load_numel = 6
    info.loaded_weights.append(("q", MagicMock()))
    worker.weight_transfer_engine.update_weights.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        worker.update_weights({})
    assert info.load_numel == 0 and not info.loaded_weights
    assert worker._incomplete_weight_updates == {False} and not worker._weight_update_active
    worker.weight_transfer_engine.finish_weight_update.assert_called_once()


def test_reject_direct_reload_and_unavailable_manifest(worker):
    model = worker.get_model()
    model._ckpt_param_names = set()
    with pytest.raises(ValueError, match="layerwise"):
        worker._online_reload.begin(model)
    del model._ckpt_param_names
    worker._online_reload.expected.clear()
    with pytest.raises(ValueError, match="manifest"):
        worker._online_reload.begin(model)


@pytest.mark.parametrize("mode", ["target", "uses_mtp", "transforms", "no_mapper"])
def test_target_manifest_respects_explicit_mtp_drop(worker, monkeypatch, mode):
    model = worker.get_model()
    metadata = {k: {"shape": list(x.shape)} for k, x in inputs()}
    metadata["mtp.fc.weight"] = {"shape": [1, 2]}
    monkeypatch.setattr("vllm.transformers_utils.config.get_safetensors_params_metadata", lambda *a, **kw: metadata)
    if mode != "no_mapper":
        model.hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={"mtp.": "draft." if mode == "uses_mtp" else None},
            weights_transforms=[iter] if mode == "transforms" else [],
        )
    guard = OnlineReload(model, worker.vllm_config)
    guard.begin(model)
    assert guard.accept(inputs())
    if mode == "target":
        assert guard.incomplete() is None
    else:
        assert "mtp.fc.weight" in guard.incomplete()
    assert guard.accept([("mtp.fc.weight", inputs()[1][1])])
    assert guard.incomplete() is None
    guard.begin(model)
    assert guard.accept(inputs()[:1])
    assert "including k" in guard.incomplete()
    assert not guard.accept([("mtp.fc.weight", inputs()[0][1])])
    assert "expected BF16" in guard.incomplete()


def test_mtp_only_checkpoint_cannot_publish_an_empty_target(worker, monkeypatch):
    model = worker.get_model()
    model.hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"mtp.": None})
    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_safetensors_params_metadata",
        lambda *a, **kw: {"mtp.fc.weight": {"shape": [1, 2]}},
    )
    with pytest.raises(ValueError, match="manifest"):
        OnlineReload(model, worker.vllm_config).begin(model)
