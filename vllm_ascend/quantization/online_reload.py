# SPDX-License-Identifier: Apache-2.0
"""Validate full BF16 refreshes of an online MXFP8 model on an Ascend worker."""

from collections.abc import Iterable

import torch


def _layout(model):
    """Record graph-visible addresses without retaining the tensors."""
    import torch_npu

    def describe(t):
        return (t.data_ptr(), t.dtype, tuple(t.shape), t.stride(), t.device, torch_npu.get_npu_format(t))

    result = {key: describe(t) for key, t in model.named_parameters()}
    for prefix, module in model.named_modules():
        for name in ("_mxfp8_weight_buf", "_mxfp8_scale_buf", "agmm_v3_weight", "agmm_v3_scale"):
            value = getattr(module, name, None)
            if isinstance(value, torch.Tensor):
                result[f"{prefix}.{name}"] = describe(value)
        for name, pair in getattr(module, "_mxfp8_moe_buffers", {}).items():
            for i, t in enumerate(pair):
                result[f"{prefix}.{name}.buffer.{i}"] = describe(t)
    return result


class OnlineReload:
    """One worker's full-update manifest. The trainer owns version publication."""

    def __init__(self, model, config):
        from vllm.transformers_utils.config import get_safetensors_params_metadata

        source = config.model_config
        metadata = get_safetensors_params_metadata(source.model, revision=source.revision)
        self.expected = {k: tuple(v["shape"]) for k, v in metadata.items() if k != "__metadata__"}
        # A combined checkpoint can include a draft MTP tower that the
        # target loader explicitly drops. Keep the source shape checks for
        # full-checkpoint senders but do not require a trainer to own it.
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        map_name = getattr(mapper, "map_name", None)
        self.optional: set[str] = set()
        if callable(map_name) and not getattr(mapper, "weights_transforms", None):
            self.optional = {k for k in self.expected if k.startswith("mtp.") and map_name(k) is None}
        self.backend = config.weight_transfer_config.backend
        self.layout = _layout(model)
        self.seen: set[str] = set()
        self.error: str | None = None
        self.generation = 0

    def check_layout(self, model):
        actual = _layout(model)
        if actual != self.layout:
            changed = sorted(k for k in actual.keys() | self.layout.keys() if actual.get(k) != self.layout.get(k))
            raise RuntimeError(f"OQ_RELOAD: graph tensor layout changed at {changed[:3]}; cold restart required")

    def begin(self, model):
        from vllm.model_executor.model_loader.reload.direct import reloads_directly

        if self.backend not in ("npu_ipc", "hccl") or reloads_directly(model):
            raise ValueError("OQ_RELOAD: online MXFP8 requires layerwise NPU IPC or HCCL updates")
        if not self.expected.keys() - self.optional:
            raise ValueError("OQ_RELOAD: missing safetensors source manifest")
        self.check_layout(model)
        self.seen.clear()
        self.error = None

    def accept(self, weights):
        # Drain remaining HCCL chunks on error, without feeding invalid data to
        # the loader. All ranks can then finish the transport before rejection.
        if self.error:
            return False
        for name, tensor in weights:
            if name in self.seen:
                self.error = f"duplicate tensor {name}"
            elif name not in self.expected:
                self.error = f"unexpected tensor {name}"
            elif tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != self.expected[name]:
                self.error = f"{name} expected BF16 {self.expected[name]}, got {tensor.dtype} {tuple(tensor.shape)}"
            if self.error:
                return False
            self.seen.add(name)
        return True

    def incomplete(self):
        missing = self.expected.keys() - self.optional - self.seen
        if self.error:
            return self.error
        if missing:
            return f"missing {len(missing)} tensors including {min(missing)}"
        return None

    @staticmethod
    def discard_pending(model):
        from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

        # Incomplete fused layers must take the upstream no-input path at
        # finish_reload. Completed layers may already contain new data, so
        # inference remains blocked until a successful full retry.
        for module in model.modules():
            info = get_layerwise_info(module)
            if info.kernel_tensors is not None and info.can_load():
                info.loaded_weights.clear()
                info.load_numel = 0


def checkpoint_loader(engine):
    """Use the ordinary loader unless a worker opted into full online updates."""
    load = engine.model.load_weights
    guard = getattr(engine, "online_reload", None)
    if not isinstance(guard, OnlineReload):
        return load

    def checked(weights: Iterable[tuple[str, torch.Tensor]]):
        batch = list(weights)
        if guard.accept(batch):
            return load(batch)
        return set()

    return checked
