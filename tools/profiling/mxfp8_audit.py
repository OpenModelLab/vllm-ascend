"""Worker-side consistency checks for a single-card Qwen3-8B comparison."""

import hashlib
import json
from collections import Counter


def _digest(tensor):
    import torch
    import torch_npu

    data = tensor.detach()
    if torch_npu.get_npu_format(data) not in (0, 2):
        # A5 HiFloat8 matmul uses a transposed view of an NZ allocation.
        # Restore the storage orientation for the cast, then hash the logical view.
        if data.ndim == 2 and not data.is_contiguous() and data.T.is_contiguous():
            data = torch_npu.npu_format_cast(data.T, 2).T
        else:
            data = torch_npu.npu_format_cast(data, 2)
    raw = data.contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy()).hexdigest()


class MxAudit:
    def mx_inspect(self):
        import torch

        if torch.npu.device_count() != 1:
            raise RuntimeError("Expose one NPU per run")
        manager = self.model_runner.cudagraph_manager
        captured = manager.captured_token_counts() if manager is not None else []
        model = self.model_runner.model
        rows = {}
        self.mx_ptrs = {}
        for name, layer in model.named_modules():
            if name.split(".")[-1] not in {
                "qkv_proj",
                "o_proj",
                "gate_up_proj",
                "down_proj",
                "lm_head",
                "embed_tokens",
            }:
                continue
            weight = layer.weight
            scale = getattr(layer, "weight_scale", None)
            if scale is not None:
                self.mx_ptrs[name] = (weight.data_ptr(), scale.data_ptr())
            rows[name] = dict(
                method=type(layer.quant_method).__name__,
                shape=list(weight.shape),
                dtype=str(weight.dtype),
                weight=_digest(weight),
                scale=_digest(scale) if scale is not None else None,
                scale_dtype=str(scale.dtype) if scale is not None else None,
                scale_shape=list(scale.shape) if scale is not None else None,
            )
        return json.dumps(
            dict(
                rows=rows,
                captured=captured,
                device=torch.npu.get_device_name(0),
                total=sum(p.nbytes for p in model.parameters()),
                graph_mode=str(self.vllm_config.compilation_config.cudagraph_mode),
            )
        )

    def mx_trace_start(self):
        manager = self.model_runner.cudagraph_manager
        if not manager or not manager.captured_token_counts():
            raise RuntimeError("No captured ACL Graphs")
        self.mx_calls = Counter()
        original = manager.run_fullgraph

        def traced(desc):
            result = original(desc)
            self.mx_calls[desc.num_tokens] += 1
            return result

        self.mx_original = original
        manager.run_fullgraph = traced

    def mx_trace_stop(self):
        self.model_runner.cudagraph_manager.run_fullgraph = self.mx_original
        del self.mx_original
        return dict(self.mx_calls)

    def mx_check_stability(self):
        modules = dict(self.model_runner.model.named_modules())
        for key, prior in self.mx_ptrs.items():
            layer = modules[key]
            if (layer.weight.data_ptr(), layer.weight_scale.data_ptr()) != prior:
                raise RuntimeError(f"{key}: storage changed during inference")
        return len(self.mx_ptrs)
