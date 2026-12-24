# SPDX-License-Identifier: Apache-2.0
"""Collect cold-load and KV planning evidence even if engine startup is rejected."""

import json
import os
from pathlib import Path

import torch

from tools.profiling.mxfp8_audit import _digest
from tools.profiling.online_quant_worker import ParallelLoadWorker


class CapacityWorker(ParallelLoadWorker):
    def determine_available_memory(self):
        available = super().determine_available_memory()
        base = self.report
        record = {
            key: base[key]
            for key in ("loader", "world", "rank", "device", "before", "after", "load_seconds", "converted")
        }
        record.update(
            total_bytes=int(self.init_snapshot.total_memory),
            free_bytes=int(self.init_snapshot.free_memory),
            budget_bytes=int(self.requested_memory),
            kv_bytes=int(available),
            max_len=self.model_config.max_model_len,
            max_seqs=self.scheduler_config.max_num_seqs,
            max_batch=self.scheduler_config.max_num_batched_tokens,
            utilization=self.cache_config.gpu_memory_utilization,
            eager=self.model_config.enforce_eager,
            prefix_cache=self.cache_config.enable_prefix_caching,
        )
        if not record["eager"]:
            record["graph_mode"] = str(self.vllm_config.compilation_config.cudagraph_mode)
        path = Path(os.environ["OQ_CAPACITY_DIR"]) / f"rank{self.rank}.json"
        with path.open("x") as out:
            json.dump(record, out, allow_nan=False)
        return available

    def capacity_projections(self):
        """Hash the actual MXFP8 and E8M0 tensors, including offline layers."""
        projections = {}
        for name, layer in self.model_runner.model.named_modules():
            for key in ("weight", "w13_weight", "w2_weight"):
                w = getattr(layer, key, None)
                if not isinstance(w, torch.Tensor) or w.dtype != torch.float8_e4m3fn:
                    continue
                scale = getattr(layer, key + "_scale")
                if w.device.type != "npu" or scale.dtype != torch.uint8 or scale.device != w.device:
                    raise ValueError(f"Unexpected MXFP8 storage for {name}.{key}")
                unit = name if key == "weight" else name + "." + key
                projections[unit] = dict(
                    weight=_digest(w), scale=_digest(scale), weight_shape=list(w.shape), scale_shape=list(scale.shape)
                )
        audit = dict(rank=self.rank, projections=projections)
        if not self.model_config.enforce_eager:
            manager = self.model_runner.cudagraph_manager
            audit["captured"] = sorted(manager.captured_token_counts())
        return json.dumps(audit)
