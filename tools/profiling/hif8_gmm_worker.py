# SPDX-License-Identifier: Apache-2.0
"""Substitute split activation scales on isolated benchmarking workers only."""

from tools.profiling.bench_hif8_gmm_scales import split_gmm
from tools.profiling.load_interval_worker import WarmHiF8Worker
from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import AscendW8A8HIF8FusedMoEMethod


class SplitScaleWorker(WarmHiF8Worker):
    def inspect_layout(self, model, report):
        super().inspect_layout(model, report)
        schemes = {}
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            scheme = getattr(method, "quant_method", None)
            if isinstance(scheme, AscendW8A8HIF8FusedMoEMethod):
                schemes[id(scheme)] = scheme
        if len(schemes) != 40:
            raise ValueError(f"Expected 40 independent HiF8 MoE schemes, got {len(schemes)}")
        for scheme in schemes.values():
            scheme._gmm = split_gmm
        report["split_gmm"] = len(schemes)
