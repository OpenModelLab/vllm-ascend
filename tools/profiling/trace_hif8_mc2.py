# SPDX-License-Identifier: Apache-2.0
"""One-shot MC2 dispatch metadata probe for a HiFloat8 EP worker."""

import torch_npu

from vllm_ascend.worker.worker import NPUWorker


class DispatchProbe(NPUWorker):
    def load_model(self):
        super().load_model()
        original = torch_npu.npu_moe_distribute_dispatch_v2

        def inspect(*args, **kwargs):
            torch_npu.npu_moe_distribute_dispatch_v2 = original
            out = original(*args, **kwargs)
            scale = out[1]
            self.mc2_sample = dict(
                mode=kwargs["quant_mode"],
                has_scale=kwargs["scales"] is not None,
                dtype=str(out[0].dtype),
                raw_scale_shape=list(scale.shape) if scale is not None else None,
                raw_scale_dtype=str(scale.dtype) if scale is not None else None,
            )
            print("MC2_SAMPLE", self.mc2_sample, flush=True)
            return out

        torch_npu.npu_moe_distribute_dispatch_v2 = inspect
