# SPDX-License-Identifier: Apache-2.0
"""Test-only intervention between online quantization and layout conversion."""

import json
import os
from unittest.mock import patch

import numpy as np
import torch

from tools.profiling.capacity_worker import CapacityWorker
from tools.profiling.compare_mxfp8_tiny import encode
from vllm_ascend.quantization.methods.online import linear, moe
from vllm_ascend.quantization.methods.w8a8.fp8_block import _mx_quantize
from vllm_ascend.worker.worker import NPUWorker


class TinyWorker(NPUWorker):
    capacity_projections = CapacityWorker.capacity_projections

    def tiny_audit(self):
        return json.dumps(dict(changed=self.changed, groups=self.groups, mode=self.mode))

    def load_model(self):
        self.mode = os.environ["OQ_TINY_MODE"]
        self.changed = self.groups = 0
        if self.mode == "native":
            return super().load_model()
        if self.mode != "reference":
            raise ValueError(self.mode)
        lut = np.fromiter((encode(i, 0) for i in range(65536)), dtype=np.uint8)

        def recode(x, scale_alg):
            q, s = _mx_quantize(x, scale_alg)
            mask = s.view(torch.uint8).cpu().numpy().reshape(-1) == 0
            if mask.any():
                if x.dtype != torch.bfloat16 or q.dtype != torch.float8_e4m3fn:
                    raise ValueError("Unexpected recoding dtype")
                src = x.view(torch.int16).cpu().numpy().view(np.uint16).reshape(-1, 32)
                host = q.view(torch.uint8).cpu().contiguous()
                weights = host.numpy().reshape(-1, 32)
                updated = lut[src[mask]]
                self.groups += int(mask.sum())
                self.changed += int((weights[mask] != updated).sum())
                weights[mask] = updated
                q.view(torch.uint8).copy_(host)
            return q, s

        with patch.object(linear, "_mx_quantize", recode), patch.object(moe, "_mx_quantize", recode):
            return super().load_model()
