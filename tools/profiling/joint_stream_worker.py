# SPDX-License-Identifier: Apache-2.0
"""Take a TP1 parameter snapshot after compilation and verify the first real graph replay."""

import json
import os
from pathlib import Path
from time import perf_counter

from tools.profiling.eval_gpqa_checkpoint import CheckpointAudit
from vllm_ascend.worker.worker import NPUWorker


class JointStreamWorker(NPUWorker):
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        root = Path(os.environ["OQ_STREAM_EVIDENCE"])
        cfg = json.loads((root / "source.json").read_bytes())
        audit = json.loads(CheckpointAudit.joint_snapshot(self, cfg["scheme"], cfg["mode"]))
        data = dict(pid=os.getpid(), card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], audit=audit, at=perf_counter())
        with (root / "worker.json").open("x") as f:
            json.dump(data, f, allow_nan=False)
        manager = self.model_runner.cudagraph_manager
        original = manager.run_fullgraph

        def first(desc):
            answer = original(desc)
            manager.run_fullgraph = original
            stable = CheckpointAudit.joint_stable(self)
            with (root / "decode.json").open("x") as f:
                json.dump(dict(pid=os.getpid(), at=perf_counter(), tokens=desc.num_tokens, stable=stable), f)
            return answer

        manager.run_fullgraph = first
        return result
