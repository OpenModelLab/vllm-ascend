"""Count block FP8 weight transformations inside each test worker."""

import hashlib
import json
from contextlib import ExitStack
from unittest.mock import patch

import torch

from vllm_ascend.quantization.methods.w8a8 import fp8_block as block
from vllm_ascend.worker.worker import NPUWorker


def _digest(t):
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return [str(t.dtype), list(t.shape), hashlib.sha256(raw).hexdigest()]


class BlockAuditWorker(NPUWorker):
    def load_model(self):
        from vllm_ascend.model_loader.online_loader import AscendOnlineLoader

        ordered = AscendOnlineLoader.get_all_weights
        self.ordered_keys = 0
        self.ordered_pairs = 0

        def observe_sources(loader, model_config, model):
            pending = None
            for name, weight in ordered(loader, model_config, model):
                if pending is not None:
                    assert name == pending + "_scale_inv", (pending, name)
                    self.ordered_pairs += 1
                    pending = None
                elif weight.dtype == torch.float8_e4m3fn:
                    pending = name
                else:
                    assert not name.endswith("_scale_inv")
                self.ordered_keys += 1
                yield name, weight
            assert pending is None

        self.block_rows = {}
        current = None
        quantize = block._mx_quantize

        def counted(band, scale_alg):
            if current is None:
                raise AssertionError("MX conversion outside a block scheme")
            current["converted"] += band.numel()
            return quantize(band, scale_alg)

        def wrap(cls, expert, native):
            process = cls.process_weights_after_loading

            def trace(scheme, layer):
                nonlocal current
                name = layer.layer_name if expert else layer.prefix
                if name in self.block_rows or current is not None:
                    raise AssertionError(f"duplicate or nested processing: {name}")
                keys = ("w13_weight", "w2_weight") if expert else ("weight",)
                current = dict(kind="moe" if expert else "linear", native=native, converted=0, source=0)
                for k in keys:
                    weight = getattr(layer, k)
                    scale = getattr(layer, k + "_scale_inv")
                    assert weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
                    current["source"] += weight.numel()
                process(scheme, layer)
                current["mx"] = not native and scheme.use_mxfp8
                self.block_rows[name] = current
                current = None

            return trace

        with ExitStack() as stack:
            stack.enter_context(patch.object(AscendOnlineLoader, "get_all_weights", observe_sources))
            stack.enter_context(patch.object(block, "_mx_quantize", counted))
            for cls, expert, native in [
                (block.AscendFp8BlockLinearMethod, False, False),
                (block.AscendFp8BlockFusedMoEMethod, True, False),
                (block.AscendNativeFp8BlockLinearMethod, False, True),
                (block.AscendNativeFp8BlockFusedMoEMethod, True, True),
            ]:
                stack.enter_context(patch.object(cls, "process_weights_after_loading", wrap(cls, expert, native)))
            super().load_model()
        self.load_peak = torch.npu.max_memory_allocated()

    def block_audit(self):
        online = self.vllm_config.quant_config.online_quantization_config
        model = self.model_runner.model
        digests = {}
        online_layers = []
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            if getattr(method, "uses_meta_device", False):
                assert layer.weight.dtype == torch.float8_e4m3fn and layer.weight_scale.dtype == torch.uint8, name
                online_layers.append(name)
            scheme = getattr(method, "quant_method", None)
            if not isinstance(scheme, (block.AscendFp8BlockLinearMethod, block.AscendFp8BlockFusedMoEMethod)):
                continue
            for k, t in layer.named_parameters(recurse=False):
                if "weight" in k and t.numel():
                    digests[f"{name}.{k}"] = _digest(t)
        return json.dumps(
            dict(
                rows=self.block_rows,
                peak=self.load_peak,
                ordered_keys=self.ordered_keys,
                ordered_pairs=self.ordered_pairs,
                online=online_layers,
                targets=online.quantized_layers if online else {},
                digests=digests,
            )
        )

    def parallel_block_audit(self):
        from vllm.distributed import get_ep_group, get_tp_group

        result = json.loads(self.block_audit())
        tp = get_tp_group()
        ep = get_ep_group() if self.parallel_config.enable_expert_parallel else None
        result.update(
            rank=self.rank,
            tp_rank=tp.rank_in_group,
            tp_size=tp.world_size,
            ep_rank=ep.rank_in_group if ep else 0,
            ep_size=ep.world_size if ep else 1,
            captured=sorted(self.model_runner.cudagraph_manager.captured_token_counts()),
        )
        return json.dumps(result)
