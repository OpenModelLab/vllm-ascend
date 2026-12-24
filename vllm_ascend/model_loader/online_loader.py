# SPDX-License-Identifier: Apache-2.0
"""Opt-in ordered safetensors loader for online quantization."""

import time
from functools import partial
from pathlib import Path

from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader

from .online_source import ordered_weights


@register_model_loader("ascend_online")
class AscendOnlineLoader(DefaultModelLoader):
    """Use vLLM for layerwise processing and validate sources before dispatch."""

    def __init__(self, load_config):
        super().__init__(load_config)
        if (
            load_config.safetensors_load_strategy not in (None, "lazy", "prefetch")
            or load_config.shuffle_safetensors_files
            or load_config.release_weight_page_cache
            or load_config.model_loader_extra_config.get("enable_multithread_load")
        ):
            raise ValueError("ascend_online requires ordered, single-threaded tensor delivery with lazy or prefetch")

    def download_model(self, model_config):
        if not (Path(model_config.model) / "model.safetensors.index.json").is_file():
            raise ValueError("ascend_online requires a local indexed safetensors checkpoint")

    def get_all_weights(self, model_config, model):
        self.download_model(model_config)
        config = getattr(model_config, "hf_config", None)
        if getattr(config, "model_type", None) not in ("qwen3_5_moe", "glm5_next"):
            config = model_config.hf_text_config
        block_source = (
            config.model_type in ("qwen3_5_moe", "glm5_next")
            and model_config.quantization == "fp8"
            and getattr(config, "quantization_config", None)
            and getattr(model_config, "quantization_config", None) is not None
        )
        if (model_config.quantization != "online" and not block_source) or getattr(model, "secondary_weights", ()):
            raise ValueError("ascend_online requires an online model with a single checkpoint source")
        self.counter_before_loading_weights = time.perf_counter()
        prefetch = None
        if self.load_config.safetensors_load_strategy == "prefetch":
            from vllm.model_executor.model_loader.weight_utils import _prefetch_all_checkpoints

            prefetch = partial(
                _prefetch_all_checkpoints,
                num_prefetch_threads=self.load_config.safetensors_prefetch_num_threads,
                block_size=self.load_config.safetensors_prefetch_block_size,
            )
        yield from ordered_weights(Path(model_config.model), config, prefetch=prefetch)
