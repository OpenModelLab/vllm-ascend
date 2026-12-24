# SPDX-License-Identifier: Apache-2.0
"""Online quantization for explicitly selected, independent output heads."""

from vllm.config import get_current_vllm_config

from vllm_ascend.quantization.methods.online.int8 import AscendOnlineInt8LinearMethod
from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod


def validate_head(prefix: str) -> None:
    config = get_current_vllm_config()
    model = config.model_config
    if getattr(model, "convert_type", None) == "classify":
        raise NotImplementedError(f"{prefix}: classification requires an unquantized lm_head")
    if getattr(config, "speculative_config", None) is not None:
        raise NotImplementedError(f"{prefix}: online lm_head with speculative decoding is not validated")
    for cfg in (model.hf_config, model.hf_text_config):
        if getattr(cfg, "tie_word_embeddings", False):
            raise ValueError(f"{prefix}: Ascend online lm_head requires untied embeddings")


class AscendOnlineInt8LMHeadMethod(AscendOnlineInt8LinearMethod):
    """The vocabulary loader shards output rows only, leaving K intact."""

    supports_lm_head = True


class AscendOnlineMXFP8LMHeadMethod(AscendOnlineLinearMethod):
    supports_lm_head = True
