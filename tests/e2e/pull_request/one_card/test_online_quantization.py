# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise loading and decoding from the same unquantized source on Ascend 950."""

import math

import pytest
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner


@pytest.mark.parametrize("recipe", ["int8_per_channel_static", "mxfp8"])
def test_online_quantization_from_bf16(recipe: str):
    with VllmRunner(
        "Qwen/Qwen3-0.6B",
        dtype="bfloat16",
        max_model_len=256,
        enforce_eager=True,
        quantization="online",
        quantization_config={"linear": recipe},
    ) as runner:
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=1)
        request = runner.model.generate(["The capital of France is"], params)[0]
        output = request.outputs[0]
        assert len(output.token_ids) == 4
        assert output.logprobs is not None
        for token, candidates in zip(output.token_ids, output.logprobs, strict=True):
            assert math.isfinite(candidates[token].logprob)
