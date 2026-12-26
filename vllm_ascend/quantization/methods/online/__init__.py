#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ascend load-time recipes. Keep vLLM's own method tables unchanged."""

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8StaticChannelSym,
    kMxfp8Static,
)

from vllm_ascend.quantization.method_adapters import AscendOnlineFusedMoEMethod, AscendOnlineLinearMethod

from .int8 import AscendInt8PerChannelOnlineLinearMethod, AscendInt8PerChannelOnlineMoEMethod
from .mxfp8 import AscendMXFP8OnlineLinearMethod, AscendMXFP8OnlineMoEMethod

# Each backend method owns its activation format.
ONLINE_METHODS: dict[QuantKey, tuple[type[AscendOnlineLinearMethod], type[AscendOnlineFusedMoEMethod]]] = {
    kInt8StaticChannelSym: (AscendInt8PerChannelOnlineLinearMethod, AscendInt8PerChannelOnlineMoEMethod),
    kMxfp8Static: (AscendMXFP8OnlineLinearMethod, AscendMXFP8OnlineMoEMethod),
}
