# SPDX-License-Identifier: Apache-2.0
"""Exercise the real A5 quantizer, scale packing and MXFP8 QMM."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.model_executor.layers.linear import RowParallelLinear

from vllm_ascend.quantization.methods.online.linear import AscendOnlineLinearMethod


@pytest.mark.parametrize("k", [1, 31, 32, 33, 64, 65, 80, 95, 96, 97, 128, 160])
@pytest.mark.parametrize("row_parallel", [False, True])
def test_mxfp8_group_tail(k, row_parallel):
    if not torch.npu.is_available() or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("MXFP8 QMM requires Ascend 950")

    config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16), quant_config=None)
    with (
        patch("vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config", return_value=config),
        patch("vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config", return_value=config),
    ):
        method = AscendOnlineLinearMethod()
    if row_parallel:
        layer = RowParallelLinear.__new__(RowParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.tp_rank = 0
    else:
        layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.prefix = "projection"
    layer.skip_weight_nz_conversion = True
    rng = torch.Generator().manual_seed(k)
    x = torch.randn(13, k, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(128, k, generator=rng, dtype=torch.bfloat16)
    w[0].zero_()
    w[1, 0] = 1024
    w[2, -1] = -512
    layer.weight = torch.nn.Parameter(w.npu(), requires_grad=False)
    method.process_weights_after_loading(layer)
    groups = (k + 31) // 32
    assert layer._mxfp8_original_shapes["weight_scale"] == (128, groups)
    assert layer.weight_scale.shape == ((groups + 1) // 2, 128, 2)
    assert layer.weight.shape == (k + (-k % 32 if row_parallel else 0), 128)
    if groups % 2:
        assert layer.weight_scale[-1, :, 1].cpu().count_nonzero().item() == 0

    # Explicit zero-padding to full pairs is independent of the loader path.
    def quantize(t):
        padded = torch.nn.functional.pad(t, (0, -k % 64)).npu()
        return torch_npu.npu_dynamic_mx_quant(
            padded, dst_type=torch.float8_e4m3fn, scale_alg=method.quant_method.dynamic_mx_quant_scale_alg
        )

    qx, sx = quantize(x)
    qw, sw = quantize(w)
    assert torch.equal(layer.weight_scale.cpu().transpose(0, 1).flatten(1)[:, :groups], sw.cpu().flatten(1)[:, :groups])
    expected = torch_npu.npu_quant_matmul(
        qx,
        qw.t().clone(memory_format=torch.contiguous_format),
        sw.transpose(0, 1).clone(memory_format=torch.contiguous_format),
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=sx,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    with patch("vllm_ascend.quantization.method_adapters.get_tensor_model_parallel_rank", return_value=0):
        actual = method.apply(layer, x.npu())
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    # The offline scheme must unpack logical checkpoint shapes without
    # rebinding the persistent buffers used by captured graphs.
    ptrs = layer.weight.data_ptr(), layer.weight_scale.data_ptr()
    method.quant_method.restore_weights_for_rl_loading(layer)
    assert layer.weight.shape == (128, k)
    assert layer.weight_scale.shape == (128, groups)
    torch.testing.assert_close(layer.weight.cpu().float(), qw.cpu()[:, :k].float(), rtol=0, atol=0)
    assert torch.equal(layer.weight_scale.cpu(), sw.cpu().flatten(1)[:, :groups])
    method.quant_method.process_weights_after_loading(layer)
    assert (layer.weight.data_ptr(), layer.weight_scale.data_ptr()) == ptrs
