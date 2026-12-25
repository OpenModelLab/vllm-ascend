"""BF16/FP16 to dynamic W8A8 Linear. The checkpoint has no quantization parameters."""

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kInt8DynamicTokenSym, weight_amax
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter

from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.online_report import report_conversion

# Bound each float32 tile in the INT8 encoding pass to 16 MiB.
_TILE_ELEMENTS = 4 * 1024 * 1024


def _k_group(layer, local_k, global_k):
    if local_k == global_k:
        return None
    op = getattr(layer, "custom_op", None)
    group = op.comm_group if op is not None else get_tp_group()
    if (
        group is None
        or group.world_size != layer.tp_size
        or group.rank_in_group != layer.tp_rank
        or local_k * group.world_size != global_k
    ):
        raise ValueError(f"{layer.prefix}: inconsistent reduction group for K={global_k}, local K={local_k}")
    return group


def row_maxima(weight: torch.Tensor, prefix: str, *, allow_fp16: bool = False) -> torch.Tensor:
    valid_dtype = weight.dtype == torch.bfloat16 or (allow_fp16 and weight.dtype == torch.float16)
    if weight.ndim != 2 or min(weight.shape) == 0 or not valid_dtype or weight.is_meta:
        raise ValueError(f"{prefix}: expected a nonempty materialized BF16 matrix or an allowed FP16 input")
    # Reduce in the source dtype without expanding the weight to FP32.
    # Only the per-row extrema need promotion for collectives and scaling.
    return weight_amax(weight, dim=-1, keepdim=True).float()


def quantize_rows(weight: torch.Tensor, prefix: str, group=None, *, expected_shape: tuple[int, int] | None = None):
    """Compute symmetric scales from the entire K axis and quantize using stored scales."""
    maxima = reduced_row_maxima(weight, prefix, group, allow_fp16=True, expected_shape=expected_shape)
    return quantize_with_maxima(weight, maxima)


def reduced_row_maxima(
    weight: torch.Tensor,
    prefix: str,
    group=None,
    *,
    allow_fp16: bool = False,
    expected_shape: tuple[int, int] | None = None,
):
    """Validate Linear row shards before computing the shared INT8 or HiF8 maxima."""
    error = None
    maxima = None
    try:
        if expected_shape is not None and weight.shape != expected_shape:
            raise ValueError(f"{prefix}: expected shard {expected_shape}, got {tuple(weight.shape)}")
        maxima = row_maxima(weight, prefix, allow_fp16=allow_fp16)
        if not torch.isfinite(maxima).all():
            raise ValueError(f"{prefix}: non-finite weights in Linear input")
    except ValueError as exc:
        if group is None:
            raise
        error = str(exc)
    if group is not None:
        # A rank rejecting its input must still participate in the CPU check.
        # Never enter the device collective with an invalid or mismatched shard.
        state = (prefix, tuple(weight.shape), weight.dtype, error)
        peers = [None] * group.world_size
        dist.all_gather_object(peers, state, group=group.cpu_group)
        if any(peer[:-1] != state[:-1] or peer[-1] for peer in peers):
            raise ValueError(f"{prefix}: inconsistent row shards or load order: {peers}")
    assert maxima is not None
    if group is not None:
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group.device_group)
    return maxima


def quantize_with_maxima(weight: torch.Tensor, maxima: torch.Tensor):
    """Quantize rows once maxima have been validated and reduced over K."""
    rows, k = weight.shape
    step = max(1, _TILE_ELEMENTS // k)
    # Dynamic matmul on Ascend needs an FP32 scale for FP16 activations.
    # Fix the reciprocal rounding across CPU and NPU for this storage format.
    if weight.dtype == torch.float16:
        scale = maxima * (1.0 / 127.0)
    else:
        scale = (maxima / 127.0).to(weight.dtype)
    stored = scale.float()
    valid = stored > 0
    # Qwen3.5 has nonzero subnormal BF16 scales. A device division can
    # overflow while computing their reciprocal even for a small quotient.
    # Shift both operands by an exact power of two only on those rows.
    shift = torch.where(stored < torch.finfo(torch.float32).tiny, 2.0**64, 1.0)
    denominator = torch.where(valid, stored * shift, 1.0)
    quantized = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    for start in range(0, rows, step):
        tile = slice(start, start + step)
        values = weight[tile].float().mul_(shift[tile]).div_(denominator[tile]).round_().clamp_(-127, 127)
        quantized[tile] = torch.where(valid[tile], values, 0.0).to(torch.int8)
    return quantized, scale, int((maxima == 0).sum()), int(((maxima > 0) & ~valid).sum())


@register_weight_loader_v2_supported_method
class AscendOnlineInt8LinearMethod(OnlineLinearBase):
    """Use the checkpoint-free meta loader and the existing dynamic W8A8 scheme."""

    accepts_activation_override = True
    activation_quant_key = kInt8DynamicTokenSym

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey:
        if not explicit or activation_quant_key != kInt8DynamicTokenSym:
            raise ValueError("Ascend online INT8 requires explicit int8_per_token_dynamic activations")
        return kInt8DynamicTokenSym

    def __init__(self, activation_quant_key: QuantKey | None = None):
        super().__init__()
        self.quant_method = AscendW8A8DynamicLinearMethod()
        self.adapter = AscendLinearMethod(self.quant_method)

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if params_dtype not in (torch.bfloat16, torch.float16) or self.requantization_source is not None:
            raise ValueError(f"{layer.prefix}: online INT8 requires a BF16 or FP16 checkpoint")
        self.global_k = input_size
        self.local_shape = (sum(output_partition_sizes), input_size_per_partition)
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    @report_conversion
    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online INT8 cannot process pre-processed weights")
        weight = self.get_weight_for_quantization(layer)
        # Resolve the group from the partition plan, even if one rank
        # accidentally received a full-width tensor.
        group = _k_group(layer, self.local_shape[1], self.global_k)
        q, scale, self.zero_rows, self.underflow_rows = quantize_rows(
            weight, layer.prefix, group, expected_shape=self.local_shape
        )
        layer.weight.data = q
        replace_parameter(layer, "weight_scale", scale)
        replace_parameter(layer, "weight_offset", torch.zeros_like(scale))
        self.adapter.process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer, x, bias=None):
        return self.adapter.apply(layer, x, bias)
