from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from tests.ut.base import TestBase
from vllm_ascend.models.deepseek_v41 import model
from vllm_ascend.models.deepseek_v41.model import dequantize_block_fp8, to_checkpoint_layer_name


class TestDeepseekV41CheckpointLayerName(TestBase):
    """Runtime prefix -> checkpoint name translation used for scheme lookup."""

    def assertMapped(self, runtime_prefix: str, checkpoint_name: str):
        self.assertEqual(to_checkpoint_layer_name(runtime_prefix), checkpoint_name)

    def test_strips_model_prefix_and_restores_checkpoint_modules(self):
        self.assertMapped("model.layers.3.self_attn.wq_a", "layers.3.attn.wq_a")
        self.assertMapped("model.layers.3.mlp.gate", "layers.3.ffn.gate")
        self.assertMapped("model.layers.3.input_layernorm", "layers.3.attn_norm")
        self.assertMapped("model.layers.3.post_attention_layernorm", "layers.3.ffn_norm")

    def test_restores_expert_projection_names(self):
        for runtime_leaf, checkpoint_leaf in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            self.assertMapped(
                f"model.layers.10.mlp.experts.0.{runtime_leaf}",
                f"layers.10.ffn.experts.0.{checkpoint_leaf}",
            )
        self.assertMapped(
            "model.layers.10.mlp.experts.0.gate_proj.weight_packed",
            "layers.10.ffn.experts.0.w1.weight_packed",
        )

    def test_fused_shared_expert_projection_maps_to_first_checkpoint_shard(self):
        self.assertMapped(
            "model.layers.10.mlp.shared_experts.gate_up_proj",
            "layers.10.ffn.shared_experts.w1",
        )
        self.assertMapped(
            "model.layers.10.mlp.shared_experts.down_proj",
            "layers.10.ffn.shared_experts.w2",
        )

    def test_keeps_draft_stage_and_synthetic_prefixes_in_checkpoint_naming(self):
        self.assertMapped("mtp.0.self_attn.wkv", "mtp.0.attn.wkv")
        self.assertMapped("model.layers.45.mlp.experts.3.gate_proj", "layers.45.ffn.experts.3.w1")
        self.assertMapped("lm_head", "lm_head")

    def test_strips_multimodal_wrapper_prefix(self):
        # The registered VL entry point builds the text model under ``language_model``.
        self.assertMapped("language_model.model.layers.0.mlp.experts.0.gate_proj", "layers.0.ffn.experts.0.w1")
        self.assertMapped("language_model.model.layers.0.self_attn.wq_a", "layers.0.attn.wq_a")


class TestDeepseekV41BlockFp8Dequantize(TestBase):
    """engram.wkv fallback: FP8 weight with a 32x32 E8M0 block scale -> bf16."""

    def test_matches_reference_for_e8m0_and_uint8_scales(self):
        weight = torch.randn(64, 96).to(torch.float8_e4m3fn)
        exponents = torch.randint(-3, 4, (2, 3), dtype=torch.int16)
        expected = (weight.float().reshape(2, 32, 3, 32) * torch.exp2(exponents.float())[:, None, :, None]).reshape(
            64, 96
        )
        raw = (exponents + 127).to(torch.uint8)
        torch.testing.assert_close(dequantize_block_fp8(weight, raw), expected)
        torch.testing.assert_close(dequantize_block_fp8(weight, raw.view(torch.float8_e8m0fnu)), expected)

    def test_rejects_mismatched_shapes(self):
        weight = torch.zeros(64, 96).to(torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            dequantize_block_fp8(weight, torch.full((2, 4), 127, dtype=torch.uint8))
        with self.assertRaises(ValueError):
            bad_rows = torch.zeros(60, 96).to(torch.float8_e4m3fn)
            dequantize_block_fp8(bad_rows, torch.full((2, 3), 127, dtype=torch.uint8))

    def test_engram_wkv_loads_bf16_and_fp8_sources(self):
        prefix = "layers.1.engram.wkv"
        checkpoint_name = f"{prefix}.weight"
        runtime_name = f"model.{checkpoint_name}"
        original = torch.ones(32, 32, dtype=torch.bfloat16)
        for fp8 in (False, True):
            with self.subTest(fp8=fp8):
                destination = torch.nn.Parameter(torch.zeros_like(original), requires_grad=False)
                target = SimpleNamespace(
                    model=object(),
                    config=SimpleNamespace(n_routed_experts=1, num_attention_heads=1),
                    num_redundant_experts=0,
                    named_parameters=lambda param=destination: [(runtime_name, param)],
                    use_flashmla=False,
                )
                if fp8:
                    weights = [
                        (checkpoint_name, original.to(torch.float8_e4m3fn)),
                        (f"{prefix}.scale", torch.full((1, 1), 128, dtype=torch.uint8)),
                    ]
                else:
                    weights = [(checkpoint_name, original)]
                with patch.multiple(
                    model,
                    get_ascend_config=lambda: SimpleNamespace(mix_placement=False),
                    fused_moe_make_expert_params_mapping=lambda *args, **kwargs: [],
                    get_tensor_model_parallel_rank=lambda: 0,
                    get_tensor_model_parallel_world_size=lambda: 1,
                    is_pp_missing_parameter=lambda *args: False,
                ):
                    loaded = model.AscendDeepseekV41LLMForCausalLM._load_model_weights(target, weights)
                self.assertEqual(loaded, {runtime_name})
                torch.testing.assert_close(destination, original * (2 if fp8 else 1))


class TestDeepseekV41PackedExperts(TestBase):
    """``pack-quantized`` INT4 experts reach the expert parameters still packed."""

    def test_packed_int4_expert_weights_are_loaded_still_packed(self):
        intermediate, hidden = 8, 16
        packed = pack_to_int32(torch.randint(-8, 8, (intermediate, hidden), dtype=torch.int8), 4)
        # ``w13_weight_packed`` is ``[experts, 2 * intermediate, hidden // 8]``; ``w1`` is its first half.
        # The mapping replaces ``experts.0.gate_proj.weight`` as a whole, naming the fused parameter.
        weight = torch.nn.Parameter(
            torch.zeros(1, 2 * intermediate, hidden // 8, dtype=torch.int32), requires_grad=False
        )
        param_name = "model.layers.0.mlp.w13_weight_packed"

        def load_shard(param, loaded, name, shard_id, expert_id, return_success):
            param.data[expert_id, :intermediate].copy_(loaded)
            return True

        weight.weight_loader = load_shard
        target = SimpleNamespace(
            model=object(),
            config=SimpleNamespace(n_routed_experts=1, num_attention_heads=1),
            num_redundant_experts=0,
            named_parameters=lambda: [(param_name, weight)],
            use_flashmla=False,
        )
        stem = "layers.0.ffn.experts.0.w1"
        weights = [
            (f"{stem}.weight_shape", torch.tensor([intermediate, hidden])),
            (f"{stem}.weight_packed", packed),
        ]
        with patch.multiple(
            model,
            get_ascend_config=lambda: SimpleNamespace(mix_placement=False),
            fused_moe_make_expert_params_mapping=lambda *args, **kwargs: [
                ("w13_weight", "experts.0.gate_proj.weight", 0, "w1")
            ],
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_world_size=lambda: 1,
            is_pp_missing_parameter=lambda *args: False,
        ):
            loaded = model.AscendDeepseekV41LLMForCausalLM._load_model_weights(target, weights)
        self.assertEqual(loaded, {param_name})
        torch.testing.assert_close(weight[0, :intermediate], packed)

    def test_packed_weights_outside_the_experts_are_rejected(self):
        target = SimpleNamespace(
            model=object(),
            config=SimpleNamespace(n_routed_experts=1, n_shared_experts=0, num_attention_heads=1),
            num_redundant_experts=0,
            named_parameters=lambda: [],
            use_flashmla=False,
        )
        with patch.multiple(
            model,
            get_ascend_config=lambda: SimpleNamespace(mix_placement=False),
            fused_moe_make_expert_params_mapping=lambda *args, **kwargs: [],
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_world_size=lambda: 1,
        ), self.assertRaisesRegex(NotImplementedError, "only supported for the routed experts"):
            model.AscendDeepseekV41LLMForCausalLM._load_model_weights(
                target, [("layers.0.attn.wq_a.weight_packed", torch.zeros(2, 2, dtype=torch.int32))]
            )
