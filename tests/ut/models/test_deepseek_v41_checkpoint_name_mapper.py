from tests.ut.base import TestBase
from vllm_ascend.models.deepseek_v41.model import to_checkpoint_layer_name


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
