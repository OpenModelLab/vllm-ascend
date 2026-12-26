# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from tests.ut.base import TestBase
from vllm_ascend.model_loader.online_loader import AscendOnlineLoader
from vllm_ascend.model_loader.online_source import ordered_weights, qwen3_shapes


class TestOnlineLoader(TestBase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.idx = self.root / "model.safetensors.index.json"
        self.config = SimpleNamespace(
            model_type="qwen3",
            hidden_size=8,
            head_dim=4,
            intermediate_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            vocab_size=37,
            tie_word_embeddings=False,
            attention_bias=False,
        )
        self.shapes = qwen3_shapes(self.config)
        self.data = {n: torch.full(size, i, dtype=torch.bfloat16) for i, (n, size) in enumerate(self.shapes.items())}
        self.files = ["a.safetensors", "b.safetensors"]
        self.mapping = {key: self.files[i % 2] for i, key in enumerate(reversed(self.shapes))}
        self.write()

    def write(self):
        self.idx.write_text(json.dumps({"weight_map": self.mapping}))
        for file in self.files:
            save_file({n: t for n, t in self.data.items() if self.mapping[n] == file}, self.root / file)

    def stream(self):
        return ordered_weights(self.root, self.config)

    def reject(self, pattern):
        # Even corruption in the very last field must fail before any weight reaches the model.
        with self.assertRaisesRegex(ValueError, pattern):
            next(self.stream())

    def test_shuffled_headers_and_retry(self):
        first = self.stream()
        self.assertEqual(next(first)[0], "model.embed_tokens.weight")
        first.close()
        for _ in range(2):
            items = list(self.stream())
            self.assertEqual(len(items), 25)
            self.assertEqual(
                [name for name, _ in items][2:5], [f"model.layers.0.self_attn.{k}_proj.weight" for k in "qkv"]
            )
            self.assertEqual(
                [name for name, _ in items][9:11], [f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up")]
            )
            self.assertEqual(items[-1][1].shape, (37, 8))
            for name, t in items:
                self.assertEqual(t.device.type, "cpu")
                torch.testing.assert_close(t, self.data[name])

    def test_missing_field_and_wrong_file(self):
        name = "model.layers.1.self_attn.v_proj.weight"
        file = self.mapping.pop(name)
        self.idx.write_text(json.dumps({"weight_map": self.mapping}))
        self.reject("missing.*v_proj")
        self.mapping[name] = next(f for f in self.files if f != file)
        self.idx.write_text(json.dumps({"weight_map": self.mapping}))
        self.reject("wrong shard")
        self.mapping[name] = file
        del self.data[name]
        self.write()
        self.reject("headers.*v_proj")

    def test_duplicate_key_or_tensor(self):
        self.idx.write_text('{"weight_map":{"x":"a","x":"b"}}')
        self.reject("Duplicate checkpoint index entry")
        self.write()
        name = "lm_head.weight"
        other = next(f for f in self.files if f != self.mapping[name])
        save_file({name: self.data[name].clone()}, self.root / other)
        self.reject("Duplicate tensor")

    def test_shape_dtype_and_recovery(self):
        name = "lm_head.weight"
        self.data[name] = torch.zeros(38, 8, dtype=torch.bfloat16)
        self.write()
        self.reject("lm_head.*expected")
        self.data[name] = torch.zeros(37, 8, dtype=torch.int8)
        self.write()
        self.reject("lm_head.*expected")
        self.data[name] = torch.zeros(37, 8, dtype=torch.float16)
        self.write()
        self.assertEqual(list(self.stream())[-1][1].dtype, torch.float16)

    def test_reject_unknown_layout_and_nonlocal_filename(self):
        self.mapping["lm_head.weight"] = "../other.safetensors"
        self.idx.write_text(json.dumps({"weight_map": self.mapping}))
        self.reject("local safetensors")
        self.config.quantization_config = {"quant_method": "fp8"}
        self.reject("floating-point")
        self.config.quantization_config = None
        self.config.model_type = "qwen3_moe"
        self.reject("floating-point")

    def test_tied_and_qkv_bias(self):
        self.config.tie_word_embeddings = True
        self.config.attention_bias = True
        shapes = qwen3_shapes(self.config)
        self.assertNotIn("lm_head.weight", shapes)
        self.assertEqual(shapes["model.layers.1.self_attn.q_proj.bias"], (8,))
        self.assertEqual(shapes["model.layers.1.self_attn.v_proj.bias"], (4,))
        self.reject("missing.*bias")

    def test_optional_norm_and_inferred_head_dim(self):
        self.config.qk_norm = False
        self.config.head_dim = None
        shapes = qwen3_shapes(self.config)
        self.assertNotIn("model.layers.0.self_attn.q_norm.weight", shapes)
        self.assertEqual(shapes["model.layers.0.self_attn.k_proj.weight"], (4, 8))

    @patch("vllm.model_executor.model_loader.weight_utils._prefetch_all_checkpoints")
    def test_prefetch_follows_preflight_and_preserves_delivery(self, prefetch):
        from vllm.config.load import LoadConfig
        from vllm.model_executor.model_loader import get_model_loader

        cfg = SimpleNamespace(model=str(self.root), hf_text_config=self.config, quantization="online")
        for strategy in (None, "lazy", "prefetch"):
            loader = get_model_loader(
                LoadConfig(
                    load_format="ascend_online",
                    safetensors_load_strategy=strategy,
                    safetensors_prefetch_num_threads=2,
                    safetensors_prefetch_block_size=65536,
                )
            )
            stream = loader.get_all_weights(cfg, SimpleNamespace())
            prefetch.assert_not_called()
            first = next(stream)
            if strategy == "prefetch":
                files = list(dict.fromkeys(str(self.root / self.mapping[k]) for k in self.shapes))
                prefetch.assert_called_once_with(files, num_prefetch_threads=2, block_size=65536)
            else:
                prefetch.assert_not_called()
            rows = [first, *stream]
            self.assertEqual([k for k, _ in rows], list(self.shapes))
            for name, tensor in rows:
                self.assertTrue(torch.equal(tensor, self.data[name]))
            self.assertEqual(prefetch.call_count, int(strategy == "prefetch"))

        prefetch.reset_mock()
        self.data[next(reversed(self.shapes))] = torch.zeros(3)
        self.write()
        with self.assertRaisesRegex(ValueError, "expected"):
            next(loader.get_all_weights(cfg, SimpleNamespace()))
        prefetch.assert_not_called()

    def test_registered_loader_and_modes(self):
        from vllm.config.load import LoadConfig
        from vllm.model_executor.model_loader import get_model_loader

        loader = get_model_loader(LoadConfig(load_format="ascend_online"))
        self.assertIsInstance(loader, AscendOnlineLoader)
        cfg = SimpleNamespace(model=str(self.root), hf_text_config=self.config, quantization="online")
        self.assertEqual(len(list(loader.get_all_weights(cfg, SimpleNamespace()))), 25)
        with self.assertRaisesRegex(ValueError, "single checkpoint"):
            next(loader.get_all_weights(cfg, SimpleNamespace(secondary_weights=["another"])))
        cfg.quantization = None
        with self.assertRaisesRegex(ValueError, "online model"):
            next(loader.get_all_weights(cfg, SimpleNamespace()))
        with self.assertRaisesRegex(ValueError, "single-threaded"):
            get_model_loader(
                LoadConfig(load_format="ascend_online", model_loader_extra_config={"enable_multithread_load": True})
            )
        cfg.model = str(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "local indexed"):
            loader.download_model(cfg)

    @patch("vllm.model_executor.model_loader.weight_utils._prefetch_all_checkpoints")
    def test_early_online_head(self, prefetch):
        from vllm.config.load import LoadConfig

        loader = AscendOnlineLoader(LoadConfig(load_format="ascend_online", safetensors_load_strategy="prefetch"))
        cfg = SimpleNamespace(model=str(self.root), hf_text_config=self.config, quantization="online")
        parallel = SimpleNamespace(pipeline_parallel_size=1)
        head = SimpleNamespace(
            quant_method=SimpleNamespace(supports_lm_head=True), weight=torch.empty(37, 8, device="meta")
        )
        model = SimpleNamespace(lm_head=head, vllm_config=SimpleNamespace(parallel_config=parallel))
        # Put the head alone in a different file so file prefetch order is observable.
        self.mapping = {k: self.files[int(k == "lm_head.weight")] for k in self.shapes}
        self.write()
        expected = ["lm_head.weight", *list(self.shapes)[:-1]]
        for _ in range(2):
            prefetch.reset_mock()
            items = list(loader.get_all_weights(cfg, model))
            self.assertEqual([name for name, _ in items], expected)
            self.assertEqual(prefetch.call_args.args[0], [str(self.root / f) for f in reversed(self.files)])
            for name, t in items:
                torch.testing.assert_close(t, self.data[name])
        for size, support, device in ((2, True, "meta"), (1, False, "meta"), (1, True, "cpu")):
            parallel.pipeline_parallel_size = size
            head.quant_method.supports_lm_head = support
            head.weight = torch.empty(37, 8, device=device)
            self.assertEqual([n for n, _ in loader.get_all_weights(cfg, model)], list(self.shapes))

    def test_head_first_still_preflights_every_shard(self):
        from unittest.mock import Mock

        prefetch = Mock()
        self.data["model.norm.weight"] = torch.zeros(3, dtype=torch.bfloat16)
        self.write()
        with self.assertRaisesRegex(ValueError, "model.norm.weight"):
            next(ordered_weights(self.root, self.config, prefetch=prefetch, head_first=True))
        prefetch.assert_not_called()

    def test_no_independent_head(self):
        self.config.tie_word_embeddings = True
        del self.mapping["lm_head.weight"]
        del self.data["lm_head.weight"]
        self.write()
        self.assertEqual([k for k, _ in self.stream()], list(qwen3_shapes(self.config)))
        with self.assertRaisesRegex(ValueError, "independent"):
            next(ordered_weights(self.root, self.config, head_first=True))
