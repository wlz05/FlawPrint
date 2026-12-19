# -*- coding: utf-8 -*-
# FlawPrint: Cross-Domain Multimodal Fake News Detection via Copula Residuals of Physical Imperfection Traces

from __future__ import annotations
import copy
from dataclasses import asdict, replace
import os
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings
import numpy as np
from engine import embeddings
from engine.copula import score
from engine.experiment import indices
from engine.profile import DomainProfile, ProfileConfig
from engine.storage import subset, write_rows, read_rows, read_json, save_bundle, load_bundle, write_json, digest
if __package__:
    from .matrices import fixture
else:
    from matrices import fixture
try:
    import torch
    from engine.neural import NeuralConfig, ResidualAttention, ResidualBlock, potential, scramble, contrast, summarize, transport, sensitivity, regroup, exchange
    from engine.learning import prepare, relation, fit, predict, standardize, logits, scored
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "Optional PyTorch dependency is unavailable")
class NeuralTests(unittest.TestCase):
    def setUp(self) -> None:
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        Path("./tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir="./tmp")
        self.root = Path(self.temporary.name).relative_to(Path.cwd())
        self.bundle = fixture(seed=42, per_split=12)
        self.bundle["observed"][:] = True
        for row in self.bundle["rows"]:
            row["image"] = "./images/" + row["id"] + ".jpg"
            row["has_image"] = True
        rng = np.random.default_rng(52)
        features = {name: rng.normal(size=(len(self.bundle["rows"]), size)).astype(np.float32) for name, size in zip(embeddings.STREAMS, (8, 6, 4, 4))}
        features["bert"][:, 0] += np.asarray([3 * (2 * row.get("label", 0) - 1) for row in self.bundle["rows"]])
        self.archive = {"features": features, "observed": np.ones((len(self.bundle["rows"]), 4), dtype=bool), "rows": copy.deepcopy(self.bundle["rows"]), "provenance": {"encoders": {name: {"sha256": "a" * 64, "frozen": True} for name in ("bert", "mae", "clip")}}}
        self.profile = ProfileConfig(bootstrap=2, min_samples=4, seed=42)
        self.config = NeuralConfig(dimension=16, heads=2, layers=1, dropout=0.0, epochs=12, batch_size=12, learning_rate=0.003, patience=12, seed=42)

    def test_local_text_pooling_excludes_padding_and_special_tokens(self):
        from engine.neural import TextPool
        model = TextPool(8, 4).eval()
        hidden = torch.randn(2, 7, 8)
        mask = torch.tensor([[False, True, True, True, True, True, False], [False, True, True, False, False, False, False]])
        first = model(hidden, mask)
        changed = hidden.clone()
        changed[:, -1] = torch.nan
        torch.testing.assert_close(first, model(changed, mask))
        padded = torch.cat((hidden, torch.full((2, 5, 8), torch.nan)), dim=1)
        padded_mask = torch.cat((mask, torch.zeros(2, 5, dtype=torch.bool)), dim=1)
        torch.testing.assert_close(first, model(padded, padded_mask))
        self.assertEqual(tuple(first.shape), (2, 20))

    def test_local_text_pooling_handles_short_empty_context_and_gradients(self):
        from engine.neural import TextPool
        model = TextPool(8, 4)
        hidden = torch.randn(2, 2, 8, requires_grad=True)
        mask = torch.tensor([[False, True], [False, False]])
        result = model(hidden, mask)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result[1, 8:], torch.zeros(12))
        result.sum().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertGreater(float(model.filters[0].weight.grad.abs().sum()), 0)
        hidden = hidden.detach();hidden[0, 1] = torch.nan
        with self.assertRaises(ValueError):
            model(hidden, mask)

    def test_local_text_pooling_reload_reproduces_features(self):
        from engine.neural import TextPool
        model = TextPool(8, 4).eval()
        root = self.root / "encoder";root.mkdir()
        write_json(root / "pooler.json", dict(version=1, hidden_size=8, width=4))
        torch.save(model.state_dict(), root / "pooler.pt")
        hidden = torch.randn(2, 7, 8);mask = torch.ones(2, 7, dtype=torch.bool)
        restored = embeddings.load_pooler(root)
        self.assertFalse(restored.training)
        torch.testing.assert_close(model(hidden, mask), restored(hidden, mask))
        (root / "pooler.pt").unlink()
        with self.assertRaises(ValueError):
            embeddings.load_pooler(root)
        (root / "pooler.json").unlink()
        self.assertIsNone(embeddings.load_pooler(root))

    def test_pooler_reload_ignores_default_dtype_and_device_without_consuming_rng(self):
        from engine.neural import TextPool
        directory = self.root / "pooler"
        directory.mkdir()
        model = TextPool(8, 4).eval()
        write_json(directory / "pooler.json", dict(version=1, hidden_size=8, width=4))
        torch.save(model.state_dict(), directory / "pooler.pt")
        hidden, observed = torch.randn(2, 7, 8), torch.ones(2, 7, dtype=torch.bool)
        expected = model(hidden, observed)
        torch.manual_seed(52)
        before = torch.get_rng_state().clone()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device("meta"):
                restored = embeddings.load_pooler(directory, "cpu")
                actual = restored(hidden, observed)
        finally:
            torch.set_default_dtype(previous)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(all(value.device.type == "cpu" and value.dtype == torch.float32 for value in restored.parameters()))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_neural_reload_ignores_default_dtype_and_device_without_consuming_rng(self):
        directory = self.root / "selected"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        expected = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        torch.manual_seed(3047)
        before = torch.get_rng_state().clone()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device("meta"):
                actual = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(actual, expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_unit_coordinates_remove_double_averaging(self):
        logits = torch.zeros(2, 2, 8, 8)
        observed = torch.ones(2, 8, dtype=torch.bool)
        graph = torch.eye(3).expand(2, -1, -1)
        original = potential(logits, observed, graph, "coupled")
        normalized = potential(logits, observed, graph, "coupled", unit=True)
        torch.testing.assert_close(normalized[:, :, :5, :5], original[:, :, :5, :5] * 3)
        torch.testing.assert_close(normalized[:, :, 5:, 5:], original[:, :, 5:, 5:])
        torch.testing.assert_close(normalized[:, :, :5, 5:], original[:, :, :5, 5:] * math.sqrt(3))

    def test_local_text_pooling_rejects_ambiguous_or_oversized_configuration(self):
        root = self.root / "invalid pooling"
        root.mkdir()
        torch.save({}, root / "pooler.pt")
        configurations = ('{"version":1,"hidden_size":8,"hidden_size":16,"width":4}', '{"version":1,"hidden_size":NaN,"width":4}', '{"version":1,"hidden_size":true,"width":4}', '{"version":1,"hidden_size":8,"width":false}', '{"version":1,"hidden_size":8192,"width":1}', '{"version":1,"hidden_size":8,"width":0}')
        for content in configurations:
            with self.subTest(content=content):
                (root / "pooler.json").write_text(content, encoding="utf-8")
                with patch("engine.neural.TextPool", side_effect=AssertionError("Invalid model allocation")):
                    with self.assertRaises(ValueError):
                        embeddings.load_pooler(root)

    def test_local_text_pooling_validates_parameters_before_device_transfer(self):
        from engine.neural import TextPool
        root = self.root / "damaged pooling"
        root.mkdir()
        write_json(root / "pooler.json", dict(version=1, hidden_size=8, width=4))
        valid = TextPool(8, 4).state_dict()
        key = next(iter(valid))
        cases = [dict(valid, extra=torch.zeros(1)), {name: value for name, value in valid.items() if name != key}, dict(valid, **{key: valid[key].double()}), dict(valid, **{key: torch.full_like(valid[key], torch.nan)}), dict(valid, **{key: valid[key][:-1]}), [valid[key]]]
        for state in cases:
            with self.subTest(state=type(state).__name__):
                torch.save(state, root / "pooler.pt")
                with patch.object(TextPool, "to", side_effect=AssertionError("Premature device transfer")):
                    with self.assertRaisesRegex(ValueError, "pooling"):
                        embeddings.load_pooler(root, "cuda:0")
        (root / "pooler.pt").write_bytes(b"broken parameters")
        with self.assertRaisesRegex(ValueError, "pooling"):
            embeddings.load_pooler(root)
        (root / "pooler.json").write_text(json.dumps(dict(version=1, hidden_size=8, width=4)), encoding="utf-8-sig")
        torch.save(valid, root / "pooler.pt")
        restored = embeddings.load_pooler(root)
        self.assertFalse(restored.training)
        self.assertTrue(all(not value.requires_grad for value in restored.parameters()))

    def test_unit_coordinates_bound_and_missing_anchor_gradients(self):
        logits = torch.randn(3, 2, 9, 9, requires_grad=True)
        observed = torch.ones(3, 9, dtype=torch.bool)
        observed[0, 5:] = False
        observed[1, 7:] = False
        graph = torch.randn(3, 4, 4)
        graph = (graph + graph.transpose(-1, -2)) / 2
        result = potential(logits, observed, graph, "coupled", unit=True)
        mask = observed[:, 5:]
        graph = graph.masked_fill(~(mask[:, :, None] & mask[:, None]), 0)
        bound = torch.linalg.matrix_norm(graph, ord=2)
        self.assertTrue(torch.all(result.abs().amax((1, 2, 3)) <= bound + 1e-6))
        self.assertEqual(float(result[0].abs().sum().detach()), 0)
        result.square().sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        with self.assertRaises(ValueError):
            potential(logits, observed, graph, "coupled", unit=1)

    def test_unit_coordinates_preserve_field_fallback_and_explanations(self):
        model, inputs = self.field_inputs()
        config = replace(model.config, unit_coordinates=True)
        current = ResidualAttention({name: value.shape[1] for name, value in self.archive["features"].items()}, 26, config).eval()
        current.load_state_dict(model.state_dict())
        inputs["graph"] = torch.zeros_like(inputs["graph"])
        first = current(**inputs, explain=True)
        inputs["ranks"] = inputs["ranks"] + 5
        second = current(**inputs, explain=True)
        torch.testing.assert_close(first["logit"], second["logit"], atol=0, rtol=0)
        for value in second.values():
            self.assertTrue(torch.isfinite(value).all())
        with self.assertRaises(ValueError):
            replace(config, unit_coordinates=True, mode="concat", field_only=False).validate()

    def test_pairing_preserves_structure_beyond_cosine_and_scale(self):
        from engine.learning import pairing
        features = {"clip_text": np.array([[1., 0., 0.], [1., 0., 0.], [0., 0., 0.], [np.nan, 0., 0.]]), "clip_image": np.array([[0., 1., 0.], [0., 0., 1.], [0., 1., 0.], [0., 1., 0.]])}
        mask = np.ones((4, 2), dtype=bool);mask[3, 0] = False
        result = pairing(features, mask)
        self.assertEqual(result.shape, (4, 8))
        np.testing.assert_array_equal(result[:2, -2], np.zeros(2))
        self.assertFalse(np.array_equal(result[0], result[1]))
        np.testing.assert_array_equal(result[2:], np.zeros((2, 8)))
        scaled = {"clip_text": features["clip_text"] * 1e250, "clip_image": features["clip_image"] * 1e-200}
        np.testing.assert_array_equal(result, pairing(scaled, mask))
        with self.assertRaises(ValueError):
            pairing(features, mask.astype(float))

    def test_pairing_survives_independent_source_normalization(self):
        from engine.learning import pairing
        packet, _ = prepare(self.bundle, self.archive, self.profile, 2, use_pairing=True)
        expected = pairing(self.archive["features"], self.archive["observed"])
        normalized, _ = standardize(packet, list(range(12)))
        np.testing.assert_array_equal(packet["pairing"], expected)
        np.testing.assert_array_equal(normalized["pairing"], expected)

    def test_pairing_uses_the_same_masked_content_selection(self):
        from engine.learning import batch
        packet, _ = prepare(self.bundle, self.archive, self.profile, 2, use_pairing=True)
        inputs = batch(packet, list(range(4)), "cpu")
        config = replace(self.config, paired=True, content_query=True, field_only=True, unit_coordinates=True)
        model = ResidualAttention({name: value.shape[1] for name, value in self.archive["features"].items()}, 26, config).eval()
        first = model(**inputs, explain=True)
        for value in first.values():
            self.assertTrue(torch.isfinite(value).all())
        order = torch.tensor([2, 0, 3, 1])
        permuted = {key: {name: value[order] for name, value in item.items()} if isinstance(item, dict) else item[order] for key, item in inputs.items()}
        torch.testing.assert_close(model(**permuted)["logit"], first["logit"][order])
        inputs["observed"][0, 2] = False
        with self.assertRaises(ValueError):
            model(**inputs)

    def test_pairing_fusion_reloads_without_changing_predictions(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        root = self.root / "paired"
        fit(bundle, archive, root.as_posix(), replace(self.config, paired=True, content_query=True, epochs=2), self.profile, "cpu")
        first = predict(bundle, archive, root.as_posix(), device="cpu")
        self.assertEqual(first, predict(bundle, archive, root.as_posix(), device="cpu"))
        self.assertTrue(read_json(root / "model.json")["config"]["paired"])

    def test_ddin_mae_preprocessing_preserves_the_center_crop(self):
        from PIL import Image
        pixels = np.zeros((256, 512, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(512, dtype=np.uint16)[None] % 256
        pixels[:, :, 1] = np.arange(256, dtype=np.uint8)[:, None]
        image = Image.fromarray(pixels)
        result = embeddings.mae_pixels([image])
        expected = torch.from_numpy(pixels[16:240, 144:368].copy()).permute(2, 0, 1).float() / 255
        expected = (expected - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        torch.testing.assert_close(result[0], expected, atol=0, rtol=0)
        np.testing.assert_array_equal(np.asarray(image), pixels)

    def test_ddin_mae_preprocessing_handles_portraits_and_tiny_images(self):
        from PIL import Image
        images = [Image.new("RGB", (3, 7), (255, 0, 0)), Image.new("L", (9, 2), 255)]
        result = embeddings.mae_pixels(images)
        self.assertEqual(tuple(result.shape), (2, 3, 224, 224))
        self.assertTrue(torch.isfinite(result).all())
        expected = (torch.tensor([1., 0., 0.]) - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
        torch.testing.assert_close(result[0, :, 50, 50], expected)
        with self.assertRaises(ValueError):
            embeddings.mae_pixels([])
        with self.assertRaises(ValueError):
            embeddings.mae_pixels([None])

    def test_mae_preprocessing_is_bound_to_the_feature_protocol(self):
        before = embeddings.protocol(self.archive)
        changed = copy.deepcopy(self.archive)
        changed["provenance"].update(image_processing="ddin", image_processing_sha256=embeddings.image_processing_hash("ddin"))
        embeddings.validate(changed)
        self.assertNotEqual(before, embeddings.protocol(changed))
        changed["provenance"]["image_processing_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            embeddings.validate(changed)
        with self.assertRaises(ValueError):
            embeddings.image_processing_hash("unknown")

    def test_linear_adapter_starts_identical_and_merges_without_drift(self):
        from engine.neural import LinearAdapter
        linear = torch.nn.Linear(8, 6)
        adapter = LinearAdapter(linear, 2)
        values = torch.randn(3, 8)
        torch.testing.assert_close(adapter(values), linear(values), atol=0, rtol=0)
        initial = linear.weight.detach().clone()
        optimizer = torch.optim.SGD([p for p in adapter.parameters() if p.requires_grad], lr=.1)
        for _ in range(2):
            optimizer.zero_grad();adapter(values).square().mean().backward();optimizer.step()
        self.assertGreater(float(adapter.down.weight.grad.abs().sum()), 0)
        self.assertIsNone(linear.weight.grad)
        torch.testing.assert_close(initial, linear.weight)
        expected = adapter(values)
        merged = adapter.merged()
        torch.testing.assert_close(expected, merged(values), atol=0, rtol=0)
        torch.testing.assert_close(expected, adapter.merged()(values), atol=0, rtol=0)
        torch.testing.assert_close(expected, adapter(values), atol=0, rtol=0)

    def test_clip_adapters_merge_into_a_native_checkpoint(self):
        from transformers import CLIPConfig, CLIPModel
        from engine.neural import adapt_linears, merge_linears, LinearAdapter
        text = dict(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=8, bos_token_id=0, eos_token_id=1, pad_token_id=1)
        vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, image_size=16, patch_size=8)
        config = CLIPConfig(text_config=text, vision_config=vision, projection_dim=4)
        model = CLIPModel(config).eval()
        initial = set(model.state_dict())
        names = adapt_linears(model, 1, 2)
        self.assertEqual(len(names), 4)
        self.assertTrue(all(isinstance(model.get_submodule(name), LinearAdapter) for name in names))
        for layer in model.modules():
            if isinstance(layer, LinearAdapter):
                torch.nn.init.normal_(layer.up.weight, std=.01)
        inputs = torch.tensor([[0, 4, 1], [0, 7, 1]])
        expected = model.get_text_features(input_ids=inputs)
        self.assertEqual(merge_linears(model), 4)
        self.assertEqual(merge_linears(model), 0)
        self.assertEqual(set(model.state_dict()), initial)
        restored = CLIPModel(config).eval();restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(expected, restored.get_text_features(input_ids=inputs), atol=0, rtol=0)

    def test_chinese_clip_adapters_preserve_native_text_loading(self):
        from transformers import ChineseCLIPConfig, ChineseCLIPModel
        from engine.neural import adapt_linears, merge_linears
        text = dict(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8)
        vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=16, patch_size=8)
        config = ChineseCLIPConfig(text_config=text, vision_config=vision, projection_dim=4)
        model = ChineseCLIPModel(config).eval()
        inputs = dict(input_ids=torch.tensor([[2, 7, 3], [2, 5, 3]]), attention_mask=torch.ones(2, 3, dtype=torch.long))
        before = embeddings.cliptext(model, inputs)
        names = adapt_linears(model, 1, 2)
        self.assertEqual(len(names), 4)
        torch.testing.assert_close(before, embeddings.cliptext(model, inputs), atol=0, rtol=0)
        self.assertEqual(merge_linears(model), 4)
        restored = ChineseCLIPModel(config).eval();restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(before, embeddings.cliptext(restored, inputs), atol=0, rtol=0)

    def test_invalid_clip_adaptation_leaves_the_model_unchanged(self):
        from engine.neural import LinearAdapter, adapt_linears
        model = torch.nn.Linear(4, 4)
        initial = model.weight.detach().clone()
        with self.assertRaises(ValueError):
            adapt_linears(model, 1, 2)
        self.assertTrue(model.weight.requires_grad)
        torch.testing.assert_close(initial, model.weight)
        with self.assertRaises(ValueError):
            LinearAdapter(model, 8)

    def test_live_pairing_matches_cached_features_and_preserves_gradients(self):
        from engine.learning import pairing, pairing_tensor
        text = torch.randn(4, 5, requires_grad=True)
        image = torch.randn(4, 5, requires_grad=True)
        observed = torch.ones(4, 2, dtype=torch.bool);observed[1, 0] = False
        with torch.no_grad():
            text[1] = torch.nan;text[2] = 0
        result = pairing_tensor(text, image, observed)
        expected = pairing({"clip_text": text.detach().numpy(), "clip_image": image.detach().numpy()}, observed.numpy())
        np.testing.assert_allclose(result.detach().numpy(), expected, rtol=1e-6, atol=1e-7)
        result.square().sum().backward()
        self.assertTrue(torch.isfinite(text.grad).all())
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertGreater(float(text.grad.abs().sum()), 0)

    def field_inputs(self):
        from engine.learning import batch
        packet, _ = prepare(self.bundle, self.archive, self.profile, 2)
        inputs = batch(packet, list(range(4)), "cpu")
        config = replace(self.config, field_only=True, content_query=True, layers=2, bias_limit=8.0)
        model = ResidualAttention({name: value.shape[1] for name, value in self.archive["features"].items()}, 26, config).eval()
        return model, inputs

    def test_field_routing_ignores_anchor_values_without_relations(self):
        model, inputs = self.field_inputs()
        inputs["graph"] = torch.zeros_like(inputs["graph"])
        first = model(**inputs)["logit"]
        inputs["ranks"] = inputs["ranks"] + 17
        second = model(**inputs)["logit"]
        inputs["trace_observed"] = torch.zeros_like(inputs["trace_observed"])
        third = model(**inputs)["logit"]
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(first, third, atol=0, rtol=0)

    def test_field_routing_transmits_relation_gradients(self):
        model, inputs = self.field_inputs()
        graph = torch.randn_like(inputs["graph"])
        inputs["graph"] = ((graph + graph.transpose(-1, -2)) / 2).requires_grad_()
        result = model(**inputs)
        result["logit"].square().sum().backward()
        self.assertTrue(torch.isfinite(inputs["graph"].grad).all())
        self.assertGreater(float(inputs["graph"].grad.abs().sum()), 0)
        self.assertGreater(float(model.trace_projection.weight.grad.abs().sum()), 0)

    def test_field_routing_masks_missing_anchors_and_explains(self):
        model, inputs = self.field_inputs()
        inputs["trace_observed"][0] = False
        inputs["ranks"][0] = torch.nan
        inputs["graph"][0] = torch.nan
        result = model(**inputs, explain=True)
        for value in result.values():
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(float(result["value_transport_rms"][0].detach()), 0)
        order = torch.tensor([2, 0, 3, 1])
        permuted = {key: {name: value[order] for name, value in item.items()} if isinstance(item, dict) else item[order] for key, item in inputs.items()}
        torch.testing.assert_close(model(**permuted)["logit"], result["logit"][order])

    def test_field_routing_reload_and_validation(self):
        model, inputs = self.field_inputs()
        restored = ResidualAttention({name: value.shape[1] for name, value in self.archive["features"].items()}, 26, model.config).eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(**inputs)["logit"], restored(**inputs)["logit"])
        with self.assertRaises(ValueError):
            replace(self.config, field_only=True, mode="concat").validate()
        with self.assertRaises(ValueError):
            replace(self.config, field_only=1).validate()

    def test_chinese_clip_projects_unpooled_class_token(self):
        from transformers import ChineseCLIPConfig, ChineseCLIPModel
        text = {"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 16}
        vision = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 16, "patch_size": 8}
        model = ChineseCLIPModel(ChineseCLIPConfig(text_config=text, vision_config=vision, projection_dim=8)).eval()
        inputs = {"input_ids": torch.tensor([[2, 7, 3], [2, 9, 3]]), "attention_mask": torch.ones(2, 3, dtype=torch.long)}
        with torch.inference_mode():
            hidden = model.text_model(**inputs, return_dict=True)
            self.assertIsNone(hidden.pooler_output)
            actual = embeddings.cliptext(model, inputs)
            expected = model.text_projection(hidden.last_hidden_state[:, 0])
        self.assertEqual(tuple(actual.shape), (2, 8))
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)

    def test_trace_dropout_preserves_inputs_and_evaluation(self):
        config = replace(self.config, trace_dropout=1.0, dropout=0.0)
        model = ResidualAttention({name: value.shape[1] for name, value in self.archive["features"].items()}, 26, config)
        packet, _ = prepare(self.bundle, self.archive, self.profile, 2)
        from engine.learning import batch
        inputs = batch(packet, list(range(4)), "cpu")
        original = inputs["trace_observed"].clone()
        model.train()
        dropped = model(**inputs)["logit"]
        absent = dict(inputs, trace_observed=torch.zeros_like(original))
        torch.testing.assert_close(dropped, model(**absent)["logit"], rtol=0, atol=0)
        torch.testing.assert_close(inputs["trace_observed"], original)
        model.eval()
        torch.testing.assert_close(model(**inputs)["logit"], model(**inputs)["logit"], rtol=0, atol=0)
        self.assertFalse(torch.equal(model(**inputs)["logit"], model(**absent)["logit"]))

    def test_regularization_rejects_invalid_configuration(self):
        for name, value in (("trace_dropout", -0.1), ("trace_dropout", 1.1), ("trace_dropout", float("nan")), ("label_smoothing", -0.1), ("label_smoothing", 1.0), ("label_smoothing", True)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                replace(self.config, **{name: value}).validate()

    def test_news_label_smoothing_keeps_both_target_directions(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        original = torch.nn.functional.binary_cross_entropy_with_logits
        targets = []
        def capture(risks, target, *arguments, **options):
            targets.extend(target.detach().cpu().tolist())
            return original(risks, target, *arguments, **options)
        with patch("engine.learning.torch.nn.functional.binary_cross_entropy_with_logits", side_effect=capture):
            fit(bundle, archive, (self.root / "smoothing").as_posix(), replace(self.config, epochs=1, label_smoothing=.2, auxiliary_weight=0.), self.profile, "cpu")
        self.assertEqual({round(value, 5) for value in targets}, {.1, .9})

    def test_pretrained_agreement_preserves_geometry_and_missing_inputs(self):
        from engine.learning import agreement
        features = {"clip_text": np.array([[3., 0.], [1., 0.], [0., 0.]]), "clip_image": np.array([[6., 0.], [-5., 0.], [0., 1.]])}
        mask = np.ones((3, 2), dtype=bool)
        expected = np.array([[1., 1.], [-1., 1.], [0., 0.]], dtype=np.float32)
        np.testing.assert_array_equal(agreement(features, mask), expected)
        scaled = {name: value * 7 for name, value in features.items()}
        np.testing.assert_array_equal(agreement(scaled, mask), expected)
        mask[0, 1] = False
        expected[0] = 0
        np.testing.assert_array_equal(agreement(features, mask), expected)
        with self.assertRaisesRegex(ValueError, "aligned"):
            agreement(dict(features, clip_image=np.zeros((3, 4))), mask)

    def test_aligned_fusion_reloads_without_changing_predictions(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        root = self.root / "aligned"
        fit(bundle, archive, root.as_posix(), replace(self.config, aligned=True, epochs=2), self.profile, "cpu")
        first = predict(bundle, archive, root.as_posix(), device="cpu")
        second = predict(bundle, archive, root.as_posix(), device="cpu")
        self.assertEqual(first, second)
        self.assertTrue(read_json(root / "model.json")["config"]["aligned"])

    def test_agreement_handles_extreme_scales_and_masked_nonfinite_values(self):
        from engine.learning import agreement
        features = {"clip_text": np.array([[1e300, 0.], [1e-300, 0.], [np.nan, np.inf]]), "clip_image": np.array([[1e300, 0.], [-1e-300, 0.], [np.inf, np.nan]])}
        observed = np.array([[True, True], [True, True], [False, False]])
        expected = np.array([[1., 1.], [-1., 1.], [0., 0.]], dtype=np.float32)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.testing.assert_array_equal(agreement(features, observed), expected)
        with self.assertRaisesRegex(ValueError, "Boolean masks"):
            agreement(features, observed.astype(float))

    def test_eann_semantic_cleaning_matches_the_released_rule(self):
        text = " Beauty and the Beast. "
        self.assertEqual(embeddings.clean_text(text), text)
        self.assertEqual(embeddings.clean_text(text, "eann"), "beautyadthebeat")
        self.assertEqual(len(embeddings.processing_hash("eann")), 64)
        with self.assertRaises(ValueError):
            embeddings.clean_text(text, "unknown")

    def test_preprocessing_policy_is_bound_to_the_embedding_protocol(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        root = self.root / "processing"
        fit(bundle, archive, root.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        changed = copy.deepcopy(archive)
        changed["provenance"].update(text_processing="eann", text_processing_sha256=embeddings.processing_hash("eann"))
        embeddings.validate(changed)
        self.assertNotEqual(embeddings.protocol(archive), embeddings.protocol(changed))
        with self.assertRaisesRegex(ValueError, "preprocessing protocol changed"):
            predict(bundle, changed, root.as_posix(), device="cpu")
        changed["provenance"]["text_processing_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "preprocessing definition"):
            embeddings.validate(changed)

    def test_content_query_is_sample_local_and_mask_safe(self):
        from engine.learning import batch
        packet, _ = prepare(self.bundle, self.archive, self.profile, 2)
        inputs = batch(packet, list(range(4)), "cpu")
        dimensions = {name: value.shape[1] for name, value in self.archive["features"].items()}
        plain = ResidualAttention(dimensions, 26, self.config).eval()
        model = ResidualAttention(dimensions, 26, replace(self.config, content_query=True)).eval()
        model.load_state_dict(plain.state_dict())
        queries = []
        hook = lambda module, arguments, output: queries.append(output[:, 0, :self.config.dimension].detach().clone())
        handle = plain.blocks[0].qkv.register_forward_hook(hook)
        plain(**inputs)
        handle.remove()
        handle = model.blocks[0].qkv.register_forward_hook(hook)
        expected = model(**inputs)["logit"]
        handle.remove()
        torch.testing.assert_close(queries[0], queries[0][:1].expand_as(queries[0]))
        self.assertFalse(torch.allclose(queries[1], queries[1][:1].expand_as(queries[1])))
        order = torch.tensor([2, 0, 3, 1])
        shuffled = {key: value[order] for key, value in inputs.items() if key != "features"}
        shuffled["features"] = {key: value[order] for key, value in inputs["features"].items()}
        torch.testing.assert_close(model(**shuffled)["logit"], expected[order])
        absent = dict(inputs, observed=torch.zeros_like(inputs["observed"]), trace_observed=torch.zeros_like(inputs["trace_observed"]))
        self.assertTrue(torch.isfinite(model(**absent)["logit"]).all())

    def test_content_query_checkpoint_reloads(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        root = self.root / "content"
        fit(bundle, archive, root.as_posix(), replace(self.config, content_query=True, epochs=1), self.profile, "cpu")
        first = predict(bundle, archive, root.as_posix(), device="cpu")
        self.assertEqual(first, predict(bundle, archive, root.as_posix(), device="cpu"))
        self.assertTrue(read_json(root / "model.json")["config"]["content_query"])
        with self.assertRaises(ValueError):
            replace(self.config, content_query=1).validate()

    def test_context_summary_ignores_padding_and_handles_empty_context(self):
        hidden = torch.tensor([[[10., 20.], [1., 3.], [7., 9.], [100., 200.]], [[4., 5.], [float("nan"), float("inf")], [3., 5.], [0., 0.]]])
        mask = torch.tensor([[False, True, True, False], [False, False, False, False]])
        expected = torch.tensor([[10., 20., 4., 6., 7., 9.], [4., 5., 0., 0., 0., 0.]])
        torch.testing.assert_close(embeddings.pool_summary(hidden, mask), expected)
        with self.assertRaisesRegex(ValueError, "Boolean"):
            embeddings.pool_summary(hidden, mask.float())
        mask[1, 1] = True
        with self.assertRaisesRegex(ValueError, "finite"):
            embeddings.pool_summary(hidden, mask)

    def test_reference_folds_preserve_source_mixtures_and_groups(self):
        from engine.learning import reference_folds
        rows = []
        for group, (size, label) in enumerate(((60, 1), (40, 1), (30, 0), (20, 0))):
            for index in range(size):
                key = "group" + str(group) + ":" + str(index)
                rows.append(dict(id=key, group=str(group), text=key, image="", domain="source", split="train", label=label))
        folds = reference_folds(rows, 2, 42, True)
        queries = []
        for fitting, query in folds:
            self.assertAlmostEqual(np.mean([rows[i]["label"] for i in fitting]), 2 / 3)
            self.assertFalse({rows[i]["group"] for i in fitting} & {rows[i]["group"] for i in query})
            queries.extend(query)
        self.assertEqual(sorted(queries), list(range(len(rows))))
        changed = copy.deepcopy(rows)
        changed[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "training rows"):
            reference_folds(changed, 2, 42, True)

    def test_reference_balancing_does_not_use_test_labels(self):
        bundle, archive = self.source_data(("train", "validation", "test"))
        changed, vectors = copy.deepcopy(bundle), copy.deepcopy(archive)
        for row in changed["rows"]:
            if row["split"] == "test":
                row["label"] = 1 - row["label"]
        for row in vectors["rows"]:
            if row["split"] == "test":
                row["label"] = 1 - row["label"]
        first, second = self.root / "balanced", self.root / "unchanged"
        config = replace(self.config, epochs=1, balanced_reference=True)
        fit(bundle, archive, first.as_posix(), config, self.profile, "cpu")
        fit(changed, vectors, second.as_posix(), config, self.profile, "cpu")
        original = torch.load(first / "parameters.pt", map_location="cpu", weights_only=True)
        repeated = torch.load(second / "parameters.pt", map_location="cpu", weights_only=True)
        for name in original:
            torch.testing.assert_close(original[name], repeated[name], rtol=0, atol=0)

    def tearDown(self) -> None:
        self.temporary.cleanup()
        torch.set_num_threads(self.threads)

    def source_data(self, roles: tuple = ("train", "validation", "calibration", "test")) -> tuple[dict, dict]:
        selected = [index for index, row in enumerate(self.bundle["rows"]) if row["domain"].startswith("source") and row["split"] in roles]
        bundle = subset(self.bundle, selected)
        archive = copy.deepcopy(self.archive)
        archive["rows"] = [archive["rows"][index] for index in selected]
        archive["features"] = {name: values[selected] for name, values in archive["features"].items()}
        archive["observed"] = archive["observed"][selected]
        return bundle, archive

    def test_three_partition_training_preserves_roles_and_uses_uncalibrated_outputs(self) -> None:
        bundle, archive = self.source_data(("train", "validation", "test"))
        before = copy.deepcopy(bundle["rows"])
        output = self.root / "official"
        with patch("torch.optim.AdamW", wraps=torch.optim.AdamW) as optimizer:
            result = fit(bundle, archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertEqual(optimizer.call_args.kwargs["weight_decay"], 0.01)
        metadata = read_json(output / "model.json")
        self.assertEqual(metadata["config"]["weight_decay"], 0.01)
        self.assertEqual(bundle["rows"], before)
        self.assertIsNone(metadata["calibration"])
        self.assertEqual(metadata["calibration_protocol"], "uncalibrated")
        self.assertEqual(result["calibration_samples"], 0)
        self.assertEqual(metadata["partition_counts"], {role: sum(row["split"] == role for row in before) for role in ("train", "validation", "calibration", "profile", "test")})
        rows = predict(bundle, archive, output.as_posix(), device="cpu")
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in before if row["split"] == "test"])
        for row in rows:
            self.assertFalse(row["probability_calibrated"])
            self.assertIsNone(row["prediction_set"])
            self.assertFalse(row["abstain"])
            self.assertEqual(row["prediction"], int(row["fusion_risk"] >= 0))

    def test_experiment_runs_and_summarizes_all_four_seed_tests(self) -> None:
        import deep
        from engine.metrics import evaluate
        bundle, archive = self.source_data(("train", "validation", "test"))
        physical, vectors = self.root / "physical.npz", self.root / "vectors.npz"
        save_bundle(physical, bundle["values"], bundle["observed"], bundle["patches"], bundle["rows"], bundle["names"])
        embeddings.save(vectors, archive)
        args = SimpleNamespace(features=physical.as_posix(), embeddings=vectors.as_posix(), config="builtin:neural", profile_config="builtin:default", seeds=list(deep.SEEDS), dataset="weibo", mode="coupled", device="cpu", output=(self.root / "experiment").as_posix(), dry_run=False)
        expected = [row for row in bundle["rows"] if row["split"] == "test"]
        def launch(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            if command[3] == "train":
                seed = int(command[command.index("--seed") + 1])
                output.mkdir(parents=True)
                write_json(output / "model.json", {"config": {"seed": seed}, "source_sha256": deep.source_digest()})
            else:
                model = command[command.index("--model") + 1]
                seed = read_json(Path(model) / "model.json")["config"]["seed"]
                rows = []
                for index, row in enumerate(expected):
                    prediction = 1 - row["label"] if index < deep.SEEDS.index(seed) else row["label"]
                    rows.append(dict(row, prediction=prediction, fusion_risk=float(2 * prediction - 1)))
                write_rows(output, rows)
                write_json(output.with_name(output.stem + ".report.json"), evaluate(rows))
        with patch("deep.subprocess.run", side_effect=launch) as process:
            result = deep.run_experiment(args)
        self.assertEqual(process.call_count, 8)
        self.assertEqual(result["seeds"], list(deep.SEEDS))
        means = [result["byseed"][str(seed)]["accuracy"] for seed in deep.SEEDS]
        self.assertAlmostEqual(result["metrics"]["accuracy"]["mean"], sum(means) / 4)
        self.assertTrue((Path(args.output) / "summary.json").is_file())
        self.assertEqual(result["protocol"]["source_sha256"], deep.source_digest())
        with self.assertRaisesRegex(ValueError, "fresh"):
            deep.experiment_commands(args)

    def test_experiment_stops_on_source_changes_without_publishing_an_average(self) -> None:
        import deep
        from engine.metrics import evaluate
        bundle, archive = self.source_data(("train", "validation", "test"))
        physical, vectors = self.root / "physical.npz", self.root / "vectors.npz"
        save_bundle(physical, bundle["values"], bundle["observed"], bundle["patches"], bundle["rows"], bundle["names"])
        embeddings.save(vectors, archive)
        predictions = [dict(row, prediction=row["label"], fusion_risk=float(2 * row["label"] - 1)) for row in bundle["rows"] if row["split"] == "test"]
        for phase in ("training", "prediction", "between seeds", "checkpoint"):
            with self.subTest(phase=phase):
                state = {"source": "a" * 64}
                args = SimpleNamespace(features=physical.as_posix(), embeddings=vectors.as_posix(), config="builtin:neural", profile_config="builtin:default", seeds=list(deep.SEEDS), dataset="weibo", mode="coupled", device="cpu", output=(self.root / phase).as_posix(), dry_run=False)
                def launch(command, **kwargs):
                    output = Path(command[command.index("--output") + 1])
                    if command[3] == "train":
                        output.mkdir(parents=True)
                        seed = int(command[command.index("--seed") + 1])
                        write_json(output / "model.json", {"config": {"seed": seed}, "source_sha256": "b" * 64 if phase == "checkpoint" else state["source"]})
                        if phase == "training":
                            state["source"] = "b" * 64
                    else:
                        write_rows(output, predictions)
                        write_json(output.with_name(output.stem + ".report.json"), evaluate(predictions))
                        if phase == "prediction":
                            state["source"] = "b" * 64
                def publish(path, value):
                    write_json(path, value)
                    if phase == "between seeds" and Path(path).name == "result.json":
                        state["source"] = "b" * 64
                with patch("deep.source_digest", side_effect=lambda: state["source"]), patch("deep.subprocess.run", side_effect=launch), patch("deep.write_json", side_effect=publish):
                    with self.assertRaisesRegex(ValueError, "source|implementation"):
                        deep.run_experiment(args)
                self.assertFalse((Path(args.output) / "summary.json").exists())

    def test_four_training_seeds_keep_the_same_frozen_partitions(self) -> None:
        bundle, archive = self.source_data(("train", "validation", "test"))
        before = copy.deepcopy(bundle["rows"])
        identities = [row["id"] for role in ("train", "validation") for row in before if row["split"] == role]
        for seed in (42, 52, 3047, 3407):
            with self.subTest(seed=seed):
                output = self.root / ("seed" + str(seed))
                fit(bundle, archive, output.as_posix(), replace(self.config, seed=seed, epochs=1), self.profile, "cpu")
                metadata = read_json(output / "model.json")
                self.assertEqual(metadata["config"]["seed"], seed)
                self.assertEqual(metadata["fit_identifiers"], identities)
                self.assertEqual(bundle["rows"], before)

    def test_optional_calibration_does_not_change_the_trained_checkpoint(self) -> None:
        plain, plain_archive = self.source_data(("train", "validation", "test"))
        calibrated, calibrated_archive = self.source_data()
        outputs = self.root / "plain", self.root / "calibrated"
        for bundle, archive, output in ((plain, plain_archive, outputs[0]), (calibrated, calibrated_archive, outputs[1])):
            fit(bundle, archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        first, second = [torch.load(output / "parameters.pt", map_location="cpu", weights_only=True) for output in outputs]
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        one = predict(plain, plain_archive, outputs[0].as_posix(), device="cpu")
        two = predict(calibrated, calibrated_archive, outputs[1].as_posix(), device="cpu")
        np.testing.assert_array_equal([row["fusion_risk"] for row in one], [row["fusion_risk"] for row in two])
        self.assertTrue(all(row["probability_calibrated"] and row["prediction_set"] is not None for row in two))

    def test_training_still_requires_source_train_and_validation_roles(self) -> None:
        for roles in (("train", "test"), ("validation", "test")):
            bundle, archive = self.source_data(roles)
            with self.subTest(roles=roles):
                with self.assertRaisesRegex(ValueError, "requires train and validation"):
                    fit(bundle, archive, (self.root / "missing").as_posix(), self.config, self.profile, "cpu")

    def test_builtin_neural_defaults_match_the_runtime_dataclass(self) -> None:
        from inspect import signature
        from engine.package import configuration
        self.assertEqual(configuration("builtin:neural"), asdict(NeuralConfig()))
        self.assertEqual(configuration("builtin:experiment")["seeds"], [42, 52, 3047, 3407])
        self.assertEqual(NeuralConfig().weight_decay, 0.01)
        self.assertEqual(signature(embeddings.extract).parameters["max_length"].default, 128)
        self.assertEqual(embeddings.context(128, 512, 77), 77)

    def test_cache_alignment_requires_matching_well_formed_image_fingerprints(self) -> None:
        for physical, deep in ((None, "a" * 64), ("a" * 64, None), ("a" * 64, "b" * 64), ("invalid", "invalid"), (False, False)):
            bundle, archive = copy.deepcopy(self.bundle), copy.deepcopy(self.archive)
            if physical is not None:
                bundle["rows"][0]["content_sha256"] = physical
            if deep is not None:
                archive["rows"][0]["content_sha256"] = deep
            with self.subTest(physical=physical, deep=deep):
                with self.assertRaisesRegex(ValueError, "different image bytes"):
                    embeddings.align(bundle, archive)
        self.bundle["rows"][0]["content_sha256"] = "a" * 64
        self.archive["rows"][0]["content_sha256"] = "a" * 64
        embeddings.align(self.bundle, self.archive)

    def test_embedding_rows_must_match_the_original_encoding_image_ledger(self) -> None:
        archive = copy.deepcopy(self.archive)
        archive["provenance"]["image_sha256"] = {}
        for row in archive["rows"]:
            row["content_sha256"] = "a" * 64
            archive["provenance"]["image_sha256"][row["image"]] = "a" * 64
        embeddings.validate(archive)
        original = copy.deepcopy(archive)
        archive["rows"][0]["content_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "image provenance"):
            embeddings.validate(archive)
        archive = copy.deepcopy(original)
        archive["provenance"]["image_sha256"].pop(archive["rows"][0]["image"])
        with self.assertRaisesRegex(ValueError, "image provenance"):
            embeddings.validate(archive)

    def test_image_ledger_path_aliases_are_portable_and_cannot_disagree(self) -> None:
        archive = copy.deepcopy(self.archive)
        for row in archive["rows"]:
            row["content_sha256"] = "a" * 64
        archive["provenance"]["image_sha256"] = {
            row["image"].replace("/", "\\"): "a" * 64 for row in archive["rows"]}
        embeddings.validate(archive)
        archive["provenance"]["image_sha256"][archive["rows"][0]["image"]] = "b" * 64
        with self.assertRaisesRegex(ValueError, "conflicting path aliases"):
            embeddings.validate(archive)

    def test_malformed_image_provenance_never_loads_as_a_valid_cache(self) -> None:
        for ledger in (None, [], {"": "a" * 64}, {"images/a.jpg": "bad"},
                {PurePosixPath('/', 'external', 'a.jpg').as_posix(): "a" * 64}, {"https://example.test/a.jpg": "a" * 64}):
            archive = copy.deepcopy(self.archive)
            archive["provenance"]["image_sha256"] = ledger
            with self.subTest(ledger=ledger), self.assertRaises(ValueError):
                embeddings.validate(archive)

    def test_image_provenance_validation_does_not_require_original_images(self) -> None:
        archive = copy.deepcopy(self.archive)
        for row in archive["rows"]:
            row["content_sha256"] = "a" * 64
        archive["provenance"]["image_sha256"] = {row["image"]: "a" * 64 for row in archive["rows"]}
        with patch("engine.embeddings.digest", side_effect=AssertionError("Cached validation must stay offline")):
            embeddings.validate(archive)
        path = self.root / "portable.npz"
        embeddings.save(path.as_posix(), archive)
        restored = embeddings.load(path.as_posix())
        self.assertEqual(restored["provenance"]["image_sha256"], archive["provenance"]["image_sha256"])

    def test_cache_alignment_requires_matching_frame_selection(self) -> None:
        archive = copy.deepcopy(self.archive)
        archive["rows"][0]["image_frame"] = 0
        with self.assertRaisesRegex(ValueError, "metadata"):
            embeddings.align(self.bundle, archive)
        bundle = copy.deepcopy(self.bundle)
        bundle["rows"][0]["image_frame"] = 0
        embeddings.align(bundle, archive)
        archive["rows"][0]["image_frame"] = 1
        with self.assertRaises(ValueError):
            embeddings.align(bundle, archive)

    def test_cache_alignment_preserves_the_declared_benchmark_contract(self) -> None:
        bundle = subset(self.bundle, [0])
        bundle["rows"][0].update(id="finefake:0", group="finefake:0", split="train", source_ordinal=0, benchmark_protocol="finefake-paper-3407")
        archive = dict(self.archive, rows=copy.deepcopy(bundle["rows"]), features={name: value[:1] for name, value in self.archive["features"].items()}, observed=self.archive["observed"][:1])
        embeddings.align(bundle, archive)
        archive["rows"][0].pop("benchmark_protocol")
        with self.assertRaisesRegex(ValueError, "metadata|contract"):
            embeddings.align(bundle, archive)
        archive["rows"][0].update(benchmark_protocol="finefake-paper-3407", source_ordinal=1)
        with self.assertRaises(ValueError):
            embeddings.align(bundle, archive)

    def test_cache_alignment_normalizes_portable_paths_without_mutating_inputs(self) -> None:
        archive = copy.deepcopy(self.archive)
        for row in archive["rows"]:
            row["image"] = row["image"].replace("/", "\\")
            if row["split"] == "validation":
                row["split"] = "val"
        before = copy.deepcopy(archive["rows"])
        aligned, observed = embeddings.align(self.bundle, archive)
        for name in embeddings.STREAMS:
            np.testing.assert_array_equal(aligned[name], self.archive["features"][name])
        np.testing.assert_array_equal(observed, self.archive["observed"])
        self.assertEqual(archive["rows"], before)

    def test_cache_alignment_rejects_duplicate_physical_rows_before_reindexing(self) -> None:
        bundle = copy.deepcopy(self.bundle)
        bundle["rows"][1] = copy.deepcopy(bundle["rows"][0])
        indices = [index for index in range(len(self.archive["rows"])) if index != 1]
        archive = dict(self.archive, rows=[self.archive["rows"][index] for index in indices], features={name: value[indices] for name, value in self.archive["features"].items()}, observed=self.archive["observed"][indices])
        with self.assertRaisesRegex(ValueError, "identifiers|unique"):
            embeddings.align(bundle, archive)

    def test_selected_epoch_restores_the_first_best_validation_checkpoint(self) -> None:
        bundle, archive = self.source_data(("train", "validation", "test"))
        states = []
        def observed(model, *arguments, **options):
            states.append({name: value.detach().cpu().clone() for name, value in model.state_dict().items()})
            return logits(model, *arguments, **options)
        output = self.root / "selected"
        with patch("engine.learning.logits", side_effect=observed), patch("engine.learning.binary", side_effect=[{"macro_f1": value, "accuracy": accuracy, "auc": .9} for value, accuracy in zip((.8, .3, .8), (.2, .9, .95))]):
            result = fit(bundle, archive, output.as_posix(), replace(self.config, epochs=3, patience=2), self.profile, "cpu")
        metadata = read_json(output / "model.json")
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(metadata["selected_epoch"], 1)
        self.assertEqual(result["epochs"], 3)
        self.assertEqual([item["validation_accuracy"] for item in metadata["history"]], [.2, .9, .95])
        self.assertTrue(any(not torch.equal(states[0][name], states[2][name]) for name in states[0]))
        restored = torch.load(output / "parameters.pt", map_location="cpu", weights_only=True)
        for name in restored:
            torch.testing.assert_close(restored[name], states[0][name], rtol=0, atol=0)
            torch.testing.assert_close(states[3][name], states[0][name], rtol=0, atol=0)

    def test_invalid_prediction_report_path_preserves_existing_predictions(self) -> None:
        import deep
        physical, vectors, output = self.root / "physical.npz", self.root / "vectors.npz", self.root / "predictions.jsonl"
        for path in (physical, vectors):
            path.write_bytes(b"fixture")
        write_rows(output, [{"id": "retained"}])
        report = self.root / "predictions.report.json"
        report.mkdir()
        before = output.read_bytes()
        args = SimpleNamespace(command="predict", features=physical.as_posix(), embeddings=vectors.as_posix(), output=output.as_posix(), model=(self.root / "model").as_posix(), split="test", device="cpu", reference_domain=None, explain=False)
        with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "news", "label": 0}]), patch("engine.metrics.evaluate", side_effect=AssertionError("Invalid output paths must fail before evaluation")):
            with self.assertRaisesRegex(SystemExit, "regular files"):
                deep.main()
        self.assertEqual(output.read_bytes(), before)
        self.assertTrue(report.is_dir())

    def test_embedding_roundtrip_and_identity_alignment(self) -> None:
        path = self.root / "features.npz"
        embeddings.save(path.as_posix(), self.archive)
        restored = embeddings.load(path.as_posix())
        order = np.arange(len(restored["rows"]))[::-1]
        restored["rows"] = [restored["rows"][index] for index in order]
        restored["features"] = {name: value[order] for name, value in restored["features"].items()}
        restored["observed"] = restored["observed"][order]
        aligned, mask = embeddings.align(self.bundle, restored)
        np.testing.assert_array_equal(aligned["bert"], self.archive["features"]["bert"])
        np.testing.assert_array_equal(mask, self.archive["observed"])
        restored["rows"][0]["text"] = "A different news story."
        with self.assertRaisesRegex(ValueError, "metadata"):
            embeddings.align(self.bundle, restored)

    def test_invalid_embedding_values_and_masks_are_rejected(self) -> None:
        for damage in ("nan", "mask", "missing"):
            archive = copy.deepcopy(self.archive)
            if damage == "nan":
                archive["features"]["mae"][0, 0] = np.nan
            elif damage == "mask":
                archive["observed"] = archive["observed"].astype(float)
            else:
                archive["observed"][0, 0] = False
            with self.assertRaises(ValueError):
                embeddings.validate(archive)

    def test_failed_cache_replacement_preserves_the_existing_archive(self) -> None:
        path = self.root / "cache.npz"
        embeddings.save(path.as_posix(), self.archive)
        original = path.read_bytes()
        with patch("engine.embeddings.np.savez_compressed", side_effect=OSError("Interrupted cache write")):
            with self.assertRaisesRegex(OSError, "Interrupted"):
                embeddings.save(path.as_posix(), self.archive)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(self.root.glob(".flawprint-*.tmp")))
        embeddings.validate(embeddings.load(path.as_posix()))

    def test_invalid_npz_archives_fail_with_an_explicit_format_error(self) -> None:
        valid = self.root / "valid.npz"
        embeddings.save(valid.as_posix(), self.archive)
        for damage in ("truncated", "array", "duplicate", "metadata", "missing"):
            with self.subTest(damage=damage):
                path = self.root / (damage + ".npz")
                if damage == "truncated":
                    path.write_bytes(valid.read_bytes()[:40])
                elif damage == "array":
                    with path.open("wb") as stream:
                        np.save(stream, np.zeros((2, 2)))
                else:
                    metadata = '{"version":"bad","version":"flawprint-embeddings-v1"}' if damage == "duplicate" else "[]"
                    if damage == "missing":
                        metadata = json.dumps({"version": "flawprint-embeddings-v1", "streams": list(embeddings.STREAMS)})
                    np.savez_compressed(path, metadata=np.asarray(metadata))
                original = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "Invalid embedding archive"):
                    embeddings.load(path.as_posix())
                self.assertEqual(path.read_bytes(), original)

    def test_utf8_byte_metadata_loads_with_the_recorded_stream_order(self) -> None:
        path = self.root / "encoded.npz"
        embeddings.save(path.as_posix(), self.archive)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        arrays["metadata"] = np.asarray(arrays["metadata"].item().encode("utf-8"))
        np.savez_compressed(path, **arrays)
        restored = embeddings.load(path.as_posix())
        self.assertEqual(list(restored["features"]), list(embeddings.STREAMS))
        np.testing.assert_array_equal(restored["features"]["bert"], self.archive["features"]["bert"])

    def test_embedding_metadata_rejects_overflow_in_unknown_fields(self) -> None:
        path = self.root / "overflow.npz"
        embeddings.save(path.as_posix(), self.archive)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        arrays["metadata"] = np.asarray('{"extra":1e999,' + arrays["metadata"].item()[1:])
        np.savez_compressed(path, **arrays)
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "finite"):
            embeddings.load(path.as_posix())
        self.assertEqual(path.read_bytes(), original)

    def test_empty_extraction_fails_before_optional_encoder_imports(self) -> None:
        with patch.dict(sys.modules, {"transformers": None}):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                embeddings.extract([], {name: "./missing" for name in ("bert", "mae", "clip")}, device="cpu")

    def test_blank_samples_fail_before_loading_pretrained_encoders(self) -> None:
        with patch.dict(sys.modules, {"transformers": None}):
            with self.assertRaisesRegex(ValueError, "every sample"):
                embeddings.extract([{"id": "empty", "text": "   "}], {name: "./missing" for name in ("bert", "mae", "clip")}, device="cpu")

    def test_deep_extraction_protects_original_images_before_model_loading(self) -> None:
        import deep
        from PIL import Image
        image = self.root / "image.png"
        Image.new("RGB", (64, 64), (30, 80, 100)).save(image)
        manifest = self.root / "manifest.jsonl"
        write_rows(manifest, [{"id": "news", "text": "Report.", "image": image.as_posix()}])
        before = image.read_bytes()
        args = SimpleNamespace(command="extract", manifest=manifest.as_posix(), bert="./missing", mae="./missing", clip="./missing", forensic=None, batch_size=1, device="cpu", max_length=8, output=image.as_posix())
        with patch("deep.arguments", return_value=args), patch("engine.embeddings.extract", side_effect=AssertionError("Model loading must not start")):
            with self.assertRaisesRegex(SystemExit, "overwrite"):
                deep.main()
        self.assertEqual(image.read_bytes(), before)
        args.output = (self.root / "features.npz").as_posix()
        with patch("deep.arguments", return_value=args), patch("engine.embeddings.extract", side_effect=Image.DecompressionBombError("Image exceeds the pixel limit")):
            with self.assertRaisesRegex(SystemExit, "pixel limit"):
                deep.main()
        self.assertFalse(Path(args.output).exists())

    def test_cuda_errors_precede_training_and_explain_the_device_choice(self) -> None:
        output = self.root / "cuda"
        with patch("torch.cuda.is_available", return_value=False), patch("engine.learning.prepare", side_effect=AssertionError("Reference fitting must not start")):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                fit(self.bundle, self.archive, output.as_posix(), self.config, self.profile, "cuda:0")
        self.assertFalse(output.exists())
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "device index"):
                embeddings.runtime("cuda:1")
        self.assertEqual(embeddings.runtime("cpu"), "cpu")

    def test_malformed_cache_metadata_and_float_overflow_are_rejected(self) -> None:
        for damage in ("identifier", "context", "ratio", "readout", "overflow", "container"):
            with self.subTest(damage=damage):
                archive = copy.deepcopy(self.archive)
                if damage == "identifier":
                    archive["rows"][0]["id"] = " "
                elif damage == "context":
                    archive["provenance"].update(max_text_length=8, text_context={"bert": 12, "clip": 8})
                elif damage == "ratio":
                    archive["provenance"]["mae_mask_ratio"] = False
                elif damage == "readout":
                    archive["provenance"]["readout"] = {"bert": "class_token"}
                elif damage == "overflow":
                    archive["features"]["bert"] = archive["features"]["bert"].astype(np.float64)
                    archive["features"]["bert"][0, 0] = 1e300
                else:
                    archive["features"]["bert"] = archive["features"]["bert"].tolist()
                with self.assertRaises(ValueError):
                    embeddings.validate(archive)

    def test_training_rejects_boolean_and_nonfinite_numeric_settings(self) -> None:
        for name in ("dropout", "bias_limit", "learning_rate", "weight_decay", "auxiliary_weight"):
            for value in (False, True, float("nan"), float("inf"), "0.1"):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        replace(self.config, **{name: value}).validate()
        with self.assertRaises(ValueError):
            replace(self.config, seed=2 ** 32).validate()

    def test_standardization_rejects_observed_overflow_and_ignores_missing_streams(self) -> None:
        values = np.array([[0.], [0.], [3e38]], dtype=np.float32)
        packet = {"features": {"bert": values}, "observed": np.ones((3, 1), dtype=bool)}
        with self.assertRaisesRegex(ValueError, "float32 range"):
            standardize(packet, [0, 1])
        packet["features"]["bert"] = np.array([[3e38], [3e38], [0.]], dtype=np.float32)
        packet["observed"][2, 0] = False
        result, state = standardize(packet, [0, 1])
        self.assertTrue(np.isfinite(result["features"]["bert"]).all())
        self.assertEqual(result["features"]["bert"][2, 0], 0)

    def test_checkpoint_rejects_changed_feature_protocol_and_loads_legacy_metadata(self) -> None:
        archive = copy.deepcopy(self.archive)
        archive["provenance"].update(max_text_length=128, mae_mask_ratio=0.0, text_context={"bert": 128, "clip": 77}, readout={name: "class_token" if name in ("bert", "mae") else "projected_vector" for name in embeddings.STREAMS})
        directory = self.root / "protocol"
        fit(self.bundle, archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        before = predict(self.bundle, archive, directory.as_posix(), device="cpu")
        self.assertTrue(all(row["embedding_protocol_verified"] for row in before))
        changed = copy.deepcopy(archive)
        changed["provenance"].update(max_text_length=64, text_context={"bert": 64, "clip": 64})
        with self.assertRaisesRegex(ValueError, "preprocessing protocol"):
            predict(self.bundle, changed, directory.as_posix(), device="cpu")
        metadata = read_json(directory / "model.json")
        metadata.pop("embedding_protocol")
        write_json(directory / "model.json", metadata)
        legacy = predict(self.bundle, archive, directory.as_posix(), device="cpu")
        self.assertFalse(any(row["embedding_protocol_verified"] for row in legacy))
        np.testing.assert_array_equal([row["fusion_risk"] for row in before], [row["fusion_risk"] for row in legacy])

    def test_checkpoint_rejects_malformed_metadata_before_inference(self) -> None:
        from engine.learning import checkpoint
        directory = self.root / "metadata"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = read_json(directory / "model.json")
        self.assertEqual(original["evidence_identity_policy"], "split-independent-content")
        legacy = dict(original, benchmark_protocols=["finefake-paper-3407"])
        legacy.pop("evidence_identity_policy")
        with self.assertRaisesRegex(ValueError, "split-independent"):
            checkpoint(legacy)
        cases = [None, [], 1, {}, {key: value for key, value in original.items() if key != "config"}]
        for key, value in (("config", []), ("config", {"unexpected": 1}), ("profiles", []), ("profile_sha256", {}), ("fit_history", None), ("fit_identifiers", [["invalid"]]), ("fit_identifiers", ["a", "a"]), ("feature_order", {}), ("trace_names", ["x", "x"]), ("normalizers", []), ("embedding_protocol", []), ("calibration", {})):
            damaged = copy.deepcopy(original)
            damaged[key] = value
            cases.append(damaged)
        for metadata in cases:
            with self.subTest(metadata=metadata):
                write_json(directory / "model.json", metadata)
                with patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
                    with self.assertRaises(ValueError):
                        predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        write_json(directory / "model.json", original)
        self.assertTrue(predict(self.bundle, self.archive, directory.as_posix(), device="cpu"))

    def test_invalid_checkpoint_normalizers_fail_before_loading_references(self) -> None:
        directory = self.root / "normalizers"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = read_json(directory / "model.json")
        cases = [dict(original, normalizers={})]
        for key, value in (("center", [0.]), ("scale", [1.]),
                ("scale", [0.] * original["dimensions"]["bert"]),
                ("center", [True] * original["dimensions"]["bert"]), ("scale", None)):
            damaged = copy.deepcopy(original)
            damaged["normalizers"]["bert"][key] = value
            cases.append(damaged)
        for metadata in cases:
            write_json(directory / "model.json", metadata)
            with patch.object(DomainProfile, "load", side_effect=AssertionError("Reference loading must not start")):
                with self.assertRaisesRegex(ValueError, "normalizer"):
                    predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_unused_reference_files_are_checked_for_domain_and_feature_identity(self) -> None:
        directory = self.root / "unusedreference"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = read_json(directory / "model.json")
        reference = next(iter(original["profiles"]))
        saved = read_json(directory / original["profiles"][reference])
        extra = directory / "profiles" / "unused.json"
        for change in ("domain", "columns", "names"):
            document = copy.deepcopy(saved)
            document["domain"] = "unused"
            if change == "domain":
                document["domain"] = "wrong"
            elif change == "columns":
                document["columns"][0] = len(original["trace_names"]) + 1
            else:
                document["names"][0] = "unrelated_trace"
            write_json(extra, document)
            metadata = copy.deepcopy(original)
            metadata["profiles"]["unused"] = "profiles/unused.json"
            metadata["profile_sha256"]["unused"] = digest(extra)
            write_json(directory / "model.json", metadata)
            with self.subTest(change=change), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
                with self.assertRaisesRegex(ValueError, "reference.*domain|reference.*schema"):
                    predict(self.bundle, self.archive, directory.as_posix(), device="cpu", reference_domain=reference)

    def test_reference_reload_decodes_each_saved_profile_once(self) -> None:
        directory = self.root / "sharedreference"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        metadata = read_json(directory / "model.json")
        reference = next(iter(metadata["profiles"]))
        original, calls = DomainProfile.load, []
        def loading(path, *args):
            calls.append(Path(path).as_posix())
            return original(path, *args)
        with patch.object(DomainProfile, "load", side_effect=loading):
            predictions = predict(self.bundle, self.archive, directory.as_posix(), device="cpu", reference_domain=reference)
        self.assertEqual(sorted(calls), sorted((directory / name).as_posix() for name in metadata["profiles"].values()))
        self.assertTrue(all(row["reference_domain"] == reference for row in predictions))

    def test_explicit_reference_names_are_not_coerced_to_default_selection(self) -> None:
        for reference in ("", " ", False, [], 1):
            with self.subTest(reference=reference), self.assertRaisesRegex(ValueError, "reference domain"):
                predict(self.bundle, self.archive, "missing", device="cpu", reference_domain=reference)

    def test_checkpoint_rejects_corrupt_or_nonfinite_weights_before_inference(self) -> None:
        directory = self.root / "weights"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        before = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        path = directory / "parameters.pt"
        original = path.read_bytes()
        metadata = read_json(directory / "model.json")
        state = torch.load(path, map_location="cpu", weights_only=True)
        name = next(iter(state))
        for damage in ("empty", "invalid", "truncated", "container", "missing", "extra", "shape", "dtype", "nontensor", "nan", "inf"):
            with self.subTest(damage=damage):
                damaged = copy.deepcopy(state)
                if damage in ("empty", "invalid", "truncated"):
                    path.write_bytes({"empty": b"", "invalid": b"invalid checkpoint", "truncated": original[:80]}[damage])
                else:
                    if damage == "container":
                        damaged = []
                    elif damage == "missing":
                        damaged.pop(name)
                    elif damage == "extra":
                        damaged["unexpected"] = torch.tensor(1.)
                    elif damage == "shape":
                        damaged[name] = damaged[name].flatten()[:1]
                    elif damage == "dtype":
                        damaged[name] = damaged[name].double()
                    elif damage == "nontensor":
                        damaged[name] = 0
                    else:
                        damaged[name].reshape(-1)[0] = float(damage)
                    torch.save(damaged, path)
                metadata["weights_sha256"] = digest(path)
                write_json(directory / "model.json", metadata)
                with patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
                    with self.assertRaisesRegex(ValueError, "checkpoint"):
                        predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        path.write_bytes(original)
        metadata["weights_sha256"] = digest(path)
        write_json(directory / "model.json", metadata)
        after = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        np.testing.assert_array_equal([row["fusion_risk"] for row in before], [row["fusion_risk"] for row in after])

    def test_checkpoint_detects_metadata_changed_during_loading(self) -> None:
        directory = self.root / "metadatachange"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        def changing(path, *arguments):
            result = read_json(path, *arguments)
            Path(path).write_bytes(Path(path).read_bytes() + b" ")
            return result
        with patch("engine.learning.read_json", side_effect=changing), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
            with self.assertRaisesRegex(ValueError, "changed"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_metadata_replacement_and_restoration_cannot_change_the_loaded_state(self) -> None:
        directory = self.root / "metadatasnapshot"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        def changing(path, *arguments):
            original = Path(path).read_bytes()
            document = read_json(path)
            document["normalizers"]["bert"]["center"][0] += 1
            write_json(path, document)
            try:
                return read_json(path, *arguments)
            finally:
                Path(path).write_bytes(original)
        with patch("engine.learning.read_json", side_effect=changing):
            with self.assertRaisesRegex(ValueError, "changed|fingerprint"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_reference_replacement_and_restoration_cannot_change_the_loaded_state(self) -> None:
        directory = self.root / "referencesnapshot"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = DomainProfile.load
        def changing(path, *arguments):
            content = Path(path).read_bytes()
            document = read_json(path)
            document["sorted_values"] = (np.asarray(document["sorted_values"]) + 1).tolist()
            write_json(path, document)
            try:
                return original(path, *arguments)
            finally:
                Path(path).write_bytes(content)
        with patch.object(DomainProfile, "load", side_effect=changing):
            with self.assertRaisesRegex(ValueError, "changed|fingerprint"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_weight_decoding_uses_the_verified_bytes(self) -> None:
        import io
        from engine.learning import parameters
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config)
        expected = {name: value.clone() for name, value in model.state_dict().items()}
        path = self.root / "parameters.pt"
        torch.save(expected, path)
        content, checksum = path.read_bytes(), digest(path)
        alternate = copy.deepcopy(expected)
        name = next(name for name, value in alternate.items() if value.dtype.is_floating_point)
        alternate[name] += 1
        stream = io.BytesIO()
        torch.save(alternate, stream)
        original = torch.load
        def changing(source, **options):
            if not isinstance(source, (str, Path)):
                return original(source, **options)
            path.write_bytes(stream.getvalue())
            try:
                return original(source, **options)
            finally:
                path.write_bytes(content)
        with patch("engine.learning.torch.load", side_effect=changing):
            parameters(model, path, checksum)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    def test_checkpoint_requires_all_saved_files_before_inference(self) -> None:
        directory = self.root / "completecopy"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        metadata = read_json(directory / "model.json")
        backup = self.root / "retained"
        files = [directory / "model.json", directory / "parameters.pt"] + [directory / name for name in metadata["profiles"].values()]
        for path in files:
            path.rename(backup)
            with self.subTest(file=path.name), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
                try:
                    with self.assertRaisesRegex(ValueError, "missing|incomplete"):
                        predict(self.bundle, self.archive, directory.as_posix(), device="cpu", reference_domain="source_alpha")
                finally:
                    backup.rename(path)
        self.assertTrue(predict(self.bundle, self.archive, directory.as_posix(), device="cpu"))

    def test_checkpoint_rejects_external_duplicate_and_mislabeled_references(self) -> None:
        directory = self.root / "referencepaths"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        document = directory / "model.json"
        metadata = read_json(document)
        domains = list(metadata["profiles"])
        path = directory / metadata["profiles"][domains[0]]
        external = self.root / "external.json"
        shutil.copyfile(path, external)
        for filename in ("../external.json", external.resolve().as_posix(), metadata["profiles"][domains[1]]):
            damaged = copy.deepcopy(metadata)
            damaged["profiles"][domains[0]] = filename
            write_json(document, damaged)
            with self.subTest(path=filename), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
                with self.assertRaises(ValueError):
                    predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        profile = read_json(path)
        profile["domain"] = "mislabeled"
        write_json(path, profile)
        metadata["profile_sha256"][domains[0]] = digest(path)
        write_json(document, metadata)
        with patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
            with self.assertRaisesRegex(ValueError, "domain does not match"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_checkpoint_detects_references_changed_during_loading(self) -> None:
        directory = self.root / "referencechange"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = DomainProfile.load
        def changing(path, *arguments):
            document = read_json(path)
            document["sorted_values"] = (np.asarray(document["sorted_values"]) + 1).tolist()
            write_json(path, document)
            return original(path, *arguments)
        with patch.object(DomainProfile, "load", side_effect=changing), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
            with self.assertRaisesRegex(ValueError, "changed"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_model_changes_during_inference_preserve_previous_exports(self) -> None:
        import deep
        directory = self.root / "inferencechange"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        metadata = read_json(directory / "model.json")
        physical, vectors, output = self.root / "physical.npz", self.root / "vectors.npz", self.root / "predictions.jsonl"
        save_bundle(physical, self.bundle["values"], self.bundle["observed"], self.bundle["patches"], self.bundle["rows"], self.bundle["names"].tolist())
        embeddings.save(vectors.as_posix(), self.archive)
        report = output.with_name("predictions.report.json")
        write_rows(output, [{"id": "retained"}])
        write_json(report, {"retained": True})
        before = output.read_bytes(), report.read_bytes()
        args = SimpleNamespace(command="predict", features=physical.as_posix(), embeddings=vectors.as_posix(), output=output.as_posix(), model=directory.as_posix(), split="test", device="cpu", reference_domain=None, explain=False)
        files = [directory / "model.json", directory / "parameters.pt", directory / next(iter(metadata["profiles"].values()))]
        for path in files:
            original = path.read_bytes()
            def changing(*arguments, **options):
                values = logits(*arguments, **options)
                path.write_bytes(original + b" ")
                return values
            with self.subTest(file=path.name), patch("deep.arguments", return_value=args), patch("engine.learning.logits", side_effect=changing):
                try:
                    with self.assertRaisesRegex(SystemExit, "changed"):
                        deep.main()
                    self.assertEqual((output.read_bytes(), report.read_bytes()), before)
                finally:
                    path.write_bytes(original)
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_checkpoint_detects_weights_changed_during_loading(self) -> None:
        directory = self.root / "changing"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        original = torch.load
        path = directory / "parameters.pt"
        def changing(source, **options):
            state = original(source, **options)
            with path.open("ab") as stream:
                stream.write(b"changed")
            return state
        with patch("engine.learning.torch.load", side_effect=changing):
            with self.assertRaisesRegex(ValueError, "changed while loading"):
                predict(self.bundle, self.archive, directory.as_posix(), device="cpu")

    def test_explanation_differences_promote_finite_float32_risks(self) -> None:
        directory = self.root / "differences"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        count = sum(row["split"] == "test" for row in self.bundle["rows"])
        maximum = np.float32(3e38)
        risks = [np.full(count, value, dtype=np.float32) for value in (maximum, -maximum, -maximum, -maximum, -maximum, -maximum)]
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", RuntimeWarning)
            with patch("engine.learning.logits", side_effect=risks):
                rows = predict(self.bundle, self.archive, directory.as_posix(), device="cpu", explain=True)
        self.assertFalse(recorded)
        for row in rows:
            self.assertEqual(row["potential_risk_delta"], 2 * float(maximum))
            self.assertEqual(row["query_readout_delta"], 2 * float(maximum))
            self.assertEqual(row["pair_readout_delta"], 2 * float(maximum))
            self.assertEqual(row["pair_readout_interaction"], 2 * float(maximum))

    def test_inference_rejects_nonfinite_or_misaligned_batch_outputs(self) -> None:
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config)
        packet = {"features": {name: np.zeros((2, 4), dtype=np.float32) for name in embeddings.STREAMS}, "observed": np.ones((2, 4), dtype=bool), "ranks": np.zeros((2, 3), dtype=np.float32), "graph": np.zeros((2, 3, 3), dtype=np.float32), "trace_observed": np.zeros((2, 3), dtype=bool)}
        for risk in (None, [0., 1.], torch.tensor(0.), torch.zeros(2, 1), torch.zeros(1), torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.long), torch.tensor([0., float("nan")]), torch.tensor([0., float("inf")])):
            with self.subTest(risk=risk):
                with patch.object(model, "forward", return_value={"logit": risk}):
                    with self.assertRaisesRegex(ValueError, "inference"):
                        logits(model, packet, [0, 1], "cpu", 2)
        for size in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "batch size"):
                logits(model, packet, [0, 1], "cpu", size)
        np.testing.assert_array_equal(logits(model, packet, [], "cpu", 2), np.empty(0))

    def test_inference_diagnostics_reject_missing_or_invalid_batch_values(self) -> None:
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config)
        packet = {"features": {name: np.zeros((2, 4), dtype=np.float32) for name in embeddings.STREAMS}, "observed": np.ones((2, 4), dtype=bool), "ranks": np.zeros((2, 3), dtype=np.float32), "graph": np.zeros((2, 3, 3), dtype=np.float32), "trace_observed": np.zeros((2, 3), dtype=bool)}
        for name, value in (("attention_shift_tv", torch.tensor([0., 1.1])), ("attention_contrast_rms", torch.tensor([-1., 0.])), ("attention_shift_tv", torch.tensor([float("nan"), 0.])), ("attention_shift_tv", torch.zeros(1)), ("attention_shift_tv", [0., 0.]), ("pair_relation_fraction", torch.tensor([0., 1.1])), ("pair_contrast_rms", torch.tensor([-1., 0.])), ("pair_attention_shift_tv", torch.tensor([float("nan"), 0.]))):
            diagnostics = {"retained": "value"}
            with patch.object(model, "forward", return_value={"logit": torch.zeros(2), name: value}):
                with self.assertRaisesRegex(ValueError, "diagnostics"):
                    logits(model, packet, [0, 1], "cpu", 2, diagnostics)
            self.assertEqual(diagnostics, {"retained": "value"})
        outputs = [{"logit": torch.zeros(1), "attention_shift_tv": torch.zeros(1)}, {"logit": torch.zeros(1)}]
        with patch.object(model, "forward", side_effect=outputs):
            with self.assertRaisesRegex(ValueError, "every selected sample"):
                logits(model, packet, [0, 1], "cpu", 1, {})

    def test_scoring_cannot_silently_drop_samples(self) -> None:
        for risks in (np.zeros(1), np.zeros(3), np.zeros((2, 1)), np.array([0., np.nan]), np.array([0., np.inf]), np.ones(2, dtype=bool), np.array([0j, 1j])):
            with self.subTest(risks=risks):
                with self.assertRaisesRegex(ValueError, "one finite risk"):
                    scored(self.bundle["rows"], [0, 1], risks)
        rows = scored(self.bundle["rows"], [1, 0], np.array([0.1, -0.1]))
        self.assertEqual([row["id"] for row in rows], [self.bundle["rows"][1]["id"], self.bundle["rows"][0]["id"]])

    def test_standardizer_rejects_malformed_stored_vectors(self) -> None:
        packet = {"features": {"bert": np.ones((2, 2), dtype=np.float32)}, "observed": np.ones((2, 1), dtype=bool)}
        for state in ([], {}, {"bert": []}, {"bert": {"center": [0., 0.]}}, {"bert": {"center": ["0", "0"], "scale": [1., 1.]}}, {"bert": {"center": [False, False], "scale": [1., 1.]}}, {"bert": {"center": [0., 0.], "scale": [1., 0.]}}):
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, "standardizer"):
                    standardize(packet, [], state)

    def test_potential_rejects_nonsquare_matrices_and_numeric_masks(self) -> None:
        values, mask, graph = torch.zeros(2, 2, 7, 7), torch.ones(2, 7, dtype=torch.bool), torch.zeros(2, 3, 3)
        for mode in ("coupled", "uniform", "broadcast"):
            for logits_value, mask_value, graph_value in ((values[..., :6], mask, graph), (values[:, 0], mask, graph), (values, mask.float(), graph), (values.long(), mask, graph), (values, mask, graph.double()), (values, mask, graph[:, :, :2]), (values, mask, torch.zeros(2, 0, 0))):
                with self.subTest(mode=mode):
                    with self.assertRaises(ValueError):
                        potential(logits_value, mask_value, graph_value, mode)
        for dimensions, traces in (({"bert": True}, 3), ({"bert": 4}, True), ({"bert": 4}, 3.5)):
            with self.assertRaises(ValueError):
                ResidualAttention(dimensions, traces, self.config)

    def test_relation_graph_reconstructs_the_copula_quadratic_form(self) -> None:
        training = subset(self.bundle, indices(self.bundle, "train", "source_alpha"))
        query = subset(self.bundle, indices(self.bundle, "validation", "source_alpha"))
        profile = DomainProfile.fit(training, "source_alpha", self.profile)
        ranks, graph, mask = relation(profile, query)
        values = profile.transform(query)
        expected = score(values, profile.reference) + np.linalg.slogdet(profile.reference)[1]
        np.testing.assert_allclose(graph.sum((1, 2)), expected, rtol=1e-5, atol=1e-4)
        self.assertTrue(np.isfinite(ranks).all() and mask.any())
        with self.assertRaisesRegex(ValueError, "overlaps"):
            relation(profile, training)

    def test_potential_changes_attention_and_receives_training_gradients(self) -> None:
        torch.manual_seed(42)
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config)
        features = {name: torch.randn(5, 4) for name in embeddings.STREAMS}
        observed = torch.ones(5, 4, dtype=torch.bool)
        ranks, graph, trace_mask = torch.randn(5, 3), torch.randn(5, 3, 3), torch.ones(5, 3, dtype=torch.bool)
        graph = graph + graph.transpose(-1, -2)
        coupled = model(features, observed, ranks, graph, trace_mask)["logit"]
        model.config = replace(self.config, mode="unbiased")
        unbiased = model(features, observed, ranks, graph, trace_mask)["logit"]
        self.assertGreater(float((coupled - unbiased).abs().max().detach()), 1e-6)
        coupled.square().mean().backward()
        self.assertGreater(float(model.blocks[0].strength.grad.abs()), 0)

    def test_missing_streams_and_trace_values_cannot_change_predictions(self) -> None:
        torch.manual_seed(42)
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config).eval()
        features = {name: torch.randn(5, 4) for name in embeddings.STREAMS}
        observed = torch.ones(5, 4, dtype=torch.bool)
        observed[:, 0] = False
        ranks, graph, mask = torch.randn(5, 3), torch.randn(5, 3, 3), torch.ones(5, 3, dtype=torch.bool)
        mask[:, 0] = False
        first = model(features, observed, ranks, graph, mask)["logit"]
        features["bert"] = torch.randn(5, 4) * 100
        ranks[:, 0], graph[:, 0, :], graph[:, :, 0] = 1000, 1000, 1000
        second = model(features, observed, ranks, graph, mask)["logit"]
        torch.testing.assert_close(first, second)

    def test_masked_nonfinite_inputs_are_neutral_in_every_neural_mode(self) -> None:
        features = {name: torch.randn(2, 4) for name in embeddings.STREAMS}
        observed = torch.tensor([[False, True, True, True], [True, False, True, False]])
        ranks, graph = torch.randn(2, 4), torch.randn(2, 4, 4)
        graph = graph + graph.transpose(-1, -2)
        mask = torch.tensor([[False, True, True, True], [False, False, False, False]])
        pairs = mask[:, :, None] & mask[:, None, :]
        for mode in ("coupled", "unbiased", "independent", "deep", "concat", "uniform", "broadcast", "diagonal", "shuffled", "summary", "interaction", "exchange"):
            model = ResidualAttention({name: 4 for name in features}, 4, replace(self.config, mode=mode)).eval()
            expected = model(features, observed, ranks, graph, mask, explain=True)
            for value in (float("nan"), float("inf"), -float("inf")):
                changed = {name: values.masked_fill(~observed[:, column, None], value) for column, (name, values) in enumerate(features.items())}
                damaged_ranks = torch.full_like(ranks, value) if mode == "deep" else ranks.masked_fill(~mask, value)
                damaged_graph = torch.full_like(graph, value) if mode == "deep" else graph.masked_fill(~pairs, value)
                actual = model(changed, observed, damaged_ranks, damaged_graph, mask, explain=True)
                for name in expected:
                    with self.subTest(mode=mode, value=value, output=name):
                        self.assertTrue(torch.isfinite(actual[name]).all())
                        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    def test_masked_nonfinite_features_keep_training_gradients_finite(self) -> None:
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 4, self.config)
        observed = torch.tensor([[False, True, True, True], [False, True, True, True]])
        features = {name: torch.randn(2, 4).requires_grad_() for name in embeddings.STREAMS}
        features["bert"] = torch.full((2, 4), float("nan"), requires_grad=True)
        mask = torch.ones(2, 4, dtype=torch.bool)
        graph = torch.eye(4)[None].expand(2, -1, -1)
        model(features, observed, torch.zeros(2, 4), graph, mask)["logit"].square().mean().backward()
        self.assertTrue(all(value.grad is None or torch.isfinite(value.grad).all() for value in model.parameters()))
        torch.testing.assert_close(features["bert"].grad, torch.zeros_like(features["bert"]))

    def test_attention_helpers_ignore_masked_nonfinite_queries_and_relations(self) -> None:
        values = torch.randn(1, 2, 7, 7)
        observed = torch.tensor([[True, False, True, False, True, True, True]])
        graph = torch.randn(1, 4, 4)
        graph = graph + graph.transpose(-1, -2)
        damaged = values.masked_fill(~(observed[:, None, :, None] & observed[:, None, None, :]), float("nan"))
        trace_mask = observed[:, 3:]
        changed = graph.masked_fill(~(trace_mask[:, :, None] & trace_mask[:, None, :]), float("nan"))
        torch.testing.assert_close(contrast(damaged, observed), contrast(values, observed))
        for mode in ("coupled", "uniform", "broadcast", "diagonal", "shuffled", "summary"):
            torch.testing.assert_close(potential(damaged, observed, changed, mode), potential(values, observed, graph, mode))
        for arguments in ((None, observed, graph), (values, None, graph), (values, observed, None)):
            with self.assertRaises(ValueError):
                potential(*arguments, "coupled")
        for tensor, mask in ((None, observed), (values, None), (values.long(), observed)):
            with self.assertRaises(ValueError):
                contrast(tensor, mask)

    def test_content_queries_select_different_reference_interactions(self) -> None:
        logits = torch.zeros(1, 2, 7, 7, requires_grad=True)
        with torch.no_grad():
            logits[:, :, 0, 3] = 4
            logits[:, :, 1, 4] = 4
        relation = torch.tensor([[[0.1, 0.4, -0.2, 0.0], [0.4, -0.1, 0.0, -0.2], [-0.2, 0.0, 0.1, 0.3], [0.0, -0.2, 0.3, -0.1]]])
        observed = torch.ones(1, 7, dtype=torch.bool)
        result = potential(logits, observed, relation, "coupled")
        self.assertGreater(float((result[:, :, 0, 3:] - result[:, :, 1, 3:]).abs().max().detach()), 0.1)
        self.assertGreater(float(result[:, :, :3, :3].abs().max().detach()), 0.1)
        result[:, :, 0, 1].sum().backward()
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_reference_transport_is_bounded_and_missing_anchors_are_neutral(self) -> None:
        torch.manual_seed(52)
        graph = torch.randn(3, 4, 4)
        graph = (graph + graph.transpose(-1, -2)) / 2
        graph = graph / (1 + torch.linalg.matrix_norm(graph, keepdim=True))
        observed = torch.ones(3, 7, dtype=torch.bool)
        observed[0, 3:] = False
        observed[1, 4] = False
        values = torch.randn(3, 2, 7, 7)
        for mode in ("coupled", "diagonal", "shuffled"):
            bias = potential(values, observed, graph, mode)
            self.assertTrue(torch.isfinite(bias).all())
            self.assertLess(float(bias.abs().max()), 1)
            self.assertTrue(torch.all(bias[0] == 0))
            damaged = graph.clone()
            damaged[1, 1, :], damaged[1, :, 1] = 999, 999
            torch.testing.assert_close(bias, potential(values, observed, damaged, mode))

    def test_pair_structure_survives_equal_scalar_and_row_summaries(self) -> None:
        cycle = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]], dtype=torch.float64)
        graphs = []
        for sign in (-1, 1):
            covariance = torch.linalg.inv(torch.eye(4, dtype=torch.float64) + sign * 0.2 * cycle)
            scale = covariance.diagonal().sqrt()
            reference = covariance / (scale[:, None] * scale[None, :])
            graphs.append(torch.eye(4, dtype=torch.float64) - torch.linalg.inv(reference))
        first, second = graphs
        torch.testing.assert_close(first.sum(), second.sum())
        torch.testing.assert_close(first.sum(-1), second.sum(-1))
        torch.testing.assert_close(first.diagonal(), second.diagonal())
        torch.testing.assert_close(first.norm(), second.norm())
        graph = torch.stack(graphs)
        graph = graph / (1 + torch.linalg.matrix_norm(graph, keepdim=True))
        logits = torch.zeros(2, 1, 6, 6, dtype=torch.float64)
        logits[:, :, 0, 2], logits[:, :, 1, 3] = 8, 8
        observed = torch.ones(2, 6, dtype=torch.bool)
        lifted = potential(logits, observed, graph, "coupled")
        broadcast = potential(logits, observed, graph, "broadcast")
        self.assertGreater(float((lifted[0, :, :2, :2] - lifted[1, :, :2, :2]).abs().max()), 0.1)
        torch.testing.assert_close(broadcast[0, :, :2], broadcast[1, :, :2])
        uniform = potential(logits, observed, graph, "uniform")
        torch.testing.assert_close(uniform[0, :, :2], uniform[1, :, :2])
        reconstructed = potential(logits, observed, graph, "summary")
        torch.testing.assert_close(reconstructed[0], reconstructed[1])

    def test_frozen_rank_reference_and_pair_matrix_match_the_paper_equations(self) -> None:
        from scipy.special import ndtri
        from engine.copula import Marginals
        bundle, _ = self.source_data(("train", "validation", "test"))
        domain = bundle["rows"][0]["domain"]
        fitting = subset(bundle, indices(bundle, "train", domain))
        query = subset(bundle, indices(bundle, "test", domain))
        profile = DomainProfile.fit(fitting, domain, self.profile)
        columns = np.asarray(profile.columns)
        reference = profile.reference.copy()
        marginals = profile.marginals.sorted_values.copy()
        query["values"][0, columns[0]] = marginals[len(marginals) // 2, 0]
        query["observed"][0, columns[-1]] = False
        clean = np.where(query["observed"][:, columns], query["values"][:, columns], profile.medians)
        count = len(marginals)
        ranks = np.column_stack([ndtri(np.clip((np.searchsorted(marginals[:, index], clean[:, index], side="left") + np.searchsorted(marginals[:, index], clean[:, index], side="right")) / (2 * count), .5 / count, 1 - .5 / count)) for index in range(len(columns))])
        reference_ranks = profile.marginals.transform(fitting["values"][:, columns])
        expected_reference = (1 - self.profile.shrinkage) * np.corrcoef(reference_ranks, rowvar=False) + self.profile.shrinkage * np.eye(len(columns))
        np.testing.assert_allclose(reference, expected_reference, rtol=1e-10, atol=1e-10)
        mask = query["observed"][:, columns]
        ranks[~mask] = 0
        operator = np.eye(len(columns)) - np.linalg.solve(reference, np.eye(len(columns)))
        expected = operator[None] * ranks[:, :, None] * ranks[:, None, :]
        with patch.object(Marginals, "fit", side_effect=AssertionError("Queries must not refit marginals")):
            actual_ranks, actual_graph, observed = relation(profile, query)
        np.testing.assert_allclose(actual_ranks[:, columns], ranks, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(actual_graph[:, columns[:, None], columns[None, :]], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(actual_graph.sum((1, 2)), np.einsum("bi,ij,bj->b", ranks, operator, ranks), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(observed[:, columns], mask)
        np.testing.assert_array_equal(profile.reference, reference)
        np.testing.assert_array_equal(profile.marginals.sorted_values, marginals)
        for row in query["rows"]:
            row["label"] = 1 - row["label"]
        np.testing.assert_array_equal(relation(profile, query)[1], actual_graph)

    def test_bounded_relation_preserves_ordinary_values_zero_gradients_and_large_doubles(self) -> None:
        from engine.neural import bounded_relation
        torch.manual_seed(3047)
        values = (torch.randn(2, 4, 4, dtype=torch.float64) / 10).requires_grad_(True)
        expected = values / (1 + torch.linalg.matrix_norm(values, keepdim=True))
        actual = bounded_relation(values)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        first, = torch.autograd.grad(actual.sum(), values, retain_graph=True)
        second, = torch.autograd.grad(expected.sum(), values)
        torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-12)
        zero = torch.zeros(1, 4, 4, requires_grad=True)
        bounded_relation(zero).sum().backward()
        torch.testing.assert_close(zero.grad, torch.ones_like(zero), rtol=0, atol=0)
        huge = torch.full((1, 4, 4), 1e300, dtype=torch.float64, requires_grad=True)
        result = bounded_relation(huge)
        torch.testing.assert_close(result, torch.full_like(huge, .25), rtol=1e-14, atol=1e-14)
        result.sum().backward()
        self.assertTrue(torch.isfinite(huge.grad).all())
        for invalid in (None, values[0], values[:, :, :3], values.detach().bool(), torch.full_like(values, torch.inf)):
            with self.subTest(value_type=type(invalid).__name__), self.assertRaises(ValueError):
                bounded_relation(invalid)

    def test_missing_trace_marginalization_removes_phantom_pair_and_preserves_real_pair(self) -> None:
        from engine.learning import observed_pairs
        from scipy.stats import multivariate_normal
        ranks = np.asarray([[.7, 1.1, 0.], [.7, 1.1, 900.], [.7, 1.1, .8], [0., 1.1, 0.], [0., 0., 0.]])
        observed = np.asarray([[True, True, False], [True, True, False], [True, True, True], [False, True, False], [False, False, False]])
        for correlation in (0., .25):
            with self.subTest(correlation=correlation):
                reference = np.asarray([[1., correlation, .5], [correlation, 1., .5], [.5, .5, 1.]])
                legacy = (np.eye(3) - np.linalg.inv(reference))[None] * ranks[:, :, None] * ranks[:, None, :]
                corrected = observed_pairs(reference, ranks, observed)
                self.assertEqual(corrected[0, 0, 1] == 0., correlation == 0.)
                self.assertEqual(abs(legacy[0, 0, 1]) < 1e-12, correlation == .25)
                np.testing.assert_array_equal(corrected[0], corrected[1])
                np.testing.assert_allclose(corrected[2], legacy[2], atol=1e-14)
                np.testing.assert_array_equal(corrected[3:], 0.)
                np.testing.assert_array_equal(corrected[0, 2], 0.)
                np.testing.assert_array_equal(corrected[0, :, 2], 0.)
                marginal = reference[:2, :2]
                selected = ranks[0, :2]
                independent = multivariate_normal.logpdf(selected, cov=np.eye(2))
                joint = multivariate_normal.logpdf(selected, cov=marginal)
                self.assertAlmostEqual(corrected[0].sum() - np.linalg.slogdet(marginal)[1], 2 * (joint - independent))

    def test_observed_precision_train_predict_and_experiment_reuse_policy(self) -> None:
        import deep
        from engine.evidence import transmission
        from engine.learning import checkpoint
        bundle, archive = self.source_data(("train", "validation", "test"))
        domain = bundle["rows"][0]["domain"]
        query = indices(bundle, "test", domain)
        bundle["observed"][query[0], 2] = False
        bundle["observed"][query[1], 1:] = False
        packet, profiles = prepare(bundle, archive, self.profile, 2, reference_precision="observed")
        expected_ranks, expected_graph, expected_mask = relation(profiles[domain], subset(bundle, query), "observed")
        np.testing.assert_array_equal(packet["graph"][query], expected_graph)
        np.testing.assert_array_equal(packet["ranks"][query], expected_ranks)
        np.testing.assert_array_equal(packet["trace_observed"][query], expected_mask)
        np.testing.assert_array_equal(expected_graph[1], 0.)
        directory = self.root / "observed"
        config = replace(self.config, epochs=1, reference_precision="observed")
        fit(bundle, archive, directory.as_posix(), config, self.profile, "cpu")
        metadata = read_json(directory / "model.json")
        self.assertEqual(checkpoint(metadata), config)
        self.assertTrue(metadata["relation_operator"].endswith("-observed"))
        metadata["config"]["reference_precision"] = "joint"
        with self.assertRaisesRegex(ValueError, "relation operator"):
            checkpoint(metadata)
        with patch("engine.learning.relation", wraps=relation) as reader:
            rows = predict(bundle, archive, directory.as_posix(), device="cpu", explain=True)
        self.assertTrue(reader.called and all(call.args[-1] == "observed" for call in reader.call_args_list))
        self.assertTrue(all(row["reference_precision"] == "observed" and np.isfinite(row["fusion_risk"]) for row in rows))
        unlabeled = [{key: value for key, value in row.items() if key != "label"} for row in rows]
        self.assertEqual(transmission(unlabeled, repeats=20)["reference_precision"], "observed")
        args = ["deep.py", "experiment", "./data/physical.npz", "./data/vectors.npz", "--dataset", "weibo", "--reference-precision", "Observed", "--dry-run"]
        with patch.object(sys, "argv", args):
            plan = deep.run_experiment(deep.arguments())
        self.assertEqual(plan["seeds"], [42, 52, 3047, 3407])
        for command in plan["commands"]:
            position = command["train"].index("--reference-precision")
            self.assertEqual(command["train"][position + 1], "observed")

    def test_large_finite_pair_relations_reach_decisions_gradients_and_reload(self) -> None:
        torch.manual_seed(42)
        config = replace(self.config, layers=1, dropout=0.)
        dimensions = {name: 4 for name in embeddings.STREAMS}
        model = ResidualAttention(dimensions, 4, config).eval()
        with torch.no_grad():
            model.identities.mul_(10)
        hidden = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]])
        graph = (torch.stack((hidden, -hidden)) * 1e30).requires_grad_(True)
        inputs = dict(features={name: torch.randn(1, 4).repeat(2, 1) for name in dimensions}, observed=torch.ones(2, 4, dtype=torch.bool), ranks=torch.zeros(2, 4), trace_observed=torch.ones(2, 4, dtype=torch.bool))
        relations, nodes = [], []
        relation_hook = model.blocks[0].register_forward_pre_hook(lambda module, args: relations.append(args[2].detach().clone()))
        node_hook = model.trace_projection.register_forward_pre_hook(lambda module, args: nodes.append(args[0].detach().clone()))
        full = model(**inputs, graph=graph)["logit"]
        relation_hook.remove()
        node_hook.remove()
        exact = graph.detach().double()
        exact = (exact / (1 + torch.linalg.matrix_norm(exact, keepdim=True))).float()
        torch.testing.assert_close(relations[0], exact, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(nodes[0][0], nodes[0][1], rtol=0, atol=0)
        self.assertGreater(float((full[0] - full[1]).abs().detach()), 1e-6)
        model.config = replace(config, mode="summary")
        summarized = model(**inputs, graph=graph)["logit"]
        torch.testing.assert_close(summarized[0], summarized[1], rtol=0, atol=0)
        model.config = config
        with torch.no_grad():
            model.classifier[-1].bias.sub_(full.mean())
        decision = model(**inputs, graph=graph)["logit"]
        self.assertEqual(int((decision >= 0).sum()), 1)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**inputs, graph=graph)["logit"], torch.tensor([1., 0.]))
        loss.backward()
        for gradient in (graph.grad, model.blocks[0].strength.grad, model.blocks[0].qkv.weight.grad, model.classifier[-1].weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        optimizer.step()
        model.eval()
        expected = model(**inputs, graph=graph.detach())["logit"].detach()
        path = self.root / "pair.pt"
        torch.save(model.state_dict(), path)
        restored = ResidualAttention(dimensions, 4, config).eval()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        torch.testing.assert_close(restored(**inputs, graph=graph.detach())["logit"], expected, rtol=0, atol=0)

    def test_summary_reconstruction_preserves_summaries_and_is_orthogonal(self) -> None:
        torch.manual_seed(42)
        original = torch.randn(3, 6, 6, dtype=torch.float64, requires_grad=True)
        relation = (original + original.transpose(-1, -2)) / 2
        mask = torch.tensor([[True] * 6, [True, False, True, True, False, True], [False] * 6])
        pairs = mask[:, :, None] & mask[:, None, :]
        values = relation.masked_fill(~pairs, 0)
        reconstructed = summarize(relation, mask)
        torch.testing.assert_close(reconstructed.diagonal(dim1=-2, dim2=-1), values.diagonal(dim1=-2, dim2=-1))
        torch.testing.assert_close(reconstructed.sum(-1), values.sum(-1))
        torch.testing.assert_close(reconstructed, reconstructed.transpose(-1, -2))
        torch.testing.assert_close(summarize(reconstructed, mask), reconstructed)
        remainder = values - reconstructed
        torch.testing.assert_close((reconstructed * remainder).sum((1, 2)), torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertTrue(torch.all(reconstructed.norm(dim=(-2, -1)) <= values.norm(dim=(-2, -1)) + 1e-12))
        self.assertTrue(torch.all(reconstructed[~pairs] == 0))
        reconstructed.square().sum().backward()
        self.assertTrue(torch.isfinite(original.grad).all())

    def test_summary_reconstruction_handles_small_support_and_masked_garbage(self) -> None:
        values = torch.randn(4, 5, 5, dtype=torch.float64)
        values = (values + values.transpose(-1, -2)) / 2
        mask = torch.arange(5)[None] < torch.arange(4)[:, None]
        pairs = mask[:, :, None] & mask[:, None, :]
        expected = values.masked_fill(~pairs, 0)
        damaged = values.masked_fill(~pairs, float("nan"))
        torch.testing.assert_close(summarize(damaged, mask), expected, atol=1e-12, rtol=0)

    def test_summary_reconstruction_rejects_invalid_active_relations(self) -> None:
        graph, mask = torch.eye(4)[None], torch.ones(1, 4, dtype=torch.bool)
        for relation, observed in ((graph[:, :, :3], mask), (graph, mask.float()), (graph.long(), mask), (None, mask), (graph, None)):
            with self.assertRaises(ValueError):
                summarize(relation, observed)
        for value in (float("nan"), float("inf"), 1.0):
            damaged = graph.clone()
            damaged[0, 0, 1] = value
            with self.assertRaisesRegex(ValueError, "finite symmetric"):
                summarize(damaged, mask)

    def test_summary_reconstruction_rejects_overflow_in_finite_inputs(self) -> None:
        graph = torch.full((1, 6, 6), torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError, "overflowed"):
            summarize(graph, torch.ones(1, 6, dtype=torch.bool))

    def test_summary_cli_and_experiment_metadata_share_the_same_controls(self) -> None:
        import deep
        from engine.package import configuration
        for command in ("train", "experiment"):
            for mode in ("summary", "conditional", "mass", "interaction", "exchange"):
                with self.subTest(command=command, mode=mode), patch.object(sys, "argv", ["deep.py", command, "./physical.npz", "./deep.npz", "--dataset", "weibo", "--mode", mode.capitalize()]):
                    self.assertEqual(deep.arguments().mode, mode)
        extension = configuration("builtin:experiment")["neural_extension"]
        self.assertTrue({"summary", "conditional", "mass", "interaction"}.issubset(extension["modes"]))
        self.assertEqual(extension["core_comparisons"]["pair_information"], ["summary", "coupled"])
        self.assertEqual(extension["core_comparisons"]["content_readout"], ["uniform", "coupled"])
        self.assertEqual(extension["core_comparisons"]["pair_selection_and_mass"], ["summary", "conditional", "mass", "coupled"])
        self.assertEqual(extension["core_comparisons"]["pair_query_interaction"], ["summary", "interaction", "coupled"])
        self.assertEqual(extension["core_comparisons"]["fixed_key_totals"], ["summary", "exchange"])

    def test_exchange_is_the_two_row_quadratic_step_at_fixed_key_totals(self) -> None:
        selected = torch.ones(1, 3, dtype=torch.bool)
        summary = torch.tensor([[[[.7, .2, .1], [.1, .2, .7], [.5, .3, .2]]]], dtype=torch.float64)
        bias = torch.tensor([[[[.8, .3, -.2], [-.8, -.3, .2], [0., 0., 0.]]]], dtype=summary.dtype)
        tilted = (summary.log() + bias).softmax(-1)
        self.assertGreater(float((tilted - summary).sum(-2).abs().max()), .01)
        actual = exchange(summary, bias, selected, 2)
        p, q = summary[0, 0, :2]
        difference = bias[0, 0, 0] - bias[0, 0, 1]
        # Solve the constrained quadratic independently of the closed form.
        system = torch.ones(4, 4, dtype=summary.dtype)
        system[:3, :3] = torch.diag(1 / p + 1 / q)
        system[3, 3] = 0
        solution = torch.linalg.solve(system, torch.cat((difference, difference.new_zeros(1))))
        step = solution[:3] / (1 + (difference - solution[3]).abs().max())
        torch.testing.assert_close(actual[0, 0, 0], p + step)
        torch.testing.assert_close(actual[0, 0, 1], q - step)
        torch.testing.assert_close(actual.sum(-2), summary.sum(-2))
        torch.testing.assert_close(actual.sum(-1), summary.sum(-1))
        self.assertGreater(float(((actual - summary) * bias).sum()), 0.)

    def test_contracted_exchange_resolves_small_pairs_before_subtracting_scores(self) -> None:
        from engine.neural import anchors, differences
        generator = torch.Generator().manual_seed(52)
        logits = torch.randn(1, 2, 7, 7, generator=generator)
        mask = torch.ones(1, 7, dtype=torch.bool)
        cycle = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]])
        graph = (.4 * torch.eye(4) + 1e-10 * cycle)[None]
        summary = summarize(graph, mask[:, 3:])
        def dense(dtype):
            full = potential(logits.to(dtype), mask, graph.to(dtype), "coupled")
            base = potential(logits.to(dtype), mask, summary.to(dtype), "coupled")
            delta = full - base
            rows = delta[:, :, :1] - delta[:, :, 1:3]
            return rows - rows[:, :, :, :1]
        direct = differences(anchors(logits, mask, 3, False), graph - summary, 3)
        target = dense(torch.float64)
        self.assertGreater(float(target.abs().max()), 1e-12)
        self.assertEqual(float(dense(torch.float32).abs().max()), 0.)
        torch.testing.assert_close(direct.double(), target, rtol=1e-5, atol=2e-16)

    def test_exchange_matches_dense_scores_and_gradients_with_missing_anchors(self) -> None:
        from engine.neural import anchors, differences
        generator = torch.Generator().manual_seed(3047)
        logits = torch.randn(3, 2, 8, 8, generator=generator, dtype=torch.float64, requires_grad=True)
        mask = torch.ones(3, 8, dtype=torch.bool)
        mask[0, 1] = False
        mask[1, -2:] = False
        mask[2, 3:] = False
        raw = torch.randn(3, 5, 5, generator=generator, dtype=logits.dtype, requires_grad=True)
        graph = raw + raw.transpose(-1, -2)
        summary = summarize(graph, mask[:, 3:])
        for unit in (True, False):
            full = potential(logits, mask, graph, "coupled", unit)
            reduced = potential(logits, mask, summary, "coupled", unit)
            direct = differences(anchors(logits, mask, 3, unit), graph - summary, 3)
            for field in (True, False):
                selected = mask.clone()
                if field:
                    selected[:, 3:] = False
                base = (logits + reduced).masked_fill(~selected[:, None, None, :], -torch.inf).softmax(-1)
                actual = exchange(base, direct, selected, 3)
                expected = exchange(base, full - reduced, selected, 3)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-14)
                torch.testing.assert_close(actual[1:], base[1:], rtol=0, atol=0)
                backward = exchange(base, -direct, selected, 3)
                torch.testing.assert_close((actual + backward) / 2, base, rtol=0, atol=1e-15)
                self.assertTrue(torch.all(backward >= 0))
                gradients = [torch.autograd.grad(value.square().sum(), (logits, raw), retain_graph=True) for value in (actual, expected)]
                torch.testing.assert_close(*gradients, rtol=0, atol=1e-13)

    def test_last_exchange_replays_only_the_final_block_with_opposite_residuals(self) -> None:
        torch.manual_seed(3407)
        features = {name: torch.randn(3, 4, dtype=torch.float64) for name in embeddings.STREAMS}
        raw = torch.randn(3, 5, 5, dtype=torch.float64)
        traces = torch.ones(3, 5, dtype=torch.bool)
        traces[1, 3:] = False
        traces[2] = False
        observed = torch.ones(3, 4, dtype=torch.bool)
        observed[0, 1] = False
        packet = dict(features=features, observed=observed, ranks=raw[:, 0], graph=raw + raw.transpose(-1, -2), trace_observed=traces)
        for field in (True, False):
            config = replace(self.config, layers=3, dropout=.3, field_only=field, unit_coordinates=field)
            model = ResidualAttention({name: 4 for name in features}, 5, config).double().eval()
            layer = model.blocks[-1]
            captured = []
            handle = layer.register_forward_pre_hook(lambda module, args: captured.append(args[:3]))
            try:
                output = model(**packet, explain=True)
            finally:
                handle.remove()
            self.assertEqual(len(captured), 1)
            tokens, available, graph = captured[0]
            summary = summarize(graph, traces)
            # Replay the final block with H, zero and -H from its actual input.
            cases = (("last_exchange_risk", graph), ("last_summary_risk", summary), ("last_reverse_risk", 2 * summary - graph))
            for name, relation in cases:
                state = layer(tokens, available, relation, "exchange")
                expected = model.classifier(state[:, 0]).squeeze(-1)
                torch.testing.assert_close(output[name], expected, rtol=0, atol=1e-13)
                torch.testing.assert_close(output[name][1:], output["last_summary_risk"][1:], rtol=0, atol=0)
            gap = output["last_exchange_risk"][0] - output["last_reverse_risk"][0]
            self.assertGreater(float(gap.abs().detach()), 1e-12)
            plain = model(**packet)
            torch.testing.assert_close(output["logit"], plain["logit"], rtol=0, atol=0)
            self.assertNotIn("last_summary_risk", plain)

    def test_exchange_preserves_support_and_ignores_row_and_key_offsets(self) -> None:
        generator = torch.Generator().manual_seed(3407)
        selected = torch.tensor([[True, False, True, True, True, False], [True, False, False, False, True, True]])
        logits = torch.randn(2, 2, 6, 6, generator=generator, dtype=torch.float64, requires_grad=True)
        summary = logits.masked_fill(~selected[:, None, None, :], -torch.inf).softmax(-1)
        bias = torch.randn(logits.shape, generator=generator, dtype=logits.dtype, requires_grad=True)
        offsets = logits[:, :, :1] + logits[:, :, :, :1]
        actual = exchange(summary, bias, selected, 4)
        torch.testing.assert_close(exchange(summary, offsets, selected, 4), summary)
        torch.testing.assert_close(exchange(summary, bias + offsets, selected, 4), actual)
        torch.testing.assert_close(actual.sum(-2), summary.sum(-2))
        torch.testing.assert_close(actual.sum(-1), summary.sum(-1))
        torch.testing.assert_close(actual[:, :, 4:], summary[:, :, 4:])
        torch.testing.assert_close(actual[1], summary[1])
        self.assertTrue(torch.equal(actual > 0, summary > 0))
        self.assertGreater(float(((actual - summary) * bias).sum().detach()), 0.)
        actual[:, :, 0].square().sum().backward()
        for gradient in (logits.grad, bias.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_exchange_handles_disjoint_and_single_key_support(self) -> None:
        logits = torch.tensor([[[[0., -1000., -1000.], [-1000., 0., -1000.], [0., 0., -1000.]]]], requires_grad=True)
        summary = logits.softmax(-1)
        selected = torch.ones(1, 3, dtype=torch.bool)
        bias = torch.arange(9, dtype=logits.dtype).reshape_as(logits).square().requires_grad_()
        updated = exchange(summary, bias, selected, 3)
        torch.testing.assert_close(updated, summary, atol=0, rtol=0)
        updated.square().sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and torch.isfinite(bias.grad).all())

    def test_exchange_changes_the_class_logit_at_fixed_node_summaries(self) -> None:
        torch.manual_seed(52)
        graph = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]])
        features = {name: torch.randn(1, 4).expand(2, -1) for name in embeddings.STREAMS}
        inputs = dict(features=features, observed=torch.ones(2, 4, dtype=torch.bool), ranks=torch.ones(2, 4),
                      graph=torch.stack((graph, -graph)), trace_observed=torch.ones(2, 4, dtype=torch.bool))
        for field in (False, True):
            config = replace(self.config, mode="exchange", field_only=field)
            model = ResidualAttention({name: 4 for name in features}, 4, config).double().eval()
            packet = {key: value.double() if torch.is_tensor(value) and value.is_floating_point() else value for key, value in inputs.items()}
            packet["features"] = {name: value.double() for name, value in features.items()}
            result = model(**packet, explain=True)
            torch.testing.assert_close(result["logit"], model(**packet)["logit"])
            self.assertTrue(torch.all(result["pair_value_transport_rms"] > 0))
            self.assertGreater(float(result["logit"].diff().abs().detach().item()), 1e-10)
            result["logit"].diff().backward()
            self.assertGreater(float(model.blocks[0].strength.grad.abs()), 0.)
            model.config = replace(config, mode="summary")
            control = model(**packet)["logit"]
            torch.testing.assert_close(control[0], control[1], atol=1e-14, rtol=0)

    def test_legal_copula_pair_residual_can_only_change_shared_content_preferences(self) -> None:
        cycle = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]], dtype=torch.float64)
        identity = torch.eye(4, dtype=cycle.dtype)
        covariance = torch.linalg.inv(identity - .3 * cycle)
        scale = covariance.diagonal().sqrt()
        correlation = covariance / (scale[:, None] * scale[None, :])
        raw = identity - torch.linalg.inv(correlation)
        graph = (raw / (1 + raw.norm()))[None]
        observed = torch.ones(1, 6, dtype=torch.bool)
        base = torch.zeros(1, 1, 6, 6, dtype=cycle.dtype)
        base[0, 0, :2, 2:] = torch.tensor([.55, .25, .15, .05], dtype=cycle.dtype).log()
        base[0, 0, 1, 0] = 1.
        summary, full, interaction = ((base + potential(base, observed, graph, mode)).softmax(-1) for mode in ("summary", "coupled", "interaction"))
        values = torch.arange(6, dtype=cycle.dtype)[:, None]
        self.assertGreater(float((full[:, :, :2] - summary[:, :, :2]).abs().sum(-1).min()), .005)
        self.assertGreater(float(((full - summary) @ values)[:, :, :2].abs().min()), .002)
        torch.testing.assert_close(interaction[:, :, :2], summary[:, :, :2], atol=1e-12, rtol=0.)
        self.assertGreater(float((interaction[:, :, 2:] - summary[:, :, 2:]).abs().amax()), .01)

    def test_interaction_preserves_cross_query_odds_and_masks_the_shared_reader(self) -> None:
        generator = torch.Generator().manual_seed(3047)
        observed = torch.tensor([[True, True, False, True, True, True, False, True], [True, False, False, True, True, True, True, False], [True, False, False, False, False, False, False, False]])
        raw = torch.randn(3, 5, 5, generator=generator, dtype=torch.float64, requires_grad=True)
        logits = torch.randn(3, 2, 8, 8, generator=generator, dtype=torch.float64, requires_grad=True)
        traces = observed[:, 3:]
        graph = ((raw + raw.transpose(-1, -2)) / 2).masked_fill(~(traces[:, :, None] & traces[:, None, :]), torch.nan)
        for unit in (False, True):
            with self.subTest(unit=unit):
                summary, full, interaction = (potential(logits, observed, graph, mode, unit) for mode in ("summary", "coupled", "interaction"))
                active = observed[:, None, :, None] & observed[:, None, None, :]
                expected = full - (full - summary)[:, :, :3].sum(-2, keepdim=True) / observed[:, :3].sum(-1)[:, None, None, None]
                expected = expected.masked_fill(~active, 0)
                torch.testing.assert_close(interaction, expected, atol=1e-12, rtol=0.)
                torch.testing.assert_close((interaction - summary)[0, :, :2].mean(-2), torch.zeros_like(interaction[0, :, 0]), atol=1e-12, rtol=0.)
                torch.testing.assert_close(interaction[1, :, 0], summary[1, :, 0], atol=1e-12, rtol=0.)
                torch.testing.assert_close(interaction[2], torch.zeros_like(interaction[2]))
                self.assertGreater(float((interaction - summary)[0, :, :2].abs().amax().detach()), .01)
                for keys in (observed[0], observed[0] & (torch.arange(8) < 3)):
                    full_log, interaction_log = ((logits + bias)[0, :, :2, keys].log_softmax(-1) for bias in (full, interaction))
                    full_odds = full_log - full_log[..., :1]
                    interaction_odds = interaction_log - interaction_log[..., :1]
                    torch.testing.assert_close(full_odds[:, 0] - full_odds[:, 1], interaction_odds[:, 0] - interaction_odds[:, 1], atol=1e-12, rtol=0.)
        interaction.square().sum().backward()
        for gradient in (raw.grad, logits.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_same_summary_pair_dispersion_moves_mass_at_equal_mean_bias(self) -> None:
        hidden = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]], dtype=torch.float64)[None]
        observed = torch.ones(1, 6, dtype=torch.bool)
        responsibilities = torch.tensor([.4, .3, .2, .1], dtype=hidden.dtype)
        base = torch.zeros(1, 1, 6, 6, dtype=hidden.dtype)
        base[:, :, :2, 2:] = responsibilities.log()
        reconstructed = summarize(hidden, observed[:, 2:])
        torch.testing.assert_close(reconstructed, torch.zeros_like(hidden))
        bias = potential(base, observed, hidden, "coupled")
        torch.testing.assert_close(bias[0, 0, 0, 0], bias[0, 0, 0, 2:] @ responsibilities)
        self.assertGreater(float(bias[0, 0, 0, 2:].std()), 0.)
        summary, full = base.softmax(-1), (base + bias).softmax(-1)
        conditional = regroup(summary, base + bias, observed, 2)
        mass = regroup(full, base, observed, 2)
        self.assertGreater(float(full[0, 0, 0, 2:].sum()), float(summary[0, 0, 0, 2:].sum()))
        torch.testing.assert_close(conditional[..., 2:].sum(-1), summary[..., 2:].sum(-1))
        torch.testing.assert_close(mass[..., 2:].sum(-1), full[..., 2:].sum(-1))
        self.assertGreater(float((conditional - summary).abs().amax()), 0.)
        values = torch.tensor([[[[0.], [0.], [1.], [1.], [1.], [1.]]]], dtype=hidden.dtype)
        torch.testing.assert_close((conditional @ values)[:, :, :2], (summary @ values)[:, :, :2])
        torch.testing.assert_close((mass @ values)[:, :, :2], (full @ values)[:, :, :2])

    def test_regroup_preserves_local_odds_with_missing_and_underflowed_groups(self) -> None:
        summary = torch.tensor([[[[-1000., -1001., 2., 1.]]], [[[0., 1., 2., 3.]]]], dtype=torch.float64, requires_grad=True)
        full = torch.tensor([[[[1., 2., 3., 1.]]], [[[1., 2., float("nan"), float("nan")]]]], dtype=torch.float64, requires_grad=True)
        selected = torch.tensor([[True, True, True, True], [True, True, False, False]])
        keys = selected[:, None, None, :]
        first = summary.masked_fill(~keys, -torch.inf).softmax(-1)
        second = full.masked_fill(~keys, -torch.inf).softmax(-1)
        conditional, mass = regroup(first, full, selected, 2), regroup(second, summary, selected, 2)
        torch.testing.assert_close(mass[0, 0, 0, 0] / mass[0, 0, 0, 1], torch.exp(torch.tensor(1., dtype=torch.float64)))
        torch.testing.assert_close(conditional[1], second[1])
        torch.testing.assert_close(mass[1], first[1])
        torch.testing.assert_close(conditional[0, ..., :2], torch.zeros_like(conditional[0, ..., :2]))
        selection = ((conditional - first) + (second - mass)) / 2
        allocation = ((mass - first) + (second - conditional)) / 2
        torch.testing.assert_close(selection + allocation, second - first)
        (conditional[..., 0] + mass[..., 1]).sum().backward()
        self.assertTrue(torch.isfinite(full.grad).all() and torch.isfinite(summary.grad).all())
        torch.testing.assert_close(full.grad[1, ..., 2:], torch.zeros_like(full.grad[1, ..., 2:]))

    def test_pair_readout_modes_train_reload_and_reject_mismatched_metadata(self) -> None:
        from engine.learning import checkpoint
        for mode in ("conditional", "mass", "interaction", "exchange"):
            with self.subTest(mode=mode):
                directory = self.root / mode
                configuration = replace(self.config, epochs=1, mode=mode)
                fit(self.bundle, self.archive, directory.as_posix(), configuration, self.profile, "cpu")
                metadata = read_json(directory / "model.json")
                self.assertEqual(checkpoint(metadata), configuration)
                self.assertEqual(metadata["relation_operator"], "pair-" + mode + "-reference-v1")
                metadata["relation_operator"] = "content-conditioned-reference-v2"
                with self.assertRaisesRegex(ValueError, "relation operator"):
                    checkpoint(metadata)
                metadata["version"] = "flawprint-neural-v1"
                with self.assertRaisesRegex(ValueError, "legacy checkpoint"):
                    checkpoint(metadata)
                plain = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
                explained = predict(self.bundle, self.archive, directory.as_posix(), device="cpu", explain=True)
                self.assertTrue(explained and all(row["model_mode"] == mode for row in explained))
                self.assertEqual([row["fusion_risk"] for row in plain], [row["fusion_risk"] for row in explained])
                if mode in ("interaction", "exchange"):
                    self.assertTrue(all(row["relation_operator"] == "pair-" + mode + "-reference-v1" and np.isfinite(row["fusion_risk"]) for row in explained))
                    continue
                shifts = [row["pair_trace_mass_shift"] for row in explained]
                self.assertTrue(all(0 <= shift <= 1 for shift in shifts))
                if mode == "conditional":
                    self.assertLess(max(shifts), 1e-6)
                else:
                    self.assertGreater(max(shifts), 1e-6)

    def test_summary_control_keeps_the_same_input_nodes_and_query_parameters(self) -> None:
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 4, self.config).eval()
        features = {name: torch.randn(2, 4) for name in embeddings.STREAMS}
        observed, mask = torch.ones(2, 4, dtype=torch.bool), torch.ones(2, 4, dtype=torch.bool)
        ranks, graph = torch.randn(2, 4), torch.randn(2, 4, 4)
        graph = graph + graph.transpose(-1, -2)
        seen = []
        hook = model.blocks[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
        try:
            model(features, observed, ranks, graph, mask)
            model.config = replace(self.config, mode="summary")
            result = model(features, observed, ranks, graph, mask)
        finally:
            hook.remove()
        torch.testing.assert_close(seen[0], seen[1], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(result["logit"]).all())

    def test_relation_mismatch_preserves_active_spectrum_and_parameter_budget(self) -> None:
        torch.manual_seed(3047)
        relation = torch.randn(2, 4, 4)
        relation = relation + relation.transpose(-1, -2)
        mask = torch.tensor([[True, True, True, False], [False, True, False, False]])
        relation *= mask[:, :, None] * mask[:, None, :]
        permuted = scramble(relation, mask)
        torch.testing.assert_close(torch.linalg.eigvalsh(relation), torch.linalg.eigvalsh(permuted))
        torch.testing.assert_close(relation.norm(dim=(-2, -1)), permuted.norm(dim=(-2, -1)))
        self.assertFalse(torch.allclose(relation[0], permuted[0]))
        budgets = []
        for mode in ("coupled", "uniform", "broadcast", "diagonal", "shuffled", "summary"):
            model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 4, replace(self.config, mode=mode))
            budgets.append(sum(value.numel() for value in model.parameters() if value.requires_grad))
        self.assertEqual(len(set(budgets)), 1)

    def test_cross_fitted_packets_ignore_target_test_annotations(self) -> None:
        altered = copy.deepcopy(self.bundle)
        for row in altered["rows"]:
            if row["split"] == "test":
                row["label"] = 1 - row["label"]
                row["physical_manipulated"] = True
        first, _ = prepare(self.bundle, self.archive, self.profile, 2)
        second, _ = prepare(altered, self.archive, self.profile, 2)
        np.testing.assert_array_equal(first["graph"], second["graph"])
        np.testing.assert_array_equal(first["ranks"], second["ranks"])
        first_path, second_path = self.root / "first", self.root / "second"
        fit(self.bundle, self.archive, first_path.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        fit(altered, self.archive, second_path.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        first_state = torch.load(first_path / "parameters.pt", weights_only=True)
        second_state = torch.load(second_path / "parameters.pt", weights_only=True)
        for name in first_state:
            torch.testing.assert_close(first_state[name], second_state[name], rtol=0, atol=0)

    def test_neural_training_rejects_text_reused_across_splits(self) -> None:
        bundle, archive = copy.deepcopy(self.bundle), copy.deepcopy(self.archive)
        train = next(index for index, row in enumerate(bundle["rows"]) if row["split"] == "train")
        validation = next(index for index, row in enumerate(bundle["rows"]) if row["split"] == "validation")
        bundle["rows"][validation]["text"] = bundle["rows"][train]["text"]
        archive["rows"][validation]["text"] = bundle["rows"][train]["text"]
        with self.assertRaisesRegex(ValueError, "Cross-split leakage"):
            prepare(bundle, archive, self.profile, 2)

    def test_neural_reload_rejects_training_text_under_a_test_identity(self) -> None:
        output = self.root / "text"
        fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        bundle, archive = copy.deepcopy(self.bundle), copy.deepcopy(self.archive)
        train = next(index for index, row in enumerate(bundle["rows"]) if row["split"] == "train")
        query = next(index for index, row in enumerate(bundle["rows"]) if row["split"] == "test")
        bundle["rows"][query]["text"] = bundle["rows"][train]["text"]
        archive["rows"][query]["text"] = bundle["rows"][train]["text"]
        with patch.object(ResidualAttention, "forward", side_effect=AssertionError("Inference must not start")):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                predict(bundle, archive, output.as_posix(), device="cpu")

    def test_neural_fit_reload_and_encoder_provenance(self) -> None:
        directory = (self.root / "model").as_posix()
        report = fit(self.bundle, self.archive, directory, self.config, self.profile, "cpu")
        self.assertGreater(report["trainable_parameters"], 0)
        self.assertEqual(report["image_supervised_samples"], 0)
        predictions = predict(self.bundle, self.archive, directory, device="cpu", explain=True)
        self.assertEqual(len(predictions), len(indices(self.bundle, "test")))
        self.assertTrue(all(np.isfinite(row["fusion_risk"]) for row in predictions))
        self.assertTrue(all(np.isfinite(row["potential_risk_delta"]) for row in predictions))
        plain = predict(self.bundle, self.archive, directory, device="cpu")
        np.testing.assert_array_equal([row["fusion_risk"] for row in predictions], [row["fusion_risk"] for row in plain])
        np.testing.assert_array_equal([row["probability"] for row in predictions], [row["probability"] for row in plain])
        for row in predictions:
            self.assertTrue(np.isfinite(row["uniform_readout_risk"]))
            self.assertAlmostEqual(row["query_readout_delta"], row["fusion_risk"] - row["uniform_readout_risk"])
            self.assertTrue(np.isfinite(row["summary_readout_risk"]))
            self.assertAlmostEqual(row["pair_readout_delta"], row["fusion_risk"] - row["summary_readout_risk"])
            self.assertGreaterEqual(row["attention_contrast_rms"], 0)
            self.assertTrue(0 <= row["attention_shift_tv"] <= 1)
            self.assertTrue(0 <= row["pair_relation_fraction"] <= 1)
            self.assertGreaterEqual(row["pair_contrast_rms"], 0)
            self.assertTrue(0 <= row["pair_attention_shift_tv"] <= 1)
        self.assertTrue(all(row["checkpoint_version"] == "flawprint-neural-v2" for row in predictions))
        self.assertEqual(read_json(Path(directory) / "model.json")["feature_order"], list(embeddings.STREAMS))
        history = read_json(Path(directory) / "model.json")["history"]
        self.assertLess(history[-1]["loss"], history[0]["loss"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            predict(self.bundle, self.archive, directory, split="train", device="cpu")
        damaged = copy.deepcopy(self.archive)
        damaged["provenance"]["encoders"]["mae"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "encoder"):
            predict(self.bundle, damaged, directory, device="cpu")
        path = Path(directory) / "parameters.pt"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            predict(self.bundle, self.archive, directory, device="cpu")

    def test_interrupted_checkpoint_write_preserves_the_destination(self) -> None:
        def interrupted(parameters, path):
            Path(path).write_bytes(b"partial checkpoint")
            raise OSError("Interrupted checkpoint write")

        for preexisting in (False, True):
            with self.subTest(preexisting=preexisting):
                output = self.root / ("empty" if preexisting else "new")
                if preexisting:
                    output.mkdir()
                with patch("engine.learning.torch.save", side_effect=interrupted):
                    with self.assertRaisesRegex(OSError, "Interrupted checkpoint"):
                        fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
                self.assertEqual(output.exists(), preexisting)
                self.assertFalse(output.exists() and list(output.iterdir()))
                self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_failed_final_checkpoint_rename_preserves_the_empty_destination(self) -> None:
        for error in (OSError, KeyboardInterrupt):
            for preexisting in (False, True):
                output = self.root / (error.__name__.lower() + ("empty" if preexisting else "new"))
                if preexisting:
                    output.mkdir()
                with self.subTest(error=error.__name__, preexisting=preexisting), patch.object(Path, "rename", side_effect=error("Publication interrupted")):
                    with self.assertRaisesRegex(error, "Publication interrupted"):
                        fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
                self.assertEqual(output.exists(), preexisting)
                self.assertFalse(output.exists() and list(output.iterdir()))
                self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_checkpoint_published_before_interrupt_remains_reloadable(self) -> None:
        output = self.root / "published"
        original = Path.rename
        def interrupted(stage, target):
            original(stage, target)
            raise KeyboardInterrupt("Publication completed before interruption")
        with patch.object(Path, "rename", interrupted):
            with self.assertRaisesRegex(KeyboardInterrupt, "Publication completed"):
                fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertTrue(predict(self.bundle, self.archive, output.as_posix(), device="cpu"))
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_training_interrupt_can_restart_deterministically(self) -> None:
        output, baseline = self.root / "restarted", self.root / "baseline"
        output.mkdir()
        original = torch.optim.AdamW.step
        def interrupted(optimizer, *arguments, **options):
            original(optimizer, *arguments, **options)
            raise KeyboardInterrupt("Training interrupted")
        with patch.object(torch.optim.AdamW, "step", interrupted):
            with self.assertRaisesRegex(KeyboardInterrupt, "Training interrupted"):
                fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertEqual(list(output.iterdir()), [])
        self.assertFalse(list(self.root.glob(".flawprint-*")))
        for destination in (output, baseline):
            fit(self.bundle, self.archive, destination.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        states = [torch.load(destination / "parameters.pt", map_location="cpu", weights_only=True) for destination in (output, baseline)]
        for name in states[0]:
            torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)

    def test_training_state_resume_matches_uninterrupted_stochastic_training(self) -> None:
        config = replace(self.config, epochs=3, patience=3, dropout=.2, trace_dropout=.25, paired=True)
        state, output, baseline = self.root / "progress.pt", self.root / "resumed", self.root / "continuous"
        fit(self.bundle, self.archive, baseline.as_posix(), config, self.profile, "cpu")
        calls = []
        def interrupted(*args, **kwargs):
            calls.append(None)
            if len(calls) == 2:
                raise KeyboardInterrupt("Interrupted during the next epoch")
            return logits(*args, **kwargs)
        with patch("engine.learning.logits", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            fit(self.bundle, self.archive, output.as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        self.assertEqual(torch.load(state, map_location="cpu", weights_only=True)["epoch"], 1)
        self.assertFalse(output.exists())
        fit(self.bundle, self.archive, output.as_posix(), config, self.profile, "cpu", state_path=state.as_posix(), resume=True)
        first, second = [torch.load(path / "parameters.pt", map_location="cpu", weights_only=True) for path in (baseline, output)]
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        expected, actual = [read_json(path / "model.json") for path in (baseline, output)]
        self.assertEqual(actual["history"], expected["history"])
        self.assertEqual(actual["selected_epoch"], expected["selected_epoch"])
        self.assertEqual([row["fusion_risk"] for row in predict(self.bundle, self.archive, baseline.as_posix(), device="cpu")], [row["fusion_risk"] for row in predict(self.bundle, self.archive, output.as_posix(), device="cpu")])

    def test_training_state_rejects_changed_protocol_and_unsafe_paths(self) -> None:
        config = replace(self.config, epochs=1)
        state = self.root / "progress.pt"
        fit(self.bundle, self.archive, (self.root / "original").as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        original = state.read_bytes()
        changed = copy.deepcopy(self.archive)
        changed["features"]["bert"][0, 0] += 1
        cases = [(self.archive, replace(config, learning_rate=config.learning_rate * 2), self.profile), (changed, config, self.profile), (self.archive, config, replace(self.profile, shrinkage=.2))]
        for index, (archive, settings, profile) in enumerate(cases):
            with self.subTest(index=index), patch.object(ResidualAttention, "forward", side_effect=AssertionError("Training must not start")):
                with self.assertRaisesRegex(ValueError, "protocol"):
                    fit(self.bundle, archive, (self.root / ("changed" + str(index))).as_posix(), settings, profile, "cpu", state_path=state.as_posix(), resume=True)
            self.assertEqual(state.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "state"):
            fit(self.bundle, self.archive, (self.root / "missing").as_posix(), config, self.profile, "cpu", resume=True)
        with self.assertRaisesRegex(ValueError, "state"):
            fit(self.bundle, self.archive, (self.root / "occupied").as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        directory = self.root / "nested"
        with self.assertRaisesRegex(ValueError, "outside"):
            fit(self.bundle, self.archive, directory.as_posix(), config, self.profile, "cpu", state_path=(directory / "progress.pt").as_posix())
        self.assertFalse(directory.exists())

    def test_portable_cache_metadata_and_order_preserve_interrupted_training(self) -> None:
        bundle, archive = self.source_data(("train", "validation", "test"))
        settings = replace(self.config, epochs=3, patience=3, dropout=.2, trace_dropout=.25)
        state, baseline, resumed = self.root / "progress.pt", self.root / "continuous", self.root / "resumed"
        fit(bundle, archive, baseline.as_posix(), settings, self.profile, "cpu")
        calls = []
        def interrupted(*args, **kwargs):
            calls.append(None)
            if len(calls) == 2:
                raise KeyboardInterrupt("Interrupted after a saved epoch")
            return logits(*args, **kwargs)
        with patch("engine.learning.logits", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            fit(bundle, archive, resumed.as_posix(), settings, self.profile, "cpu", state_path=state.as_posix())
        physical, cached = copy.deepcopy(bundle), copy.deepcopy(archive)
        aliases = {"train": " Training ", "validation": " VAL ", "test": " Testing "}
        for rows in (physical["rows"], cached["rows"]):
            for row in rows:
                row["split"] = aliases[row["split"]]
                row["image"] = row["image"].replace("/", "\\")
        order = np.arange(len(cached["rows"]))[::-1]
        cached["rows"] = [cached["rows"][index] for index in order]
        cached["features"] = {name: value[order] for name, value in cached["features"].items()}
        cached["observed"] = cached["observed"][order]
        paths = self.root / "relocated inputs"
        save_bundle(paths / "traces.npz", physical["values"], physical["observed"], physical["patches"], physical["rows"], physical["names"])
        embeddings.save(paths / "content.npz", cached)
        physical, cached = load_bundle(paths / "traces.npz"), embeddings.load(paths / "content.npz")
        original_rows = copy.deepcopy((physical["rows"], cached["rows"]))
        result = fit(physical, cached, resumed.as_posix(), settings, self.profile, "cpu", state_path=state.as_posix(), resume=True)
        expected, actual = [read_json(path / "model.json") for path in (baseline, resumed)]
        self.assertEqual(result["selected_epoch"], expected["selected_epoch"])
        self.assertEqual(actual["history"], expected["history"])
        parameters = [torch.load(path / "parameters.pt", map_location="cpu", weights_only=True) for path in (baseline, resumed)]
        for name in parameters[0]:
            torch.testing.assert_close(parameters[0][name], parameters[1][name], rtol=0, atol=0)
        expected_rows = predict(bundle, archive, resumed.as_posix(), device="cpu")
        self.assertEqual(predict(physical, cached, resumed.as_posix(), split=" Testing ", device="cpu"), expected_rows)
        self.assertEqual((physical["rows"], cached["rows"]), original_rows)
        for path, expected_cache in ((paths / "traces.npz", physical), (paths / "content.npz", cached)):
            restored = load_bundle(path) if path.name == "traces.npz" else embeddings.load(path)
            self.assertEqual(restored["rows"], expected_cache["rows"])

    def test_training_state_rejects_corrupt_tensors_history_and_optimizer(self) -> None:
        config = replace(self.config, epochs=1)
        state, output = self.root / "progress.pt", self.root / "original"
        fit(self.bundle, self.archive, output.as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        valid = torch.load(state, map_location="cpu", weights_only=True)
        original = digest(output / "parameters.pt")
        for kind in ("model", "best", "history", "optimizer", "moments", "numpy", "cuda", "rng"):
            damaged = copy.deepcopy(valid)
            if kind in ("model", "best"):
                key = next(iter(damaged[kind]))
                damaged[kind][key] = torch.full_like(damaged[kind][key], torch.nan)
            elif kind == "history":
                damaged["history"][0]["epoch"] = 4
            elif kind == "optimizer":
                damaged["optimizer"]["param_groups"][0]["lr"] = float("inf")
            elif kind == "moments":
                moment = next(iter(damaged["optimizer"]["state"].values()))
                moment["exp_avg_sq"] = torch.full_like(moment["exp_avg_sq"], -1)
            elif kind == "numpy":
                damaged["numpy_rng"][1][0] = 2 ** 40
            elif kind == "cuda":
                damaged["cuda_rng"] = torch.zeros(8, dtype=torch.uint8)
            else:
                damaged["torch_rng"] = torch.zeros(2)
            torch.save(damaged, state)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                fit(self.bundle, self.archive, (self.root / kind).as_posix(), config, self.profile, "cpu", state_path=state.as_posix(), resume=True)
            self.assertEqual(digest(output / "parameters.pt"), original)

    def test_failed_training_state_write_retains_the_previous_epoch(self) -> None:
        config = replace(self.config, epochs=3, patience=3)
        state, output = self.root / "progress.pt", self.root / "recovered"
        save, observed = torch.save, []
        def interrupted(value, target, *args, **kwargs):
            if isinstance(value, dict) and value.get("version") == "flawprint-training-v1":
                observed.append(value["epoch"])
                if len(observed) == 2:
                    target.write(b"partial state")
                    raise OSError("State write failed")
            return save(value, target, *args, **kwargs)
        with patch("engine.learning.torch.save", side_effect=interrupted), self.assertRaisesRegex(OSError, "State write failed"):
            fit(self.bundle, self.archive, output.as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        self.assertEqual(torch.load(state, map_location="cpu", weights_only=True)["epoch"], 1)
        self.assertFalse(list(self.root.glob(".flawprint-*")))
        self.assertFalse(output.exists())
        fit(self.bundle, self.archive, output.as_posix(), config, self.profile, "cpu", state_path=state.as_posix(), resume=True)
        self.assertEqual(len(read_json(output / "model.json")["history"]), 3)

    def test_training_state_preserves_early_stopping_and_first_best_selection(self) -> None:
        config = replace(self.config, epochs=5, patience=2)
        state, first, resumed = self.root / "progress.pt", self.root / "stopped", self.root / "resumed"
        scores = [{"macro_f1": value, "accuracy": .5, "auc": .8} for value in (.8, .3, .8)]
        with patch("engine.learning.binary", side_effect=scores):
            fit(self.bundle, self.archive, first.as_posix(), config, self.profile, "cpu", state_path=state.as_posix())
        with patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("Early stopping must remain complete")):
            result = fit(self.bundle, self.archive, resumed.as_posix(), config, self.profile, "cpu", state_path=state.as_posix(), resume=True)
        self.assertEqual(result["epochs"], 3)
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(read_json(first / "model.json")["history"], read_json(resumed / "model.json")["history"])

    def test_training_state_does_not_overwrite_a_competing_run(self) -> None:
        state, output = self.root / "progress.pt", self.root / "contended"
        def competing(*args, **kwargs):
            result = logits(*args, **kwargs)
            state.write_bytes(b"Another run owns this state")
            return result
        with patch("engine.learning.logits", side_effect=competing), self.assertRaisesRegex(ValueError, "state changed"):
            fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu", state_path=state.as_posix())
        self.assertEqual(state.read_bytes(), b"Another run owns this state")
        self.assertFalse(output.exists())

    def test_training_state_can_resume_after_the_repository_moves(self) -> None:
        from engine.provenance import source_files
        original, moved = self.root / "first machine", self.root / "second machine"
        original.mkdir()
        for source in source_files():
            target = original / source
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        bundle, archive = self.source_data(("train", "validation", "test"))
        physical, vectors = original / "data/physical.npz", original / "data/vectors.npz"
        save_bundle(physical, bundle["values"], bundle["observed"], bundle["patches"], bundle["rows"], bundle["names"])
        embeddings.save(vectors, archive)
        write_json(original / "settings/neural.json", asdict(replace(self.config, epochs=3, patience=3, dropout=.2)))
        write_json(original / "settings/profile.json", asdict(self.profile))
        command = ["train", "data/physical.npz", "data/vectors.npz", "--config", "settings/neural.json", "--profile-config", "settings/profile.json", "--state", "outputs/progress.pt", "--output", "models/selected", "--device", "cpu"]
        bootstrap = "import runpy, sys\nsys.modules['transformers'] = None\nimport engine.learning as learning\noriginal = learning.logits\ncalls = 0\ndef interrupted(*args, **kwargs):\n    global calls\n    calls += 1\n    if calls == 2:\n        raise KeyboardInterrupt('Simulated process interruption')\n    return original(*args, **kwargs)\nlearning.logits = interrupted\nsys.argv = ['deep.py'] + sys.argv[1:]\nrunpy.run_path('deep.py', run_name='__main__')"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
        result = subprocess.run([sys.executable, "-B", "-c", bootstrap, *command], cwd=original, env=environment, capture_output=True, text=True, timeout=90)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Simulated process interruption", result.stderr)
        self.assertTrue((original / "outputs/progress.pt").is_file())
        shutil.copytree(original, moved)
        self.assertTrue(original.resolve().is_relative_to(self.root.resolve()))
        shutil.rmtree(original)
        for source in source_files(moved.as_posix()):
            content = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            source.write_bytes(content.replace(b"\n", b"\r\n"))
        result = subprocess.run([sys.executable, "-B", "deep.py", *command, "--resume"], cwd=moved, env=environment, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        metadata = read_json(moved / "models/selected/model.json")
        self.assertEqual(metadata["training_state"]["resumed_from_epoch"], 1)
        self.assertEqual(len(metadata["history"]), 3)
        (moved / "outputs/progress.pt").unlink()
        result = subprocess.run([sys.executable, "-B", "deep.py", "predict", "data/physical.npz", "data/vectors.npz", "--model", "models/selected", "--device", "cpu", "--output", "outputs/predictions.jsonl"], cwd=moved, env=environment, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(read_rows(moved / "outputs/predictions.jsonl")), sum(row["split"] == "test" for row in bundle["rows"]))

    def test_training_keeps_one_private_configuration_snapshot(self) -> None:
        settings = replace(self.config, epochs=1)
        expected = asdict(settings)
        def changed(*args, **kwargs):
            settings.seed, settings.epochs, settings.learning_rate = 3047, 9, 1.
            return prepare(*args, **kwargs)
        output = self.root / "frozenconfig"
        with patch("engine.learning.prepare", side_effect=changed):
            fit(self.bundle, self.archive, output.as_posix(), settings, self.profile, "cpu")
        self.assertEqual(read_json(output / "model.json")["config"], expected)

    def test_training_rejects_a_different_declared_source_before_fitting(self) -> None:
        with patch("engine.learning.prepare", side_effect=AssertionError("Fitting must not start")):
            with self.assertRaisesRegex(ValueError, "different source"):
                fit(self.bundle, self.archive, (self.root / "wrongsource").as_posix(), self.config,
                    self.profile, "cpu", {"inputs": [], "source_sha256": "invalid"})
        self.assertFalse((self.root / "wrongsource").exists())

    def test_source_changes_during_checkpoint_writes_never_publish_a_model(self) -> None:
        from engine.provenance import source_digest
        implementation, changed = source_digest(), []
        original = torch.save
        output = self.root / "changedsource"
        def saving(*args, **kwargs):
            original(*args, **kwargs)
            changed.append(True)
        with patch("engine.learning.source_digest", side_effect=lambda: "changed" if changed else implementation):
            with patch("engine.learning.torch.save", side_effect=saving), self.assertRaisesRegex(ValueError, "source implementation changed"):
                fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_invalid_resume_randomness_is_rejected_before_restoring_live_weights(self) -> None:
        from engine.learning import read_training
        settings = replace(self.config, epochs=1)
        state = self.root / "randomness.pt"
        fit(self.bundle, self.archive, (self.root / "rngsource").as_posix(), settings,
            self.profile, "cpu", state_path=state.as_posix())
        saved = torch.load(state, map_location="cpu", weights_only=True)
        saved["torch_rng"] = torch.zeros(2)
        torch.save(saved, state)
        model = ResidualAttention({name: values.shape[1] for name, values in self.archive["features"].items()},
            len(self.bundle["names"]), settings)
        optimizer = torch.optim.AdamW((value for value in model.parameters() if value.requires_grad),
            lr=settings.learning_rate, weight_decay=settings.weight_decay)
        with patch.object(model, "load_state_dict", side_effect=AssertionError("Live weights must remain untouched")):
            with self.assertRaisesRegex(ValueError, "random generators"):
                read_training(state, digest(state), saved["protocol"], model, optimizer, np.random.default_rng(42))

    def test_checkpoint_publication_rejects_a_competing_output_owner(self) -> None:
        output = self.root / "contended"
        save = torch.save

        def competing(parameters, path):
            save(parameters, path)
            output.mkdir(exist_ok=True)
            (output / "owner.txt").write_text("Another run", encoding="utf-8")

        with patch("engine.learning.torch.save", side_effect=competing):
            with self.assertRaisesRegex(ValueError, "became occupied"):
                fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertEqual([path.name for path in output.iterdir()], ["owner.txt"])
        self.assertEqual((output / "owner.txt").read_text(encoding="utf-8"), "Another run")
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_complete_checkpoint_can_replace_an_empty_output_directory(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        metadata = read_json(output / "model.json")
        self.assertTrue(metadata["weights_sha256"] and metadata["profiles"])
        self.assertTrue(predict(self.bundle, self.archive, output.as_posix(), device="cpu"))
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_changed_training_inputs_never_publish_a_checkpoint(self) -> None:
        source = self.root / "source.json"
        original = torch.save
        for preexisting in (False, True):
            with self.subTest(preexisting=preexisting):
                source.write_bytes(b"original")
                provenance = {"inputs": [{"path": source.as_posix(), "sha256": digest(source)}]}
                output = self.root / ("empty" if preexisting else "new")
                if preexisting:
                    output.mkdir()
                def changing(parameters, path):
                    original(parameters, path)
                    source.write_bytes(b"changed")
                with patch("engine.learning.torch.save", side_effect=changing):
                    with self.assertRaisesRegex(ValueError, "not published"):
                        fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu", provenance)
                self.assertEqual(output.exists(), preexisting)
                self.assertFalse(output.exists() and list(output.iterdir()))
                self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_failed_provenance_write_preserves_the_empty_model_directory(self) -> None:
        output = self.root / "empty"
        output.mkdir()
        source = self.root / "source.json"
        source.write_bytes(b"original")
        provenance = {"inputs": [{"path": source.as_posix(), "sha256": digest(source)}]}
        original = write_json
        def interrupted(path, value):
            if Path(path).name == "provenance.json":
                raise OSError("Interrupted provenance write")
            return original(path, value)
        with patch("engine.learning.write_json", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "Interrupted provenance"):
                fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu", provenance)
        self.assertEqual(list(output.iterdir()), [])
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_provenance_is_present_before_checkpoint_publication(self) -> None:
        source = self.root / "source.json"
        source.write_bytes(b"original")
        provenance = {"inputs": [{"path": source.as_posix(), "sha256": digest(source)}], "dataset": "weibo"}
        output = self.root / "complete"
        original = Path.rename
        def inspected(stage, target):
            self.assertEqual(read_json(stage / "provenance.json"), provenance)
            self.assertTrue((stage / "parameters.pt").is_file())
            self.assertTrue((stage / "model.json").is_file())
            return original(stage, target)
        with patch.object(Path, "rename", inspected):
            fit(self.bundle, self.archive, output.as_posix(), replace(self.config, epochs=1), self.profile, "cpu", provenance)
        self.assertEqual(read_json(output / "provenance.json"), provenance)
        self.assertTrue(predict(self.bundle, self.archive, output.as_posix(), device="cpu"))

    def test_stale_or_malformed_training_provenance_fails_before_fitting(self) -> None:
        source = self.root / "source.json"
        source.write_bytes(b"original")
        stale = {"inputs": [{"path": source.as_posix(), "sha256": digest(source)}]}
        source.write_bytes(b"changed")
        for provenance in ([], {}, {"inputs": [None]}, {"inputs": [{"path": source.as_posix(), "sha256": "invalid"}]}, stale):
            with self.subTest(provenance=provenance):
                with patch("engine.learning.prepare", side_effect=AssertionError("Reference fitting must not start")):
                    with self.assertRaises(ValueError):
                        fit(self.bundle, self.archive, (self.root / "invalid").as_posix(), self.config, self.profile, "cpu", provenance)
        self.assertFalse((self.root / "invalid").exists())

    def test_unavailable_physical_references_preserve_deep_predictions(self) -> None:
        directory = (self.root / "deepfallback").as_posix()
        fit(self.bundle, self.archive, directory, replace(self.config, epochs=1), replace(self.profile, min_samples=1000), "cpu")
        rows = predict(self.bundle, self.archive, directory, device="cpu")
        self.assertTrue(rows and all(not row["physical_reference_available"] for row in rows))
        self.assertTrue(all(np.isfinite(row["fusion_risk"]) for row in rows))

    def test_image_auxiliary_loss_requires_observed_visual_streams(self) -> None:
        bundle, archive = self.source_data(("train", "validation", "test"))
        training = indices(bundle, "train")
        hidden = training[:2]
        for index in training:
            bundle["rows"][index]["physical_manipulated"] = bool(index % 2)
        for name in ("mae", "clip_image"):
            archive["features"][name][hidden] = 0
            archive["observed"][hidden, list(archive["features"]).index(name)] = False
        forward = ResidualAttention.forward
        def unavailable(model, *args, **kwargs):
            output = forward(model, *args, **kwargs)
            columns = [index for index, name in enumerate(model.names) if name in ("mae", "clip_image", "forensic")]
            missing = ~kwargs["observed"][:, columns].any(-1)
            output["image_logit"] = output["image_logit"].masked_fill(missing, torch.nan)
            return output
        directory = self.root / "visualavailability"
        with patch.object(ResidualAttention, "forward", unavailable):
            result = fit(bundle, archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        expected = len(training) - len(hidden)
        self.assertEqual(result["image_supervised_samples"], expected)
        self.assertEqual(read_json(directory / "model.json")["history"][0]["image_supervised_samples"], expected)

    def test_image_auxiliary_loss_requires_independent_image_attributes(self) -> None:
        bundle = copy.deepcopy(self.bundle)
        for index, row in enumerate(bundle["rows"]):
            if row["split"] == "train":
                row["physical_manipulated"] = bool(index % 2)
        result = fit(bundle, self.archive, (self.root / "attributes").as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        self.assertEqual(result["image_supervised_samples"], len(indices(bundle, "train")))
        disabled = fit(bundle, self.archive, (self.root / "disabled").as_posix(), replace(self.config, epochs=1, auxiliary_weight=0), self.profile, "cpu")
        self.assertEqual(disabled["image_supervised_samples"], 0)

    def test_reloaded_predictions_roundtrip_across_all_export_formats(self) -> None:
        import deep
        from engine.results import prediction_rows
        physical, vectors, directory = self.root / "physical.npz", self.root / "vectors.npz", self.root / "exportmodel"
        index = next(index for index, row in enumerate(self.bundle["rows"]) if row["split"] == "test")
        text = 'Report, with "quotes"\nand context. ' + self.bundle["rows"][index]["text"]
        for rows in (self.bundle["rows"], self.archive["rows"]):
            rows[index]["text"] = text
            rows[index].update(image_frame=0, physical_trace_disabled=False)
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, epochs=1), self.profile, "cpu")
        save_bundle(physical, self.bundle["values"], self.bundle["observed"], self.bundle["patches"], self.bundle["rows"], self.bundle["names"].tolist())
        embeddings.save(vectors.as_posix(), self.archive)
        expected = prediction_rows(predict(self.bundle, self.archive, directory.as_posix(), device="cpu", explain=True))
        checksum = digest(directory / "model.json")
        self.assertTrue(all(row["checkpoint_sha256"] == checksum for row in expected))
        reports = []
        for suffix in ("jsonl", "ndjson", "json", "csv", "tsv"):
            output = self.root / ("predictions." + suffix)
            arguments = ["deep.py", "predict", physical.as_posix(), vectors.as_posix(), "--model", directory.as_posix(), "--device", "cpu", "--explain", "--output", output.as_posix()]
            with self.subTest(format=suffix), patch.object(sys, "argv", arguments), patch("builtins.print"):
                deep.main()
                self.assertEqual(prediction_rows(read_rows(output)), expected)
                reports.append(read_json(output.with_name("predictions.report.json")))
        self.assertTrue(all(report == reports[0] for report in reports))
        from engine.evidence import transmission
        analysis = transmission(expected, repeats=20)
        self.assertEqual(analysis["checkpoint_sha256"], checksum)
        self.assertEqual(analysis["remainder_check"]["violations"], 0)
        self.assertIn("selection_vs_summary", analysis["comparisons"])
        self.assertIn("mass_vs_summary", analysis["comparisons"])
        self.assertIn("exchange_vs_reverse", analysis["comparisons"])
        self.assertIn("exchange_vs_last_summary", analysis["comparisons"])
        row = next(item for item in analysis["rows"] if item["id"] == expected[0]["id"])
        self.assertAlmostEqual(row["pair_readout"]["interaction"], expected[0]["pair_readout_interaction"])
        incomplete = [dict(item) for item in expected]
        incomplete[0].pop("mass_readout_risk")
        with self.assertRaisesRegex(ValueError, "complete --explain"):
            transmission(incomplete, repeats=20)
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_neural_cli_trains_and_predicts_from_aligned_caches(self) -> None:
        physical, vectors = self.root / "physical.npz", self.root / "vectors.npz"
        save_bundle(physical, self.bundle["values"], self.bundle["observed"], self.bundle["patches"], self.bundle["rows"], self.bundle["names"].tolist())
        embeddings.save(vectors.as_posix(), self.archive)
        configuration, profile = self.root / "neural.json", self.root / "profile.json"
        write_json(configuration, asdict(replace(self.config, epochs=1)))
        write_json(profile, asdict(self.profile))
        model, output = self.root / "checkpoint", self.root / "predictions.jsonl"
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        state = self.root / "progress.pt"
        command = [sys.executable, "-B", "deep.py", "train", physical.as_posix(), vectors.as_posix(), "--config", configuration.as_posix(), "--profile-config", profile.as_posix(), "--dataset", "Weibo21", "--device", "cpu", "--output", model.as_posix(), "--state", state.as_posix()]
        training = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(training.returncode, 0, training.stderr)
        resumed = self.root / "resumed"
        restart = list(command)
        restart[restart.index("--output") + 1] = resumed.as_posix()
        result = subprocess.run(restart + ["--resume"], capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read_json(resumed / "model.json")["training_state"]["resumed_from_epoch"], 1)
        self.assertEqual(read_json(resumed / "model.json")["history"], read_json(model / "model.json")["history"])
        prediction = subprocess.run([sys.executable, "-B", "deep.py", "predict", physical.as_posix(), vectors.as_posix(), "--model", model.as_posix(), "--device", "cpu", "--explain", "--output", output.as_posix()], capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(prediction.returncode, 0, prediction.stderr)
        self.assertEqual(read_json(output.with_name("predictions.report.json"))["samples"], len(indices(self.bundle, "test")))
        self.assertTrue(all("potential_risk_delta" in row and "query_readout_delta" in row and "attention_shift_tv" in row for row in read_rows(output)))
        provenance = read_json(model / "provenance.json")
        self.assertEqual(provenance["dataset"], "weibo21")
        self.assertFalse(provenance["inputs_changed_during_training"])

    def test_cached_training_and_prediction_survive_a_workspace_move(self) -> None:
        original, moved = self.root / "first machine", self.root / "moved experiment"
        original.mkdir()
        shutil.copy2("deep.py", original / "deep.py")
        shutil.copytree("engine", original / "engine", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        bundle, archive = copy.deepcopy(self.bundle), copy.deepcopy(self.archive)
        for rows in (bundle["rows"], archive["rows"]):
            for row in rows:
                row["image"] = "assets/" + row["id"] + ".jpg"
        save_bundle(original / "data" / "physical.npz", bundle["values"], bundle["observed"], bundle["patches"], bundle["rows"], bundle["names"].tolist())
        embeddings.save((original / "data" / "vectors.npz").as_posix(), archive)
        write_json(original / "settings" / "neural.json", asdict(replace(self.config, epochs=1)))
        write_json(original / "settings" / "profile.json", asdict(self.profile))
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
        bootstrap = "import runpy, sys; sys.modules['transformers'] = None; runpy.run_path('deep.py', run_name='__main__')"
        training = ["train", "data\\physical.npz", "data\\vectors.npz", "--config", "settings\\neural.json", "--profile-config", "settings\\profile.json", "--device", "cpu", "--output", "models\\checkpoint"]
        prediction = ["predict", "data\\physical.npz", "data\\vectors.npz", "--model", "models\\checkpoint", "--device", "cpu", "--output", "outputs\\predictions.jsonl"]
        for arguments in (training, prediction):
            result = subprocess.run([sys.executable, "-B", "-c", bootstrap, *arguments], cwd=original, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
        before = read_rows(original / "outputs" / "predictions.jsonl")
        provenance = read_json(original / "models" / "checkpoint" / "provenance.json")
        self.assertTrue(all("\\" not in item["path"] for item in provenance["inputs"]))
        self.assertTrue(all(path.resolve().is_relative_to(self.root.resolve()) for path in (original, moved)))
        original.rename(moved)
        self.assertFalse(original.exists())
        retraining = training[:-1] + ["models\\retrained"]
        result = subprocess.run([sys.executable, "-B", "-c", bootstrap, *retraining], cwd=moved, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        for filename in ("neural.json", "profile.json"):
            (moved / "settings" / filename).unlink()
        result = subprocess.run([sys.executable, "-B", "-c", bootstrap, *prediction], cwd=moved, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        after = read_rows(moved / "outputs" / "predictions.jsonl")
        self.assertEqual(after, before)
        parameters = [torch.load(moved / "models" / name / "parameters.pt", map_location="cpu", weights_only=True) for name in ("checkpoint", "retrained")]
        for name in parameters[0]:
            torch.testing.assert_close(parameters[0][name], parameters[1][name], rtol=0, atol=0)
        relocated = moved / "cached inputs"
        relocated.mkdir()
        self.assertTrue(relocated.resolve().is_relative_to(self.root.resolve()))
        # Move caches and the complete model independently of their training paths.
        (moved / "data" / "physical.npz").rename(relocated / "traces.npz")
        (moved / "data" / "vectors.npz").rename(relocated / "content.npz")
        (moved / "models" / "checkpoint").rename(moved / "restored model")
        arguments = ["predict", "cached inputs\\traces.npz", "cached inputs/content.npz", "--model", "restored model", "--device", "cpu", "--output", "outputs/relocated.jsonl"]
        result = subprocess.run([sys.executable, "-B", "-c", bootstrap, *arguments], cwd=moved, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read_rows(moved / "outputs" / "relocated.jsonl"), before)

    def test_alignment_output_cannot_replace_encoder_files_or_source_images(self) -> None:
        import encode
        from PIL import Image
        model, manifest, image = self.root / "encoder", self.root / "manifest.jsonl", self.root / "image.png"
        model.mkdir()
        configuration = model / "config.json"
        configuration.write_text("{}", encoding="utf-8")
        Image.new("RGB", (32, 32)).save(image)
        write_rows(manifest, [{"id": "news", "image": image.as_posix(), "text": "Report."}])
        for output in (configuration, image):
            before = output.read_bytes()
            arguments = ["encode.py", manifest.as_posix(), "--model", model.as_posix(), "--output", output.as_posix()]
            with self.subTest(output=output.name), patch.object(sys, "argv", arguments), patch.dict(sys.modules, {"transformers": None}):
                with self.assertRaises(SystemExit):
                    encode.main()
            self.assertEqual(output.read_bytes(), before)

    def alignment_assets(self, family="chinese_clip"):
        from PIL import Image
        from transformers import CLIPConfig, CLIPModel, ChineseCLIPConfig, ChineseCLIPModel
        directory = self.root / family
        directory.mkdir()
        text = dict(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8, pad_token_id=0, bos_token_id=2, eos_token_id=3)
        vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=16, patch_size=8)
        configuration, model_type = (ChineseCLIPConfig, ChineseCLIPModel) if family == "chinese_clip" else (CLIPConfig, CLIPModel)
        model = model_type(configuration(text_config=text, vision_config=vision, projection_dim=4)).eval()
        model.save_pretrained(directory)
        image = self.root / (family + ".png")
        Image.new("RGB", (16, 16), "red").save(image)
        class Processor:
            tokenizer = SimpleNamespace(model_max_length=100000)
            def __call__(self, text, images, **kwargs):
                if kwargs.get("max_length") != 8 or kwargs.get("truncation") is not True:
                    raise AssertionError("The checkpoint context was not respected")
                pixels = torch.stack([torch.from_numpy(np.array(value.resize((16, 16)), copy=True)).permute(2, 0, 1).float() / 255 for value in images])
                return {"input_ids": torch.tensor([[2, 7, 3]] * len(text)), "attention_mask": torch.ones(len(text), 3, dtype=torch.long), "pixel_values": pixels}
        return directory, [{"id": "news", "image": image.as_posix(), "text": "A news caption."}], Processor(), model

    def test_alignment_control_supports_native_clip_families_and_context_limits(self):
        import encode
        from PIL import Image
        for family in ("clip", "chinese_clip"):
            with self.subTest(family=family):
                directory, rows, processor, model = self.alignment_assets(family)
                with patch("transformers.AutoProcessor.from_pretrained", return_value=processor):
                    result = encode.alignment(rows, directory, device="cpu", max_length=128)
                with Image.open(rows[0]["image"]) as image:
                    inputs = processor(text=[rows[0]["text"]], images=[image.convert("RGB")], truncation=True, max_length=8)
                with torch.inference_mode():
                    text = {key: value for key, value in inputs.items() if key != "pixel_values"}
                    first = model.text_projection(model.text_model(**text).last_hidden_state[:, 0]) if family == "chinese_clip" else model.get_text_features(**text)
                    second = model.get_image_features(pixel_values=inputs["pixel_values"])
                    first, second = [getattr(value, "pooler_output", value).double() for value in (first, second)]
                    expected = torch.nn.functional.cosine_similarity(first, second).item()
                self.assertAlmostEqual(result[0]["alignment_cosine"], expected, places=6)
                self.assertAlmostEqual(result[0]["logit"], -expected, places=6)
                self.assertEqual(result[0]["text_context"], 8)
                self.assertEqual(result[0]["encoder_sha256"], embeddings.checkpoint_digest(directory))
                self.assertEqual(result[0]["content_sha256"], digest(rows[0]["image"]))

    def test_alignment_control_requires_explicit_frames_and_current_image_bytes(self):
        import encode
        from PIL import Image
        directory, rows, processor, _ = self.alignment_assets()
        image = self.root / "animated.gif"
        Image.new("RGB", (16, 16), "red").save(image, save_all=True, append_images=[Image.new("RGB", (16, 16), "blue")], duration=100)
        animated = [dict(rows[0], image=image.as_posix())]
        with patch("transformers.AutoProcessor.from_pretrained", return_value=processor):
            with self.assertRaisesRegex(ValueError, "Animated or multipage"):
                encode.alignment(animated, directory)
            selected = encode.alignment([dict(animated[0], image_frame=0)], directory)
            still = encode.alignment(rows, directory)
            self.assertAlmostEqual(selected[0]["alignment_cosine"], still[0]["alignment_cosine"], places=6)
            with self.assertRaisesRegex(ValueError, "checksum is stale"):
                encode.alignment([dict(rows[0], content_sha256="0" * 64)], directory)

    def test_alignment_control_preserves_outputs_when_inputs_change(self):
        import encode
        from PIL import Image
        directory, rows, processor, _ = self.alignment_assets()
        manifest, output = self.root / "manifest.jsonl", self.root / "alignment.jsonl"
        write_rows(manifest, rows)
        write_rows(output, [{"id": "previous"}])
        existing = output.read_bytes()
        arguments = ["encode.py", manifest.as_posix(), "--model", directory.as_posix(), "--output", output.as_posix(), "--device", "cpu"]
        for kind, target in (("image", Path(rows[0]["image"])), ("encoder", directory / "config.json"), ("manifest", manifest)):
            with self.subTest(kind=kind):
                original = target.read_bytes()
                def changing(*args, **kwargs):
                    result = processor(*args, **kwargs)
                    target.write_bytes(original + b" ")
                    return result
                try:
                    with patch.object(sys, "argv", arguments), patch("transformers.AutoProcessor.from_pretrained", return_value=changing):
                        changing.tokenizer = processor.tokenizer
                        with self.assertRaises(SystemExit):
                            encode.main()
                    self.assertEqual(output.read_bytes(), existing)
                finally:
                    target.write_bytes(original)

    def test_alignment_control_rejects_invalid_projection_vectors(self):
        import encode
        directory, rows, processor, _ = self.alignment_assets()
        for value in (torch.zeros(1, 4), torch.full((1, 4), torch.nan), torch.zeros(4)):
            with self.subTest(shape=tuple(value.shape)), patch("transformers.AutoProcessor.from_pretrained", return_value=processor), patch("engine.embeddings.cliptext", return_value=value):
                with self.assertRaises(ValueError):
                    encode.alignment(rows, directory)

    def test_failed_metric_validation_preserves_existing_prediction_files(self) -> None:
        import deep
        physical, vectors, output = self.root / "physical.npz", self.root / "vectors.npz", self.root / "predictions.jsonl"
        for path in (physical, vectors):
            path.write_bytes(b"fixture")
        write_rows(output, [{"id": "existing"}])
        report = output.with_name("predictions.report.json")
        write_json(report, {"retained": True})
        before = output.read_bytes(), report.read_bytes()
        args = SimpleNamespace(command="predict", features=physical.as_posix(), embeddings=vectors.as_posix(), output=output.as_posix(), model=(self.root / "model").as_posix(), split="test", device="cpu", reference_domain=None, explain=False)
        with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "sample", "label": 0}]), patch("engine.metrics.evaluate", side_effect=ValueError("Invalid report inputs")):
            with self.assertRaisesRegex(SystemExit, "Invalid report inputs"):
                deep.main()
        self.assertEqual((output.read_bytes(), report.read_bytes()), before)
        with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "news", "label": 0}]), patch("engine.metrics.evaluate", return_value={"samples": 1}), patch("deep.write_json", side_effect=OSError("Report write failed")):
            with self.assertRaisesRegex(SystemExit, "Report write failed"):
                deep.main()
        self.assertEqual((output.read_bytes(), report.read_bytes()), before)
        with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "unlabeled", "fusion_risk": 0.2, "prediction": 1}]):
            with self.assertRaisesRegex(SystemExit, "fresh output path"):
                deep.main()
        self.assertEqual((output.read_bytes(), report.read_bytes()), before)
        args.output = (self.root / "unlabeled.jsonl").as_posix()
        with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "unlabeled", "label": None, "fusion_risk": 0.2, "prediction": 1}]), patch("builtins.print"):
            deep.main()
        self.assertEqual(read_rows(args.output)[0]["id"], "unlabeled")
        self.assertFalse((self.root / "unlabeled.report.json").exists())
        self.assertFalse(list(self.root.glob(".flawprint-*.tmp")))

    def test_prediction_exports_protect_images_referenced_by_the_cache(self) -> None:
        import deep
        from PIL import Image
        physical, vectors = self.root / "physical.npz", self.root / "vectors.npz"
        for path in (physical, vectors):
            path.write_bytes(b"fixture")
        for report in (False, True):
            with self.subTest(report=report):
                image = self.root / ("predictions.report.json" if report else "asset.json")
                Image.new("RGB", (64, 64), (20, 80, 100)).save(image, format="PNG")
                before = image.read_bytes()
                output = self.root / "predictions.jsonl" if report else image
                args = SimpleNamespace(command="predict", features=physical.as_posix(), embeddings=vectors.as_posix(), output=output.as_posix(), model=(self.root / "model").as_posix(), split="test", device="cpu", reference_domain=None, explain=False)
                with patch("deep.arguments", return_value=args), patch("deep.load_bundle", return_value=self.bundle), patch("engine.embeddings.load", return_value=self.archive), patch("engine.learning.predict", return_value=[{"id": "news", "image": image.as_posix()}]):
                    with self.assertRaisesRegex(SystemExit, "overwrite"):
                        deep.main()
                self.assertEqual(image.read_bytes(), before)

    def test_training_cli_input_changes_do_not_leave_a_published_model(self) -> None:
        import deep
        physical, vectors = self.root / "physical.npz", self.root / "vectors.npz"
        save_bundle(physical, self.bundle["values"], self.bundle["observed"], self.bundle["patches"], self.bundle["rows"], self.bundle["names"].tolist())
        embeddings.save(vectors.as_posix(), self.archive)
        config, profile = self.root / "config.json", self.root / "profile.json"
        write_json(config, asdict(replace(self.config, epochs=1)))
        write_json(profile, asdict(self.profile))
        output = self.root / "model"
        args = SimpleNamespace(command="train", features=physical.as_posix(), embeddings=vectors.as_posix(), config=config.as_posix(), profile_config=profile.as_posix(), output=output.as_posix(), seed=None, mode=None, dataset="weibo", device="cpu")
        original = torch.save
        def changed(parameters, path):
            original(parameters, path)
            with physical.open("ab") as stream:
                stream.write(b"changed")
        with patch("deep.arguments", return_value=args), patch("engine.learning.torch.save", side_effect=changed):
            with self.assertRaisesRegex(SystemExit, "not published"):
                deep.main()
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".flawprint-*")))

    def test_all_neural_controls_have_finite_predictions(self) -> None:
        for mode in ("unbiased", "independent", "deep", "concat", "uniform", "broadcast", "diagonal", "shuffled", "summary"):
            with self.subTest(mode=mode):
                directory = (self.root / mode).as_posix()
                fit(self.bundle, self.archive, directory, replace(self.config, mode=mode, epochs=1), self.profile, "cpu")
                rows = predict(self.bundle, self.archive, directory, device="cpu", explain=True)
                self.assertTrue(rows and all(np.isfinite(row["fusion_risk"]) for row in rows))
                if mode == "concat":
                    self.assertTrue(all(row["attention_contrast_rms"] is None and row["attention_shift_tv"] is None for row in rows))
                elif mode in ("unbiased", "independent", "deep"):
                    self.assertTrue(all(row["attention_contrast_rms"] == 0 and row["attention_shift_tv"] == 0 for row in rows))
                if mode == "uniform":
                    self.assertTrue(all(row["query_readout_delta"] == 0 for row in rows))
                else:
                    self.assertTrue(all(row["uniform_readout_risk"] is None for row in rows))
                if mode == "summary":
                    self.assertTrue(all(row["pair_readout_delta"] == 0 for row in rows))
                else:
                    self.assertTrue(all(row["summary_readout_risk"] is None for row in rows))
                self.assertTrue(all(row[name] is None for row in rows for name in ("pair_relation_fraction", "pair_contrast_rms", "pair_attention_shift_tv")))
                if mode == "deep":
                    self.assertFalse(read_json(Path(directory) / "model.json")["profiles"])

    def test_legacy_checkpoint_keeps_its_broadcast_operator(self) -> None:
        directory = self.root / "legacy"
        fit(self.bundle, self.archive, directory.as_posix(), replace(self.config, mode="broadcast", epochs=1), self.profile, "cpu")
        before = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        metadata = read_json(directory / "model.json")
        metadata["version"], metadata["config"]["mode"] = "flawprint-neural-v1", "coupled"
        metadata.pop("relation_operator")
        write_json(directory / "model.json", metadata)
        after = predict(self.bundle, self.archive, directory.as_posix(), device="cpu")
        np.testing.assert_array_equal([row["fusion_risk"] for row in before], [row["fusion_risk"] for row in after])
        self.assertTrue(all(row["model_mode"] == "broadcast" for row in after))

    def test_deep_cli_protects_its_manifest_before_loading_models(self) -> None:
        path = self.root / "manifest.jsonl"
        write_rows(path, [{"id": "sample", "text": "A news report."}])
        original = path.read_bytes()
        result = subprocess.run([sys.executable, "-B", "deep.py", "extract", path.as_posix(), "--bert", "./missing", "--mae", "./missing", "--clip", "./missing", "--output", path.as_posix()], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("overwrite", result.stderr)
        self.assertEqual(path.read_bytes(), original)

    def test_local_transformer_extraction_preserves_vectors_and_missing_masks(self) -> None:
        try:
            from PIL import Image
            from transformers import BertConfig, BertModel, BertTokenizer, ViTMAEConfig, ViTMAEModel, ViTImageProcessor, CLIPConfig, CLIPModel, CLIPTokenizer, CLIPProcessor, CLIPImageProcessor
        except ImportError:
            self.skipTest("Optional Transformers image encoders are unavailable")
        import inspect
        directories = {name: self.root / name for name in ("bert", "mae", "clip")}
        for path in directories.values():
            path.mkdir()
        vocabulary = directories["bert"] / "vocab.txt"
        vocabulary.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nnews\nreport\n", encoding="utf-8")
        if "vocab" in inspect.signature(BertTokenizer.__init__).parameters:
            tokenizer = BertTokenizer(vocab={token: index for index, token in enumerate(vocabulary.read_text().splitlines())})
        else:
            tokenizer = BertTokenizer(vocab_file=vocabulary.as_posix())
        tokenizer.save_pretrained(directories["bert"])
        BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=8)).save_pretrained(directories["bert"])
        ViTMAEModel(ViTMAEConfig(image_size=32, patch_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)).save_pretrained(directories["mae"])
        ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(directories["mae"])
        (directories["clip"] / "vocab.json").write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}), encoding="utf-8")
        (directories["clip"] / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        if "vocab" in inspect.signature(CLIPTokenizer.__init__).parameters:
            tokenizer = CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[])
        else:
            tokenizer = CLIPTokenizer(vocab_file=(directories["clip"] / "vocab.json").as_posix(), merges_file=(directories["clip"] / "merges.txt").as_posix(), bos_token="<|startoftext|>", eos_token="<|endoftext|>", pad_token="<|endoftext|>")
        processor = CLIPProcessor(tokenizer=tokenizer, image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}))
        processor.save_pretrained(directories["clip"])
        config = CLIPConfig(text_config={"vocab_size": max(tokenizer.get_vocab().values()) + 1, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 16, "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}, vision_config={"image_size": 32, "patch_size": 16, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}, projection_dim=8)
        CLIPModel(config).save_pretrained(directories["clip"])
        image = self.root / "image.png"
        Image.new("RGB", (32, 32), (90, 120, 150)).save(image)
        rows = [{"id": "image", "image": image.as_posix(), "text": "a news report " * 10}, {"id": "text", "image": "", "text": "news"}]
        paths = {name: path.as_posix() for name, path in directories.items()}
        first = embeddings.extract(rows, paths, batch_size=2, device="cpu", max_length=12)
        from transformers import AutoModel
        windows = {name: path.replace("/", "\\") for name, path in paths.items()}
        with patch("transformers.AutoModel.from_pretrained", wraps=AutoModel.from_pretrained) as loading:
            second = embeddings.extract(rows, windows, batch_size=2, device="cpu", max_length=12)
        self.assertTrue(all("\\" not in call.args[0] for call in loading.call_args_list))
        for name in embeddings.STREAMS:
            np.testing.assert_allclose(first["features"][name], second["features"][name], rtol=1e-6, atol=1e-7)
        self.assertEqual(first["features"]["bert"].shape, (2, 16))
        self.assertEqual(first["features"]["clip_image"].shape, (2, 8))
        self.assertFalse(first["observed"][1, 1])
        self.assertTrue(np.all(first["features"]["mae"][1] == 0))
        self.assertEqual(first["provenance"]["text_context"], {"bert": 8, "clip": 12})
        self.assertTrue(embeddings.protocol(first)["complete"])
        embeddings.save((self.root / "encoded.npz").as_posix(), first)
        self.assertEqual(embeddings.protocol(embeddings.load((self.root / "encoded.npz").as_posix())), embeddings.protocol(first))
        from engine.neural import TextPool
        pooler = TextPool(16, 4).eval()
        write_json(directories["bert"] / "pooler.json", dict(version=1, hidden_size=16, width=4))
        torch.save(pooler.state_dict(), directories["bert"] / "pooler.pt")
        local = embeddings.extract(rows, paths, batch_size=2, device="cpu", max_length=12)
        summary = embeddings.extract(rows, paths, batch_size=2, device="cpu", max_length=12, pooling="summary")
        self.assertEqual(local["features"]["bert"].shape, (2, 28))
        self.assertEqual(local["provenance"]["readout"]["bert"], "class_local_cnn")
        np.testing.assert_allclose(local["features"]["bert"], summary["features"]["bert"], rtol=1e-6, atol=1e-7)
        self.assertEqual(summary["features"]["mae"].shape, (2, 48))
        animated = self.root / "animated.gif"
        Image.new("RGB", (32, 32), (10, 20, 30)).save(animated, save_all=True, append_images=[Image.new("RGB", (32, 32), (100, 120, 140))], duration=100, loop=0)
        with self.assertRaisesRegex(ValueError, "Animated or multipage"):
            embeddings.extract([{"id": "animated", "image": animated.as_posix(), "text": "news"}], paths, batch_size=1, device="cpu", max_length=8)

    def test_row_constant_bias_is_invisible_to_masked_attention(self) -> None:
        torch.manual_seed(42)
        values = torch.randn(3, 2, 6, 6, dtype=torch.float64)
        observed = torch.tensor([[True, True, True, True, True, True], [True, False, True, False, True, False], [False, False, False, False, False, False]])
        offsets = torch.randn(3, 2, 6, 1, dtype=torch.float64)
        centered = contrast(values, observed)
        torch.testing.assert_close(centered, contrast(values + offsets, observed))
        self.assertTrue(torch.all(centered[2] == 0))
        self.assertTrue(torch.all(centered[1, :, ~observed[1]] == 0))
        torch.testing.assert_close(centered.sum(-1), torch.zeros_like(centered.sum(-1)), atol=1e-14, rtol=0)
        first = values[:2].masked_fill(~observed[:2, None, None, :], -torch.inf)
        second = (values + offsets)[:2].masked_fill(~observed[:2, None, None, :], -torch.inf)
        torch.testing.assert_close(first.softmax(-1), second.softmax(-1))
        with self.assertRaises(ValueError):
            contrast(values, observed.float())

    def test_query_contrast_equals_the_fixed_layer_log_odds_change(self) -> None:
        torch.manual_seed(52)
        values = torch.randn(1, 2, 7, 7, dtype=torch.float64)
        graph = torch.randn(1, 4, 4, dtype=torch.float64)
        graph = (graph + graph.transpose(-1, -2)) / 4
        observed = torch.ones(1, 7, dtype=torch.bool)
        observed[:, -1] = False
        graph[:, -1], graph[:, :, -1] = 0, 0
        bias = potential(values, observed, graph, "coupled")
        responsibility = values[:, :, :3, 3:].masked_fill(~observed[:, None, None, 3:], -torch.inf).softmax(-1)
        expected = torch.einsum("bhi,bij,bhj->bh", responsibility[:, :, 0], graph, responsibility[:, :, 1] - responsibility[:, :, 2])
        torch.testing.assert_close(bias[:, :, 0, 1] - bias[:, :, 0, 2], expected)
        base = values.masked_fill(~observed[:, None, None, :], -torch.inf).log_softmax(-1)
        shifted = (values + 0.7 * bias).masked_fill(~observed[:, None, None, :], -torch.inf).log_softmax(-1)
        measured = shifted[:, :, 0, 1] - shifted[:, :, 0, 2] - base[:, :, 0, 1] + base[:, :, 0, 2]
        torch.testing.assert_close(measured, 0.7 * expected)

    def test_summary_null_information_depends_on_responsibility_contrasts(self) -> None:
        graph = torch.tensor([[[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]]], dtype=torch.float64)
        observed = torch.ones(1, 7, dtype=torch.bool)
        delta = torch.tensor([[.1, -.1, 0., 0.], [0., .1, -.1, 0.], [.1, 0., -.1, 0.]], dtype=torch.float64)
        torch.testing.assert_close(summarize(graph, observed[:, 3:]), torch.zeros_like(graph))
        outputs = []
        for scale in (0., .5, 1.):
            values = torch.zeros(1, 1, 7, 7, dtype=torch.float64)
            responsibilities = .25 + scale * delta
            values[0, 0, :3, 3:] = responsibilities.log()
            outputs.append(potential(values, observed, graph, "coupled"))
            measured = outputs[-1][0, 0, 0, 1] - outputs[-1][0, 0, 0, 2]
            expected = (responsibilities[0] - .25) @ graph[0] @ (responsibilities[1] - responsibilities[2])
            torch.testing.assert_close(measured, expected)
            bound = torch.linalg.matrix_norm(graph[0], ord=2) * (responsibilities[0] - .25).norm() * (responsibilities[1] - responsibilities[2]).norm()
            self.assertLessEqual(measured.abs(), bound + 1e-14)
        torch.testing.assert_close(outputs[0][:, :, :3], torch.zeros_like(outputs[0][:, :, :3]), atol=1e-14, rtol=0)
        torch.testing.assert_close(outputs[1][:, :, :3, :3], outputs[2][:, :, :3, :3] / 4, atol=1e-14, rtol=0)
        torch.testing.assert_close(outputs[1][:, :, :3, 3:], outputs[2][:, :, :3, 3:] / 2, atol=1e-14, rtol=0)
        self.assertGreater(outputs[2][:, :, :3, :3].abs().max(), 0)

    def test_value_transport_matches_finite_attention_updates_and_value_offsets(self) -> None:
        torch.manual_seed(3407)
        observed = torch.tensor([[True, False, True, True], [False, False, False, False]])
        current, reference = [torch.softmax(torch.randn(2, 2, 4, 4, dtype=torch.float64).masked_fill(~observed[:, None, None, :], -1e20), -1) for _ in range(2)]
        values = torch.randn(2, 2, 4, 3, dtype=torch.float64)
        actual = transport(current, reference, values, observed)
        clean = values.masked_fill(~observed[:, None, :, None], 0)
        expected = ((current - reference) @ clean).masked_fill(~observed[:, None, :, None], 0)
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-13)
        torch.testing.assert_close(transport(current, reference, values + 19, observed), actual, atol=1e-14, rtol=1e-13)
        values[~observed[:, None, :, None].expand_as(values)] = float("nan")
        torch.testing.assert_close(transport(current, reference, values, observed), actual, atol=1e-14, rtol=1e-13)
        constant = torch.full_like(values, 17)
        torch.testing.assert_close(transport(current, reference, constant, observed), torch.zeros_like(actual), rtol=0, atol=0)

    def test_valid_copula_can_change_attention_without_transmitting_values(self) -> None:
        graph = torch.tensor([[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]], dtype=torch.float64)
        precision = torch.eye(4, dtype=torch.float64) - .2 * graph
        inverse = torch.linalg.inv(precision)
        scale = inverse.diag().mean()
        correlation = inverse / scale
        torch.testing.assert_close(correlation.diag(), torch.ones(4, dtype=torch.float64))
        self.assertGreater(float(torch.linalg.eigvalsh(correlation).min()), 0)
        relation = (torch.eye(4, dtype=torch.float64) - torch.linalg.inv(correlation))[None]
        relation = relation / (1 + torch.linalg.matrix_norm(relation, keepdim=True))
        observed = torch.ones(1, 5, dtype=torch.bool)
        summary = summarize(relation, observed[:, 1:])
        hidden = relation - summary
        torch.testing.assert_close(hidden.sum(-1), torch.zeros(1, 4, dtype=torch.float64), atol=1e-14, rtol=0)
        self.assertGreater(float(hidden.norm()), 0)
        logits = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
        logits[0, 0, 0, 1:] = torch.tensor([.35, .25, .25, .15], dtype=torch.float64).log()
        base = logits + potential(logits, observed, summary, "coupled")
        direction = potential(logits, observed, relation, "coupled") - potential(logits, observed, summary, "coupled")
        reference = torch.softmax(base, -1)
        values = torch.zeros(1, 1, 5, 1, dtype=torch.float64)
        values[0, 0, 0, 0] = 1
        values[0, 0, 1, 0] = -reference[0, 0, 0, 0] / reference[0, 0, 0, 1]
        for strength in (.1, .5, 1., 2.):
            current = torch.softmax(base + strength * direction, -1)
            self.assertGreater(float((current - reference)[0, 0, 0].abs().sum()), 0)
            torch.testing.assert_close(transport(current, reference, values, observed)[0, 0, 0], torch.zeros(1, dtype=torch.float64), atol=1e-13, rtol=0)
            changed = values.clone()
            changed[0, 0, 2, 0] = 1
            self.assertGreater(float(transport(current, reference, changed, observed)[0, 0, 0].abs()), 1e-6)

    def test_zero_first_order_transport_does_not_imply_zero_finite_response(self) -> None:
        observed = torch.ones(1, 3, dtype=torch.bool)
        reference = torch.full((1, 1, 3, 3), 1 / 3, dtype=torch.float64)
        direction = torch.tensor([-1., 0., 1.], dtype=torch.float64).expand_as(reference)
        values = torch.tensor([1., -2., 1.], dtype=torch.float64).reshape(1, 1, 3, 1)
        strength = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        output = transport(torch.softmax(strength * direction, -1), reference, values, observed)[0, 0, 0, 0]
        derivative, = torch.autograd.grad(output, strength)
        torch.testing.assert_close(derivative, torch.tensor(0., dtype=torch.float64), atol=1e-14, rtol=0)
        current = torch.softmax(.5 * direction, -1)
        expected = (2 * math.cosh(.5) - 2) / (2 * math.cosh(.5) + 1)
        torch.testing.assert_close(transport(current, reference, values, observed)[0, 0, 0, 0], torch.tensor(expected, dtype=torch.float64))

    def test_value_transport_obeys_the_value_diameter_bound(self) -> None:
        torch.manual_seed(52)
        observed = torch.ones(1, 5, dtype=torch.bool)
        values = torch.randn(1, 2, 5, 4, dtype=torch.float64)
        reference, current = [torch.softmax(torch.randn(1, 2, 5, 5, dtype=torch.float64), -1) for _ in range(2)]
        diameter = torch.cdist(values[0], values[0]).amax((-1, -2))
        bound = diameter[None, :, None] * (current - reference).abs().sum(-1) / 2
        self.assertTrue(torch.all(transport(current, reference, values, observed).norm(dim=-1) <= bound + 1e-13))

    def test_post_projection_transport_detects_a_value_null_update(self) -> None:
        torch.manual_seed(3047)
        block = ResidualBlock(self.config).double().eval()
        tokens = torch.randn(1, 7, self.config.dimension, dtype=torch.float64)
        observed = torch.ones(1, 7, dtype=torch.bool)
        relation = torch.tensor([[[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]]], dtype=torch.float64) / 5
        measurements = []
        expected = block(tokens, observed, relation, "coupled", measurements)
        self.assertGreater(float(measurements[0]["pair_attention_shift_tv"].detach()), 0)
        self.assertGreater(float(measurements[0]["pair_value_transport_rms"].detach()), 0)
        torch.testing.assert_close(block(tokens, observed, relation, "coupled"), expected, rtol=0, atol=0)
        with torch.no_grad():
            block.output.weight.zero_()
        measurements = []
        block(tokens, observed, relation, "coupled", measurements)
        self.assertGreater(float(measurements[0]["pair_attention_shift_tv"].detach()), 0)
        torch.testing.assert_close(measurements[0]["pair_value_transport_rms"], torch.zeros(1, dtype=torch.float64), rtol=0, atol=0)

    def test_continuous_logit_transport_has_a_finite_remainder_bound(self) -> None:
        torch.manual_seed(3047)
        observed = torch.tensor([[True, True, False, True, True], [False, False, False, False, False]])
        base = torch.randn(2, 2, 5, 5, dtype=torch.float64)
        reference = torch.softmax(base.masked_fill(~observed[:, None, None, :], -1e20), -1)
        direction = torch.randn_like(base)
        values = torch.randn(2, 2, 5, 3, dtype=torch.float64)
        tangent, bound = sensitivity(reference, direction, values, observed)
        for strength in (-2., -.2, 0., .3, 1., 3.):
            current = torch.softmax((base + strength * direction).masked_fill(~observed[:, None, None, :], -1e20), -1)
            actual = transport(current, reference, values, observed)
            error = torch.linalg.vector_norm(actual - strength * tangent, dim=-1)
            self.assertTrue(torch.all(error <= strength ** 2 * bound + 1e-13))
        shifted, shifted_bound = sensitivity(reference, direction + 17, values + 23, observed)
        torch.testing.assert_close(shifted, tangent, atol=1e-13, rtol=1e-12)
        torch.testing.assert_close(shifted_bound, bound, atol=1e-13, rtol=1e-12)
        step = 1e-5
        plus = torch.softmax((base + step * direction).masked_fill(~observed[:, None, None, :], -1e20), -1)
        minus = torch.softmax((base - step * direction).masked_fill(~observed[:, None, None, :], -1e20), -1)
        torch.testing.assert_close(transport(plus, minus, values, observed) / (2 * step), tangent, atol=1e-9, rtol=1e-8)

    def test_distinct_continuous_logits_can_have_zero_tangent_and_nonzero_response(self) -> None:
        observed = torch.ones(1, 4, dtype=torch.bool)
        reference = torch.full((1, 1, 4, 4), .25, dtype=torch.float64)
        delta = torch.tensor([-1.5, -.2, .6, 1.3], dtype=torch.float64)
        centered = delta - delta.mean()
        values = centered.square() - centered.square().mean()
        values = values - (values @ centered) / (centered @ centered) * centered
        values = values.reshape(1, 1, 4, 1)
        direction = delta.expand_as(reference)
        tangent, bound = sensitivity(reference, direction, values, observed)
        self.assertEqual(len(delta.unique()), 4)
        torch.testing.assert_close(tangent, torch.zeros_like(tangent), atol=1e-14, rtol=0)
        current = torch.softmax(.3 * direction, -1)
        actual = transport(current, reference, values, observed)
        self.assertGreater(float(actual.abs().max()), .001)
        self.assertTrue(torch.all(actual.abs().squeeze(-1) <= .3 ** 2 * bound + 1e-14))
        for scale in (1e-6, 1e-3):
            changed = values + scale * centered.reshape(1, 1, 4, 1)
            slope, _ = sensitivity(reference, direction, changed, observed)
            expected = scale * centered.square().mean()
            torch.testing.assert_close(slope, torch.full_like(slope, expected), atol=1e-14, rtol=1e-10)

    def test_transport_sensitivity_ignores_missing_nodes_and_rejects_bad_inputs(self) -> None:
        observed = torch.tensor([[True, False, False], [False, False, False]])
        reference = torch.zeros(2, 1, 3, 3, dtype=torch.float64)
        reference[0, 0, 0, 0] = 1
        values = torch.full((2, 1, 3, 2), float("nan"), dtype=torch.float64)
        values[0, 0, 0] = 3
        direction = torch.full_like(reference, float("inf"))
        direction[0, 0, 0, 0] = 2
        tangent, bound = sensitivity(reference, direction, values, observed)
        torch.testing.assert_close(tangent, torch.zeros_like(tangent), atol=0, rtol=0)
        torch.testing.assert_close(bound, torch.zeros_like(bound), atol=0, rtol=0)
        for damaged in (direction.float(), direction[:, :, :2], None):
            with self.assertRaises(ValueError):
                sensitivity(reference, damaged, values, observed)
        direction[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            sensitivity(reference, direction, values, observed)

    def test_projected_pair_tangent_and_bound_match_the_same_layer_path(self) -> None:
        torch.manual_seed(52)
        block = ResidualBlock(self.config).double().eval()
        tokens = torch.randn(2, 7, self.config.dimension, dtype=torch.float64)
        observed = torch.ones(2, 7, dtype=torch.bool)
        observed[1, 5:] = False
        relation = torch.randn(2, 4, 4, dtype=torch.float64)
        relation = (relation + relation.transpose(-1, -2)) / 10
        measurements = []
        expected = block(tokens, observed, relation, "coupled", measurements)
        qkv = block.qkv(block.norm(tokens.masked_fill(~observed[:, :, None], 0))).reshape(2, 7, 3, block.heads, block.width).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        base = query @ key.transpose(-1, -2) / math.sqrt(block.width)
        relation = relation.masked_fill(~(observed[:, 3:, None] & observed[:, None, 3:]), 0)
        strength = block.limit * torch.sigmoid(block.strength)
        full = strength * potential(base, observed, relation, "coupled")
        reduced = strength * potential(base, observed, summarize(relation, observed[:, 3:]), "coupled")
        reference = torch.softmax((base + reduced).masked_fill(~observed[:, None, None, :], -torch.inf), -1)
        current = torch.softmax((base + full).masked_fill(~observed[:, None, None, :], -torch.inf), -1)
        tangent, _ = sensitivity(reference, full - reduced, value, observed)
        error = transport(current, reference, value, observed) - tangent
        error = torch.nn.functional.linear(error.transpose(1, 2).reshape(2, 7, self.config.dimension), block.output.weight)
        measured_error = (error[:, :3].square().sum((1, 2)) / (3 * self.config.dimension)).sqrt()
        torch.testing.assert_close(measurements[0]["pair_transport_remainder_rms"], measured_error, atol=1e-13, rtol=1e-7)
        self.assertTrue(torch.all(measured_error <= measurements[0]["pair_transport_remainder_bound"] + 1e-13))
        torch.testing.assert_close(block(tokens, observed, relation, "coupled"), expected, atol=0, rtol=0)
        with torch.no_grad():
            block.output.weight.zero_()
        measurements = []
        block(tokens, observed, relation, "coupled", measurements)
        for name in ("pair_tangent_transport_rms", "pair_transport_remainder_rms", "pair_transport_remainder_bound"):
            torch.testing.assert_close(measurements[0][name], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)

    def test_reference_mixture_changes_pair_direction_with_the_content_state_fixed(self) -> None:
        observed = torch.ones(1, 3, dtype=torch.bool)
        logits = torch.zeros(1, 1, 3, 3, dtype=torch.float64)
        logits[0, 0, 0, 1:] = torch.tensor([.8, .2], dtype=torch.float64).log()
        relations = []
        for proportion in (0., .5, 1.):
            coefficient = (1 - 2 * proportion) * .8
            correlation = torch.tensor([[1., coefficient], [coefficient, 1.]], dtype=torch.float64)
            raw = torch.eye(2, dtype=torch.float64) - torch.linalg.inv(correlation)
            relations.append((raw / (1 + raw.norm()))[None])
        biases = [potential(logits, observed, graph, "coupled") for graph in relations]
        endpoint_contrasts = [bias[0, 0, 0, 1] - bias[0, 0, 0, 2] for bias in biases]
        self.assertLess(float(endpoint_contrasts[0] * endpoint_contrasts[2]), 0)
        torch.testing.assert_close(relations[1], torch.zeros_like(relations[1]), atol=0, rtol=0)
        values = torch.tensor([0., 1., -1.], dtype=torch.float64).reshape(1, 1, 3, 1)
        reference = torch.softmax(logits + biases[0], -1)
        current = torch.softmax(logits + biases[2], -1)
        tangent, bound = sensitivity(reference, biases[2] - biases[0], values, observed)
        actual = transport(current, reference, values, observed)
        self.assertTrue(torch.all((actual - tangent).abs().squeeze(-1) <= bound + 1e-13))

    def test_shrunken_reference_changes_obey_the_relation_continuity_bound(self) -> None:
        torch.manual_seed(3407)
        for _ in range(12):
            matrices = []
            for _ in range(2):
                raw = torch.randn(4, 4, dtype=torch.float64)
                covariance = raw @ raw.T
                diagonal = covariance.diag().sqrt()
                matrices.append(.9 * covariance / diagonal[:, None] / diagonal[None] + .1 * torch.eye(4, dtype=torch.float64))
            first, second = matrices
            precision, changed = torch.linalg.inv(first), torch.linalg.inv(second)
            difference = torch.linalg.matrix_norm(first - second)
            self.assertLessEqual(float((precision - changed).norm()), 100 * float(difference) + 1e-12)
            ranks = torch.randn(4, dtype=torch.float64)
            relations = [torch.diag(ranks) @ (torch.eye(4, dtype=torch.float64) - inverse) @ torch.diag(ranks) for inverse in (precision, changed)]
            normalized = [graph / (1 + graph.norm()) for graph in relations]
            distance = torch.linalg.matrix_norm(normalized[0] - normalized[1])
            self.assertLessEqual(float(distance), float((relations[0] - relations[1]).norm()) + 1e-12)
            self.assertLessEqual(float(distance), float(ranks.abs().max().square() * 100 * difference) + 1e-12)

    def test_value_transport_rejects_invalid_observed_probabilities(self) -> None:
        weights = torch.full((1, 1, 3, 3), 1 / 3, dtype=torch.float64)
        values = torch.ones(1, 1, 3, 2, dtype=torch.float64)
        observed = torch.ones(1, 3, dtype=torch.bool)
        for damaged in (weights * 2, weights * -1, weights * float("nan")):
            with self.assertRaises(ValueError):
                transport(damaged, weights, values, observed)
        with self.assertRaises(ValueError):
            transport(weights, weights, values.float(), observed)

    def test_pair_diagnostics_separate_available_information_from_local_use(self) -> None:
        torch.manual_seed(42)
        block = ResidualBlock(self.config).double().eval()
        tokens = torch.randn(2, 7, self.config.dimension, dtype=torch.float64)
        observed = torch.ones(2, 7, dtype=torch.bool)
        observed[1, 3:] = False
        graph = torch.tensor([[[0., 1., -1., 0.], [1., 0., 0., -1.], [-1., 0., 0., 1.], [0., -1., 1., 0.]]], dtype=torch.float64).repeat(2, 1, 1) / 5
        graph[1] = 0
        original = copy.deepcopy(block.qkv.state_dict())
        with torch.no_grad():
            block.qkv.weight.zero_()
            block.qkv.bias.zero_()
        measurements = []
        block(tokens, observed, graph, "coupled", measurements)
        uniform = measurements[0]
        torch.testing.assert_close(uniform["pair_relation_fraction"], torch.tensor([1., 0.], dtype=torch.float64))
        torch.testing.assert_close(uniform["pair_contrast_rms"], torch.zeros(2, dtype=torch.float64), atol=1e-14, rtol=0)
        torch.testing.assert_close(uniform["pair_attention_shift_tv"], torch.zeros(2, dtype=torch.float64), atol=1e-14, rtol=0)
        block.qkv.load_state_dict(original)
        measurements = []
        expected = block(tokens, observed, graph, "coupled", measurements)
        selected = measurements[0]
        torch.testing.assert_close(selected["pair_contrast_rms"], selected["attention_contrast_rms"])
        torch.testing.assert_close(selected["pair_attention_shift_tv"], selected["attention_shift_tv"])
        self.assertGreater(selected["pair_contrast_rms"][0], 0)
        self.assertGreater(selected["pair_attention_shift_tv"][0], 0)
        self.assertEqual(selected["pair_contrast_rms"][1], 0)
        changed_tokens = tokens.masked_fill(~observed[:, :, None], float("nan"))
        mask = observed[:, 3:]
        changed_graph = graph.masked_fill(~(mask[:, :, None] & mask[:, None, :]), float("nan"))
        measured = []
        actual = block(changed_tokens, observed, changed_graph, "coupled", measured)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name in selected:
            torch.testing.assert_close(measured[0][name], selected[name], rtol=0, atol=0)

    def test_uniform_readout_ignores_queries_and_respects_missing_anchors(self) -> None:
        torch.manual_seed(3047)
        graph = torch.randn(2, 4, 4)
        observed = torch.tensor([[True, False, True, True, False, True, False], [True, True, True, False, False, False, False]])
        first = potential(torch.randn(2, 2, 7, 7), observed, graph, "uniform")
        second = potential(torch.randn(2, 2, 7, 7) * 20, observed, graph, "uniform")
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.all(first[1] == 0))
        self.assertTrue(torch.all(first[0, :, 1] == 0))
        self.assertTrue(torch.all(first[0, :, :, 4] == 0))
        damaged = graph.clone()
        damaged[0, 1], damaged[0, :, 1] = 1000, 1000
        damaged[0, 3], damaged[0, :, 3] = -1000, -1000
        torch.testing.assert_close(first, potential(torch.randn(2, 2, 7, 7), observed, damaged, "uniform"))

    def test_uniform_and_coupled_agree_when_content_has_no_anchor_preference(self) -> None:
        graph = torch.tensor([[[0.2, -0.1, 0.3], [-0.1, 0.0, 0.2], [0.3, 0.2, -0.2]]])
        observed = torch.ones(1, 6, dtype=torch.bool)
        values = torch.zeros(1, 2, 6, 6)
        torch.testing.assert_close(potential(values, observed, graph, "coupled"), potential(values, observed, graph, "uniform"))
        observed[:, 4:] = False
        values = torch.randn(1, 2, 6, 6)
        torch.testing.assert_close(potential(values, observed, graph, "coupled"), potential(values, observed, graph, "uniform"))

    def test_nonzero_relation_can_have_zero_effective_attention_contrast(self) -> None:
        torch.manual_seed(3407)
        block = ResidualBlock(self.config).eval()
        tokens = torch.randn(2, 7, self.config.dimension)
        observed = torch.ones(2, 7, dtype=torch.bool)
        graph = torch.full((2, 4, 4), 0.1)
        diagnostics = []
        coupled = block(tokens, observed, graph, "coupled", diagnostics)
        plain = block(tokens, observed, graph, "unbiased")
        self.assertGreater(float(graph.norm()), 0)
        torch.testing.assert_close(coupled, plain, atol=1e-6, rtol=1e-6)
        self.assertLess(float(diagnostics[0]["attention_contrast_rms"].max().detach()), 1e-6)
        self.assertLess(float(diagnostics[0]["attention_shift_tv"].max().detach()), 1e-6)

    def test_opt_in_attention_diagnostics_leave_the_prediction_unchanged(self) -> None:
        torch.manual_seed(42)
        model = ResidualAttention({name: 4 for name in embeddings.STREAMS}, 3, self.config).eval()
        features = {name: torch.randn(2, 4) for name in embeddings.STREAMS}
        observed = torch.ones(2, 4, dtype=torch.bool)
        ranks, graph = torch.randn(2, 3), torch.randn(2, 3, 3)
        graph = graph + graph.transpose(-1, -2)
        mask = torch.tensor([[True, True, True], [False, False, False]])
        ordinary = model(features, observed, ranks, graph, mask)
        measured = model(features, observed, ranks, graph, mask, explain=True)
        torch.testing.assert_close(ordinary["logit"], measured["logit"], rtol=0, atol=0)
        self.assertTrue(torch.all(measured["attention_contrast_rms"] >= 0))
        self.assertTrue(torch.all((measured["attention_shift_tv"] >= 0) & (measured["attention_shift_tv"] <= 1)))
        self.assertEqual(float(measured["attention_contrast_rms"][1].detach()), 0)
        self.assertEqual(float(measured["attention_shift_tv"][1].detach()), 0)

# Author: Weiliang Zhu
# Email: wlzchina05@gmail.com
