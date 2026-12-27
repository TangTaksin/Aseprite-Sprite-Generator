"""Regression tests for previously encountered bugs."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.tuners_utils import BaseTunerLayer
from PIL import Image

from src.models_manager import ModelManager
from src.prompt_encoder import PromptEncoder
from src.sprite_pipeline import SpriteGenerationSpec, SpritePipeline


class FakeLoraPipeline:
    """Minimal pipeline using real PEFT LoRA layers to test fusing and weight restoration."""

    def __init__(self):
        self.unet = torch.nn.Sequential(torch.nn.Linear(8, 8)).to(torch.bfloat16)

    def load_lora_weights(self, *_args, adapter_name, **_kwargs):
        inject_adapter_in_model(LoraConfig(r=2, target_modules=["0"], init_lora_weights=False), self.unet, adapter_name)

    def set_adapters(self, name, strength):
        self.unet[0].set_scale(name, strength)

    def fuse_lora(self, components):
        assert components == ["unet"]
        self.unet[0].merge()

    def unload_lora_weights(self):
        if isinstance(self.unet[0], BaseTunerLayer):
            self.unet[0] = self.unet[0].get_base_layer()


class TestLoraFusion(unittest.TestCase):
    def setUp(self):
        self.mm = ModelManager()
        self.mm.pipeline = self.pipe = FakeLoraPipeline()
        self.original = self.pipe.unet[0].weight.detach().clone()

    def test_fuse_then_restore_is_bit_exact(self):
        for name, strength in [("org/a", 1.0), ("org/a", 0.5), ("org/b", 0.5)]:
            self.mm._sync_lora(name, strength)
            self.assertNotIsInstance(self.pipe.unet[0], BaseTunerLayer)
            self.assertFalse(torch.equal(self.pipe.unet[0].weight, self.original))
        self.mm._sync_lora(None, 1.0)
        self.assertTrue(torch.equal(self.pipe.unet[0].weight, self.original))
        self.assertEqual((self.mm._fused_layers, self.mm._original_weights), ([], {}))

    def test_original_weights_are_copied_once_and_freed_on_offload(self):
        self.mm._sync_lora("org/a", 1.0)
        kept = self.mm._original_weights["unet", "0"]
        with patch("src.models_manager.psutil.virtual_memory", return_value=SimpleNamespace(available=0)):
            self.mm._sync_lora("org/b", 1.0)
        self.assertIs(self.mm._original_weights["unet", "0"], kept)
        self.assertNotIsInstance(self.pipe.unet[0], BaseTunerLayer)
        self.mm._offload_current_pipeline()
        self.assertEqual(self.pipe.unet[0].weight.data_ptr(), kept.data_ptr())
        self.assertEqual(self.mm._original_weights, {})
        self.assertTrue(torch.equal(self.pipe.unet[0].weight, self.original))

    def test_low_ram_keeps_lora_unfused(self):
        with patch("src.models_manager.psutil.virtual_memory", return_value=SimpleNamespace(available=0)):
            self.mm._sync_lora("org/a", 0.5)
        self.assertIsInstance(self.pipe.unet[0], BaseTunerLayer)
        self.mm._sync_lora(None, 1.0)
        self.assertTrue(torch.equal(self.pipe.unet[0].weight, self.original))

    def test_fuse_failure_falls_back_to_unfused(self):
        def broken_fuse(components):
            self.pipe.unet[0].merge()
            raise RuntimeError("boom")

        self.pipe.fuse_lora = broken_fuse
        self.mm._sync_lora("org/a", 0.5)
        layer = self.pipe.unet[0]
        self.assertIsInstance(layer, BaseTunerLayer)
        self.assertFalse(layer.merged)
        self.assertTrue(torch.equal(layer.get_base_layer().weight, self.original))


class TestStepCallback(unittest.TestCase):
    def test_cfg_cutoff_keeps_positive_half_once(self):
        pipe = SimpleNamespace(_guidance_scale=7.0)
        callback = ModelManager._build_step_callback(None, 2)
        inputs = {"prompt_embeds": torch.tensor([[0.0], [1.0]])}
        self.assertIs(callback(pipe, 0, None, inputs), inputs)
        self.assertEqual(callback(pipe, 1, None, inputs)["prompt_embeds"].tolist(), [[1.0]])
        self.assertEqual(pipe._guidance_scale, 1.0)

    def test_cancel_wins_over_cutoff(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(InterruptedError):
            ModelManager._build_step_callback(event, 1)(SimpleNamespace(), 0, None, {})


class TestRegressions(unittest.TestCase):
    def tearDown(self):
        PromptEncoder.clear_cache()

    def test_lru_does_not_evict_requested_model(self):
        mm = ModelManager()
        mm.device = "cpu"
        loads = []

        def fake_load(name, *_args):
            loads.append(name)
            return MagicMock()

        mm._load_pipeline_from_disk = fake_load
        for name in ["A.xl", "B.xl", "C.xl", "A.xl", "B.xl", "C.xl"]:
            self.assertTrue(mm.load_model(name))
        self.assertEqual(loads, ["A.xl", "B.xl", "C.xl"])

    def test_invalid_spec_rejected_before_model_load(self):
        bad_specs = [
            {"colors": 1}, {"colors": 300}, {"pixel_width": 0}, {"width": 1001}, {"height": 0},
        ]
        for bad in bad_specs:
            with self.subTest(bad=bad):
                mm = MagicMock()
                pipeline = SpritePipeline(mm, MagicMock())
                with self.assertRaises(ValueError):
                    pipeline.render_sprite(SpriteGenerationSpec(prompt="x", **bad))
                mm.load_model.assert_not_called()

    def test_strength_change_invalidates_embeddings(self):
        mm = ModelManager()
        mm.pipeline = MagicMock()
        mm.current_lora = "l"
        mm.current_lora_strength = 0.5
        PromptEncoder._cache["k"] = {}
        mm._sync_lora("l", 0.8)
        mm.pipeline.set_adapters.assert_called_once_with("sprite_lora", 0.8)
        self.assertFalse(PromptEncoder._cache)

    def test_lora_switch_invalidates_embeddings_and_reapplies_strength(self):
        mm = ModelManager()
        mm.pipeline = MagicMock()
        mm._apply_scheduler = MagicMock()
        mm._sync_lora("org/a", 0.8)
        PromptEncoder._cache["k"] = {}
        mm._sync_lora("org/b", 0.8)
        self.assertFalse(PromptEncoder._cache)
        self.assertEqual(mm.pipeline.set_adapters.call_count, 2)

    @patch("src.sprite_pipeline.is_model_available", new=lambda name: True)
    def test_background_failure_keeps_image_and_warns(self):
        mm, ip = MagicMock(), MagicMock()
        raw = Image.new("RGB", (64, 64))
        mm.default_settings = {}
        mm.generate_image.return_value = (raw, 1)
        ip.remove_background.side_effect = RuntimeError("boom")
        ip.process_for_pixel_art.return_value = raw
        ip.image_to_base64.return_value = "x"
        result = SpritePipeline(mm, ip).render_sprite(
            SpriteGenerationSpec(prompt="x", remove_background=True)
        )
        self.assertIs(ip.process_for_pixel_art.call_args.args[0], raw)
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("boom", result.warnings[0])


if __name__ == "__main__":
    unittest.main()
