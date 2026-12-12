import threading
import unittest
from unittest.mock import MagicMock
from PIL import Image

from src.sprite_pipeline import (
    GeneratedSpriteResult,
    SpriteGenerationSpec,
    SpritePipeline,
)


class TestSpritePipeline(unittest.TestCase):
    def test_spec_from_dict_defaults(self):
        data = {
            "prompt": "pixel art hero",
            "steps": 25,
            "remove_background": True,
        }
        defaults = {
            "negative_prompt": "blurry",
            "num_inference_steps": 16,
            "guidance_scale": 7.5,
        }
        spec = SpriteGenerationSpec.from_dict(data, defaults=defaults)
        self.assertEqual(spec.prompt, "pixel art hero")
        self.assertEqual(spec.steps, 25)
        self.assertEqual(spec.negative_prompt, "blurry")
        self.assertTrue(spec.remove_background)
        self.assertEqual(spec.pixel_width, 64)
        self.assertEqual(spec.pixel_height, 64)

    def test_validate_compatibility_success(self):
        pipeline = SpritePipeline()
        # SDXL with SDXL LoRA
        err = pipeline.validate_compatibility(
            model_name="stabilityai/stable-diffusion-xl-base-1.0",
            lora_name="nerijs/pixel-art-xl",
        )
        self.assertIsNone(err)

        # None LoRA is always compatible
        err_none = pipeline.validate_compatibility(
            model_name="stabilityai/stable-diffusion-xl-base-1.0",
            lora_name="None",
        )
        self.assertIsNone(err_none)

    def test_validate_compatibility_mismatch(self):
        pipeline = SpritePipeline()
        # SDXL model with SD 1.5 LoRA (does not have xl/pony keywords)
        err = pipeline.validate_compatibility(
            model_name="stabilityai/stable-diffusion-xl-base-1.0",
            lora_name="classic_v15_lora.safetensors",
        )
        self.assertIsNotNone(err)
        self.assertIn("incompatible", err.lower())

    def test_empty_prompt_raises_value_error(self):
        pipeline = SpritePipeline()
        spec = SpriteGenerationSpec(prompt="   ")
        with self.assertRaises(ValueError):
            pipeline.render_sprite(spec)

    def test_render_sprite_mock_flow(self):
        mock_mm = MagicMock()
        mock_ip = MagicMock()

        dummy_img = Image.new("RGB", (64, 64), (255, 0, 0))
        mock_mm.load_model.return_value = True
        mock_mm.generate_image.return_value = (dummy_img, 12345)
        mock_mm.default_settings = {"num_inference_steps": 16, "guidance_scale": 7.5}

        mock_ip.remove_background.return_value = dummy_img
        mock_ip.process_for_pixel_art.return_value = dummy_img
        mock_ip.image_to_base64.return_value = "dGVzdF9iYXNlNjQ="

        pipeline = SpritePipeline(model_manager=mock_mm, image_processor=mock_ip)
        spec = SpriteGenerationSpec(
            prompt="pixel knight",
            remove_background=True,
            pixel_snapping=True,
        )

        result = pipeline.render_sprite(spec)
        self.assertIsInstance(result, GeneratedSpriteResult)
        self.assertEqual(result.seed, 12345)
        self.assertEqual(result.base64_data, "dGVzdF9iYXNlNjQ=")
        mock_ip.remove_background.assert_called_once_with(dummy_img, threshold=0.5, auto_offload=None)
        mock_ip.process_for_pixel_art.assert_called_once()

    def test_render_sprite_cancellation(self):
        mock_mm = MagicMock()
        mock_ip = MagicMock()

        dummy_img = Image.new("RGB", (64, 64), (255, 0, 0))
        mock_mm.load_model.return_value = True
        mock_mm.default_settings = {}

        # Simulate user cancelling during generation
        cancel_event = threading.Event()
        cancel_event.set()

        mock_mm.generate_image.return_value = (dummy_img, 999)

        pipeline = SpritePipeline(model_manager=mock_mm, image_processor=mock_ip)
        spec = SpriteGenerationSpec(prompt="pixel knight")

        with self.assertRaises(InterruptedError):
            pipeline.render_sprite(spec, cancel_event=cancel_event)


    def test_render_sprite_with_architecture_tags(self):
        mock_mm = MagicMock()
        mock_ip = MagicMock()

        dummy_img = Image.new("RGB", (64, 64), (255, 0, 0))
        mock_mm.load_model.return_value = True
        mock_mm.generate_image.return_value = (dummy_img, 12345)
        mock_mm.default_settings = {}
        mock_ip.process_for_pixel_art.return_value = dummy_img
        mock_ip.image_to_base64.return_value = "base64"

        pipeline = SpritePipeline(model_manager=mock_mm, image_processor=mock_ip)
        spec = SpriteGenerationSpec(
            prompt="pixel knight",
            model_name="[SDXL] stabilityai/stable-diffusion-xl-base-1.0",
            lora_model="[SDXL] nerijs/pixel-art-xl",
        )

        result = pipeline.render_sprite(spec)
        self.assertIsInstance(result, GeneratedSpriteResult)
        # Verify stripped model name passed to load_model
        mock_mm.load_model.assert_called_once_with("stabilityai/stable-diffusion-xl-base-1.0")
        # Verify stripped lora passed to generate_image
        call_kwargs = mock_mm.generate_image.call_args[1]
        self.assertEqual(call_kwargs["lora_model"], "nerijs/pixel-art-xl")


if __name__ == "__main__":
    unittest.main()
