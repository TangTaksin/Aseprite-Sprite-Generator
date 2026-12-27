import threading
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from src.sprite_pipeline import (
    GeneratedSpriteResult,
    SpriteGenerationSpec,
    SpritePipeline,
)


@patch("src.sprite_pipeline.is_lora_available", new=lambda name: True)
@patch("src.sprite_pipeline.is_model_available", new=lambda name: True)
class TestSpritePipeline(unittest.TestCase):
    def test_spec_from_dict_defaults(self):
        data = {
            "prompt": "pixel art hero",
            "steps": 25,
            "remove_background": True,
        }
        spec = SpriteGenerationSpec.from_dict(data)
        self.assertEqual(spec.prompt, "pixel art hero")
        self.assertEqual(spec.steps, 25)
        self.assertEqual(spec.negative_prompt, None)
        self.assertTrue(spec.remove_background)
        self.assertEqual(spec.pixel_width, 64)
        self.assertEqual(spec.pixel_height, 64)

    def test_validate_compatibility(self):
        model = "stabilityai/stable-diffusion-xl-base-1.0"
        SpritePipeline.validate_compatibility(model, "nerijs/pixel-art-xl")
        SpritePipeline.validate_compatibility(model, None)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            SpritePipeline.validate_compatibility(model, "classic_v15_lora.safetensors")

    def test_only_given_settings_override_model_defaults(self):
        mm, ip = MagicMock(), MagicMock()
        ip.process_for_pixel_art.return_value = Image.new("RGB", (64, 64))
        mm.generate_image.return_value = (Image.new("RGB", (64, 64)), 1)
        optional = {"num_inference_steps", "guidance_scale", "negative_prompt"}
        pipeline = SpritePipeline(mm, ip)
        pipeline.render_sprite(SpriteGenerationSpec(prompt="x", model_name="a_xl", negative_prompt=""))
        self.assertFalse(optional & set(mm.generate_image.call_args.kwargs))
        pipeline.render_sprite(
            SpriteGenerationSpec(prompt="x", model_name="a_xl", steps=9, guidance_scale=0.0, negative_prompt="n")
        )
        sent = mm.generate_image.call_args.kwargs
        self.assertEqual([sent[name] for name in sorted(optional)], [0.0, "n", 9])

    def test_empty_prompt_raises_value_error(self):
        pipeline = SpritePipeline()
        spec = SpriteGenerationSpec(prompt="   ")
        with self.assertRaises(ValueError):
            pipeline.render_sprite(spec)

    def test_render_sprite_mock_flow(self):
        mock_mm = MagicMock(low_vram=True)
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
        )

        result = pipeline.render_sprite(spec)
        self.assertIsInstance(result, GeneratedSpriteResult)
        self.assertEqual(result.seed, 12345)
        self.assertEqual(result.base64_data, "dGVzdF9iYXNlNjQ=")
        mock_ip.remove_background.assert_called_once_with(dummy_img, threshold=0.5, keep_on_gpu=False)
        mock_ip.process_for_pixel_art.assert_called_once()

    def test_render_sprite_cancellation(self):
        mock_mm = MagicMock()
        mock_ip = MagicMock()

        dummy_img = Image.new("RGB", (64, 64), (255, 0, 0))
        mock_mm.load_model.return_value = True
        mock_mm.default_settings = {}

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
        mock_mm.load_model.assert_called_once_with("stabilityai/stable-diffusion-xl-base-1.0")
        call_kwargs = mock_mm.generate_image.call_args[1]
        self.assertEqual(call_kwargs["lora_model"], "nerijs/pixel-art-xl")

    def test_palette_is_checked_and_passed_on(self):
        for bad in ([], "red", [[1, 2]], [[0, 0, 256]], [[0, 0, 1.5]], [[0, 0, True]], [[0, 0, 0]] * 257):
            with self.assertRaisesRegex(ValueError, "Palette"):
                SpriteGenerationSpec.from_dict({"prompt": "x", "palette": bad}).validate()
        mm, ip = MagicMock(), MagicMock()
        ip.process_for_pixel_art.return_value = Image.new("RGB", (64, 64), (1, 2, 3))
        mm.generate_image.return_value = (Image.new("RGB", (64, 64)), 1)
        spec = SpriteGenerationSpec.from_dict({"prompt": "x", "model_name": "a_xl", "palette": [[1, 2, 3]]})
        SpritePipeline(mm, ip).render_sprite(spec)
        self.assertEqual(ip.process_for_pixel_art.call_args.kwargs["palette"], [[1, 2, 3]])

    def test_checks_and_stray_pixel_option_reach_the_result(self):
        image = Image.new("RGB", (16, 16), (200, 200, 200))
        image.putpixel((8, 8), (190, 190, 190))
        manager, processor = MagicMock(low_vram=False), MagicMock()
        manager.load_model.return_value = True
        manager.generate_image.return_value = (image, 1)
        processor.process_for_pixel_art.return_value = image
        processor.image_to_base64.return_value = ""
        pipeline = SpritePipeline(model_manager=manager, image_processor=processor)
        off = pipeline.render_sprite(SpriteGenerationSpec(prompt="x"))
        on = pipeline.render_sprite(SpriteGenerationSpec(prompt="x", remove_stray_pixels=True))
        self.assertEqual((off.checks["colors"], off.checks["removed_pixels"]), (2, 0))
        self.assertEqual((on.checks["colors"], on.checks["removed_pixels"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
