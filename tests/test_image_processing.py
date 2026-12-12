import base64
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image
import torch

from src.image_processing import ImageProcessor


class TestImageProcessing(unittest.TestCase):
    def setUp(self):
        self.proc = ImageProcessor(device="cpu", offline_mode=True)

    def test_process_for_pixel_art_standard_and_alpha_threshold(self):
        img = Image.new("RGBA", (128, 128), (200, 100, 50, 200))
        # Bottom half transparent below threshold
        for y in range(64, 128):
            for x in range(128):
                img.putpixel((x, y), (200, 100, 50, 50))

        out = self.proc.process_for_pixel_art(
            img,
            target_size=(32, 32),
            colors=8,
            alpha_threshold=128,
            enhance_contrast=1.2,
            sharpen_amount=1.0,
            pixel_snapping=False,
        )
        self.assertEqual(out.size, (32, 32))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((0, 0))[3], 255)
        self.assertEqual(out.getpixel((0, 31))[3], 0)

    def test_process_for_pixel_art_pixel_snapping_and_fallback(self):
        img = Image.new("RGB", (64, 64), (10, 120, 240))
        out = self.proc.process_for_pixel_art(
            img,
            target_size=(16, 16),
            colors=4,
            pixel_snapping=True,
        )
        self.assertEqual(out.size, (16, 16))

        with patch("src.image_processing.PixelSnapper.snap", side_effect=RuntimeError("snap fail")):
            fallback_out = self.proc.process_for_pixel_art(
                img,
                target_size=(16, 16),
                colors=4,
                pixel_snapping=True,
            )
            self.assertEqual(fallback_out.size, (16, 16))

    def test_process_for_pixel_art_invalid_colors_raises(self):
        img = Image.new("RGB", (32, 32), (0, 0, 0))
        with self.assertRaises(ValueError):
            self.proc.process_for_pixel_art(img, colors=1)

    def test_image_to_base64_converts_to_rgba(self):
        img = Image.new("RGB", (4, 4), (1, 2, 3))
        b64 = self.proc.image_to_base64(img)
        raw = base64.b64decode(b64)
        self.assertEqual(len(raw), 4 * 4 * 4)

    def test_load_segmentation_model_uses_float32_on_cpu(self):
        mock_model = MagicMock()
        with patch("src.image_processing.AutoModelForImageSegmentation.from_pretrained", return_value=mock_model) as mock_load:
            ok = self.proc.load_segmentation_model()
            self.assertTrue(ok)
            self.assertEqual(mock_load.call_args.kwargs["torch_dtype"], torch.float32)
            mock_model.to.assert_called_with("cpu")
            mock_model.eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
