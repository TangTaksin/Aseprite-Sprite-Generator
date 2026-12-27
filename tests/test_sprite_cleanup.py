import unittest

import numpy as np
from PIL import Image

from src.sprite_cleanup import check_sprite, remove_stray_pixels

GRAY, NEAR, BLUE = (200, 200, 200), (190, 190, 190), (0, 120, 255)


def canvas(color=GRAY, size=32):
    return np.full((size, size, 3), color, np.uint8)


class TestSpriteCleanup(unittest.TestCase):
    def test_noise_is_removed_but_rare_details_and_lines_stay(self):
        pixels = canvas()
        pixels[5, 5] = NEAR
        pixels[10, 10] = BLUE
        for i in range(6):
            pixels[20 + i, 20 + i] = NEAR
        cleaned, removed = remove_stray_pixels(Image.fromarray(pixels))
        result = np.asarray(cleaned)
        self.assertEqual((cleaned.mode, removed), ("RGB", 1))
        self.assertEqual(tuple(result[5, 5]), GRAY)
        self.assertEqual(tuple(result[10, 10]), BLUE)
        self.assertEqual(tuple(result[22, 22]), NEAR)

    def test_floating_pixel_becomes_transparent(self):
        rgba = np.zeros((32, 32, 4), np.uint8)
        rgba[10:20, 10:20] = (*GRAY, 255)
        rgba[2, 2] = (*GRAY, 255)
        cleaned, removed = remove_stray_pixels(Image.fromarray(rgba))
        self.assertEqual((removed, cleaned.getpixel((2, 2))), (1, (0, 0, 0, 0)))
        self.assertEqual(cleaned.getpixel((10, 10)), (*GRAY, 255))

    def test_empty_sprite(self):
        empty = Image.new("RGBA", (8, 8))
        self.assertEqual(remove_stray_pixels(empty)[1], 0)
        checks, problems = check_sprite(empty, 8, background_removed=True)
        self.assertEqual((checks["transparent_percent"], checks["touches_edges"]), (100, []))
        self.assertIn("whole image", problems[0])

    def test_touched_edges(self):
        pixels = canvas()
        pixels[10:, 10:20] = BLUE
        checks, problems = check_sprite(Image.fromarray(pixels), 8)
        self.assertEqual((checks["touches_edges"], checks["colors"], problems), (["bottom"], 2, []))
        noise = np.random.default_rng(0).integers(0, 256, (32, 32, 3)).astype(np.uint8)
        self.assertIsNone(check_sprite(Image.fromarray(noise), 256)[0]["touches_edges"])

    def test_problems_are_reported(self):
        pixels = canvas()
        pixels[3, 3], pixels[4, 4] = BLUE, NEAR
        image = Image.fromarray(pixels)
        self.assertIn("limit of 2", check_sprite(image, 2)[1][0])
        self.assertIn("palette", check_sprite(image, 8, palette=[list(GRAY)])[1][0])
        self.assertIn("nothing to remove", check_sprite(image, 8, background_removed=True)[1][0])
        soft = image.convert("RGBA")
        soft.putalpha(128)
        self.assertIn("partly transparent", check_sprite(soft, 8)[1][0])
