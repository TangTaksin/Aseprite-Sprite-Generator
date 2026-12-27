import unittest

import numpy as np
from PIL import Image

from src.pixelizer import build_palette, pixelize


def art(size, seed=0, colors=6):
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, (colors, 3))
    return palette[rng.integers(0, colors, (size, size))].astype(np.uint8)


class TestPixelizer(unittest.TestCase):
    def test_clean_pixel_art_is_reproduced_exactly(self):
        for size, scale in ((64, 16), (32, 16), (128, 8)):
            source = art(size)
            sprite, alpha = pixelize(Image.fromarray(source.repeat(scale, 0).repeat(scale, 1)), None, (size, size), 16)
            self.assertIsNone(alpha)
            np.testing.assert_array_equal(np.asarray(sprite), source)

    def test_specks_and_soft_edges_do_not_leak_into_the_sprite(self):
        source = art(16)
        large = source.repeat(16, 0).repeat(16, 1)
        large[7:10, 7:10] = (255, 0, 255)
        large[::16] = 255
        large[:, ::16] = 0
        sprite, _ = pixelize(Image.fromarray(large), None, (16, 16), 16)
        np.testing.assert_array_equal(np.asarray(sprite), source)

    def test_small_details_keep_their_color(self):
        gradient = np.linspace(180, 250, 64).astype(np.uint8)
        source = np.stack([np.tile(gradient, (64, 1))] * 3, axis=2)
        source[30:32, 30:32] = (0, 190, 230)
        sprite, _ = pixelize(Image.fromarray(source.repeat(8, 0).repeat(8, 1)), None, (64, 64), 8)
        eye = np.asarray(sprite)[30, 30].astype(int)
        self.assertLess(np.abs(eye - (0, 190, 230)).max(), 12)

    def test_color_limit(self):
        noise = Image.fromarray(np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8))
        for colors in (2, 16, 256):
            sprite, _ = pixelize(noise, None, (64, 64), colors)
            self.assertLessEqual(len(sprite.getcolors(4096)), colors)

    def test_removed_background_does_not_tint_the_edge(self):
        source = np.full((64, 64, 3), (0, 255, 0), np.uint8)
        alpha = np.zeros((64, 64), np.uint8)
        source[:, 7:] = (200, 30, 30)
        alpha[:, 7:] = 255
        sprite, mask = pixelize(Image.fromarray(source), Image.fromarray(alpha), (4, 4), 8)
        self.assertEqual(np.asarray(mask)[0].tolist(), [255] * 4)
        self.assertEqual(sprite.getcolors(), [(16, (200, 30, 30))])

    def test_fully_transparent_and_uneven_sizes(self):
        image = Image.fromarray(art(100))
        sprite, mask = pixelize(image, Image.new("L", (100, 100), 0), (48, 40), 16)
        self.assertEqual((sprite.size, mask.getextrema()), ((48, 40), (0, 0)))
        self.assertEqual(pixelize(image, None, (48, 40), 16)[0].size, (48, 40))
        self.assertEqual(pixelize(Image.new("RGB", (8, 8)), None, (32, 32), 16)[0].size, (32, 32))

    def test_result_is_repeatable(self):
        noise = np.random.default_rng(2).integers(0, 256, (5000, 3), dtype=np.uint8)
        np.testing.assert_array_equal(build_palette(noise, 16), build_palette(noise, 16))

    def test_locked_palette_is_the_only_source_of_colors(self):
        palette = np.array([(0, 0, 0), (250, 250, 250), (200, 40, 40)], np.uint8)
        noise = np.random.default_rng(3).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        sprite, _ = pixelize(Image.fromarray(noise), None, (32, 32), 2, palette)
        used = {color for _, color in sprite.getcolors()}
        self.assertEqual(used - {tuple(c) for c in palette.tolist()}, set())
        self.assertEqual(len(used), 3)

    def test_uneven_plain_background_becomes_one_color(self):
        rng = np.random.default_rng(4)
        source = np.full((128, 128, 3), (252, 190, 184), np.int16)
        source += rng.integers(-2, 3, (32, 32, 1)).repeat(4, 0).repeat(4, 1).astype(np.int16)
        source[40:88, 40:88] = rng.integers(0, 120, (12, 12, 3)).repeat(4, 0).repeat(4, 1)
        source[60:68, 60:68] = (255, 215, 205)
        for palette in (None, np.array([(252, 190, 184), (251, 189, 183), (253, 191, 185), (0, 0, 0)], np.uint8)):
            sprite, _ = pixelize(Image.fromarray(source.astype(np.uint8)), None, (32, 32), 64, palette)
            result = np.asarray(sprite).copy()
            background = np.ones((32, 32), bool)
            background[10:22, 10:22] = False
            self.assertEqual(len(np.unique(result[background], axis=0)), 1)
            if palette is None:
                self.assertFalse((result[16, 16] == result[0, 0]).all())

    def test_scene_without_plain_background_keeps_its_shades(self):
        ramp = np.linspace(40, 220, 32).astype(np.uint8)
        source = np.stack([np.tile(ramp[:, None], (1, 32))] * 3, axis=2).repeat(4, 0).repeat(4, 1)
        sprite, _ = pixelize(Image.fromarray(source), None, (32, 32), 64)
        self.assertEqual(len(sprite.getcolors()), 32)

    def test_grid_follows_shifted_pixel_art_only(self):
        source = art(32)
        large = source.repeat(16, 0).repeat(16, 1)
        shifted = np.roll(large, (5, 5), (0, 1))
        sprite, _ = pixelize(Image.fromarray(shifted), None, (32, 32), 16)
        np.testing.assert_array_equal(np.asarray(sprite)[1:-1, 1:-1], source[1:-1, 1:-1])

    def test_thin_dark_lines_survive(self):
        image = np.full((256, 256, 3), 230, np.uint8)
        image[:, 100:106] = 20
        sprite, _ = pixelize(Image.fromarray(image), None, (16, 16), 8)
        self.assertTrue((np.asarray(sprite)[:, 6] < 60).all())


if __name__ == "__main__":
    unittest.main()
