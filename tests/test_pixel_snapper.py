import unittest
import numpy as np
from PIL import Image

from src.pixel_snapper import (
    PixelSnapper,
    compute_profiles,
    estimate_step_size,
    resolve_step_sizes,
    walk,
    sanitize_cuts,
    snap_uniform_cuts,
    stabilize_cuts,
    stabilize_both_axes,
    resample,
    resample_alpha,
)


class TestPixelSnapper(unittest.TestCase):
    def setUp(self):
        # Create a synthetic 16x16 pixel-art checkerboard scaled to 64x64
        base = np.zeros((16, 16, 3), dtype=np.uint8)
        base[::2, ::2] = [255, 0, 0]
        base[1::2, 1::2] = [0, 255, 0]
        self.synth_img = Image.fromarray(base).resize((64, 64), Image.NEAREST)
        self.synth_alpha = Image.new("L", (64, 64), 255)

    def test_compute_profiles(self):
        arr = np.array(self.synth_img)
        col_proj, row_proj = compute_profiles(arr)
        self.assertEqual(len(col_proj), 64)
        self.assertEqual(len(row_proj), 64)
        self.assertTrue(np.any(col_proj > 0))
        self.assertTrue(np.any(row_proj > 0))

    def test_compute_profiles_small_image_raises(self):
        tiny = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            compute_profiles(tiny)

    def test_sanitize_cuts(self):
        cuts = [-5, 0, 10, 10, 25, 70]
        sanitized = sanitize_cuts(cuts, limit=50)
        self.assertEqual(sanitized[0], 0)
        self.assertEqual(sanitized[-1], 50)
        self.assertEqual(sanitized, [0, 10, 25, 50])

    def test_estimate_and_resolve_step_sizes(self):
        arr = np.array(self.synth_img)
        col_proj, row_proj = compute_profiles(arr)
        step_x = estimate_step_size(col_proj)
        step_y = estimate_step_size(row_proj)
        resolved_x, resolved_y = resolve_step_sizes(step_x, step_y, 64, 64, fallback_target_segments=16)
        self.assertGreater(resolved_x, 0)
        self.assertGreater(resolved_y, 0)

    def test_walk_cuts(self):
        profile = np.ones(64, dtype=np.float64) * 10
        cuts = walk(profile, step_size=4.0, limit=64)
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], 64)
        self.assertTrue(len(cuts) >= 15)

    def test_snap_uniform_cuts(self):
        profile = np.ones(64, dtype=np.float64) * 5
        cuts = snap_uniform_cuts(profile, limit=64, target_step=16.0, min_required=4)
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], 64)
        self.assertEqual(len(cuts), 5)  # [0, 16, 32, 48, 64]

    def test_stabilize_both_axes(self):
        profile_x = np.ones(64, dtype=np.float64) * 5
        profile_y = np.ones(64, dtype=np.float64) * 5
        raw_cols = [0, 16, 32, 48, 64]
        raw_rows = [0, 16, 32, 48, 64]
        single = stabilize_cuts(profile_x, raw_cols, 64, raw_rows, 64)
        self.assertEqual(single[0], 0)
        self.assertEqual(single[-1], 64)
        cols, rows = stabilize_both_axes(profile_x, profile_y, raw_cols, raw_rows, 64, 64)
        self.assertEqual(cols[0], 0)
        self.assertEqual(cols[-1], 64)
        self.assertEqual(rows[0], 0)
        self.assertEqual(rows[-1], 64)

    def test_resample_rgb_and_alpha(self):
        img_np = np.array(self.synth_img)
        alpha_np = np.array(self.synth_alpha)
        cuts = [0, 16, 32, 48, 64]
        rgb_resampled = resample(img_np, cuts, cuts)
        alpha_resampled = resample_alpha(alpha_np, cuts, cuts)

        self.assertEqual(rgb_resampled.shape, (4, 4, 3))
        self.assertEqual(alpha_resampled.shape, (4, 4))
        self.assertEqual(alpha_resampled[0, 0], 255)

    def test_pixel_snapper_snap_full_pipeline(self):
        snapped_rgb, snapped_alpha = PixelSnapper.snap(
            image=self.synth_img,
            target_size=(16, 16),
            colors=4,
            alpha=self.synth_alpha,
        )
        self.assertIsInstance(snapped_rgb, Image.Image)
        self.assertIsInstance(snapped_alpha, Image.Image)
        self.assertGreater(snapped_rgb.width, 0)
        self.assertGreater(snapped_rgb.height, 0)

    def test_resample_vectorized_matches_bruteforce_with_ties_and_nonuniform_cuts(self):
        rng = np.random.default_rng(42)
        palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]], dtype=np.uint8)
        idx = rng.integers(0, len(palette), size=(30, 36))
        img_np = palette[idx]
        alpha_np = rng.choice(np.array([0, 128, 255], dtype=np.uint8), size=(30, 36))

        # Force exact ties in top-left cell (2x2 with 2 red + 2 blue)
        img_np[0:2, 0:2] = np.array([
            [[255, 0, 0], [0, 0, 255]],
            [[0, 0, 255], [255, 0, 0]],
        ], dtype=np.uint8)

        cols = [0, 2, 7, 15, 24, 36]
        rows = [0, 2, 9, 17, 30]

        rgb_out = resample(img_np, cols, rows)
        alpha_out = resample_alpha(alpha_np, cols, rows)

        # Reference brute-force majority vote (smallest packed/alpha value wins ties)
        expected_rgb = np.zeros((len(rows) - 1, len(cols) - 1, 3), dtype=np.uint8)
        expected_alpha = np.zeros((len(rows) - 1, len(cols) - 1), dtype=np.uint8)
        for yi, (ys, ye) in enumerate(zip(rows[:-1], rows[1:])):
            for xi, (xs, xe) in enumerate(zip(cols[:-1], cols[1:])):
                cell = img_np[ys:ye, xs:xe].reshape(-1, 3)
                packed = (
                    (cell[:, 0].astype(np.uint32) << 16)
                    | (cell[:, 1].astype(np.uint32) << 8)
                    | cell[:, 2].astype(np.uint32)
                )
                vals, counts = np.unique(packed, return_counts=True)
                best = vals[np.argmax(counts)]
                expected_rgb[yi, xi] = [(best >> 16) & 0xFF, (best >> 8) & 0xFF, best & 0xFF]

                acell = alpha_np[ys:ye, xs:xe]
                expected_alpha[yi, xi] = np.argmax(np.bincount(acell.flat))

        np.testing.assert_array_equal(rgb_out, expected_rgb)
        np.testing.assert_array_equal(alpha_out, expected_alpha)

    def test_resample_fallback_path_nonmonotonic_cuts(self):
        img_np = np.zeros((8, 8, 3), dtype=np.uint8)
        img_np[:, 4:] = [10, 20, 30]
        # Duplicate cut triggers fallback loop cleanly without crashing
        out = resample(img_np, [0, 4, 4, 8], [0, 4, 8])
        self.assertEqual(out.shape, (2, 3, 3))
        np.testing.assert_array_equal(out[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(out[0, 1], [0, 0, 0])
        np.testing.assert_array_equal(out[0, 2], [10, 20, 30])

    def test_estimate_step_size_edge_cases(self):
        self.assertIsNone(estimate_step_size(np.array([], dtype=np.float32)))
        self.assertIsNone(estimate_step_size(np.array([1.0, 2.0], dtype=np.float32)))
        self.assertIsNone(estimate_step_size(np.zeros(20, dtype=np.float32)))
        self.assertIsNone(estimate_step_size(np.ones(20, dtype=np.float32) * 5.0))


if __name__ == "__main__":
    unittest.main()
