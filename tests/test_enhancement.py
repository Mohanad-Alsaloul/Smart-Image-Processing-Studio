"""Check enhancement against small cases with known results."""

import unittest
import numpy as np

from image_studio.enhancement import (
    contrast_stretch, histogram_equalization, log_transform,
)


class EnhancementTests(unittest.TestCase):
    def test_log_full_range_and_dark_values(self):
        pixels = np.array([[0, 1, 15, 63, 255]], dtype=np.uint8)
        # log(2), log(16), log(64) are 1/8, 1/2, and 3/4 of log(256).
        np.testing.assert_array_equal(
            log_transform(pixels), [[0, 32, 128, 191, 255]]
        )

    def test_auto_stretch_known_range(self):
        pixels = np.array([[80, 100, 120, 140, 160]], dtype=np.uint8)
        np.testing.assert_array_equal(
            contrast_stretch(pixels), [[0, 64, 128, 191, 255]]
        )

    def test_manual_stretch_clips_values_outside_bounds(self):
        pixels = np.array([[0, 40, 50, 80, 110, 120, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(
            contrast_stretch(pixels, 50, 110), [[0, 0, 0, 128, 255, 255, 255]]
        )

    def test_invalid_manual_bounds(self):
        pixels = np.zeros((2, 2), dtype=np.uint8)
        for low, high in [(100, 100), (100, 90), (-1, 255), (0, 256), (0, None), (1.5, 20)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                contrast_stretch(pixels, low, high)

    def test_equalize_uses_pixel_frequencies(self):
        pixels = np.array([[10, 10, 10, 30, 30, 90, 200]], dtype=np.uint8)
        np.testing.assert_array_equal(
            histogram_equalization(pixels), [[0, 0, 0, 128, 128, 191, 255]]
        )

    def test_uniform_image_has_no_contrast_to_stretch_or_equalize(self):
        pixels = np.full((8, 6), 120, dtype=np.uint8)
        for process in (contrast_stretch, histogram_equalization):
            result = process(pixels)
            np.testing.assert_array_equal(result, pixels)
            self.assertFalse(np.shares_memory(result, pixels))

    def test_rgb_uses_luminance_and_original_pixels_stay_intact(self):
        pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        saved = pixels.copy()
        known_gray = np.array([[76, 150, 29]], dtype=np.uint8)
        for process in (log_transform, contrast_stretch, histogram_equalization):
            result = process(pixels)
            np.testing.assert_array_equal(result, process(known_gray))
            self.assertEqual(result.dtype, np.uint8)
            self.assertFalse(np.shares_memory(result, pixels))
            np.testing.assert_array_equal(pixels, saved)


if __name__ == "__main__":
    unittest.main()
