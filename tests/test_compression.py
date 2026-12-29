"""Check encoded file sizes, decoded samples, quality metrics and isolation."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_studio.compression import (
    DEFAULT_QUALITIES, compare_jpeg, decode_jpeg, evaluate_jpeg,
)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(0, 256, (96, 128, 3), dtype=np.uint8)

    def test_actual_jpeg_file_and_shape(self):
        trial = evaluate_jpeg(self.rgb, 75, 20000)
        self.assertEqual(trial.encoded[:2], b"\xff\xd8")
        self.assertEqual(trial.encoded[-2:], b"\xff\xd9")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "preview.jpg"
            file.write_bytes(trial.encoded)
            self.assertEqual(file.stat().st_size, trial.jpeg_bytes)
        decoded = decode_jpeg(trial.encoded)
        self.assertEqual(decoded.shape, self.rgb.shape)
        self.assertEqual(decoded.dtype, self.rgb.dtype)

    def test_metrics_match_explicit_calculation(self):
        trial = evaluate_jpeg(self.rgb, 50, 20000)
        decoded = decode_jpeg(trial.encoded)
        differences = self.rgb.astype(float) - decoded.astype(float)
        expected = float(np.sum(differences ** 2) / self.rgb.size)
        self.assertAlmostEqual(trial.mse, expected, places=10)
        self.assertAlmostEqual(trial.psnr, 10 * math.log10(255**2 / expected))
        self.assertAlmostEqual(trial.raw_ratio, self.rgb.nbytes / trial.jpeg_bytes)
        self.assertAlmostEqual(trial.file_ratio, 20000 / trial.jpeg_bytes)
        self.assertAlmostEqual(trial.file_savings, 100 * (1 - trial.jpeg_bytes / 20000))

    def test_quality_sweep_uses_same_reference_and_preserves_it(self):
        original = self.rgb.copy()
        trials = compare_jpeg(self.rgb, 20000)
        self.assertEqual(tuple(t.quality for t in trials), DEFAULT_QUALITIES)
        for t in trials:
            independently_encoded = evaluate_jpeg(original, t.quality, 20000)
            self.assertEqual(t.encoded, independently_encoded.encoded)
            self.assertEqual(t.mse, independently_encoded.mse)
        np.testing.assert_array_equal(self.rgb, original)

    def test_quality_tradeoff_on_textured_sample(self):
        low, high = compare_jpeg(self.rgb, 20000, (10, 95))
        self.assertLess(low.jpeg_bytes, high.jpeg_bytes)
        self.assertGreater(low.mse, high.mse)
        self.assertLess(low.psnr, high.psnr)

    def test_grayscale_zero_error(self):
        gray = np.full((48, 64), 128, dtype=np.uint8)
        trial = evaluate_jpeg(gray, 50, 1000)
        np.testing.assert_array_equal(decode_jpeg(trial.encoded), gray)
        self.assertEqual(trial.mse, 0)
        self.assertEqual(trial.psnr, float("inf"))
        self.assertEqual(trial.raw_bytes, gray.nbytes)

    def test_small_source_may_grow(self):
        trial = evaluate_jpeg(self.rgb, 95, 100)
        self.assertLess(trial.file_savings, 0)
        self.assertLess(trial.file_ratio, 1)

    def test_validation(self):
        for quality in (-1, 0, 101, 42.5, True):
            with self.subTest(quality=quality), self.assertRaises(ValueError):
                evaluate_jpeg(self.rgb, quality, 1000)
        for size in (-1, 0, 12.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                evaluate_jpeg(self.rgb, 50, size)
        with self.assertRaises(TypeError):
            evaluate_jpeg(self.rgb.astype(float), 50, 1000)
        with self.assertRaises(ValueError):
            evaluate_jpeg(np.empty((0, 0), dtype=np.uint8), 50, 1000)


if __name__ == "__main__":
    unittest.main()
