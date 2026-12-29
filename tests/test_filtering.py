import unittest
import numpy as np

from image_studio.filtering import (
    gaussian_filter, gaussian_kernel_1d, gaussian_noise, laplacian_sharpen,
    mean_filter, median_filter, salt_pepper_noise, wiener_filter,
)
from image_studio.metrics import mse, psnr


class FilteringTests(unittest.TestCase):
    def test_mean_corner_uses_replicated_border(self):
        image = np.array([[90, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(mean_filter(image), [[40, 20, 0], [20, 10, 0], [0, 0, 0]])

    def test_median_removes_isolated_impulse(self):
        image = np.full((5, 5), 100, dtype=np.uint8)
        image[2, 2] = 255
        np.testing.assert_array_equal(median_filter(image, 3), np.full((5, 5), 100))

    def test_gaussian_kernel_and_impulse_response(self):
        sigma = np.sqrt(1 / (2 * np.log(2)))
        np.testing.assert_allclose(gaussian_kernel_1d(3, sigma), [0.25, 0.5, 0.25])
        image = np.zeros((3, 3), dtype=np.uint8)
        image[1, 1] = 160
        np.testing.assert_array_equal(gaussian_filter(image, 3, sigma), [[10, 20, 10], [20, 40, 20], [10, 20, 10]])

    def test_laplacian_cross_and_clipping(self):
        image = np.full((3, 3), 100, dtype=np.uint8)
        image[1, 1] = 120
        np.testing.assert_array_equal(laplacian_sharpen(image), [[100, 80, 100], [80, 200, 80], [100, 80, 100]])
        image[1, 1] = 250
        np.testing.assert_array_equal(laplacian_sharpen(image), [[100, 0, 100], [0, 255, 0], [100, 0, 100]])

    def test_wiener_limits(self):
        image = np.arange(9, dtype=np.uint8).reshape(3, 3)
        np.testing.assert_array_equal(wiener_filter(image, 3, 0), image)
        np.testing.assert_array_equal(wiener_filter(image, 3, 10000), mean_filter(image, 3))

    def test_constant_and_tiny_images_stay_constant(self):
        for shape in [(1, 1), (7, 2)]:
            image = np.full(shape, 135, dtype=np.uint8)
            for process in (mean_filter, median_filter, gaussian_filter, laplacian_sharpen, wiener_filter):
                np.testing.assert_array_equal(process(image), image)

    def test_noise_is_reproducible_and_does_not_change_source(self):
        image = np.full((64, 64), 128, dtype=np.uint8)
        for process in (gaussian_noise, salt_pepper_noise):
            a = process(image, seed=10)
            b = process(image, seed=10)
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(a, process(image, seed=11)))
            np.testing.assert_array_equal(image, np.full(image.shape, 128))
            np.testing.assert_array_equal(process(image, 0), image)

    def test_salt_pepper_count_and_balance(self):
        image = np.full((4, 4), 128, dtype=np.uint8)
        result = salt_pepper_noise(image, 25, 42)
        self.assertEqual(np.count_nonzero(result == 0), 2)
        self.assertEqual(np.count_nonzero(result == 255), 2)
        self.assertEqual(np.count_nonzero(result == 128), 12)

    def test_denoising_improves_flat_reference(self):
        clean = np.full((80, 80), 128, dtype=np.uint8)
        gaussian = gaussian_noise(clean, 20, 42)
        impulses = salt_pepper_noise(clean, 10, 42)
        self.assertLess(mse(clean, gaussian_filter(gaussian, 5, 1)), mse(clean, gaussian))
        self.assertLess(mse(clean, median_filter(impulses, 3)), mse(clean, impulses))

    def test_input_validation(self):
        image = np.zeros((3, 3), dtype=np.uint8)
        for fn, arguments in [
            (mean_filter, (4,)), (median_filter, (9,)),
            (gaussian_filter, (3, 0)), (gaussian_noise, (-1,)),
            (salt_pepper_noise, (101,)), (gaussian_noise, (5, -1)),
            (laplacian_sharpen, (-1,)), (wiener_filter, (3, -1)),
        ]:
            with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                fn(image, *arguments)

    def test_metrics_exact_and_no_overflow(self):
        a = np.array([[0, 255]], dtype=np.uint8)
        b = np.array([[255, 0]], dtype=np.uint8)
        self.assertEqual(mse(a, b), 65025)
        self.assertEqual(psnr(a, b), 0)
        self.assertEqual(mse(a, a), 0)
        self.assertEqual(psnr(a, a), float("inf"))
        c = np.array([[0, 0]], dtype=np.uint8)
        self.assertAlmostEqual(psnr(c, np.array([[10, 10]], dtype=np.uint8)), 28.1308036)
        with self.assertRaises(ValueError):
            mse(a, a.reshape(2, 1))


if __name__ == "__main__":
    unittest.main()
