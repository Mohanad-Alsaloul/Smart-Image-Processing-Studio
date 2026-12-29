import unittest
import numpy as np

from image_studio.edges import (
    roberts_edges, prewitt_edges, sobel_edges, laplacian_edges, canny_edges,
    nonmaximum_suppression, hysteresis,
)


class EdgeTests(unittest.TestCase):
    def test_flat_images_have_no_edges_even_with_zero_threshold(self):
        for shape in [(8, 8), (1, 1), (1, 8)]:
            image = np.full(shape, 100, dtype=np.uint8)
            for detector in (roberts_edges, prewitt_edges, sobel_edges, laplacian_edges):
                np.testing.assert_array_equal(detector(image), np.zeros(shape))
                np.testing.assert_array_equal(detector(image, 0), np.zeros(shape))
            np.testing.assert_array_equal(canny_edges(image, low=0, high=1), np.zeros(shape))

    def test_vertical_step_responses(self):
        image = np.zeros((8, 10), dtype=np.uint8)
        image[:, 5:] = 180
        expected = np.zeros_like(image)
        expected[:, 4] = 255
        np.testing.assert_array_equal(roberts_edges(image), expected)
        expected[:, 5] = 255
        for detector in (prewitt_edges, sobel_edges, laplacian_edges):
            np.testing.assert_array_equal(detector(image), expected)

    def test_sobel_prewitt_weighting_on_impulse(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 100
        # Sobel axis response 200 versus diagonal sqrt(2)*100.
        # Prewitt axis response 100 versus diagonal sqrt(2)*100.
        sobel = sobel_edges(image)
        prewitt = prewitt_edges(image)
        self.assertEqual(sobel[1, 2], 255)
        self.assertEqual(sobel[1, 1], 180)
        self.assertEqual(prewitt[1, 2], 180)
        self.assertEqual(prewitt[1, 1], 255)
        self.assertEqual(sobel[2, 2], 0)

    def test_laplacian_impulse_magnitude(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 10
        result = laplacian_edges(image)
        self.assertEqual(result[2, 2], 255)
        self.assertEqual(result[2, 1], 64)
        self.assertEqual(result[1, 1], 0)

    def test_binary_map_rejects_low_magnitudes(self):
        image = np.zeros((5, 5), dtype=np.uint8)
        image[2, 2] = 10
        result = laplacian_edges(image, 100)
        self.assertEqual(np.count_nonzero(result), 1)
        self.assertEqual(result[2, 2], 255)

    def test_nonmaximum_suppression_resolves_plateau(self):
        magnitude = np.tile(np.array([0., 10., 20., 20., 10., 0.]), (5, 1))
        gx = np.ones_like(magnitude)
        gy = np.zeros_like(magnitude)
        expected = np.zeros_like(magnitude)
        expected[1:-1, 3] = 20
        np.testing.assert_array_equal(nonmaximum_suppression(magnitude, gx, gy), expected)

    def test_hysteresis_links_diagonal_chain_and_rejects_isolated_weak(self):
        magnitude = np.zeros((7, 7), dtype=float)
        magnitude[1, 1] = 200
        magnitude[2, 2] = 80
        magnitude[3, 3] = 60
        magnitude[5, 5] = 80
        magnitude[2, 1] = 20
        expected = np.zeros((7, 7), dtype=np.uint8)
        expected[1, 1] = expected[2, 2] = expected[3, 3] = 255
        np.testing.assert_array_equal(hysteresis(magnitude, 40, 100), expected)

    def test_canny_thins_step_to_one_pixel_per_row(self):
        image = np.zeros((24, 30), dtype=np.uint8)
        image[:, 15:] = 200
        result = canny_edges(image, 5, 1, 40, 100)
        self.assertEqual(np.count_nonzero(result), 22)
        np.testing.assert_array_equal(np.count_nonzero(result[1:-1], axis=1), np.ones(22))
        self.assertTrue(np.all(np.nonzero(result)[1] >= 14))
        self.assertTrue(np.all(np.nonzero(result)[1] <= 15))

    def test_preserved_shape_dtype_and_rgb_conversion(self):
        gray = np.arange(36, dtype=np.uint8).reshape(6, 6)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        before = rgb.copy()
        for fn in (roberts_edges, prewitt_edges, sobel_edges, laplacian_edges, canny_edges):
            result = fn(rgb)
            np.testing.assert_array_equal(result, fn(gray))
            self.assertEqual(result.dtype, np.uint8)
            self.assertEqual(result.shape, gray.shape)
            np.testing.assert_array_equal(rgb, before)

    def test_invalid_thresholds(self):
        image = np.zeros((6, 6), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sobel_edges(image, -1)
        with self.assertRaises(ValueError):
            canny_edges(image, low=80, high=80)
        with self.assertRaises(ValueError):
            canny_edges(image, low=20, high=256)


if __name__ == "__main__":
    unittest.main()
