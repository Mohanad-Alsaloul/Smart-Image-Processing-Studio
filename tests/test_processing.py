"""Known-value and invariant tests for the manually implemented operations."""

import unittest

import numpy as np

from image_studio.processing import extract_channel, histograms, to_grayscale, to_rgb


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.array(
            [
                [[0, 10, 255], [0, 20, 255]],
                [[255, 10, 0], [128, 20, 64]],
            ],
            dtype=np.uint8,
        )

    def test_known_primary_colors_and_endpoints(self):
        colors = np.array(
            [[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]],
            dtype=np.uint8,
        )
        result = to_grayscale(colors)
        np.testing.assert_array_equal(result, [[0, 255, 76, 150, 29]])
        self.assertEqual(result.dtype, np.uint8)

    def test_every_gray_value_survives_rgb_round_trip(self):
        gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = to_rgb(gray)
        self.assertEqual(rgb.shape, (16, 16, 3))
        for channel in range(3):
            np.testing.assert_array_equal(rgb[..., channel], gray)
        np.testing.assert_array_equal(to_grayscale(rgb), gray)

    def test_grayscale_copy_has_independent_storage(self):
        gray = np.array([[0, 128, 255]], dtype=np.uint8)
        result = to_grayscale(gray)
        np.testing.assert_array_equal(result, gray)
        self.assertFalse(np.shares_memory(result, gray))

    def test_rgb_copy_has_independent_storage(self):
        result = to_rgb(self.rgb)
        np.testing.assert_array_equal(result, self.rgb)
        self.assertFalse(np.shares_memory(result, self.rgb))

    def test_channel_extraction_matches_hand_written_planes(self):
        expected = (
            [[0, 0], [255, 128]],
            [[10, 20], [10, 20]],
            [[255, 255], [0, 64]],
        )
        for channel, plane in enumerate(expected):
            with self.subTest(channel=channel):
                result = extract_channel(self.rgb, channel)
                np.testing.assert_array_equal(result, plane)
                self.assertFalse(np.shares_memory(result, self.rgb))
        np.testing.assert_array_equal(extract_channel(self.rgb, np.int64(0)), expected[0])

    def test_gray_histogram_has_exact_counts(self):
        gray = np.array([[0, 1, 1, 255], [4, 4, 4, 0]], dtype=np.uint8)
        result = histograms(gray)
        self.assertEqual(list(result), ["Gray"])
        expected = np.zeros(256, dtype=np.int64)
        expected[0], expected[1], expected[4], expected[255] = 2, 2, 3, 1
        np.testing.assert_array_equal(result["Gray"], expected)
        self.assertEqual(result["Gray"].sum(), 8)

    def test_rgb_histograms_have_exact_counts(self):
        result = histograms(self.rgb)
        self.assertEqual(list(result), ["Red", "Green", "Blue"])
        expected_counts = {
            "Red": {0: 2, 128: 1, 255: 1},
            "Green": {10: 2, 20: 2},
            "Blue": {0: 1, 64: 1, 255: 2},
        }
        for name, values in expected_counts.items():
            with self.subTest(channel=name):
                expected = np.zeros(256, dtype=np.int64)
                for intensity, count in values.items():
                    expected[intensity] = count
                np.testing.assert_array_equal(result[name], expected)
                self.assertEqual(result[name].dtype, np.int64)
                self.assertEqual(result[name].sum(), 4)

    def test_noncontiguous_rgb_and_gray_views(self):
        backing = np.zeros((4, 4, 3), dtype=np.uint8)
        backing[::2, ::2] = self.rgb
        view = backing[::2, ::2]
        self.assertFalse(view.flags.c_contiguous)
        np.testing.assert_array_equal(to_grayscale(view), [[35, 41], [82, 57]])
        np.testing.assert_array_equal(to_rgb(view), self.rgb)
        np.testing.assert_array_equal(extract_channel(view, 0), [[0, 0], [255, 128]])
        for name, counts in histograms(view).items():
            np.testing.assert_array_equal(counts, histograms(self.rgb)[name])

        gray_backing = np.arange(16, dtype=np.uint8).reshape(4, 4)
        gray_view = gray_backing[::2, ::2]
        self.assertFalse(gray_view.flags.c_contiguous)
        np.testing.assert_array_equal(to_grayscale(gray_view), [[0, 2], [8, 10]])
        np.testing.assert_array_equal(to_rgb(gray_view)[..., 2], [[0, 2], [8, 10]])
        self.assertEqual(histograms(gray_view)["Gray"].sum(), 4)

    def test_operations_never_modify_inputs(self):
        before = self.rgb.copy()
        gray = to_grayscale(self.rgb)
        rgb = to_rgb(self.rgb)
        channel = extract_channel(self.rgb, 1)
        result = histograms(self.rgb)
        gray.fill(0)
        rgb.fill(0)
        channel.fill(0)
        result["Red"].fill(0)
        np.testing.assert_array_equal(self.rgb, before)

    def test_invalid_array_types_and_dtypes(self):
        operations = (to_grayscale, to_rgb, histograms, lambda image: extract_channel(image, 0))
        invalid = (None, [[0]], np.zeros((2, 2), dtype=float), np.zeros((2, 2), dtype=np.uint16))
        for operation in operations:
            for image in invalid:
                with self.subTest(operation=operation.__name__, image_type=type(image)):
                    with self.assertRaises(TypeError):
                        operation(image)

    def test_invalid_shapes_and_empty_images(self):
        operations = (to_grayscale, to_rgb, histograms, lambda image: extract_channel(image, 0))
        shapes = ((), (3,), (2, 2, 1), (2, 2, 4), (1, 2, 2, 3), (0, 2), (2, 0, 3))
        for operation in operations:
            for shape in shapes:
                with self.subTest(operation=operation.__name__, shape=shape):
                    with self.assertRaises(ValueError):
                        operation(np.zeros(shape, dtype=np.uint8))

    def test_channel_requires_rgb_and_valid_integer_index(self):
        with self.assertRaisesRegex(ValueError, "requires an RGB"):
            extract_channel(np.zeros((2, 2), dtype=np.uint8), 0)
        for channel in (-1, 3, 99, 1.0, "1", None, True, np.bool_(False)):
            with self.subTest(channel=channel):
                with self.assertRaisesRegex(ValueError, "Channel must be"):
                    extract_channel(self.rgb, channel)


if __name__ == "__main__":
    unittest.main()
