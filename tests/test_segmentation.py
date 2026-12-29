import unittest

import numpy as np

from image_studio.segmentation import global_threshold, otsu_threshold, otsu_segment, adaptive_threshold, segmented_regions


class SegmentationTests(unittest.TestCase):
    def test_global_threshold_boundary_and_polarity(self):
        image = np.array([[0, 127, 128, 129, 255]], dtype=np.uint8)
        bright = global_threshold(image, 128)
        np.testing.assert_array_equal(bright, [[0, 0, 0, 255, 255]])
        np.testing.assert_array_equal(global_threshold(image, 128, True), 255 - bright)

    def test_otsu_two_intensity_classes_and_ties(self):
        image = np.array([[25, 25, 25, 180, 180, 180]], dtype=np.uint8)
        mask, threshold = otsu_segment(image)
        self.assertEqual(threshold, 25)
        np.testing.assert_array_equal(mask, [[0, 0, 0, 255, 255, 255]])

    def test_otsu_against_explicit_class_variance(self):
        image = np.array([[0, 25, 40, 45, 50, 75, 150, 180, 200, 255]], dtype=np.uint8)
        score = np.full(256, -np.inf)
        for t in range(256):
            a, b = image[image <= t], image[image > t]
            if a.size and b.size:
                score[t] = a.size * b.size * (float(a.mean()) - float(b.mean())) ** 2
        self.assertEqual(otsu_threshold(image), int(np.argmax(score)))

    def test_uniform_image_otsu_no_bright_foreground(self):
        image = np.full((3, 5), 77, dtype=np.uint8)
        mask, t = otsu_segment(image)
        self.assertEqual(t, 77)
        np.testing.assert_array_equal(mask, np.zeros_like(image))
        np.testing.assert_array_equal(otsu_segment(image, True)[0], np.full_like(image, 255))

    def test_adaptive_uses_local_means_with_replicated_borders(self):
        image = np.array([[0, 20, 40], [50, 120, 60], [30, 70, 10]], dtype=np.uint8)
        padded = np.pad(image, 1, mode="edge")
        for dark in (False, True):
            expected = np.zeros_like(image)
            for y in range(image.shape[0]):
                for x in range(image.shape[1]):
                    m = float(padded[y:y + 3, x:x + 3].mean())
                    expected[y, x] = 255 if (image[y, x] < m - 5 if dark else image[y, x] > m + 5) else 0
            np.testing.assert_array_equal(adaptive_threshold(image, 3, 5, dark), expected)

    def test_adaptive_uniform_and_large_window(self):
        image = np.full((2, 4), 123, dtype=np.uint8)
        for dark in (False, True):
            np.testing.assert_array_equal(adaptive_threshold(image, 101, 0, dark), np.zeros_like(image))

    def test_segmented_region_keeps_exact_color_values(self):
        source = np.array([[[100, 10, 20], [30, 120, 220]]], dtype=np.uint8)
        mask = np.array([[0, 255]], dtype=np.uint8)
        result = segmented_regions(source, mask)
        np.testing.assert_array_equal(result, [[[0, 0, 0], [30, 120, 220]]])
        np.testing.assert_array_equal(source, [[[100, 10, 20], [30, 120, 220]]])
        np.testing.assert_array_equal(mask, [[0, 255]])

    def test_rgb_thresholding_uses_luminance(self):
        rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        np.testing.assert_array_equal(global_threshold(rgb, 100), [[0, 255, 0]])

    def test_invalid_arguments(self):
        image = np.zeros((3, 3), dtype=np.uint8)
        for fn, args in [
            (global_threshold, (-1,)),
            (adaptive_threshold, (4, 12)), (adaptive_threshold, (103, 12)),
            (adaptive_threshold, (3, 500)),
            (segmented_regions, (np.ones_like(image),)),
            (segmented_regions, (np.zeros((2, 2), dtype=np.uint8),)),
        ]:
            with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                fn(image, *args)


if __name__ == "__main__":
    unittest.main()
