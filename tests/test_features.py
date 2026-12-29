import unittest
from collections import deque

import numpy as np

from image_studio.features import intensity_statistics, measure_components, binary_mask, annotated_mask


class FeatureTests(unittest.TestCase):
    def test_known_statistics_from_histogram(self):
        image = np.array([[0, 2], [0, 2]], dtype=np.uint8)
        s = intensity_statistics(image)["Gray"]
        self.assertEqual((s.count, s.minimum, s.maximum, s.mean, s.variance, s.std, s.mode, s.occupied_levels),
                         (4, 0, 2, 1, 1, 1, 0, 2))

    def test_rgb_channels_and_luminance(self):
        image = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
        s = intensity_statistics(image)
        self.assertEqual(set(s), {"Gray", "Red", "Green", "Blue"})
        self.assertEqual(s["Red"].mean, 127.5)
        self.assertEqual(s["Blue"].variance, 0)
        self.assertEqual(s["Gray"].mean, 113)

    def test_rectangle_area_perimeter_and_box(self):
        mask = np.zeros((6, 7), dtype=np.uint8)
        mask[1:3, 2:5] = 255
        shape, = measure_components(mask)
        self.assertEqual((shape.area, shape.perimeter, shape.x, shape.y, shape.width, shape.height),
                         (6, 10, 2, 1, 3, 2))

    def test_connectivity_and_minimum_area(self):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[0, 0] = mask[1, 1] = mask[3, 3] = 255
        self.assertEqual(len(measure_components(mask, 4)), 3)
        shape, = measure_components(mask, 8, 2)
        self.assertEqual((shape.area, shape.perimeter, shape.width, shape.height), (2, 8, 2, 2))

    def test_perimeter_counts_hole_and_image_boundary(self):
        mask = np.full((3, 3), 255, dtype=np.uint8)
        mask[1, 1] = 0
        shape, = measure_components(mask)
        self.assertEqual((shape.area, shape.perimeter), (8, 16))
        self.assertEqual(measure_components(np.zeros_like(mask)), [])
        shape, = measure_components(np.full((1, 4), 255, dtype=np.uint8))
        self.assertEqual((shape.area, shape.perimeter), (4, 10))

    def test_runs_match_independent_pixel_flood_fill(self):
        mask = np.where(np.random.default_rng(4).random((17, 23)) > 0.6, 255, 0).astype(np.uint8)
        h, w = mask.shape
        for connectivity in (4, 8):
            remaining = {(int(y), int(x)) for y, x in zip(*np.nonzero(mask))}
            expected = []
            while remaining:
                first = remaining.pop()
                pending = deque([first])
                component = [first]
                while pending:
                    y, x = pending.popleft()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if connectivity == 4 and abs(dx) + abs(dy) != 1:
                                continue
                            p = (y + dy, x + dx)
                            if p in remaining:
                                remaining.remove(p)
                                component.append(p)
                                pending.append(p)
                ys, xs = zip(*component)
                perimeter = sum(
                    not (0 <= y + dy < h and 0 <= x + dx < w and mask[y + dy, x + dx])
                    for y, x in component for dy, dx in ((1,0),(-1,0),(0,1),(0,-1))
                )
                expected.append((len(component), perimeter, min(xs), min(ys), max(xs)-min(xs)+1, max(ys)-min(ys)+1))
            actual = [(s.area, s.perimeter, s.x, s.y, s.width, s.height) for s in measure_components(mask, connectivity)]
            self.assertEqual(sorted(actual), sorted(expected))

    def test_binary_validation_and_annotation_no_mutation(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        before = mask.copy()
        rgb = np.repeat(mask[..., None], 3, axis=2)
        np.testing.assert_array_equal(binary_mask(rgb), mask)
        overlay = annotated_mask(mask, measure_components(mask))
        self.assertEqual(overlay.shape, (80, 80, 3))
        self.assertFalse(np.array_equal(overlay, rgb))
        np.testing.assert_array_equal(mask, before)
        with self.assertRaises(ValueError):
            binary_mask(np.array([[127]], dtype=np.uint8))
        with self.assertRaises(ValueError):
            measure_components(mask, 6)
        with self.assertRaises(ValueError):
            measure_components(mask, 8, 0)


if __name__ == "__main__":
    unittest.main()
