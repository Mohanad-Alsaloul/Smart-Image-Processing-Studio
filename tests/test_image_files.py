"""Check export integrity and explicit handling of different image modes."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from image_studio.image_files import load_image, save_image


class ImageFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.rgb = np.array(
            [
                [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                [[0, 0, 0], [127, 127, 127], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )

    def tearDown(self):
        self.folder.cleanup()

    def test_lossless_formats_preserve_rgb_pixels(self):
        for extension in (".png", ".bmp", ".tif", ".tiff"):
            with self.subTest(extension=extension):
                path = self.root / ("image" + extension)
                save_image(path, self.rgb)
                loaded, notes = load_image(path)
                np.testing.assert_array_equal(loaded, self.rgb)
                self.assertEqual(notes, [])

    def test_grayscale_export_keeps_one_channel_and_dimensions(self):
        gray = np.array([[0, 40, 255], [10, 128, 200]], dtype=np.uint8)
        path = self.root / "صورة رمادية.png"
        save_image(path, gray)
        loaded, _ = load_image(path)
        np.testing.assert_array_equal(loaded, gray)
        self.assertEqual(loaded.shape, (2, 3))

    def test_jpeg_file_is_readable_at_original_dimensions(self):
        path = self.root / "image.jpg"
        save_image(path, self.rgb)
        loaded, _ = load_image(path)
        self.assertEqual(loaded.shape, self.rgb.shape)
        self.assertEqual(loaded.dtype, np.uint8)

    def test_alpha_is_composited_over_white(self):
        rgba = np.array([[[255, 0, 0, 255], [0, 0, 0, 0]]], dtype=np.uint8)
        path = self.root / "transparent.png"
        Image.fromarray(rgba).save(path)
        loaded, notes = load_image(path)
        np.testing.assert_array_equal(
            loaded, [[[255, 0, 0], [255, 255, 255]]]
        )
        self.assertTrue(any("white" in note for note in notes))

    def test_multiframe_tiff_explicitly_loads_first_page(self):
        path = self.root / "pages.tif"
        first = Image.fromarray(self.rgb)
        first.save(
            path, save_all=True, append_images=[Image.fromarray(255 - self.rgb)]
        )
        loaded, notes = load_image(path)
        np.testing.assert_array_equal(loaded, self.rgb)
        self.assertTrue(any("first" in note for note in notes))

    def test_16_bit_input_and_unsupported_export_are_rejected(self):
        path = self.root / "depth16.tif"
        Image.fromarray(np.array([[0, 65535]], dtype=np.uint16)).save(path)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            load_image(path)
        with self.assertRaises(ValueError):
            save_image(self.root / "output.gif", self.rgb)


if __name__ == "__main__":
    unittest.main()
