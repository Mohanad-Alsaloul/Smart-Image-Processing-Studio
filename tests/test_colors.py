import unittest
import numpy as np

from image_studio.colors import (
    rgb_to_hsi, hsi_to_rgb, hsi_channel_preview, rgb_channel,
    color_complement, color_slice, hue_segmentation, color_filter,
)


class ColorTests(unittest.TestCase):
    def test_primaries_secondaries_and_achromatic_hsi(self):
        rgb = np.array([[[255,0,0],[255,255,0],[0,255,0],[0,255,255],
                         [0,0,255],[255,0,255],[128,128,128],[0,0,0]]], dtype=np.uint8)
        hsi = rgb_to_hsi(rgb)
        np.testing.assert_allclose(hsi[0,:,0], [0,60,120,180,240,300,0,0], atol=1e-10)
        np.testing.assert_allclose(hsi[0,:,1], [1,1,1,1,1,1,0,0], atol=1e-10)
        np.testing.assert_allclose(hsi[0,:,2], [1/3,2/3,1/3,2/3,1/3,2/3,128/255,0])
        np.testing.assert_array_equal(hsi_to_rgb(hsi), rgb)

    def test_random_full_precision_round_trip(self):
        rgb = np.random.default_rng(42).integers(0,256,(100,120,3),dtype=np.uint8)
        before = rgb.copy()
        hsi = rgb_to_hsi(rgb)
        np.testing.assert_array_equal(hsi_to_rgb(hsi), rgb)
        np.testing.assert_array_equal(rgb, before)
        self.assertEqual(hsi.dtype, np.float64)

    def test_preview_scale_and_chromatic_channels(self):
        rgb = np.array([[[255,0,0],[0,255,0],[0,0,255]]], dtype=np.uint8)
        hsi = rgb_to_hsi(rgb)
        np.testing.assert_array_equal(hsi_channel_preview(hsi,0), [[0,85,170]])
        np.testing.assert_array_equal(hsi_channel_preview(hsi,1), [[255,255,255]])
        np.testing.assert_array_equal(hsi_channel_preview(hsi,2), [[85,85,85]])
        np.testing.assert_array_equal(rgb_channel(rgb,1), [[0,255,0]])
        np.testing.assert_array_equal(rgb_channel(rgb,1,True), [[[0,0,0],[0,255,0],[0,0,0]]])

    def test_complement_is_involution(self):
        rgb = np.array([[[0,100,255],[33,222,100]]], dtype=np.uint8)
        np.testing.assert_array_equal(color_complement(rgb), [[[255,155,0],[222,33,155]]])
        np.testing.assert_array_equal(color_complement(color_complement(rgb)), rgb)

    def test_rgb_slice_distance_and_background(self):
        rgb = np.array([[[255,0,0],[250,10,10],[0,255,0],[0,0,255]]], dtype=np.uint8)
        result,mask = color_slice(rgb,(255,0,0),15)
        np.testing.assert_array_equal(mask, [[255,255,0,0]])
        np.testing.assert_array_equal(result, [[[255,0,0],[250,10,10],[150,150,150],[29,29,29]]])
        black,_ = color_slice(rgb,(255,0,0),15,False)
        np.testing.assert_array_equal(black[0,2:], [[0,0,0],[0,0,0]])

    def test_hue_wraparound_and_saturation_filter(self):
        rgb = np.array([[[255,0,10],[255,10,0],[255,0,0],[0,255,0],
                         [128,128,128],[140,135,135],[0,0,0]]], dtype=np.uint8)
        np.testing.assert_array_equal(hue_segmentation(rgb,0,10,0.25), [[255,255,255,0,0,0,0]])
        self.assertEqual(hue_segmentation(rgb,0,180,0)[0,-1], 0)

    def test_rgb_mean_impulse_and_constant_color(self):
        rgb = np.zeros((3,3,3),dtype=np.uint8)
        rgb[1,1] = [90,180,0]
        np.testing.assert_array_equal(color_filter(rgb,"mean","RGB"), np.tile([10,20,0],(3,3,1)))
        constant = np.tile(np.array([80,150,200],dtype=np.uint8),(5,6,1))
        for domain in ("RGB","HSI"):
            for method in ("mean","gaussian","sharpen"):
                np.testing.assert_array_equal(color_filter(constant,method,domain),constant)

    def test_hsi_sharp_zero_identity_and_shape(self):
        rgb = np.random.default_rng(3).integers(0,256,(16,16,3),dtype=np.uint8)
        before = rgb.copy()
        np.testing.assert_array_equal(color_filter(rgb,"sharpen","HSI",amount=0),rgb)
        result = color_filter(rgb,"gaussian","HSI",5,1.2)
        self.assertEqual(result.shape,rgb.shape)
        self.assertEqual(result.dtype,np.uint8)
        np.testing.assert_array_equal(rgb,before)

    def test_invalid_arguments(self):
        gray = np.zeros((3,3),dtype=np.uint8)
        rgb = np.zeros((3,3,3),dtype=np.uint8)
        for op,args in [
            (rgb_to_hsi,(gray,)), (hsi_to_rgb,(rgb,)),
            (hue_segmentation,(rgb,0,181,0.2)), (color_slice,(rgb,(256,0,0),80)),
            (color_filter,(rgb,"mean","XYZ")), (color_filter,(rgb,"gaussian","RGB",3,0)),
        ]:
            with self.subTest(op=op.__name__), self.assertRaises(ValueError):
                op(*args)


if __name__ == "__main__":
    unittest.main()
