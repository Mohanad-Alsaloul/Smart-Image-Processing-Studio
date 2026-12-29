"""Exercise the real Qt button connections with temporary image files."""

from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from image_studio.window import MainWindow
from image_studio.metrics import mse
from image_studio.compression import decode_jpeg
from image_studio.enhancement import log_transform
from image_studio.filtering import mean_filter, median_filter, gaussian_filter, laplacian_sharpen, wiener_filter
from image_studio.edges import sobel_edges


def run() -> None:
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        original = np.array(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]],
            dtype=np.uint8,
        )
        path = root / "input.png"
        Image.fromarray(original).save(path)
        window = MainWindow()
        window.show()
        app.processEvents()
        assert not window.save_button.isEnabled()
        assert not window.log_button.isEnabled()
        with patch(
            "image_studio.window.QFileDialog.getOpenFileName",
            return_value=(str(path), "Image files"),
        ):
            QTest.mouseClick(window.open_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        np.testing.assert_array_equal(window.current, original)
        assert window.save_button.isEnabled()
        QTest.mouseClick(window.grayscale_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        np.testing.assert_array_equal(window.current, [[76, 150, 29, 255]])
        np.testing.assert_array_equal(window.original, original)
        assert window.channel_buttons[0].isEnabled()  # Auto can still use Original RGB.
        assert window.rgb_button.isEnabled()
        output_path = root / "result.png"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(output_path), "PNG (*.png)"),
        ):
            QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
        with Image.open(output_path) as saved:
            np.testing.assert_array_equal(np.array(saved), window.current)
        QTest.mouseClick(window.rgb_button, Qt.MouseButton.LeftButton)
        assert window.current.shape == (1, 4, 3)
        np.testing.assert_array_equal(window.current[0, 0], [76, 76, 76])
        QTest.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, original)
        for index in (0, 1, 2, 0):
            button = window.channel_buttons[index]
            assert button.isEnabled()
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            np.testing.assert_array_equal(window.current, original[..., index])
            np.testing.assert_array_equal(window.original, original)
        # Current Result mode still supports chaining and channel previews.
        QTest.mouseClick(window.rgb_button, Qt.MouseButton.LeftButton)
        assert window.channel_source is None
        window.input_source.setCurrentIndex(2)
        QTest.mouseClick(window.channel_buttons[1], Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, original[..., 0])
        window.input_source.setCurrentIndex(0)
        QTest.mouseClick(window.channel_buttons[1], Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, original[..., 1])
        QTest.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
        assert window.channel_source is None
        np.testing.assert_array_equal(window.current, original)
        window.histogram_check.setChecked(False)
        assert window.histogram_panel.isHidden()
        window.histogram_check.setChecked(True)
        assert not window.histogram_panel.isHidden()
        # Exercise each enhancement operation using independently checked values.
        low_contrast = np.array([[80, 100, 120, 140, 160]], dtype=np.uint8)
        low_path = root / "low-contrast.png"
        Image.fromarray(low_contrast).save(low_path)
        assert window.load_image_path(low_path)
        window.module_selector.setCurrentIndex(1)
        app.processEvents()
        assert window.log_button.isVisible()
        assert window.log_button.isEnabled()
        QTest.mouseClick(window.log_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, [[202, 212, 221, 228, 234]])
        QTest.mouseClick(window.stretch_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, [[0, 64, 128, 191, 255]])
        QTest.mouseClick(window.equalize_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, [[0, 64, 128, 191, 255]])
        np.testing.assert_array_equal(window.original, low_contrast)
        window.input_source.setCurrentIndex(2)
        prior = window.current.copy()
        QTest.mouseClick(window.log_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, log_transform(prior))
        window.input_source.setCurrentIndex(0)
        window.auto_range.setChecked(False)
        window.low_spin.setValue(100)
        window.high_spin.setValue(100)
        assert not window.stretch_button.isEnabled()
        window.high_spin.setValue(140)
        assert window.stretch_button.isEnabled()
        QTest.mouseClick(window.stretch_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, [[0, 0, 128, 255, 255]])
        window.module_selector.setCurrentIndex(0)
        app.processEvents()
        assert window.rgb_button.isVisible()
        # Each filter automatically reuses the exact same noisy input.
        flat = np.full((64, 64), 128, dtype=np.uint8)
        flat_path = root / "flat.png"
        Image.fromarray(flat).save(flat_path)
        assert window.load_image_path(flat_path)
        window.module_selector.setCurrentIndex(2)
        app.processEvents()
        assert window.quality_panel.isVisible()
        assert not window.restore_noisy_button.isEnabled()
        window.noise_selector.setCurrentIndex(1)
        window.noise_level.setValue(10)
        QTest.mouseClick(window.noise_button, Qt.MouseButton.LeftButton)
        noisy = window.current.copy()
        np.testing.assert_array_equal(window.noise_reference, flat)
        assert mse(flat, noisy) > 0
        assert window.restore_noisy_button.isEnabled()
        expected_filters = (mean_filter(noisy, 3), median_filter(noisy, 3),
                            gaussian_filter(noisy, 3, 1.0), laplacian_sharpen(noisy, 1.0),
                            wiener_filter(noisy, 3))
        for index in range(5):
            window.filter_selector.setCurrentIndex(index)
            QTest.mouseClick(window.filter_button, Qt.MouseButton.LeftButton)
            np.testing.assert_array_equal(window.current, expected_filters[index])
            assert window.current.shape == flat.shape
            assert window.current.dtype == np.uint8
            np.testing.assert_array_equal(window.original, flat)
            if index == 1:
                assert mse(flat, window.current) < mse(flat, noisy)
        assert "Noisy: MSE" in window.quality_label.text()
        QTest.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
        assert window.noisy_input is None
        assert not window.restore_noisy_button.isEnabled()
        window.noise_selector.setCurrentIndex(0)
        QTest.mouseClick(window.noise_button, Qt.MouseButton.LeftButton)
        assert mse(flat, window.current) > 0
        window.filter_selector.setCurrentIndex(2)
        QTest.mouseClick(window.filter_button, Qt.MouseButton.LeftButton)
        assert mse(flat, window.current) < mse(flat, window.noisy_input)
        # Noisy input is also available explicitly for independent edge trials.
        window.module_selector.setCurrentIndex(3)
        window.input_source.setCurrentIndex(3)
        window.edge_selector.setCurrentIndex(2)
        window.binary_edges.setChecked(True)
        QTest.mouseClick(window.edge_apply_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, sobel_edges(window.noisy_input, window.edge_threshold.value()))
        window.input_source.setCurrentIndex(1)
        QTest.mouseClick(window.edge_apply_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, sobel_edges(flat, window.edge_threshold.value()))
        assert window.load_image_path(flat_path)
        assert window.noise_reference is None
        # Verify all detector controls and a known binary vertical step.
        step = np.zeros((24, 30), dtype=np.uint8)
        step[:, 15:] = 200
        edge_path = root / "step.png"
        Image.fromarray(step).save(edge_path)
        assert window.load_image_path(edge_path)
        window.module_selector.setCurrentIndex(3)
        app.processEvents()
        assert window.edge_analysis_panel.isVisible()
        assert not window.quality_panel.isVisible()
        for index in range(5):
            window.edge_selector.setCurrentIndex(index)
            window.binary_edges.setChecked(True)
            app.processEvents()
            assert window.edge_apply_button.isEnabled()
            QTest.mouseClick(window.edge_apply_button, Qt.MouseButton.LeftButton)
            assert set(np.unique(window.current)) == {0, 255}
            assert window.current.shape == step.shape
            assert "Edge pixels" in window.edge_analysis_label.text()
            np.testing.assert_array_equal(window.original, step)
            if index == 4:
                assert np.count_nonzero(window.current) == 22
                edge_output = root / "edges_saved.png"
                with patch(
                    "image_studio.window.QFileDialog.getSaveFileName",
                    return_value=(str(edge_output), "PNG (*.png)"),
                ):
                    QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
                with Image.open(edge_output) as saved:
                    np.testing.assert_array_equal(np.array(saved), window.current)
        window.canny_low.setValue(100)
        window.canny_high.setValue(100)
        assert not window.edge_apply_button.isEnabled()
        window.canny_low.setValue(40)
        assert window.edge_apply_button.isEnabled()
        window.edge_selector.setCurrentIndex(2)
        window.binary_edges.setChecked(False)
        QTest.mouseClick(window.edge_apply_button, Qt.MouseButton.LeftButton)
        assert "Nonzero response pixels" in window.edge_analysis_label.text()
        # Segmentation: same reference, a binary mask, and preserved source RGB.
        colors = np.array([[[25, 25, 25], [200, 210, 220], [25, 25, 25]]], dtype=np.uint8)
        seg_path = root / "seg.png"
        Image.fromarray(colors).save(seg_path)
        assert window.load_image_path(seg_path)
        window.module_selector.setCurrentIndex(4)
        app.processEvents()
        assert window.seg_analysis_panel.isVisible()
        assert not window.seg_view.isEnabled()
        QTest.mouseClick(window.seg_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, [[0, 255, 0]])
        assert window.seg_view.isEnabled()
        assert "Foreground: 1 / 3" in window.seg_analysis_label.text()
        mask = window.seg_mask.copy()
        window.seg_view.setCurrentIndex(1)
        np.testing.assert_array_equal(window.current, [[[0, 0, 0], [200, 210, 220], [0, 0, 0]]])
        np.testing.assert_array_equal(window.seg_mask, mask)
        window.seg_view.setCurrentIndex(0)
        np.testing.assert_array_equal(window.current, mask)
        mask_output = root / "binary_mask.png"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(mask_output), "PNG (*.png)"),
        ):
            QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
        with Image.open(mask_output) as saved:
            np.testing.assert_array_equal(np.array(saved), mask)
        window.seg_selector.setCurrentIndex(1)
        app.processEvents()
        QTest.mouseClick(window.seg_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, mask)
        assert "Automatic Otsu threshold: 25" in window.seg_analysis_label.text()
        window.seg_foreground.setCurrentIndex(1)
        QTest.mouseClick(window.seg_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, 255 - mask)
        window.seg_foreground.setCurrentIndex(0)
        window.seg_selector.setCurrentIndex(2)
        window.seg_offset.setValue(12)
        app.processEvents()
        QTest.mouseClick(window.seg_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, mask)
        np.testing.assert_array_equal(window.original, colors)
        # Measure two components, save the annotated preview, and export CSV,
        # leaving the binary Result unchanged for further operations.
        shape_demo = np.zeros((80, 100), dtype=np.uint8)
        shape_demo[10:20, 10:30] = 255
        shape_demo[40:55, 60:70] = 255
        shape_path = root / "components.png"
        Image.fromarray(shape_demo).save(shape_path)
        assert window.load_image_path(shape_path)
        window.module_selector.setCurrentIndex(5)
        app.processEvents()
        assert window.feature_panel.isVisible()
        QTest.mouseClick(window.measure_button, Qt.MouseButton.LeftButton)
        assert len(window.feature_shapes) == 2
        assert window.feature_table.rowCount() == 2
        assert window.feature_shapes[0].area == 200
        assert window.feature_shapes[0].perimeter == 60
        assert window.feature_display_active
        np.testing.assert_array_equal(window.current, shape_demo)
        annotation = root / "annotation.png"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(annotation), "PNG (*.png)"),
        ):
            QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
        with Image.open(annotation) as saved:
            np.testing.assert_array_equal(np.array(saved), window.feature_preview)
        csv_path = root / "shapes.csv"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(csv_path), "CSV (*.csv)"),
        ):
            window.export_feature_csv()
        assert "200,60,10,10,20,10" in csv_path.read_text(encoding="utf-8-sig")
        window.feature_boxes.setChecked(False)
        np.testing.assert_array_equal(window.feature_preview, shape_demo)
        window.module_selector.setCurrentIndex(0)
        assert not window.feature_display_active
        assert window.result_caption.text() == "Result - Original copy"
        window.module_selector.setCurrentIndex(5)
        app.processEvents()
        QTest.mouseClick(window.stats_button, Qt.MouseButton.LeftButton)
        assert window.feature_table.rowCount() == 2
        assert "Mean" in window.feature_headers
        assert not window.feature_display_active
        QTest.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
        assert not window.feature_headers
        # RGB/HSI inverse uses the floating representation, never its preview.
        color_data = np.array([[[255,0,0],[0,255,0],[0,0,255],[140,140,140],[255,0,10]]], dtype=np.uint8)
        color_path = root / "colors.png"
        Image.fromarray(color_data).save(color_path)
        assert window.load_image_path(color_path)
        window.module_selector.setCurrentIndex(6)
        app.processEvents()
        assert window.color_panel.isVisible()
        QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current, color_data[...,0])
        window.color_selector.setCurrentIndex(1)
        app.processEvents()
        QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
        assert window.hsi_data is not None
        window.hsi_channel.setCurrentIndex(1)
        np.testing.assert_array_equal(window.current, [[255,255,255,0,255]])
        QTest.mouseClick(window.hsi_inverse_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current,color_data)
        assert window.hsi_data is None
        assert "Maximum absolute channel error: 0" in window.color_analysis_label.text()
        window.color_selector.setCurrentIndex(2)
        app.processEvents()
        QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current,255-color_data)
        window.color_selector.setCurrentIndex(3)
        window.color_tolerance.setValue(20)
        app.processEvents()
        QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current[0,0], [255,0,0])
        np.testing.assert_array_equal(window.current[0,1], [150,150,150])
        window.color_selector.setCurrentIndex(4)
        app.processEvents()
        QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(window.current,[[255,0,0,0,255]])
        window.hue_view.setCurrentIndex(1)
        np.testing.assert_array_equal(window.current[0,1], [0,0,0])
        window.hue_view.setCurrentIndex(0)
        np.testing.assert_array_equal(window.seg_mask,[[255,0,0,0,255]])
        window.module_selector.setCurrentIndex(5)
        app.processEvents()
        window.measure_objects()
        assert len(window.feature_shapes)==2
        window.module_selector.setCurrentIndex(6)
        for index in (5,6,7):
            window.color_selector.setCurrentIndex(index)
            window.color_domain.setCurrentIndex(1)
            app.processEvents()
            QTest.mouseClick(window.color_button, Qt.MouseButton.LeftButton)
            assert window.current.shape == color_data.shape
            np.testing.assert_array_equal(window.original,color_data)
        # JPEG trials always compare against Original, not a previous Result.
        texture = np.random.default_rng(123).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        texture_path = root / "texture.png"
        Image.fromarray(texture).save(texture_path)
        assert window.load_image_path(texture_path)
        window.module_selector.setCurrentIndex(0)
        app.processEvents()
        QTest.mouseClick(window.grayscale_button, Qt.MouseButton.LeftButton)
        assert window.current.ndim == 2
        window.module_selector.setCurrentIndex(7)
        app.processEvents()
        assert window.compression_panel.isVisible()
        assert not window.histogram_panel.isVisible()
        assert window.jpeg_compare.isEnabled()
        QTest.mouseClick(window.jpeg_compare, Qt.MouseButton.LeftButton)
        assert window.compression_table.rowCount() == 5
        assert window.jpeg_selected.quality == 75
        assert window.current.shape == texture.shape
        assert window.jpeg_selected.source_bytes == texture_path.stat().st_size
        assert window.jpeg_selected.mse == mse(texture, window.current)
        np.testing.assert_array_equal(window.original, texture)
        window.compression_table.setCurrentCell(0, 0)
        assert window.jpeg_selected.quality == 10
        np.testing.assert_array_equal(window.current, decode_jpeg(window.jpeg_selected.encoded))
        jpeg_path = root / "quality10.jpg"
        selected = window.jpeg_selected
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(jpeg_path), "JPEG (*.jpg *.jpeg)"),
        ):
            QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
        assert jpeg_path.read_bytes() == selected.encoded
        assert jpeg_path.stat().st_size == selected.jpeg_bytes
        png_path = root / "quality10.png"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(png_path), "PNG (*.png)"),
        ):
            QTest.mouseClick(window.save_button, Qt.MouseButton.LeftButton)
        with Image.open(png_path) as decoded:
            np.testing.assert_array_equal(np.array(decoded), window.current)
        window.jpeg_quality.setValue(60)
        QTest.mouseClick(window.jpeg_apply, Qt.MouseButton.LeftButton)
        assert window.jpeg_selected.quality == 60
        assert window.compression_table.rowCount() == 6
        csv_path = root / "jpeg_comparison.csv"
        with patch(
            "image_studio.window.QFileDialog.getSaveFileName",
            return_value=(str(csv_path), "CSV (*.csv)"),
        ):
            QTest.mouseClick(window.jpeg_export, Qt.MouseButton.LeftButton)
        assert "Source bytes,Raw bytes,JPEG bytes" in csv_path.read_text(encoding="utf-8-sig")
        assert len(csv_path.read_text(encoding="utf-8-sig").splitlines()) == 7
        QTest.mouseClick(window.reset_button, Qt.MouseButton.LeftButton)
        assert window.jpeg_selected is None
        assert window.compression_table.rowCount() == 0
        assert not window.jpeg_export.isEnabled()
        np.testing.assert_array_equal(window.current, texture)
        window.jpeg_quality.setValue(75)
        QTest.mouseClick(window.jpeg_apply, Qt.MouseButton.LeftButton)
        window.module_selector.setCurrentIndex(0)
        app.processEvents()
        assert window.histogram_panel.isVisible()
        QTest.mouseClick(window.grayscale_button, Qt.MouseButton.LeftButton)
        assert window.jpeg_selected is None
        assert not window.jpeg_trials
        app.processEvents()
        window.close()
    print("GUI smoke: eight modules, JPEG sweep, exact JPEG save, CSV export, color/shape analysis, reset and save OK")


if __name__ == "__main__":
    run()
