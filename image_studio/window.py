"""Interactive workspace for all eight image processing modules."""

from pathlib import Path
import csv

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

# Import the chosen Qt binding before Matplotlib selects a Qt backend.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .image_files import load_image, save_image
from .enhancement import contrast_stretch, histogram_equalization, log_transform
from .filtering import (
    gaussian_noise, salt_pepper_noise, mean_filter, median_filter,
    gaussian_filter, laplacian_sharpen, wiener_filter,
)
from .metrics import mse, psnr
from .compression import DEFAULT_QUALITIES, evaluate_jpeg, compare_jpeg, decode_jpeg
from .edges import roberts_edges, prewitt_edges, sobel_edges, laplacian_edges, canny_edges
from .segmentation import global_threshold, otsu_segment, adaptive_threshold, segmented_regions
from .features import intensity_statistics, binary_mask, measure_components, annotated_mask
from .colors import (
    rgb_to_hsi, hsi_to_rgb, hsi_channel_preview, rgb_channel,
    color_complement, color_slice, hue_segmentation, color_filter,
)
from .processing import extract_channel, histograms, to_grayscale, to_rgb


STYLE = """
QWidget { font-family: "Segoe UI", Arial; font-size: 10pt; color: #20324b; }
QMainWindow, QWidget#workspace { background: #edf2f7; }
QLabel#heading { font-size: 20pt; font-weight: 650; color: #16375c; }
QLabel#subtitle, QLabel#hint { color: #62748a; }
QLabel#section { font-size: 10pt; font-weight: 650; color: #274765; }
QLabel#metadata { font-size: 9pt; color: #51647c; }
QFrame#pane, QFrame#sidebar {
    background: white; border: 1px solid #d5e0ec; border-radius: 10px;
}
QPushButton {
    background: #f7f9fc; border: 1px solid #cfdaea; border-radius: 6px;
    padding: 9px 13px; text-align: left;
}
QPushButton:hover { background: #eaf1fc; border-color: #96b2dc; }
QPushButton:pressed { background: #dbe8fa; }
QPushButton:disabled {
    background: #f3f5f8; color: #9aa6b6; border-color: #e5eaf1;
}
QPushButton#open {
    background: #2865c8; color: white; border: 1px solid #2865c8;
    font-weight: 600;
}
QPushButton#open:hover { background: #2056ad; }
QCheckBox { spacing: 7px; }
QComboBox, QSpinBox, QDoubleSpinBox {
    background: white; border: 1px solid #cfdaea; border-radius: 6px;
    padding: 7px 8px;
}
QComboBox { combobox-popup: 0; }
/* The popup is a separate item view. Set both foreground and background
   explicitly so a dark system palette cannot leak into the light UI. */
QComboBox QAbstractItemView {
    background-color: #ffffff; color: #20324b;
    border: 1px solid #cfdaea; outline: 0;
    selection-background-color: #2865c8; selection-color: #ffffff;
    alternate-background-color: #ffffff;
}
QComboBox QAbstractItemView::item {
    min-height: 24px; padding: 3px 8px;
    background-color: #ffffff; color: #20324b;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #eaf1fc; color: #20324b;
}
QComboBox QAbstractItemView::item:selected {
    background-color: #2865c8; color: #ffffff;
}
QComboBox QAbstractItemView::item:disabled { color: #9aa6b6; }
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { background: #f3f5f8; color: #9aa6b6; }
QTableWidget { background: white; alternate-background-color: #f4f7fc; gridline-color: #e3eaf3; border: 1px solid #d5e0ec; }
QHeaderView::section { background: #eaf0f8; color: #294563; padding: 5px; border: 0; }
QStatusBar { background: #e6edf5; color: #50657d; font-size: 9pt; }
QSplitter::handle { background: transparent; }
QScrollBar:vertical { background: #edf2f7; width: 10px; margin: 0; border-radius: 5px; }
QScrollBar::handle:vertical { background: #bdcadd; min-height: 30px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QWidget#sidebarContent { background: white; }
"""


def label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


class ImageView(QWidget):
    """Fit a copy of the image to the view without changing image pixels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._sparse_pixels = None
        self._preview_size = None
        self._preview_pixmap = None
        self.setMinimumSize(160, 120)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

    def minimumSizeHint(self):
        return QSize(160, 120)

    @staticmethod
    def _to_pixmap(array):
        height, width = array.shape[:2]
        image_format = (
            QImage.Format.Format_Grayscale8
            if array.ndim == 2
            else QImage.Format.Format_RGB888
        )
        # copy() makes Qt own its buffer after the temporary array is released.
        qimage = QImage(
            array.data, width, height, array.strides[0], image_format
        ).copy()
        return QPixmap.fromImage(qimage)

    def set_image(self, pixels: np.ndarray, preserve_sparse=False) -> None:
        array = np.ascontiguousarray(pixels)
        self._pixmap = self._to_pixmap(array)
        self._sparse_pixels = array.copy() if preserve_sparse and array.ndim == 2 else None
        self._preview_size = None
        self._preview_pixmap = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f5f8fc"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#7e91a7"))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "Open an image to start"
            )
            return
        bounds = self.rect().adjusted(10, 10, -10, -10)
        size = self._pixmap.size()
        size.scale(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio)
        if size.width() < 1 or size.height() < 1:
            return
        target = QRect(
            bounds.x() + (bounds.width() - size.width()) // 2,
            bounds.y() + (bounds.height() - size.height()) // 2,
            size.width(),
            size.height(),
        )
        # Averaged downsampling can make a one-pixel edge disappear. For a
        # fitted edge-map preview keep the maximum response in each display
        # cell; only the display pixmap changes, not processing/saved pixels.
        source_size = self._pixmap.size()
        if (self._sparse_pixels is not None and
                size.width() <= source_size.width() and
                size.height() <= source_size.height() and size != source_size):
            key = (size.width(), size.height())
            if key != self._preview_size:
                height, width = self._sparse_pixels.shape
                rows = np.arange(key[1], dtype=np.int64) * height // key[1]
                cols = np.arange(key[0], dtype=np.int64) * width // key[0]
                pooled = np.maximum.reduceat(
                    np.maximum.reduceat(self._sparse_pixels, rows, axis=0), cols, axis=1
                )
                self._preview_pixmap = self._to_pixmap(np.ascontiguousarray(pooled))
                self._preview_size = key
            painter.drawPixmap(target, self._preview_pixmap)
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(target, self._pixmap)


class HistogramView(FigureCanvasQTAgg):
    """Plot the counts calculated by our own histogram function."""

    COLORS = {
        "Red": "#d94d60",
        "Green": "#169d77",
        "Blue": "#3872d4",
        "Gray": "#405571",
    }

    def __init__(self):
        self.figure = Figure(figsize=(8, 2.2), dpi=100, layout="constrained")
        self.axes = self.figure.subplots(1, 2, sharey=True)
        super().__init__(self.figure)
        self.setMinimumHeight(170)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.show_counts(None, None)

    def show_counts(self, original, result):
        all_counts = [
            counts
            for mapping in (original, result)
            if mapping
            for counts in mapping.values()
        ]
        top = max(1, max((int(c.max()) for c in all_counts), default=1))
        for axis, title, mapping in zip(
            self.axes, ("Original", "Result"), (original, result)
        ):
            axis.clear()
            axis.set_title(title, fontsize=10, color="#294563", loc="left")
            axis.set_xlim(0, 255)
            axis.set_ylim(0, top * 1.08)
            axis.set_xticks([0, 64, 128, 192, 255])
            axis.set_xlabel("Intensity (0-255)", fontsize=8)
            axis.tick_params(labelsize=8, colors="#62748a")
            axis.grid(axis="y", alpha=0.15)
            axis.spines[["top", "right"]].set_visible(False)
            for spine in ("left", "bottom"):
                axis.spines[spine].set_color("#d8e1ec")
            if mapping:
                for channel_name, counts in mapping.items():
                    axis.plot(
                        np.arange(256),
                        counts,
                        color=self.COLORS[channel_name],
                        linewidth=1.15,
                        label=channel_name,
                    )
                axis.legend(fontsize=7, frameon=False, loc="upper right")
        self.axes[0].set_ylabel("Pixel count", fontsize=8)
        self.draw_idle()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.original = None
        self.current = None
        self.channel_source = None
        self.source_path = None
        self.source_bytes = None
        self.jpeg_trials = {}
        self.jpeg_selected = None
        self.hist_before_compression = True
        self.original_histograms = None
        self.noise_reference = None
        self.noisy_input = None
        self.seg_source = None
        self.seg_mask = None
        self.seg_title = ""
        self.seg_details = ""
        self.feature_headers = []
        self.feature_rows = []
        self.feature_mask = None
        self.feature_shapes = []
        self.feature_preview = None
        self.feature_display_active = False
        self.base_caption = "Result"
        self.base_sparse = False
        self.active_module = 0
        self.hist_before_features = True
        self.hsi_data = None
        self.hsi_source = None
        self.color_mask_active = False
        self.setWindowTitle("Smart Image Processing Studio")
        self.setMinimumSize(880, 600)
        self.resize(1180, 720)
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(
                min(1180, max(880, available.width() - 50)),
                min(720, max(600, available.height() - 65)),
            )
        self.setStyleSheet(STYLE)
        self._build_interface()
        self._update_buttons()
        self.statusBar().showMessage("Open a JPG, PNG, BMP, or TIFF image.")

    def _build_interface(self):
        workspace = QWidget()
        workspace.setObjectName("workspace")
        self.setCentralWidget(workspace)
        outer = QVBoxLayout(workspace)
        outer.setContentsMargins(18, 14, 18, 12)
        outer.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Image Studio", "heading"))
        titles.addWidget(label("Digital image processing", "subtitle"))
        header.addLayout(titles)
        header.addStretch()
        self.open_button = QPushButton("Open image")
        self.open_button.setObjectName("open")
        self.open_button.clicked.connect(self.open_dialog)
        self.save_button = QPushButton("Save result")
        self.save_button.clicked.connect(self.save_dialog)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_image)
        header.addWidget(self.open_button)
        header.addWidget(self.save_button)
        header.addWidget(self.reset_button)
        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(252)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(14, 14, 12, 12)
        side_layout.setSpacing(8)
        side_layout.addWidget(label("Module", "section"))
        self.module_selector = QComboBox()
        self.module_selector.setMinimumHeight(34)
        self.module_selector.addItems([
            "1. Representation", "2. Enhancement",
            "3. Filtering & restoration", "5. Edge detection",
            "6. Segmentation",
            "8. Feature analysis",
            "9. Color processing", "10. JPEG compression",
        ])
        side_layout.addWidget(self.module_selector)

        scroll_content = QWidget()
        scroll_content.setObjectName("sidebarContent")
        controls = QVBoxLayout(scroll_content)
        controls.setContentsMargins(0, 0, 2, 0)
        controls.setSpacing(8)
        self.input_group = QWidget()
        input_layout = QVBoxLayout(self.input_group)
        input_layout.setContentsMargins(0, 4, 0, 0)
        input_layout.setSpacing(4)
        input_layout.addWidget(label("Input source", "section"))
        self.input_source = QComboBox()
        self.input_source.addItems(["Auto (compare)", "Original image", "Current Result (chain)", "Noisy input"])
        self.input_source.setMinimumHeight(32)
        self.input_source.setToolTip("Auto compares independent operations on the original image; restoration uses the stored noisy input when available. Current Result chains operations.")
        input_layout.addWidget(self.input_source)
        controls.addWidget(self.input_group)
        self.module_stack = QStackedWidget()
        self.module_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        controls.addWidget(self.module_stack)

        representation_page = QWidget()
        representation = QVBoxLayout(representation_page)
        representation.setContentsMargins(0, 6, 0, 0)
        representation.setSpacing(9)
        self.grayscale_button = QPushButton("Convert to grayscale")
        self.grayscale_button.clicked.connect(self.apply_grayscale)
        self.rgb_button = QPushButton("Convert to RGB")
        self.rgb_button.clicked.connect(self.apply_rgb)
        representation.addWidget(self.grayscale_button)
        representation.addWidget(self.rgb_button)
        representation.addSpacing(5)
        representation.addWidget(label("Extract a channel", "section"))
        self.channel_buttons = []
        for index, name in enumerate(("Red", "Green", "Blue")):
            button = QPushButton(name + " channel")
            button.clicked.connect(
                lambda checked=False, i=index: self.apply_channel(i)
            )
            self.channel_buttons.append(button)
            representation.addWidget(button)
        representation.addStretch()
        self.module_stack.addWidget(representation_page)
        self.module_stack.addWidget(self._make_enhancement_page())
        self.module_stack.addWidget(self._make_filtering_page())
        self.module_stack.addWidget(self._make_edge_page())
        self.module_stack.addWidget(self._make_segmentation_page())
        self.module_stack.addWidget(self._make_feature_page())
        self.module_stack.addWidget(self._make_color_page())
        self.module_stack.addWidget(self._make_compression_page())
        controls.addSpacing(3)
        self.histogram_check = QCheckBox("Show histograms")
        self.histogram_check.setChecked(True)
        self.histogram_check.toggled.connect(self.toggle_histograms)
        controls.addWidget(self.histogram_check)
        controls.addSpacing(8)
        self.operation_hint = label("Choose an input source.", "hint", True)
        controls.addWidget(self.operation_hint)
        controls.addStretch()
        self.file_label = label("No image loaded", "section", True)
        self.metadata_label = label("", "metadata", True)
        self.notes_label = label("", "metadata", True)
        controls.addWidget(self.file_label)
        controls.addWidget(self.metadata_label)
        controls.addWidget(self.notes_label)
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar_scroll.setWidget(scroll_content)
        side_layout.addWidget(self.sidebar_scroll, 1)
        body.addWidget(sidebar)

        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        comparison = QWidget()
        pair = QHBoxLayout(comparison)
        pair.setContentsMargins(0, 0, 0, 0)
        pair.setSpacing(12)
        self.original_view, self.original_caption, original_panel = (
            self._make_image_panel("Original")
        )
        self.result_view, self.result_caption, result_panel = (
            self._make_image_panel("Result")
        )
        pair.addWidget(original_panel)
        pair.addWidget(result_panel)
        self.vertical_splitter.addWidget(comparison)

        self.histogram_panel = QFrame()
        self.histogram_panel.setObjectName("pane")
        histogram_layout = QVBoxLayout(self.histogram_panel)
        histogram_layout.setContentsMargins(12, 10, 12, 6)
        histogram_layout.setSpacing(3)
        histogram_layout.addWidget(label("Histograms", "section"))
        self.histogram_view = HistogramView()
        histogram_layout.addWidget(self.histogram_view)
        self.vertical_splitter.addWidget(self.histogram_panel)
        self.feature_panel = QFrame()
        self.feature_panel.setObjectName("pane")
        self.feature_panel.setMinimumHeight(165)
        feature_layout = QVBoxLayout(self.feature_panel)
        feature_layout.setContentsMargins(12, 8, 12, 8)
        feature_layout.setSpacing(4)
        feature_layout.addWidget(label("Feature analysis", "section"))
        self.feature_summary = label("Analyze intensity statistics or measure objects.", "metadata", True)
        feature_layout.addWidget(self.feature_summary)
        self.feature_table = QTableWidget(0, 0)
        self.feature_table.setAlternatingRowColors(True)
        self.feature_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.feature_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.feature_table.verticalHeader().hide()
        self.feature_table.verticalHeader().setDefaultSectionSize(25)
        self.feature_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.feature_table.setMinimumHeight(95)
        feature_layout.addWidget(self.feature_table, 1)
        self.vertical_splitter.addWidget(self.feature_panel)
        self.compression_panel = QFrame()
        self.compression_panel.setObjectName("pane")
        self.compression_panel.setMinimumHeight(184)
        compression_layout = QVBoxLayout(self.compression_panel)
        compression_layout.setContentsMargins(12, 8, 12, 8)
        compression_layout.setSpacing(4)
        compression_layout.addWidget(label("JPEG quality comparison", "section"))
        self.compression_summary = label("Open an image, then compare JPEG qualities.", "metadata", True)
        compression_layout.addWidget(self.compression_summary)
        self.compression_table = QTableWidget(0, 6)
        self.compression_table.setHorizontalHeaderLabels(
            ["Quality", "JPEG bytes", "File ratio", "Raw ratio", "MSE", "PSNR (dB)"])
        self.compression_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.compression_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.compression_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.compression_table.setAlternatingRowColors(True)
        self.compression_table.verticalHeader().hide()
        self.compression_table.verticalHeader().setDefaultSectionSize(26)
        self.compression_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col, tip in enumerate((
            "JPEG encoder quality setting, not a percentage of preserved information.",
            "Actual encoded file size in bytes.", "Source file bytes / JPEG bytes.",
            "Decoded original array bytes / JPEG bytes.",
            "Mean squared error over all original and decoded samples.",
            "Peak signal-to-noise ratio, based on a peak value of 255.")):
            self.compression_table.horizontalHeaderItem(col).setToolTip(tip)
        self.compression_table.currentCellChanged.connect(self._select_jpeg_row)
        compression_layout.addWidget(self.compression_table, 1)
        self.compression_detail = label("Select a row to preview and save that exact JPEG.", "metadata", True)
        compression_layout.addWidget(self.compression_detail)
        self.vertical_splitter.addWidget(self.compression_panel)
        self.vertical_splitter.setSizes([370, 220])
        self.vertical_splitter.setChildrenCollapsible(False)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self.vertical_splitter, 1)
        self.quality_panel = QFrame()
        self.quality_panel.setObjectName("pane")
        self.quality_panel.setMinimumHeight(80)
        quality = QVBoxLayout(self.quality_panel)
        quality.setContentsMargins(12, 8, 12, 8)
        quality.setSpacing(4)
        quality.addWidget(label("Restoration quality · vs grayscale before noise", "section", True))
        self.quality_label = label(
            "Add noise to create a reference for comparing filters.", "metadata", True
        )
        self.quality_label.setMinimumHeight(34)
        quality.addWidget(self.quality_label)
        right.addWidget(self.quality_panel)
        self.edge_analysis_panel = QFrame()
        self.edge_analysis_panel.setObjectName("pane")
        self.edge_analysis_panel.setMinimumHeight(64)
        edge_layout = QVBoxLayout(self.edge_analysis_panel)
        edge_layout.setContentsMargins(12, 8, 12, 8)
        edge_layout.setSpacing(4)
        edge_layout.addWidget(label("Edge map analysis", "section"))
        self.edge_analysis_label = label("Choose an edge detector and input source.", "metadata", True)
        self.edge_analysis_label.setMinimumHeight(27)
        edge_layout.addWidget(self.edge_analysis_label)
        right.addWidget(self.edge_analysis_panel)
        self.seg_analysis_panel = QFrame()
        self.seg_analysis_panel.setObjectName("pane")
        self.seg_analysis_panel.setMinimumHeight(80)
        seg_layout = QVBoxLayout(self.seg_analysis_panel)
        seg_layout.setContentsMargins(12, 8, 12, 8)
        seg_layout.setSpacing(4)
        seg_layout.addWidget(label("Segmentation analysis", "section"))
        self.seg_analysis_label = label("Apply thresholding to create a foreground mask.", "metadata", True)
        self.seg_analysis_label.setMinimumHeight(34)
        seg_layout.addWidget(self.seg_analysis_label)
        right.addWidget(self.seg_analysis_panel)
        self.color_panel = QFrame()
        self.color_panel.setObjectName("pane")
        self.color_panel.setMinimumHeight(80)
        color_layout = QVBoxLayout(self.color_panel)
        color_layout.setContentsMargins(12, 8, 12, 8)
        color_layout.setSpacing(4)
        color_layout.addWidget(label("Color analysis", "section"))
        self.color_analysis_label = label("Open an RGB image and choose a color operation.", "metadata", True)
        self.color_analysis_label.setMinimumHeight(34)
        color_layout.addWidget(self.color_analysis_label)
        right.addWidget(self.color_panel)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)
        self.module_selector.currentIndexChanged.connect(self._switch_module)
        self.input_source.currentIndexChanged.connect(self._input_changed)
        self._switch_module(0)

    def _switch_module(self, index):
        previous = self.active_module
        self.active_module = index
        if previous == 7 and index != 7:
            self.histogram_check.setChecked(self.hist_before_compression)
        if index == 5 and previous != 5:
            self.hist_before_features = self.histogram_check.isChecked()
        if index != 5 and self.feature_display_active:
            self._restore_base_preview()
        if index != 5 and previous == 5:
            self.histogram_check.setChecked(self.hist_before_features)
        self.module_stack.setCurrentIndex(index)
        # Avoid reserving the tallest module's sidebar space on shorter pages.
        for i in range(self.module_stack.count()):
            self.module_stack.widget(i).setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Preferred if i == index else QSizePolicy.Policy.Ignored,
            )
        self.module_stack.updateGeometry()
        self.quality_panel.setVisible(index == 2)
        self.edge_analysis_panel.setVisible(index == 3)
        self.seg_analysis_panel.setVisible(index == 4)
        self.feature_panel.setVisible(index == 5)
        self.color_panel.setVisible(index == 6)
        self.compression_panel.setVisible(index == 7)
        self.input_group.setVisible(index not in (5, 7))
        # Compression has a third panel; permit a compact histogram when shown.
        self.histogram_view.setMinimumHeight(128 if index == 7 else 170)
        self._update_input_hint()
        if index == 7 and previous != 7:
            self.hist_before_compression = self.histogram_check.isChecked()
            self.histogram_check.setChecked(False)
            self.vertical_splitter.setSizes([330, 0, 0, 270])
        if index == 5:
            self.vertical_splitter.setSizes([310, 190, 210])
            if self.feature_mask is not None:
                self.histogram_check.setChecked(False)
                self.vertical_splitter.setSizes([330, 0, 230])
                self._show_feature_preview()
        self.sidebar_scroll.verticalScrollBar().setValue(0)

    def _make_enhancement_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)
        self.log_button = QPushButton("Log transformation")
        self.log_button.clicked.connect(self.apply_log)
        layout.addWidget(self.log_button)
        self.equalize_button = QPushButton("Histogram equalization")
        self.equalize_button.clicked.connect(self.apply_equalization)
        layout.addWidget(self.equalize_button)
        layout.addSpacing(4)
        layout.addWidget(label("Contrast stretching", "section"))
        self.auto_range = QCheckBox("Use image min / max")
        self.auto_range.setChecked(True)
        layout.addWidget(self.auto_range)
        bounds = QHBoxLayout()
        for name, attribute, initial in (
            ("Low", "low_spin", 0),
            ("High", "high_spin", 255),
        ):
            column = QVBoxLayout()
            column.setSpacing(4)
            spin = QSpinBox()
            spin.setMinimumHeight(32)
            spin.setRange(0, 255)
            spin.setValue(initial)
            spin.setAccessibleName(name + " input intensity")
            setattr(self, attribute, spin)
            column.addWidget(label(name, "metadata"))
            column.addWidget(spin)
            bounds.addLayout(column)
        layout.addLayout(bounds)
        self.stretch_button = QPushButton("Apply contrast stretch")
        self.stretch_button.clicked.connect(self.apply_stretch)
        layout.addWidget(self.stretch_button)
        layout.addWidget(label("RGB is converted to grayscale first.", "hint", True))
        layout.addStretch()
        self.auto_range.toggled.connect(self._update_buttons)
        self.low_spin.valueChanged.connect(self._update_buttons)
        self.high_spin.valueChanged.connect(self._update_buttons)
        return page

    def _make_filtering_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(label("Add noise", "section"))
        self.noise_selector = QComboBox()
        self.noise_selector.addItems(["Gaussian noise", "Salt & pepper noise"])
        self.noise_selector.setMinimumHeight(32)
        layout.addWidget(self.noise_selector)
        row = QHBoxLayout()
        self.noise_level_label = label("Sigma", "metadata")
        self.noise_level = QDoubleSpinBox()
        self.noise_level.setMinimumHeight(32)
        self.noise_seed = QSpinBox()
        self.noise_seed.setRange(0, 999999)
        self.noise_seed.setValue(42)
        self.noise_seed.setMinimumHeight(32)
        self.noise_seed.setAccessibleName("Random seed")
        for field_label, widget in (
            (self.noise_level_label, self.noise_level),
            (label("Seed", "metadata"), self.noise_seed),
        ):
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(field_label)
            column.addWidget(widget)
            row.addLayout(column)
        layout.addLayout(row)
        self.noise_button = QPushButton("Add noise")
        self.noise_button.clicked.connect(self.apply_noise)
        layout.addWidget(self.noise_button)
        self.restore_noisy_button = QPushButton("Restore noisy input")
        self.restore_noisy_button.clicked.connect(self.restore_noisy_input)
        layout.addWidget(self.restore_noisy_button)
        layout.addSpacing(3)
        layout.addWidget(label("Spatial filtering", "section"))
        self.filter_selector = QComboBox()
        self.filter_selector.addItems([
            "Mean filter", "Median filter", "Gaussian filter",
            "Laplacian sharpening", "Wiener filter (optional)",
        ])
        self.filter_selector.setMinimumHeight(32)
        layout.addWidget(self.filter_selector)
        self.kernel_size = QComboBox()
        self.kernel_size.addItems(["3 x 3", "5 x 5", "7 x 7"])
        self.kernel_size.setAccessibleName("Kernel size")
        self.kernel_size.setMinimumHeight(32)
        self.filter_parameter_label = label("Sigma", "metadata")
        self.filter_parameter = QDoubleSpinBox()
        self.filter_parameter.setMinimumHeight(32)
        self.filter_parameter.setDecimals(1)
        self.filter_parameter.setSingleStep(0.1)
        row = QHBoxLayout()
        for field_label, widget in (
            (label("Kernel", "metadata"), self.kernel_size),
            (self.filter_parameter_label, self.filter_parameter),
        ):
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(field_label)
            column.addWidget(widget)
            row.addLayout(column)
        layout.addLayout(row)
        self.filter_button = QPushButton("Apply filter")
        self.filter_button.clicked.connect(self.apply_filter)
        layout.addWidget(self.filter_button)
        layout.addWidget(label("Auto filters reuse the same noisy input. Select Current Result to chain filters.", "hint", True))
        layout.addStretch()
        self.noise_selector.currentIndexChanged.connect(self._set_noise_parameters)
        self.filter_selector.currentIndexChanged.connect(self._set_filter_parameters)
        self._set_noise_parameters(0)
        self._set_filter_parameters(0)
        return page

    def _set_noise_parameters(self, index):
        self.noise_level.setDecimals(1)
        self.noise_level.setSingleStep(1.0)
        if index == 0:
            self.noise_level_label.setText("Sigma")
            self.noise_level.setAccessibleName("Gaussian noise sigma")
            self.noise_level.setRange(0, 100)
            self.noise_level.setValue(20)
        else:
            self.noise_level_label.setText("Noise %")
            self.noise_level.setAccessibleName("Salt and pepper percentage")
            self.noise_level.setRange(0, 100)
            self.noise_level.setValue(5)

    def _set_filter_parameters(self, index):
        if index == 2:
            self.filter_parameter_label.setText("Sigma")
            self.filter_parameter.setAccessibleName("Gaussian filter sigma")
            self.filter_parameter.setRange(0.1, 5.0)
            self.filter_parameter.setValue(1.0)
        elif index == 3:
            self.filter_parameter_label.setText("Amount")
            self.filter_parameter.setAccessibleName("Laplacian sharpening amount")
            self.filter_parameter.setRange(0.0, 3.0)
            self.filter_parameter.setValue(1.0)
            self.kernel_size.setCurrentIndex(0)
        else:
            self.filter_parameter_label.setText("N/A")
            self.filter_parameter.setRange(0, 0)
        self._update_filter_controls()

    def _update_filter_controls(self):
        loaded = self.current is not None
        index = self.filter_selector.currentIndex()
        self.noise_selector.setEnabled(loaded)
        self.noise_level.setEnabled(loaded)
        self.noise_seed.setEnabled(loaded)
        self.noise_button.setEnabled(loaded)
        self.restore_noisy_button.setEnabled(self.noisy_input is not None)
        self.filter_selector.setEnabled(loaded)
        self.kernel_size.setEnabled(loaded and index != 3)
        self.filter_parameter.setEnabled(loaded and index in (2, 3))
        self.filter_button.setEnabled(loaded)

    def _make_edge_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(label("Edge detector", "section"))
        self.edge_selector = QComboBox()
        self.edge_selector.addItems(["Roberts", "Prewitt", "Sobel", "Laplacian", "Canny"])
        self.edge_selector.setCurrentIndex(2)
        self.edge_selector.setMinimumHeight(34)
        layout.addWidget(self.edge_selector)
        self.edge_description = label("", "hint", True)
        layout.addWidget(self.edge_description)
        self.edge_parameters = QStackedWidget()
        self.edge_parameters.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.edge_parameters)

        basic_page = QWidget()
        basic = QVBoxLayout(basic_page)
        basic.setContentsMargins(0, 0, 0, 0)
        basic.setSpacing(7)
        self.binary_edges = QCheckBox("Binary edge map")
        basic.addWidget(self.binary_edges)
        basic.addWidget(label("Response threshold (0–255)", "metadata"))
        self.edge_threshold = QSpinBox()
        self.edge_threshold.setMinimumHeight(32)
        self.edge_threshold.setRange(0, 255)
        self.edge_threshold.setValue(64)
        self.edge_threshold.setAccessibleName("Edge response threshold")
        basic.addWidget(self.edge_threshold)
        basic.addStretch()
        self.edge_parameters.addWidget(basic_page)

        canny_page = QWidget()
        canny = QVBoxLayout(canny_page)
        canny.setContentsMargins(0, 0, 0, 0)
        canny.setSpacing(6)
        canny.addWidget(label("Gaussian smoothing", "section"))
        self.canny_size = QComboBox()
        self.canny_size.addItems(["3 x 3", "5 x 5", "7 x 7"])
        self.canny_size.setCurrentIndex(1)
        self.canny_size.setAccessibleName("Canny Gaussian kernel")
        self.canny_size.setMinimumHeight(32)
        self.canny_sigma = QDoubleSpinBox()
        self.canny_sigma.setRange(0.1, 5.0)
        self.canny_sigma.setDecimals(1)
        self.canny_sigma.setSingleStep(0.1)
        self.canny_sigma.setValue(1.0)
        self.canny_sigma.setAccessibleName("Canny Gaussian sigma")
        self.canny_sigma.setMinimumHeight(32)
        canny.addLayout(self._paired_fields(
            ("Kernel", self.canny_size), ("Sigma", self.canny_sigma)
        ))
        canny.addWidget(label("Double threshold (0–255)", "section"))
        self.canny_low = QSpinBox()
        self.canny_high = QSpinBox()
        for field, value, name in ((self.canny_low, 40, "Low"), (self.canny_high, 100, "High")):
            field.setRange(0, 255)
            field.setValue(value)
            field.setMinimumHeight(32)
            field.setAccessibleName("Canny " + name + " threshold")
        canny.addLayout(self._paired_fields(
            ("Low", self.canny_low), ("High", self.canny_high)
        ))
        canny.addStretch()
        self.edge_parameters.addWidget(canny_page)
        self.edge_apply_button = QPushButton("Detect edges")
        self.edge_apply_button.clicked.connect(self.apply_edges)
        layout.addWidget(self.edge_apply_button)
        layout.addWidget(label("Compares detectors on the selected grayscale input.", "hint", True))
        layout.addStretch()
        self.edge_selector.currentIndexChanged.connect(self._set_edge_parameters)
        self.binary_edges.toggled.connect(self._update_edge_controls)
        self.canny_low.valueChanged.connect(self._update_edge_controls)
        self.canny_high.valueChanged.connect(self._update_edge_controls)
        self._set_edge_parameters(self.edge_selector.currentIndex())
        return page

    @staticmethod
    def _paired_fields(*fields):
        row = QHBoxLayout()
        for caption, widget in fields:
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(label(caption, "metadata"))
            column.addWidget(widget)
            row.addLayout(column)
        return row

    def _set_edge_parameters(self, index):
        descriptions = [
            "2 x 2 diagonal first differences.",
            "3 x 3 first derivatives with uniform weights.",
            "3 x 3 first derivatives with weighted center samples.",
            "3 x 3 second derivative magnitude.",
            "Smooth, thin edges, double threshold, then link weak edges.",
        ]
        self.edge_description.setText(descriptions[index])
        page = int(index == 4)
        self.edge_parameters.setCurrentIndex(page)
        for i in range(self.edge_parameters.count()):
            self.edge_parameters.widget(i).setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Preferred if i == page else QSizePolicy.Policy.Ignored,
            )
        self.edge_parameters.updateGeometry()
        self._update_edge_controls()

    def _update_edge_controls(self):
        loaded = self.current is not None
        is_canny = self.edge_selector.currentIndex() == 4
        self.edge_selector.setEnabled(loaded)
        self.binary_edges.setEnabled(loaded and not is_canny)
        self.edge_threshold.setEnabled(loaded and not is_canny and self.binary_edges.isChecked())
        for field in (self.canny_size, self.canny_sigma, self.canny_low, self.canny_high):
            field.setEnabled(loaded and is_canny)
        valid = self.canny_low.value() < self.canny_high.value()
        self.edge_apply_button.setEnabled(loaded and (not is_canny or valid))
        self.edge_apply_button.setToolTip(
            "" if not is_canny or valid else "Low must be smaller than High."
        )

    def _make_segmentation_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(label("Thresholding method", "section"))
        self.seg_selector = QComboBox()
        self.seg_selector.addItems(["Global threshold", "Otsu threshold", "Adaptive mean"])
        self.seg_selector.setMinimumHeight(34)
        layout.addWidget(self.seg_selector)
        self.seg_description = label("", "hint", True)
        layout.addWidget(self.seg_description)
        layout.addWidget(label("Foreground", "metadata"))
        self.seg_foreground = QComboBox()
        self.seg_foreground.addItems(["Bright objects", "Dark objects"])
        self.seg_foreground.setMinimumHeight(32)
        layout.addWidget(self.seg_foreground)

        self.seg_global_group = QWidget()
        global_layout = QVBoxLayout(self.seg_global_group)
        global_layout.setContentsMargins(0, 0, 0, 0)
        global_layout.setSpacing(4)
        global_layout.addWidget(label("Threshold (0–255)", "metadata"))
        self.seg_threshold = QSpinBox()
        self.seg_threshold.setRange(0, 255)
        self.seg_threshold.setValue(128)
        self.seg_threshold.setMinimumHeight(32)
        self.seg_threshold.setAccessibleName("Global threshold")
        global_layout.addWidget(self.seg_threshold)
        layout.addWidget(self.seg_global_group)

        self.seg_adaptive_group = QWidget()
        adaptive = QVBoxLayout(self.seg_adaptive_group)
        adaptive.setContentsMargins(0, 0, 0, 0)
        adaptive.setSpacing(4)
        self.seg_window = QComboBox()
        self.seg_window.addItems(["15 x 15", "31 x 31", "51 x 51", "75 x 75", "101 x 101"])
        self.seg_window.setCurrentIndex(2)
        self.seg_window.setMinimumHeight(32)
        self.seg_window.setAccessibleName("Adaptive window")
        self.seg_offset = QSpinBox()
        self.seg_offset.setRange(-50, 50)
        self.seg_offset.setValue(12)
        self.seg_offset.setMinimumHeight(32)
        self.seg_offset.setAccessibleName("Adaptive offset")
        adaptive.addLayout(self._paired_fields(
            ("Window", self.seg_window), ("Offset", self.seg_offset)
        ))
        layout.addWidget(self.seg_adaptive_group)
        self.seg_button = QPushButton("Apply segmentation")
        self.seg_button.clicked.connect(self.apply_segmentation)
        layout.addWidget(self.seg_button)
        layout.addSpacing(6)
        layout.addWidget(label("Result view", "section"))
        self.seg_view = QComboBox()
        self.seg_view.addItems(["Binary mask", "Segmented regions"])
        self.seg_view.setMinimumHeight(34)
        self.seg_view.currentIndexChanged.connect(self._render_segmentation)
        layout.addWidget(self.seg_view)
        layout.addWidget(label("Mask: white = foreground. Region view keeps source colors.", "hint", True))
        layout.addStretch()
        self.seg_selector.currentIndexChanged.connect(self._set_segmentation_parameters)
        self._set_segmentation_parameters(0)
        return page

    def _set_segmentation_parameters(self, index):
        self.seg_global_group.setVisible(index == 0)
        self.seg_adaptive_group.setVisible(index == 2)
        self.seg_description.setText([
            "Use one intensity threshold for the whole image.",
            "Automatically separate two intensity classes.",
            "Compare each pixel to its local mean plus or minus an offset.",
        ][index])
        self._update_segmentation_controls()

    def _update_segmentation_controls(self):
        loaded = self.current is not None
        for widget in (self.seg_selector, self.seg_foreground, self.seg_button,
                       self.seg_threshold, self.seg_window, self.seg_offset):
            widget.setEnabled(loaded)
        self.seg_view.setEnabled(self.seg_mask is not None)

    def _make_feature_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(7)
        layout.addWidget(label("Intensity statistics", "section"))
        self.stats_button = QPushButton("Analyze intensity")
        self.stats_button.clicked.connect(self.analyze_intensity)
        layout.addWidget(self.stats_button)
        layout.addWidget(label("Compare original and current intensity distributions.", "hint", True))
        layout.addSpacing(4)
        layout.addWidget(label("Shape measurements", "section"))
        layout.addWidget(label("Mask source", "metadata"))
        self.feature_source = QComboBox()
        self.feature_source.addItems(["Last mask / binary Result", "Otsu (bright objects)", "Otsu (dark objects)"])
        self.feature_source.setMinimumHeight(32)
        layout.addWidget(self.feature_source)
        self.feature_connectivity = QComboBox()
        self.feature_connectivity.addItems(["4", "8"])
        self.feature_connectivity.setCurrentIndex(1)
        self.feature_connectivity.setMinimumHeight(32)
        self.feature_connectivity.setAccessibleName("Neighbor connectivity")
        self.feature_min_area = QSpinBox()
        self.feature_min_area.setRange(1, 1000000)
        self.feature_min_area.setValue(1)
        self.feature_min_area.setMinimumHeight(32)
        self.feature_min_area.setAccessibleName("Minimum object area")
        layout.addLayout(self._paired_fields(
            ("Connectivity", self.feature_connectivity), ("Min area", self.feature_min_area)
        ))
        self.measure_button = QPushButton("Measure objects")
        self.measure_button.clicked.connect(self.measure_objects)
        layout.addWidget(self.measure_button)
        self.feature_boxes = QCheckBox("Show boxes and IDs")
        self.feature_boxes.setChecked(True)
        self.feature_boxes.toggled.connect(self._show_feature_preview)
        layout.addWidget(self.feature_boxes)
        self.feature_csv_button = QPushButton("Export measurements CSV")
        self.feature_csv_button.clicked.connect(self.export_feature_csv)
        layout.addWidget(self.feature_csv_button)
        layout.addWidget(label("Boxes are annotations; shape measurements use the binary mask.", "hint", True))
        layout.addStretch()
        return page

    def _update_feature_controls(self):
        loaded = self.current is not None
        for widget in (self.stats_button, self.feature_source, self.feature_connectivity,
                       self.feature_min_area, self.measure_button):
            widget.setEnabled(loaded)
        self.feature_boxes.setEnabled(self.feature_mask is not None)
        self.feature_csv_button.setEnabled(bool(self.feature_headers))

    def _make_color_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(label("Color operation", "section"))
        self.color_selector = QComboBox()
        self.color_selector.addItems([
            "RGB channel", "RGB / HSI conversion", "Color complement",
            "RGB color slicing", "HSI hue segmentation", "Mean smoothing",
            "Gaussian smoothing", "Laplacian sharpening",
        ])
        self.color_selector.setMinimumHeight(34)
        layout.addWidget(self.color_selector)
        self.color_description = label("", "hint", True)
        layout.addWidget(self.color_description)

        def group():
            widget = QWidget()
            group_layout = QVBoxLayout(widget)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(6)
            layout.addWidget(widget)
            return widget, group_layout

        def combo(items, index=0):
            widget = QComboBox()
            widget.addItems(items)
            widget.setCurrentIndex(index)
            widget.setMinimumHeight(32)
            return widget

        def spin(low, high, value):
            widget = QSpinBox()
            widget.setRange(low, high)
            widget.setValue(value)
            widget.setMinimumHeight(32)
            return widget

        self.color_rgb_group, rgb = group()
        self.color_channel = combo(["Red", "Green", "Blue"])
        rgb.addWidget(label("Channel", "metadata"))
        rgb.addWidget(self.color_channel)
        self.colorized_channel = QCheckBox("Show channel in color")
        rgb.addWidget(self.colorized_channel)

        self.color_hsi_group, hsi = group()
        self.hsi_channel = combo(["Hue (0–360°)", "Saturation (0–1)", "Intensity (0–1)"])
        hsi.addWidget(label("Display HSI channel", "metadata"))
        hsi.addWidget(self.hsi_channel)
        self.hsi_inverse_button = QPushButton("Convert HSI to RGB")
        self.hsi_inverse_button.clicked.connect(self.convert_hsi_back)
        hsi.addWidget(self.hsi_inverse_button)
        hsi.addWidget(label("Full-precision HSI is kept separately from the gray preview.", "hint", True))
        self.hsi_channel.currentIndexChanged.connect(self._show_hsi_channel)

        self.color_slice_group, slicing = group()
        slicing.addWidget(label("Target RGB", "section"))
        self.target_red = spin(0, 255, 255)
        self.target_green = spin(0, 255, 0)
        self.target_blue = spin(0, 255, 0)
        slicing.addLayout(self._paired_fields(("R", self.target_red), ("G", self.target_green), ("B", self.target_blue)))
        self.color_tolerance = spin(0, 442, 80)
        slicing.addWidget(label("RGB distance tolerance", "metadata"))
        slicing.addWidget(self.color_tolerance)
        self.slice_background = combo(["Gray background", "Black background"])
        slicing.addWidget(self.slice_background)

        self.color_hue_group, hue = group()
        self.hue_center = spin(0, 359, 0)
        self.hue_width = spin(0, 180, 25)
        hue.addLayout(self._paired_fields(("Hue center", self.hue_center), ("Half width", self.hue_width)))
        self.hue_sat = spin(0, 100, 25)
        hue.addWidget(label("Minimum saturation (%)", "metadata"))
        hue.addWidget(self.hue_sat)
        self.hue_view = combo(["Binary mask", "Color regions"])
        hue.addWidget(label("Result view", "metadata"))
        hue.addWidget(self.hue_view)
        self.hue_view.currentIndexChanged.connect(self._render_hue_segmentation)

        self.color_filter_group, filt = group()
        self.color_domain = combo(["RGB channels", "HSI intensity"])
        filt.addWidget(label("Processing domain", "metadata"))
        filt.addWidget(self.color_domain)
        self.color_kernel = combo(["3 x 3", "5 x 5", "7 x 7"])
        self.color_parameter = QDoubleSpinBox()
        self.color_parameter.setMinimumHeight(32)
        self.color_parameter.setDecimals(1)
        self.color_parameter.setSingleStep(0.1)
        self.color_parameter_label = label("Sigma", "metadata")
        fields = QHBoxLayout()
        for caption, widget in ((label("Kernel", "metadata"), self.color_kernel),
                                (self.color_parameter_label, self.color_parameter)):
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(caption)
            column.addWidget(widget)
            fields.addLayout(column)
        filt.addLayout(fields)
        self.color_button = QPushButton("Apply color operation")
        self.color_button.clicked.connect(self.apply_color_operation)
        layout.addWidget(self.color_button)
        layout.addWidget(label("Auto compares color operations on the original RGB input.", "hint", True))
        layout.addStretch()
        self.color_selector.currentIndexChanged.connect(self._set_color_parameters)
        self._set_color_parameters(0)
        return page

    def _set_color_parameters(self, index):
        groups = (
            (self.color_rgb_group, index == 0), (self.color_hsi_group, index == 1),
            (self.color_slice_group, index == 3), (self.color_hue_group, index == 4),
            (self.color_filter_group, index >= 5),
        )
        for group, visible in groups:
            group.setVisible(visible)
        self.color_description.setText([
            "Extract one RGB channel as gray or isolate its color.",
            "Convert to HSI, inspect its channels, then convert back to RGB.",
            "Replace each RGB value c with 255 − c.",
            "Keep colors near the selected RGB value.",
            "Select a circular hue interval and exclude unsaturated pixels.",
            "Smooth each RGB channel or only HSI intensity.",
            "Apply Gaussian weights in RGB or HSI intensity.",
            "Increase detail in RGB or HSI intensity.",
        ][index])
        if index == 6:
            self.color_parameter_label.setText("Sigma")
            self.color_parameter.setRange(0.1, 5.0)
            self.color_parameter.setValue(1.0)
        elif index == 7:
            self.color_parameter_label.setText("Amount")
            self.color_parameter.setRange(0.0, 3.0)
            self.color_parameter.setValue(1.0)
            self.color_kernel.setCurrentIndex(0)
        else:
            self.color_parameter_label.setText("N/A")
            self.color_parameter.setRange(0, 0)
        self._update_color_controls()

    def _update_color_controls(self):
        source, _ = self._operation_input("color")
        rgb = source is not None and source.ndim == 3
        index = self.color_selector.currentIndex()
        self.color_button.setEnabled(rgb or (index == 1 and self.hsi_data is not None))
        self.color_button.setText("Convert RGB to HSI" if index == 1 and self.hsi_data is None else
                                  "Show HSI channel" if index == 1 else "Apply color operation")
        self.hsi_inverse_button.setEnabled(self.hsi_data is not None)
        self.hsi_channel.setEnabled(rgb or self.hsi_data is not None)
        self.hue_view.setEnabled(rgb or self.color_mask_active)
        self.color_kernel.setEnabled(rgb and index in (5, 6))
        self.color_parameter.setEnabled(rgb and index in (6, 7))

    def _make_compression_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(label("JPEG quality", "section"))
        self.jpeg_quality = QSpinBox()
        self.jpeg_quality.setMinimumHeight(34)
        self.jpeg_quality.setRange(1, 100)
        self.jpeg_quality.setValue(75)
        self.jpeg_quality.setAccessibleName("JPEG quality")
        layout.addWidget(self.jpeg_quality)
        self.jpeg_apply = QPushButton("Compress at selected quality")
        self.jpeg_apply.clicked.connect(self.apply_jpeg)
        layout.addWidget(self.jpeg_apply)
        self.jpeg_compare = QPushButton("Compare 5 qualities")
        self.jpeg_compare.clicked.connect(self.run_jpeg_comparison)
        layout.addWidget(self.jpeg_compare)
        layout.addWidget(label("10, 30, 50, 75, 95 • same original input", "hint", True))
        self.jpeg_export = QPushButton("Export comparison CSV")
        self.jpeg_export.clicked.connect(self.export_jpeg_csv)
        layout.addWidget(self.jpeg_export)
        layout.addWidget(label("JPEG settings", "section"))
        layout.addWidget(label("4:4:4 chroma (RGB), optimized coding, no source metadata.", "hint", True))
        layout.addWidget(label("Click a comparison row to preview its decoded image. Save result as JPEG preserves the exact measured file.", "hint", True))
        layout.addStretch()
        return page

    @staticmethod
    def _make_image_panel(title):
        frame = QFrame()
        frame.setObjectName("pane")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        caption = label(title, "section")
        view = ImageView()
        layout.addWidget(caption)
        layout.addWidget(view, 1)
        return view, caption, frame

    def _operation_input(self, family):
        """Select a predictable input without overwriting the visible Result."""
        if self.current is None:
            return None, "No image"
        mode = self.input_source.currentIndex()
        if mode == 2:
            if family == "channel" and self.channel_source is not None:
                return self.channel_source, "Shared RGB Result"
            return self.current, "Current Result"
        if mode == 3 and self.noisy_input is not None:
            return self.noisy_input, "Noisy input"
        if mode == 0:
            if family == "filter" and self.noisy_input is not None:
                return self.noisy_input, "Noisy input"
            if family == "channel":
                if self.channel_source is not None:
                    return self.channel_source, "Shared RGB input"
                if self.original.ndim == 2 and self.current.ndim == 3:
                    return self.current, "Current RGB Result"
            if family in ("color", "grayscale") and self.original.ndim == 2 and self.current.ndim == 3:
                return self.current, "Current RGB Result"
        return self.original, "Original image"

    def _update_input_hint(self):
        if self.active_module == 7:
            message = "JPEG trials always use Original. Reset clears comparisons."
        elif self.active_module == 5:
            message = "Intensity compares Original/Result. Shapes use the selected mask source."
        elif self.active_module == 0:
            _, name = self._operation_input("channel")
            message = f"Channels: {name}. RGB conversion uses the gray Result."
        elif self.active_module == 2:
            _, noise = self._operation_input("noise")
            _, filtering = self._operation_input("filter")
            message = f"Add noise: {noise}. Filter: {filtering}."
        else:
            family = {1: "enhancement", 3: "edges", 4: "segmentation", 6: "color"}[self.active_module]
            _, name = self._operation_input(family)
            message = f"Apply to: {name}. Reset restores Original."
        self.operation_hint.setText(message)

    def _input_changed(self, _index=None):
        # An explicit change of source begins a new channel/HSI comparison.
        self.channel_source = None
        self.hsi_data = None
        self.hsi_source = None
        self._update_buttons()

    def _update_buttons(self):
        loaded = self.current is not None
        rgb = loaded and self.current.ndim == 3
        self.input_source.setEnabled(loaded)
        self.input_source.model().item(3).setEnabled(self.noisy_input is not None)
        if self.input_source.currentIndex() == 3 and self.noisy_input is None:
            self.input_source.blockSignals(True)
            self.input_source.setCurrentIndex(0)
            self.input_source.blockSignals(False)
        gray_source, _ = self._operation_input("grayscale")
        channel_source, _ = self._operation_input("channel")
        self.save_button.setEnabled(loaded)
        self.reset_button.setEnabled(loaded)
        self.grayscale_button.setEnabled(gray_source is not None and gray_source.ndim == 3)
        self.rgb_button.setEnabled(bool(loaded and not rgb))
        for button in self.channel_buttons:
            button.setEnabled(channel_source is not None and channel_source.ndim == 3)
        self.histogram_check.setEnabled(loaded)
        self.log_button.setEnabled(loaded)
        self.equalize_button.setEnabled(loaded)
        self.auto_range.setEnabled(loaded)
        manual = loaded and not self.auto_range.isChecked()
        self.low_spin.setEnabled(manual)
        self.high_spin.setEnabled(manual)
        valid = self.low_spin.value() < self.high_spin.value()
        self.stretch_button.setEnabled(loaded and (not manual or valid))
        self.stretch_button.setToolTip(
            "" if not manual or valid else "Low must be smaller than High."
        )
        self._update_filter_controls()
        self._update_edge_controls()
        self._update_segmentation_controls()
        self._update_feature_controls()
        self._update_color_controls()
        self.jpeg_quality.setEnabled(loaded)
        self.jpeg_apply.setEnabled(loaded)
        self.jpeg_compare.setEnabled(loaded)
        self.jpeg_export.setEnabled(bool(self.jpeg_trials))
        self._update_input_hint()

    @staticmethod
    def _image_summary(pixels):
        height, width = pixels.shape[:2]
        mode = "RGB" if pixels.ndim == 3 else "Grayscale"
        return f"{width} x {height} px | {mode} | 8-bit/channel"

    def open_dialog(self):
        start = self.source_path.parent if self.source_path else Path.home()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            str(start),
            "Image files (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)",
        )
        if path:
            self.load_image_path(path)

    def load_image_path(self, path):
        """Public entry point also used by the integration smoke test."""
        try:
            pixels, notes = load_image(path)
            original_counts = histograms(pixels)
            source_bytes = Path(path).stat().st_size
        except Exception as error:
            QMessageBox.warning(self, "Cannot open image", str(error))
            return False
        self.source_path = Path(path)
        self.source_bytes = source_bytes
        self.original = pixels.copy()
        self.current = pixels.copy()
        self.input_source.blockSignals(True)
        self.input_source.setCurrentIndex(0)
        self.input_source.blockSignals(False)
        self.noise_reference = None
        self.noisy_input = None
        self.original_histograms = original_counts
        self.original_view.set_image(self.original)
        self.original_caption.setText("Original")
        self.file_label.setText(self.source_path.name)
        self.file_label.setToolTip(str(self.source_path))
        self.notes_label.setText(" ".join(notes))
        self._refresh_result("Original copy")
        self.statusBar().showMessage("Image loaded. Choose an operation.")
        return True

    def _refresh_result(self, operation, keep_segmentation=False, keep_hsi=False, keep_color_mask=False, keep_compression=False, keep_channel_source=False):
        if not keep_channel_source:
            self.channel_source = None
        if not keep_compression:
            self._clear_jpeg_trials()
        if not keep_hsi:
            self.hsi_data = None
            self.hsi_source = None
        if not keep_color_mask:
            self.color_mask_active = False
        self.color_analysis_label.setText("Open an RGB image and choose a color operation.")
        self.feature_headers = []
        self.feature_rows = []
        self.feature_mask = None
        self.feature_shapes = []
        self.feature_preview = None
        self.feature_display_active = False
        self.feature_table.setRowCount(0)
        self.feature_table.setColumnCount(0)
        self.feature_summary.setText("Analyze intensity statistics or measure objects.")
        if not keep_segmentation:
            self.seg_source = None
            self.seg_mask = None
            self.seg_title = ""
            self.seg_details = ""
            self.seg_analysis_label.setText("Apply thresholding to create a foreground mask.")
        self.result_view.set_image(self.current)
        self.base_caption = "Result - " + operation
        self.base_sparse = False
        self.result_caption.setText(self.base_caption)
        self.metadata_label.setText(self._image_summary(self.current))
        if self.histogram_check.isChecked():
            self.histogram_view.show_counts(
                self.original_histograms, histograms(self.current)
            )
        self._update_buttons()
        self._update_quality()
        self.edge_analysis_label.setText("Choose an edge detector and input source.")

    def _apply(self, transform, title, family=None):
        if self.current is None:
            return False
        source, source_name = self._operation_input(family) if family else (self.current, "Current Result")
        try:
            self.current = transform(source)
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Operation unavailable", str(error))
            return False
        self._refresh_result(title)
        self.statusBar().showMessage(
            title + " applied to " + source_name + "."
        )
        return True

    def apply_grayscale(self):
        self._apply(to_grayscale, "Grayscale", "grayscale")

    def apply_rgb(self):
        self._apply(to_rgb, "RGB")
        if self.current is not None:
            self.statusBar().showMessage(
                "RGB has three channels. Converting gray to RGB keeps gray colors."
            )

    def apply_channel(self, index):
        if self.current is None:
            return
        # The first extraction preserves the RGB input so R/G/B are sibling
        # previews, not successive operations on a one-channel result.
        source, source_name = self._operation_input("channel")
        if source is None or source.ndim != 3:
            return
        try:
            result = extract_channel(source, index)
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Operation unavailable", str(error))
            return
        self.channel_source = source.copy() if source is not self.channel_source else source
        self.current = result
        title = ("Red", "Green", "Blue")[index] + " channel"
        self._refresh_result(title, keep_channel_source=True)
        self.statusBar().showMessage(title + " extracted from " + source_name + ". Switch channels directly.")

    def apply_log(self):
        self._apply(log_transform, "Log transformation", "enhancement")

    def apply_stretch(self):
        if self.current is None:
            return
        if self.auto_range.isChecked():
            self._apply(contrast_stretch, "Contrast stretch (auto)", "enhancement")
        else:
            low, high = self.low_spin.value(), self.high_spin.value()
            self._apply(
                lambda pixels: contrast_stretch(pixels, low, high),
                f"Contrast stretch ({low}-{high})",
                "enhancement",
            )

    def apply_equalization(self):
        self._apply(histogram_equalization, "Histogram equalization", "enhancement")

    def apply_noise(self):
        if self.current is None:
            return
        source, source_name = self._operation_input("noise")
        reference = to_grayscale(source)
        level = self.noise_level.value()
        seed = self.noise_seed.value()
        if self.noise_selector.currentIndex() == 0:
            result = gaussian_noise(reference, level, seed)
            title = f"Gaussian noise (sigma={level:g})"
        else:
            result = salt_pepper_noise(reference, level, seed)
            title = f"Salt & pepper noise ({level:g}%)"
        self.noise_reference = reference.copy()
        self.noisy_input = result.copy()
        self.current = result
        self._refresh_result(title)
        self.statusBar().showMessage("Noise added to " + source_name + ". Auto filters compare this same noisy input.")

    def restore_noisy_input(self):
        if self.noisy_input is not None:
            self.current = self.noisy_input.copy()
            self._refresh_result("Noisy input restored")
            self.statusBar().showMessage("The same noisy image is ready for another filter.")

    def apply_filter(self):
        size = (3, 5, 7)[self.kernel_size.currentIndex()]
        parameter = self.filter_parameter.value()
        index = self.filter_selector.currentIndex()
        if index == 0:
            operation, title = lambda image: mean_filter(image, size), f"Mean ({size}x{size})"
        elif index == 1:
            operation, title = lambda image: median_filter(image, size), f"Median ({size}x{size})"
        elif index == 2:
            operation, title = lambda image: gaussian_filter(image, size, parameter), f"Gaussian ({size}x{size}, sigma={parameter:g})"
        elif index == 3:
            operation, title = lambda image: laplacian_sharpen(image, parameter), f"Laplacian (amount={parameter:g})"
        else:
            operation, title = lambda image: wiener_filter(image, size), f"Wiener ({size}x{size})"
        self._apply(operation, title, "filter")

    def apply_edges(self):
        index = self.edge_selector.currentIndex()
        name = self.edge_selector.currentText()
        binary = self.binary_edges.isChecked() or index == 4
        if index == 4:
            size = (3, 5, 7)[self.canny_size.currentIndex()]
            sigma = self.canny_sigma.value()
            low, high = self.canny_low.value(), self.canny_high.value()
            operation = lambda image: canny_edges(image, size, sigma, low, high)
            title = f"Canny (T={low}/{high})"
        else:
            detector = (roberts_edges, prewitt_edges, sobel_edges, laplacian_edges)[index]
            threshold = self.edge_threshold.value() if binary else None
            operation = lambda image: detector(image, threshold)
            title = f"{name} (T={threshold})" if binary else name + " magnitude"
        if self._apply(operation, title, "edges"):
            self.base_sparse = True
            self.result_view.set_image(self.current, preserve_sparse=True)
            count = int(np.count_nonzero(self.current))
            percentage = 100.0 * count / self.current.size
            kind = "Edge pixels" if binary else "Nonzero response pixels"
            self.edge_analysis_label.setText(
                f"{kind}: {count:,} / {self.current.size:,} ({percentage:.2f}%)"
                " | Fit preview preserves thin edges."
            )

    def apply_segmentation(self):
        if self.current is None:
            return
        source, source_name = self._operation_input("segmentation")
        source = source.copy()
        dark = self.seg_foreground.currentIndex() == 1
        index = self.seg_selector.currentIndex()
        try:
            if index == 0:
                threshold = self.seg_threshold.value()
                mask = global_threshold(source, threshold, dark)
                title = f"Global (T={threshold})"
                details = f"Global threshold: {threshold}"
            elif index == 1:
                mask, threshold = otsu_segment(source, dark)
                title = f"Otsu (T={threshold})"
                details = f"Automatic Otsu threshold: {threshold}"
            else:
                size = (15, 31, 51, 75, 101)[self.seg_window.currentIndex()]
                offset = self.seg_offset.value()
                mask = adaptive_threshold(source, size, offset, dark)
                title = f"Adaptive ({size}x{size}, offset={offset})"
                details = f"Local window: {size}x{size}, offset: {offset}"
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Segmentation unavailable", str(error))
            return
        self.seg_source = source
        self.seg_mask = mask
        self.seg_title = title
        self.seg_details = details + (" | Dark foreground" if dark else " | Bright foreground")
        # Every new segmentation begins with its actual binary mask.
        self.seg_view.blockSignals(True)
        self.seg_view.setCurrentIndex(0)
        self.seg_view.blockSignals(False)
        self._render_segmentation()
        self.statusBar().showMessage("Mask created from " + source_name + ". Choose Segmented regions to keep selected source pixels.")

    def _render_segmentation(self, _index=None):
        if self.seg_mask is None:
            return
        if self.seg_view.currentIndex() == 0:
            self.current = self.seg_mask.copy()
            title = self.seg_title + " mask"
        else:
            self.current = segmented_regions(self.seg_source, self.seg_mask)
            title = self.seg_title + " regions"
        self._refresh_result(title, keep_segmentation=True)
        count = int(np.count_nonzero(self.seg_mask))
        total = self.seg_mask.size
        self.seg_analysis_label.setText(
            self.seg_details + f"\nForeground: {count:,} / {total:,} pixels ({100*count/total:.2f}%)"
        )

    def _fill_feature_table(self, headers, rows):
        self.feature_headers = list(headers)
        self.feature_rows = list(rows)
        displayed = self.feature_rows[:2000]
        self.feature_table.clear()
        self.feature_table.setColumnCount(len(headers))
        self.feature_table.setHorizontalHeaderLabels(headers)
        self.feature_table.setRowCount(len(displayed))
        for y, row in enumerate(displayed):
            for x, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.feature_table.setItem(y, x, item)
        self._update_feature_controls()

    def _restore_base_preview(self):
        self.feature_display_active = False
        if self.current is not None:
            self.result_view.set_image(self.current, preserve_sparse=self.base_sparse)
            self.result_caption.setText(self.base_caption)
            if self.histogram_check.isChecked():
                self.histogram_view.show_counts(self.original_histograms, histograms(self.current))

    def analyze_intensity(self):
        if self.current is None:
            return
        self._restore_base_preview()
        self.feature_mask = None
        self.feature_shapes = []
        self.feature_preview = None
        self.histogram_check.setChecked(True)
        self.vertical_splitter.setSizes([250, 190, 220])
        rows = []
        for image_name, pixels in (("Original", self.original), ("Result", self.current)):
            for channel, stats in intensity_statistics(pixels).items():
                rows.append([
                    image_name, channel, f"{stats.mean:.4f}", f"{stats.variance:.4f}",
                    f"{stats.std:.4f}", f"{stats.minimum}–{stats.maximum}",
                    stats.mode, stats.occupied_levels,
                ])
        self._fill_feature_table(
            ["Image", "Channel", "Mean", "Variance", "Std dev", "Range", "Mode", "Levels"], rows
        )
        self.feature_summary.setText("Population statistics from each histogram. Levels = occupied intensity bins.")
        self.statusBar().showMessage("Intensity statistics calculated for Original and Result.")

    def measure_objects(self):
        if self.current is None:
            return
        option = self.feature_source.currentIndex()
        try:
            if option == 0:
                if self.seg_mask is not None:
                    mask = self.seg_mask.copy()
                    source_name = "Last segmentation mask"
                else:
                    mask = binary_mask(self.current)
                    source_name = "Binary Result"
            else:
                mask, threshold = otsu_segment(self.current, dark=(option == 2))
                source_name = f"Otsu mask (T={threshold})"
            connectivity = int(self.feature_connectivity.currentText())
            minimum_area = self.feature_min_area.value()
            shapes = measure_components(mask, connectivity, minimum_area)
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Cannot measure objects", str(error))
            return
        self.feature_mask = mask
        self.feature_shapes = shapes
        rows = [[s.id, s.area, s.perimeter, s.x, s.y, s.width, s.height] for s in shapes]
        self._fill_feature_table(
            ["ID", "Area (px²)", "Perimeter (px)", "X", "Y", "Width", "Height"], rows
        )
        area = sum(s.area for s in shapes)
        summary = f"{source_name} | {connectivity}-neighbor | Objects: {len(shapes):,} | Total accepted area: {area:,} px²"
        if len(shapes) > 2000:
            summary += " | First 2,000 shown; CSV includes all."
        self.feature_summary.setText(summary)
        # Shape analysis is easier to inspect with more room for boxes and the
        # table. The histogram checkbox remains available on demand.
        self.histogram_check.setChecked(False)
        self.vertical_splitter.setSizes([330, 0, 230])
        self._show_feature_preview()
        self.statusBar().showMessage("Shape measurements ready. Save result saves the visible mask or annotations.")

    def _show_feature_preview(self, _checked=None):
        if self.feature_mask is None or self.module_selector.currentIndex() != 5:
            return
        boxes = self.feature_boxes.isChecked()
        self.feature_preview = (
            annotated_mask(self.feature_mask, self.feature_shapes)
            if boxes else self.feature_mask.copy()
        )
        self.feature_display_active = True
        self.result_view.set_image(self.feature_preview)
        self.result_caption.setText("Result - Objects (annotated mask)" if boxes else "Result - Measurement mask")
        if self.histogram_check.isChecked():
            # Histograms analyze the actual mask, not the annotation colors.
            self.histogram_view.show_counts(self.original_histograms, histograms(self.feature_mask))

    def export_feature_csv(self):
        if not self.feature_headers:
            return
        proposed = self.source_path.with_name(self.source_path.stem + "_features.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export measurements", str(proposed), "CSV (*.csv)")
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".csv")
        try:
            with destination.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(self.feature_headers)
                writer.writerows(self.feature_rows)
        except OSError as error:
            QMessageBox.warning(self, "Cannot export measurements", str(error))
            return
        self.statusBar().showMessage("Exported: " + str(destination))

    def _show_hsi_channel(self, _index=None):
        if self.hsi_data is None:
            return
        index = self.hsi_channel.currentIndex()
        name = ("Hue", "Saturation", "Intensity")[index]
        self.current = hsi_channel_preview(self.hsi_data, index)
        self._refresh_result("HSI " + name + " preview", keep_hsi=True)
        values = self.hsi_data[..., index]
        unit = "°" if index == 0 else ""
        self.color_analysis_label.setText(
            f"HSI {name}: min {values.min():.4f}{unit}, max {values.max():.4f}{unit}\n"
            "Preview encoded to 8-bit. Inverse uses unquantized HSI."
        )

    def convert_hsi_back(self):
        if self.hsi_data is None:
            return
        restored = hsi_to_rgb(self.hsi_data)
        difference = np.abs(restored.astype(np.int16) - self.hsi_source.astype(np.int16))
        error = mse(self.hsi_source, restored)
        maximum = int(difference.max())
        self.current = restored
        self._refresh_result("HSI to RGB")
        self.color_analysis_label.setText(
            f"RGB → HSI → RGB | Maximum absolute channel error: {maximum}\nMSE: {error:.6f}"
        )
        self.statusBar().showMessage("RGB reconstructed from full-precision HSI.")

    def _render_hue_segmentation(self, _index=None):
        if not self.color_mask_active or self.seg_mask is None:
            return
        view = self.hue_view.currentIndex()
        self.seg_view.blockSignals(True)
        self.seg_view.setCurrentIndex(view)
        self.seg_view.blockSignals(False)
        self.current = self.seg_mask.copy() if view == 0 else segmented_regions(self.seg_source, self.seg_mask)
        title = self.seg_title + (" mask" if view == 0 else " regions")
        self._refresh_result(title, keep_segmentation=True, keep_color_mask=True)
        count = int(np.count_nonzero(self.seg_mask))
        description = self.seg_details + f"\nSelected: {count:,} / {self.seg_mask.size:,} pixels ({100*count/self.seg_mask.size:.2f}%)"
        self.color_analysis_label.setText(description)
        self.seg_analysis_label.setText(description)

    def apply_color_operation(self):
        if self.current is None:
            return
        index = self.color_selector.currentIndex()
        source, source_name = self._operation_input("color")
        try:
            if index == 0:
                channel = self.color_channel.currentIndex()
                name = self.color_channel.currentText()
                colorized = self.colorized_channel.isChecked()
                if self._apply(lambda image: rgb_channel(image, channel, colorized), name + " channel", "color"):
                    description = "isolated RGB color" if colorized else "single-channel grayscale"
                    self.color_analysis_label.setText(f"Selected channel: {name} | Display: {description}.")
            elif index == 1:
                if self.hsi_data is None:
                    self.hsi_source = source.copy()
                    self.hsi_data = rgb_to_hsi(source)
                self._show_hsi_channel()
                self.statusBar().showMessage("HSI from " + source_name + " stored in floating point. Choose a channel or convert back to RGB.")
            elif index == 2:
                if self._apply(color_complement, "Color complement", "color"):
                    self.color_analysis_label.setText("Each channel was transformed independently: 255 − R, 255 − G, 255 − B.")
            elif index == 3:
                target = (self.target_red.value(), self.target_green.value(), self.target_blue.value())
                tolerance = self.color_tolerance.value()
                result, mask = color_slice(source, target, tolerance, self.slice_background.currentIndex() == 0)
                self.current = result
                self._refresh_result("RGB color slicing")
                count = int(np.count_nonzero(mask))
                self.color_analysis_label.setText(
                    f"RGB target: {target} | Tolerance: {tolerance}\nSelected: {count:,} / {mask.size:,} pixels ({100*count/mask.size:.2f}%)"
                )
                self.statusBar().showMessage("Color slicing applied to " + source_name + ".")
            elif index == 4:
                center, width = self.hue_center.value(), self.hue_width.value()
                saturation = self.hue_sat.value()
                mask = hue_segmentation(source, center, width, saturation / 100)
                self.seg_source = source.copy()
                self.seg_mask = mask
                self.seg_title = f"Hue ({center}±{width}°)"
                self.seg_details = f"Hue center: {center}°, half width: {width}°, minimum saturation: {saturation}%"
                self.color_mask_active = True
                self._render_hue_segmentation()
                self.statusBar().showMessage("Hue mask created from " + source_name + ". Switch Result view to keep source colors.")
            else:
                method = ("mean", "gaussian", "sharpen")[index - 5]
                domain = ("RGB", "HSI")[self.color_domain.currentIndex()]
                size = (3, 5, 7)[self.color_kernel.currentIndex()]
                parameter = self.color_parameter.value()
                name = self.color_selector.currentText()
                if self._apply(
                    lambda image: color_filter(
                        image, method, domain, size,
                        sigma=parameter if index == 6 else 1.0,
                        amount=parameter if index == 7 else 1.0,
                    ),
                    f"{name} ({domain})",
                    "color",
                ):
                    self.color_analysis_label.setText(
                        "Processed each RGB channel independently." if domain == "RGB" else
                        "Processed only HSI intensity; kept hue/saturation before inverse RGB gamut clipping."
                    )
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Color operation unavailable", str(error))

    def _clear_jpeg_trials(self):
        self.jpeg_trials.clear()
        self.jpeg_selected = None
        self.compression_table.blockSignals(True)
        self.compression_table.setRowCount(0)
        self.compression_table.blockSignals(False)
        if self.original is None:
            summary = "Open an image, then compare JPEG qualities."
        else:
            summary = (f"Source file: {self.source_bytes:,} bytes | "
                       f"Raw 8-bit pixels: {self.original.nbytes:,} bytes")
        self.compression_summary.setText(summary)
        self.compression_detail.setText("Select a row to preview and save that exact JPEG.")

    @staticmethod
    def _jpeg_values(trial):
        return [
            str(trial.quality), f"{trial.jpeg_bytes:,}", f"{trial.file_ratio:.3f}",
            f"{trial.raw_ratio:.3f}", f"{trial.mse:.4f}",
            "∞" if np.isinf(trial.psnr) else f"{trial.psnr:.2f}",
        ]

    def _fill_jpeg_table(self, selected_quality):
        items = sorted(self.jpeg_trials.values(), key=lambda trial: trial.quality)
        self.compression_table.blockSignals(True)
        self.compression_table.setRowCount(len(items))
        selected_row = 0
        for y, trial in enumerate(items):
            for x, value in enumerate(self._jpeg_values(trial)):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.compression_table.setItem(y, x, item)
            if trial.quality == selected_quality:
                selected_row = y
        self.compression_table.setCurrentCell(selected_row, 0)
        self.compression_table.blockSignals(False)
        self._select_jpeg_row(selected_row)

    def _select_jpeg_row(self, row, *_):
        if row < 0:
            return
        item = self.compression_table.item(row, 0)
        if item is None:
            return
        trial = self.jpeg_trials.get(int(item.text()))
        if trial is None:
            return
        self.current = decode_jpeg(trial.encoded)
        self.jpeg_selected = trial
        self.jpeg_quality.setValue(trial.quality)
        self._refresh_result(f"JPEG (quality {trial.quality})", keep_compression=True)
        self.compression_summary.setText(
            f"Source file: {trial.source_bytes:,} bytes | Raw 8-bit pixels: {trial.raw_bytes:,} bytes")
        self.compression_detail.setText(
            f"Quality {trial.quality}: {trial.jpeg_bytes:,} bytes | "
            f"File size change: {-trial.file_savings:+.2f}% | "
            "File ratio = source/JPEG; raw ratio = pixels/JPEG.")
        self.statusBar().showMessage(
            f"Previewing quality {trial.quality}. Save result as JPEG to preserve these exact bytes.")

    def apply_jpeg(self):
        if self.original is None:
            return
        try:
            trial = evaluate_jpeg(self.original, self.jpeg_quality.value(), self.source_bytes)
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "JPEG compression unavailable", str(error))
            return
        self.jpeg_trials[trial.quality] = trial
        self._fill_jpeg_table(trial.quality)

    def run_jpeg_comparison(self):
        if self.original is None:
            return
        preferred = self.jpeg_quality.value()
        try:
            trials = compare_jpeg(self.original, self.source_bytes)
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "JPEG compression unavailable", str(error))
            return
        self.jpeg_trials = {trial.quality: trial for trial in trials}
        self._fill_jpeg_table(preferred if preferred in self.jpeg_trials else 75)

    def export_jpeg_csv(self):
        if not self.jpeg_trials:
            return
        proposed = self.source_path.with_name(self.source_path.stem + "_jpeg_comparison.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export JPEG comparison", str(proposed), "CSV (*.csv)")
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".csv")
        try:
            with destination.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Quality", "Source bytes", "Raw bytes", "JPEG bytes",
                                 "File ratio", "Raw ratio", "File savings (%)", "MSE", "PSNR (dB)"])
                for trial in sorted(self.jpeg_trials.values(), key=lambda row: row.quality):
                    writer.writerow([trial.quality, trial.source_bytes, trial.raw_bytes,
                                     trial.jpeg_bytes, trial.file_ratio, trial.raw_ratio,
                                     trial.file_savings, trial.mse, trial.psnr])
        except OSError as error:
            QMessageBox.warning(self, "Cannot export JPEG comparison", str(error))
            return
        self.statusBar().showMessage("Exported: " + str(destination))

    def _update_quality(self):
        if self.noise_reference is None or self.noisy_input is None or self.current is None:
            self.quality_label.setText("Add noise to create a reference for comparing filters.")
            return
        reference, current = self.noise_reference, to_grayscale(self.current)
        noisy_mse, current_mse = mse(reference, self.noisy_input), mse(reference, current)
        noisy_psnr, current_psnr = psnr(reference, self.noisy_input), psnr(reference, current)
        self.quality_label.setText(
            f"Noisy: MSE {noisy_mse:.2f}, PSNR {noisy_psnr:.2f} dB\n"
            f"Current: MSE {current_mse:.2f}, PSNR {current_psnr:.2f} dB"
        )

    def reset_image(self):
        if self.original is None:
            return
        self.current = self.original.copy()
        self.noise_reference = None
        self.noisy_input = None
        self._refresh_result("Original copy")
        self.statusBar().showMessage("Original image restored.")

    def toggle_histograms(self, visible):
        self.histogram_panel.setVisible(visible)
        if self.active_module == 7:
            self.vertical_splitter.setSizes([180, 184, 0, 220] if visible else [330, 0, 0, 270])
        if visible and self.current is not None:
            pixels = self.feature_mask if self.feature_display_active else self.current
            self.histogram_view.show_counts(
                self.original_histograms, histograms(pixels)
            )

    def save_dialog(self):
        if self.current is None:
            return
        exact_jpeg = self.jpeg_selected if not self.feature_display_active else None
        if exact_jpeg is not None:
            default_path = self.source_path.with_name(
                f"{self.source_path.stem}_q{exact_jpeg.quality}.jpg")
            filters = "JPEG (*.jpg *.jpeg);;PNG (*.png);;BMP (*.bmp);;TIFF (*.tif *.tiff)"
        else:
            default_path = self.source_path.with_name(self.source_path.stem + "_processed.png")
            filters = "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;TIFF (*.tif *.tiff)"
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save processed image", str(default_path), filters)
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            extension = {
                "PNG": ".png", "JPEG": ".jpg", "BMP": ".bmp", "TIFF": ".tif"
            }.get(selected_filter.split(" ", 1)[0], ".png")
            destination = destination.with_suffix(extension)
        try:
            pixels = self.feature_preview if self.feature_display_active else self.current
            if exact_jpeg is not None and destination.suffix.lower() in (".jpg", ".jpeg"):
                # Avoid a second lossy encode: export the measured JPEG bitstream.
                destination.write_bytes(exact_jpeg.encoded)
            else:
                save_image(destination, pixels)
        except Exception as error:
            QMessageBox.warning(self, "Cannot save image", str(error))
            return
        self.statusBar().showMessage("Saved: " + str(destination))
