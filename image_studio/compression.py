"""JPEG quality experiments: encode once, decode, and measure actual bytes/errors.

The JPEG codec is provided by Pillow for the file-format demonstration.
All quantitative comparisons are computed from the original and decoded arrays.
"""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from .metrics import mse, psnr
from .processing import _validate_image


DEFAULT_QUALITIES = (10, 30, 50, 75, 95)


@dataclass(frozen=True)
class JpegTrial:
    quality: int
    encoded: bytes
    source_bytes: int
    raw_bytes: int
    mse: float
    psnr: float

    @property
    def jpeg_bytes(self):
        return len(self.encoded)

    @property
    def file_ratio(self):
        """Source file size divided by encoded JPEG file size."""
        return self.source_bytes / self.jpeg_bytes

    @property
    def raw_ratio(self):
        """Decoded 8-bit pixel storage divided by encoded JPEG file size."""
        return self.raw_bytes / self.jpeg_bytes

    @property
    def file_savings(self):
        """Percentage difference relative to the source file (can be negative)."""
        return 100 * (1 - self.jpeg_bytes / self.source_bytes)


def decode_jpeg(encoded: bytes) -> np.ndarray:
    """Return the exact pixels that would be obtained when opening this file."""
    with Image.open(BytesIO(encoded)) as image:
        if image.format != "JPEG":
            raise ValueError("Encoded data is not JPEG.")
        return np.array(image, dtype=np.uint8, copy=True)


def evaluate_jpeg(reference: np.ndarray, quality: int, source_bytes: int) -> JpegTrial:
    """Encode at one quality, measure actual encoded bytes, and compare pixels."""
    _validate_image(reference)
    if isinstance(quality, (bool, np.bool_)) or not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be an integer between 1 and 100.")
    if isinstance(source_bytes, (bool, np.bool_)) or not isinstance(source_bytes, (int, np.integer)) or source_bytes <= 0:
        raise ValueError("The source file size must be a positive integer.")
    output = BytesIO()
    # Fix 4:4:4 chroma sampling across trials to vary only the quality setting.
    # No source metadata is copied into the experimental output.
    Image.fromarray(reference).save(output, format="JPEG", quality=int(quality),
                                    subsampling=0, optimize=True, progressive=False)
    encoded = output.getvalue()
    decoded = decode_jpeg(encoded)
    return JpegTrial(int(quality), encoded, int(source_bytes), int(reference.nbytes),
                     mse(reference, decoded), psnr(reference, decoded))


def compare_jpeg(reference: np.ndarray, source_bytes: int, qualities=DEFAULT_QUALITIES) -> list[JpegTrial]:
    """Compare independent encodes of one reference, not repeated recompression."""
    return [evaluate_jpeg(reference, quality, source_bytes) for quality in qualities]
