"""Module 2: grayscale intensity enhancement with explicit NumPy algorithms."""

import numpy as np

from .processing import histograms, to_grayscale


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round real-valued intensity calculations into the 8-bit range."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def log_transform(image: np.ndarray) -> np.ndarray:
    """Map r to c * log(1 + r), with c chosen to map 255 to 255."""
    gray = to_grayscale(image).astype(np.float64)
    c = 255.0 / np.log1p(255.0)
    return _to_uint8(c * np.log1p(gray))


def contrast_stretch(
    image: np.ndarray, low: int | None = None, high: int | None = None
) -> np.ndarray:
    """Stretch a grayscale range onto 0..255, clipping outside the range.

    With neither boundary supplied, use the actual minimum and maximum.
    Preserve a constant image when its automatic range has zero width.
    """
    gray = to_grayscale(image)
    if low is None and high is None:
        low, high = int(gray.min()), int(gray.max())
        if low == high:
            return gray
    elif low is None or high is None:
        raise ValueError("Supply both input bounds or use the automatic range.")
    if (
        not isinstance(low, (int, np.integer))
        or not isinstance(high, (int, np.integer))
        or isinstance(low, (bool, np.bool_))
        or isinstance(high, (bool, np.bool_))
        or not 0 <= low < high <= 255
    ):
        raise ValueError("Input bounds must satisfy 0 <= low < high <= 255.")
    values = (gray.astype(np.float64) - low) * (255.0 / (high - low))
    return _to_uint8(values)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Redistribute intensities using the cumulative histogram (CDF)."""
    gray = to_grayscale(image)
    counts = histograms(gray)["Gray"]
    cdf = np.cumsum(counts, dtype=np.int64)
    # Ignore empty bins before the first occupied intensity.
    cdf_min = int(cdf[np.flatnonzero(counts)[0]])
    denominator = gray.size - cdf_min
    if denominator == 0:
        return gray  # Equalization has no contrast to redistribute.
    mapping = _to_uint8((cdf - cdf_min) * (255.0 / denominator))
    return mapping[gray]
