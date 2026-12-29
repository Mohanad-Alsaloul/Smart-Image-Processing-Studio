"""Module 6: global, Otsu and adaptive mean thresholding."""

import numpy as np

from .processing import _validate_image, histograms, to_grayscale


def _integer(value, name, minimum, maximum):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}.")
    return int(value)


def _binary(foreground):
    return np.where(foreground, 255, 0).astype(np.uint8)


def _global_gray(gray, threshold, dark):
    return _binary(gray <= threshold if dark else gray > threshold)


def global_threshold(image, threshold=128, dark=False):
    """White foreground is greater than T (bright) or <= T (dark)."""
    threshold = _integer(threshold, "Threshold", 0, 255)
    return _global_gray(to_grayscale(image), threshold, dark)


def _otsu_gray(gray):
    counts = histograms(gray)["Gray"]
    total = float(gray.size)
    occupied = np.flatnonzero(counts)
    if occupied.size == 1:
        return int(occupied[0])

    # For every possible split T, get class masses and weighted sums from
    # the histogram (no repeated passes over the image).
    class1 = np.cumsum(counts, dtype=np.float64)
    class2 = total - class1
    sums1 = np.cumsum(counts * np.arange(256), dtype=np.float64)
    total_sum = float(sums1[-1])
    valid = (class1 > 0) & (class2 > 0)
    score = np.full(256, -np.inf, dtype=np.float64)
    # Between-class variance is proportional to
    # (total_sum*w1 - sum1*total)^2 / (w1*w2).
    numerator = total_sum * class1[valid] - sums1[valid] * total
    score[valid] = numerator ** 2 / (class1[valid] * class2[valid])
    return int(np.argmax(score))  # first maximizing threshold on ties


def otsu_threshold(image):
    return _otsu_gray(to_grayscale(image))


def otsu_segment(image, dark=False):
    gray = to_grayscale(image)
    threshold = _otsu_gray(gray)
    return _global_gray(gray, threshold, dark), threshold


def adaptive_threshold(image, size=51, offset=12, dark=False):
    """Compare to each pixel's local mean using an integral image.

    Bright: pixel > local mean + offset.
    Dark: pixel < local mean - offset.
    Edge padding replicates the nearest pixel; output dimensions are unchanged.
    """
    size = _integer(size, "Window size", 3, 101)
    if size % 2 == 0:
        raise ValueError("Window size must be odd.")
    offset = _integer(offset, "Offset", -255, 255)
    gray = to_grayscale(image)
    radius = size // 2
    padded = np.pad(gray, radius, mode="edge")
    integral = np.pad(
        padded.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64),
        ((1, 0), (1, 0)),
    )
    # Sum each window by looking up its four integral-image corners.
    local_sum = (
        integral[size:, size:] - integral[:-size, size:]
        - integral[size:, :-size] + integral[:-size, :-size]
    )
    area = size * size
    scaled = gray.astype(np.int64) * area
    # Exact integer comparisons avoid rounding errors at constant pixels.
    if dark:
        return _binary(scaled < local_sum - offset * area)
    return _binary(scaled > local_sum + offset * area)


def segmented_regions(image, mask):
    """Keep selected source pixels (RGB or gray) and replace background with 0."""
    _validate_image(image)
    _validate_image(mask)
    if mask.ndim != 2 or mask.shape != image.shape[:2]:
        raise ValueError("Mask must be a grayscale image with the source dimensions.")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Mask must contain only 0 and 255.")
    foreground = mask == 255
    if image.ndim == 3:
        foreground = foreground[..., None]
    return np.where(foreground, image, 0).astype(np.uint8)
