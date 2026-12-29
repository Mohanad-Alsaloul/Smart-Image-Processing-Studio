"""Module 5: implement spatial edge detectors, including the Canny stages."""

from collections import deque

import numpy as np

from .filtering import _separable, gaussian_kernel_1d
from .processing import to_grayscale


def _gray_float(image):
    return to_grayscale(image).astype(np.float64)


def _normalized_response(values):
    """Scale the peak absolute response of this image to 255."""
    peak = float(values.max())
    if peak <= 1e-10:
        return np.zeros_like(values, dtype=np.float64)
    return (values / peak) * 255.0


def _threshold_value(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= value <= 255
    ):
        raise ValueError("Threshold must be an integer in 0..255.")
    return int(value)


def _edge_map(response, threshold):
    normalized = _normalized_response(response)
    if threshold is None:
        return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)
    threshold = _threshold_value(threshold)
    return np.where((normalized > 0) & (normalized >= threshold), 255, 0).astype(np.uint8)


def _gradient_3x3(values, middle_weight):
    """Correlate with Prewitt (middle=1) or Sobel (middle=2) masks."""
    p = np.pad(values, 1, mode="edge")
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w, e = p[1:-1, :-2], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    gx = (ne + middle_weight * e + se) - (nw + middle_weight * w + sw)
    gy = (sw + middle_weight * s + se) - (nw + middle_weight * n + ne)
    return gx, gy


def roberts_edges(image, threshold=None):
    """2x2 diagonal differences; anchor at upper-left, replicate right/bottom."""
    gray = _gray_float(image)
    p = np.pad(gray, ((0, 1), (0, 1)), mode="edge")
    gx = p[1:, 1:] - p[:-1, :-1]
    gy = p[1:, :-1] - p[:-1, 1:]
    return _edge_map(np.hypot(gx, gy), threshold)


def prewitt_edges(image, threshold=None):
    gx, gy = _gradient_3x3(_gray_float(image), 1)
    return _edge_map(np.hypot(gx, gy), threshold)


def sobel_edges(image, threshold=None):
    gx, gy = _gradient_3x3(_gray_float(image), 2)
    return _edge_map(np.hypot(gx, gy), threshold)


def laplacian_edges(image, threshold=None):
    """Magnitude of the four-neighbor second derivative (not sharpening)."""
    gray = _gray_float(image)
    p = np.pad(gray, 1, mode="edge")
    response = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * gray
    return _edge_map(np.abs(response), threshold)


def nonmaximum_suppression(magnitude, gx, gy):
    """Retain local ridges along the gradient direction, using four angle bins.

    The coordinate system is x right, y down. Ties are resolved by requiring
    strict superiority to the forward neighbor, giving thin plateau edges.
    """
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    p = np.pad(magnitude, 1, mode="constant")
    output = np.zeros_like(magnitude)
    directions = (
        ((angle < 22.5) | (angle >= 157.5), p[1:-1, 2:], p[1:-1, :-2]),
        ((angle >= 22.5) & (angle < 67.5), p[2:, 2:], p[:-2, :-2]),
        ((angle >= 67.5) & (angle < 112.5), p[2:, 1:-1], p[:-2, 1:-1]),
        ((angle >= 112.5) & (angle < 157.5), p[2:, :-2], p[:-2, 2:]),
    )
    for mask, forward, backward in directions:
        keep = mask & (magnitude > forward) & (magnitude >= backward) & (magnitude > 0)
        output[keep] = magnitude[keep]
    # A complete neighborhood is required for a ridge on the image boundary.
    output[[0, -1], :] = 0
    output[:, [0, -1]] = 0
    return output


def hysteresis(suppressed, low, high):
    """Keep strong pixels plus all weak pixels 8-connected to strong ones."""
    low, high = _threshold_value(low), _threshold_value(high)
    if low >= high:
        raise ValueError("Canny low threshold must be smaller than high threshold.")
    candidates = (suppressed >= low) & (suppressed > 0)
    accepted = (suppressed >= high) & (suppressed > 0)
    height, width = accepted.shape
    # Seed a flood fill from strong edges and extend through weak neighbors.
    pending = deque(zip(*np.nonzero(accepted)))
    while pending:
        y, x = pending.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if (0 <= ny < height and 0 <= nx < width and
                        candidates[ny, nx] and not accepted[ny, nx]):
                    accepted[ny, nx] = True
                    pending.append((ny, nx))
    return np.where(accepted, 255, 0).astype(np.uint8)


def canny_edges(image, size=5, sigma=1.0, low=40, high=100):
    """Smooth -> Sobel gradient -> thin ridges -> double threshold -> link."""
    low, high = _threshold_value(low), _threshold_value(high)
    if low >= high:
        raise ValueError("Canny low threshold must be smaller than high threshold.")
    gray = _gray_float(image)
    smooth = _separable(gray, gaussian_kernel_1d(size, sigma))
    gx, gy = _gradient_3x3(smooth, 2)
    magnitude = _normalized_response(np.hypot(gx, gy))
    suppressed = nonmaximum_suppression(magnitude, gx, gy)
    return hysteresis(suppressed, low, high)
