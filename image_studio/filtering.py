"""Module 3: explicit grayscale noise models and spatial filters.

The borders are padded by replicating the nearest valid pixel. Processing
keeps the original dimensions; intermediate calculations use floating point.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .processing import to_grayscale


def _uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _positive_number(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ) or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number.")
    return float(value)


def _validate_size(size):
    if not isinstance(size, (int, np.integer)) or isinstance(size, (bool, np.bool_)) or size not in (3, 5, 7):
        raise ValueError("Kernel size must be 3, 5, or 7.")
    return int(size)


def _rng(seed):
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed must be an integer from 0 to 4294967295.")
    return np.random.default_rng(int(seed))


def gaussian_noise(image, sigma=20.0, seed=42):
    gray = to_grayscale(image).astype(np.float64)
    sigma = _positive_number(sigma, "Noise sigma", allow_zero=True)
    # Add independent, zero-mean normally distributed noise at every pixel.
    return _uint8(gray + _rng(seed).normal(0.0, sigma, size=gray.shape))


def salt_pepper_noise(image, percentage=5.0, seed=42):
    result = to_grayscale(image)
    percentage = _positive_number(percentage, "Noise percentage", allow_zero=True)
    if percentage > 100:
        raise ValueError("Noise percentage cannot exceed 100.")
    count = int(round(result.size * percentage / 100))
    # Choose distinct flat indices, with approximately half salt and half pepper.
    indices = _rng(seed).choice(result.size, size=count, replace=False)
    flat = result.reshape(-1)
    flat[indices[: count // 2]] = 0
    flat[indices[count // 2 :]] = 255
    return result


def _separable(values, weights):
    """Apply a normalized 1-D kernel in x then y (equivalent to its outer product)."""
    radius = len(weights) // 2
    for axis in (1, 0):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (radius, radius)
        windows = sliding_window_view(np.pad(values, pads, mode="edge"), len(weights), axis=axis)
        values = np.einsum("ijk,k->ij", windows, weights)
    return values


def _box_mean(values, size):
    return _separable(values, np.full(size, 1.0 / size))


def mean_filter(image, size=3):
    size = _validate_size(size)
    gray = to_grayscale(image).astype(np.float64)
    return _uint8(_box_mean(gray, size))


def median_filter(image, size=3):
    size = _validate_size(size)
    gray = to_grayscale(image)
    height, width = gray.shape
    radius = size // 2
    padded = np.pad(gray, radius, mode="edge")
    result = np.empty_like(gray)
    # Work in row blocks so sorting neighborhoods does not create an enormous
    # temporary array for large images. np.median is the general order statistic.
    block_rows = max(1, min(height, 1_000_000 // (width * size * size)))
    for start in range(0, height, block_rows):
        stop = min(height, start + block_rows)
        windows = sliding_window_view(padded[start:stop + 2 * radius], (size, size))
        result[start:stop] = _uint8(np.median(windows, axis=(-2, -1)))
    return result


def gaussian_kernel_1d(size=3, sigma=1.0):
    size = _validate_size(size)
    sigma = _positive_number(sigma, "Gaussian sigma")
    x = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)
    with np.errstate(over="ignore"):
        weights = np.exp(-0.5 * (x / sigma) ** 2)
    return weights / weights.sum()


def gaussian_filter(image, size=3, sigma=1.0):
    gray = to_grayscale(image).astype(np.float64)
    return _uint8(_separable(gray, gaussian_kernel_1d(size, sigma)))


def laplacian_sharpen(image, amount=1.0):
    amount = _positive_number(amount, "Sharpen amount", allow_zero=True)
    gray = to_grayscale(image).astype(np.float64)
    padded = np.pad(gray, 1, mode="edge")
    # [0, 1, 0; 1, -4, 1; 0, 1, 0]
    lap = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4 * gray
    return _uint8(gray - amount * lap)


def wiener_filter(image, size=5, noise_variance=None):
    """Optional local adaptive Wiener estimator; estimate noise if unspecified."""
    size = _validate_size(size)
    gray = to_grayscale(image).astype(np.float64)
    mean = _box_mean(gray, size)
    variance = np.maximum(_box_mean(gray * gray, size) - mean * mean, 0.0)
    if noise_variance is None:
        noise_variance = float(variance.mean())
    else:
        noise_variance = _positive_number(noise_variance, "Noise variance", allow_zero=True)
    gain = np.divide(
        np.maximum(variance - noise_variance, 0.0), variance,
        out=np.zeros_like(variance), where=variance > 1e-12,
    )
    return _uint8(mean + gain * (gray - mean))
