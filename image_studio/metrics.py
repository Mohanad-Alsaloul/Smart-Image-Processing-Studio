"""Pixel-based quality measurements, shared by restoration and compression."""

import numpy as np
from .processing import _validate_image


def mse(reference, result):
    _validate_image(reference)
    _validate_image(result)
    if reference.shape != result.shape:
        raise ValueError("Comparison images must have equal dimensions and channels.")
    difference = reference.astype(np.float64) - result.astype(np.float64)
    return float(np.mean(difference * difference))


def psnr(reference, result):
    error = mse(reference, result)
    return float("inf") if error == 0.0 else float(10 * np.log10(255.0**2 / error))
