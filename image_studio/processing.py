"""Educational image operations for Module 1.

Images are uint8 arrays shaped (height, width) or (height, width, 3).
Every operation preserves its input and returns independently owned results.
"""

import numpy as np


def _validate_image(image: np.ndarray) -> None:
    """Require a nonempty, 8-bit grayscale or RGB NumPy array."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.dtype != np.uint8:
        raise TypeError("Image must use uint8 values from 0 to 255.")
    if image.ndim not in (2, 3):
        raise ValueError("Image must have shape (height, width) or (height, width, 3).")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("A color image must have exactly three RGB channels.")
    if image.size == 0:
        raise ValueError("Image must contain at least one pixel.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale with a weighted sum, or copy grayscale."""
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()

    # Work in floating point so intermediate arithmetic cannot overflow uint8.
    rgb = image.astype(np.float64)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Round to the nearest representable 8-bit intensity, then enforce its range.
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Copy RGB, or repeat grayscale values into three equal channels."""
    _validate_image(image)
    if image.ndim == 3:
        return image.copy()
    # Repeating gray values changes the representation, not the original color.
    return np.repeat(image[..., np.newaxis], 3, axis=2)


def extract_channel(image: np.ndarray, channel: int) -> np.ndarray:
    """Return one RGB channel as grayscale: 0=Red, 1=Green, 2=Blue."""
    _validate_image(image)
    if image.ndim != 3:
        raise ValueError("Channel extraction requires an RGB image.")
    if (
        not isinstance(channel, (int, np.integer))
        or isinstance(channel, (bool, np.bool_))
        or channel not in (0, 1, 2)
    ):
        raise ValueError("Channel must be 0 (Red), 1 (Green), or 2 (Blue).")
    return image[..., int(channel)].copy()


def histograms(image: np.ndarray) -> dict[str, np.ndarray]:
    """Count each intensity from 0 to 255 for grayscale or each RGB channel."""
    _validate_image(image)
    planes = (
        (("Gray", image),)
        if image.ndim == 2
        else tuple((name, image[..., index]) for index, name in enumerate(("Red", "Green", "Blue")))
    )
    result: dict[str, np.ndarray] = {}
    for name, plane in planes:
        counts = np.zeros(256, dtype=np.int64)
        # Each pixel contributes one count to the bin matching its intensity.
        # add.at accumulates repeated indices correctly, unlike indexed +=.
        np.add.at(counts, plane.ravel(), 1)
        result[name] = counts
    return result
