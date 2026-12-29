"""Module 9: RGB/HSI representation, selective colors and color filtering."""

import numpy as np

from .processing import _validate_image, to_grayscale
from .filtering import _box_mean, _separable, _validate_size, _positive_number, gaussian_kernel_1d


def _rgb(image):
    _validate_image(image)
    if image.ndim != 3:
        raise ValueError("This operation requires an RGB image. Open a color image or Reset first.")
    return image


def _byte(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def rgb_to_hsi(image):
    """Return float64 H (degrees 0..360), S and I (0..1)."""
    rgb = _rgb(image).astype(np.float64) / 255.0
    r, g, b = np.moveaxis(rgb, -1, 0)
    total = r + g + b
    intensity = total / 3.0
    saturation = np.where(
        total > 0, 1.0 - np.divide(3.0 * np.minimum(np.minimum(r, g), b), total,
                                 out=np.zeros_like(total), where=total > 0),
        0.0,
    )
    saturation = np.clip(saturation, 0, 1)
    angle = np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2*r - g - b)) % 360.0
    hue = np.where(saturation > 1e-12, angle, 0.0)
    return np.stack((hue, saturation, intensity), axis=-1)


def _validate_hsi(hsi):
    if not isinstance(hsi, np.ndarray) or hsi.ndim != 3 or hsi.shape[-1] != 3 or hsi.size == 0:
        raise ValueError("HSI must be a nonempty height x width x 3 array.")
    if not np.issubdtype(hsi.dtype, np.floating) or not np.all(np.isfinite(hsi)):
        raise ValueError("HSI must contain finite floating-point values.")
    if np.any((hsi[..., 0] < 0) | (hsi[..., 0] > 360)) or np.any((hsi[..., 1:] < 0) | (hsi[..., 1:] > 1)):
        raise ValueError("HSI ranges: hue 0..360 degrees, saturation/intensity 0..1.")


def hsi_to_rgb(hsi):
    """Use the three 120-degree HSI sectors, followed by 8-bit clipping."""
    _validate_hsi(hsi)
    h, s, i = np.moveaxis(hsi, -1, 0)
    h = h % 360.0
    sector = (h // 120.0).astype(np.int8)
    angle = np.radians(h % 120.0)
    low = i * (1.0 - s)
    high = i * (1.0 + s * np.cos(angle) / np.cos(np.pi / 3 - angle))
    third = 3.0 * i - low - high
    r = np.select([sector == 0, sector == 1], [high, low], default=third)
    g = np.select([sector == 0, sector == 1], [third, high], default=low)
    b = np.select([sector == 0, sector == 1], [low, third], default=high)
    return _byte(np.stack((r, g, b), axis=-1) * 255.0)


def hsi_channel_preview(hsi, channel):
    """Encode one HSI channel for display; never use this byte preview for inverse conversion."""
    _validate_hsi(hsi)
    if channel not in (0, 1, 2):
        raise ValueError("HSI channel must be Hue, Saturation or Intensity.")
    scale = 255.0 / 360.0 if channel == 0 else 255.0
    return _byte(hsi[..., channel] * scale)


def rgb_channel(image, channel, colorized=False):
    rgb = _rgb(image)
    if channel not in (0, 1, 2):
        raise ValueError("Choose a Red, Green or Blue channel.")
    if not colorized:
        return rgb[..., channel].copy()
    result = np.zeros_like(rgb)
    result[..., channel] = rgb[..., channel]
    return result


def color_complement(image):
    return 255 - _rgb(image)


def color_slice(image, target=(255, 0, 0), tolerance=80, grayscale_background=True):
    """Preserve RGB pixels within a Euclidean distance of the target color."""
    rgb = _rgb(image)
    target = np.asarray(target, dtype=np.float64)
    if target.shape != (3,) or not np.all(np.isfinite(target)) or np.any((target < 0) | (target > 255)):
        raise ValueError("Target must contain three RGB values from 0 to 255.")
    tolerance = _positive_number(tolerance, "Color tolerance", allow_zero=True)
    if tolerance > 442:
        raise ValueError("RGB tolerance must not exceed 442.")
    delta = rgb.astype(np.float64) - target
    selected = np.sum(delta * delta, axis=-1) <= tolerance ** 2
    background = np.repeat(to_grayscale(rgb)[..., None], 3, axis=-1) if grayscale_background else np.zeros_like(rgb)
    return np.where(selected[..., None], rgb, background), np.where(selected, 255, 0).astype(np.uint8)


def hue_segmentation(image, center=0, half_width=25, minimum_saturation=0.25):
    """Binary color mask with circular hue distance; grays have no hue."""
    center = _positive_number(center, "Hue center", allow_zero=True)
    half_width = _positive_number(half_width, "Hue half width", allow_zero=True)
    minimum_saturation = _positive_number(minimum_saturation, "Minimum saturation", allow_zero=True)
    if center > 360 or half_width > 180 or minimum_saturation > 1:
        raise ValueError("Hue center 0..360; half width 0..180; saturation 0..1.")
    h, s, _ = np.moveaxis(rgb_to_hsi(image), -1, 0)
    distance = np.abs((h - center + 180.0) % 360.0 - 180.0)
    selected = (distance <= half_width) & (s >= minimum_saturation) & (s > 1e-12)
    return np.where(selected, 255, 0).astype(np.uint8)


def _filter_plane(values, method, size, sigma, amount):
    if method == "mean":
        return _box_mean(values, _validate_size(size))
    if method == "gaussian":
        return _separable(values, gaussian_kernel_1d(size, sigma))
    if method == "sharpen":
        amount = _positive_number(amount, "Sharpen amount", allow_zero=True)
        p = np.pad(values, 1, mode="edge")
        lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4*values
        return values - amount * lap
    raise ValueError("Unknown color filter.")


def color_filter(image, method="gaussian", domain="RGB", size=3, sigma=1.0, amount=1.0):
    """Filter each RGB channel or only the HSI intensity, keeping H/S."""
    rgb = _rgb(image)
    if domain == "RGB":
        values = rgb.astype(np.float64)
        return _byte(np.stack([
            _filter_plane(values[..., c], method, size, sigma, amount)
            for c in range(3)
        ], axis=-1))
    if domain == "HSI":
        hsi = rgb_to_hsi(rgb)
        hsi[..., 2] = np.clip(_filter_plane(hsi[..., 2], method, size, sigma, amount), 0, 1)
        # Changed intensity can leave RGB gamut; the inverse clips those RGB values.
        return hsi_to_rgb(hsi)
    raise ValueError("Color filter domain must be RGB or HSI.")
