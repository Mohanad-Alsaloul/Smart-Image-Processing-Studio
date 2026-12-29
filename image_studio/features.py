"""Module 8: histogram statistics and connected-component shape measurements."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .processing import _validate_image, histograms, to_grayscale


@dataclass(frozen=True)
class IntensityStatistics:
    count: int
    minimum: int
    maximum: int
    mean: float
    variance: float
    std: float
    mode: int
    occupied_levels: int


def intensity_statistics(image):
    """Calculate population statistics from 256-bin intensity histograms."""
    counts_by_channel = histograms(image)
    if image.ndim == 3:
        counts_by_channel = {"Gray": histograms(to_grayscale(image))["Gray"], **counts_by_channel}
    levels = np.arange(256, dtype=np.float64)
    result = {}
    for channel, counts in counts_by_channel.items():
        count = int(counts.sum())
        nonzero = np.flatnonzero(counts)
        mean = float(np.dot(levels, counts) / count)
        variance = float(np.dot((levels - mean) ** 2, counts) / count)
        result[channel] = IntensityStatistics(
            count, int(nonzero[0]), int(nonzero[-1]), mean, variance,
            float(np.sqrt(variance)), int(np.argmax(counts)), len(nonzero),
        )
    return result


@dataclass(frozen=True)
class Shape:
    id: int
    area: int
    perimeter: int
    x: int
    y: int
    width: int
    height: int


def binary_mask(image):
    """Accept only an actual 0/255 mask, including equivalent RGB grayscale."""
    gray = to_grayscale(image)
    if not np.all((gray == 0) | (gray == 255)):
        raise ValueError("Use Module 6 to create a binary mask, or choose an Otsu mask source.")
    if image.ndim == 3 and not np.all(image == gray[..., None]):
        raise ValueError("The RGB image is not a black-and-white mask.")
    return gray


def measure_components(mask, connectivity=8, minimum_area=1):
    """Label connected white regions using horizontal runs and union-find.

    Pixels in each contiguous run share a label. Runs in adjacent rows are
    joined if they overlap (4-neighbors) or touch diagonally (8-neighbors).
    Perimeter is the count of exposed unit pixel sides, including holes.
    Bounding boxes use zero-based x, y, and inclusive-pixel width and height.
    """
    mask = binary_mask(mask)
    if connectivity not in (4, 8) or isinstance(connectivity, bool):
        raise ValueError("Connectivity must be 4 or 8.")
    if not isinstance(minimum_area, (int, np.integer)) or isinstance(minimum_area, (bool, np.bool_)) or minimum_area < 1:
        raise ValueError("Minimum area must be a positive integer.")
    parents = []
    runs = []
    shared = []
    previous = []
    extra = int(connectivity == 8)

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            # Stable first label follows the first encountered pixel.
            parents[max(ra, rb)] = min(ra, rb)

    for y, row in enumerate(mask == 255):
        # Detect transitions along a row with false sentinel pixels.
        transitions = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        current = []
        previous_index = 0
        for left, stop in transitions.reshape(-1, 2):
            left, right = int(left), int(stop) - 1
            index = len(runs)
            parents.append(index)
            runs.append((y, left, right))
            current.append((left, right, index))
            while previous_index < len(previous) and previous[previous_index][1] < left - extra:
                previous_index += 1
            j = previous_index
            while j < len(previous) and previous[j][0] <= right + extra:
                pl, pr, pi = previous[j]
                union(index, pi)
                overlap = min(right, pr) - max(left, pl) + 1
                if overlap > 0:
                    shared.append((index, overlap))
                j += 1
        previous = current

    # A run of n pixels has 2*n+2 exposed sides before vertical joins.
    aggregates = {}
    for i, (y, left, right) in enumerate(runs):
        root = find(i)
        length = right - left + 1
        if root not in aggregates:
            aggregates[root] = [0, 0, left, y, right, y]
        a = aggregates[root]
        a[0] += length
        a[1] += 2 * length + 2
        a[2] = min(a[2], left)
        a[3] = min(a[3], y)
        a[4] = max(a[4], right)
        a[5] = max(a[5], y)
    for i, overlap in shared:
        aggregates[find(i)][1] -= 2 * overlap

    shapes = []
    for area, perimeter, x0, y0, x1, y1 in aggregates.values():
        if area >= minimum_area:
            shapes.append(Shape(len(shapes) + 1, area, perimeter, x0, y0, x1 - x0 + 1, y1 - y0 + 1))
    return shapes


def annotated_mask(mask, shapes, limit=2000):
    """Draw only presentation boxes and IDs; the mask itself stays unchanged."""
    mask = binary_mask(mask)
    height, width = mask.shape
    image = Image.fromarray(mask).convert("RGB")
    draw = ImageDraw.Draw(image)
    thickness = max(1, min(5, round(min(width, height) / 200)))
    font = ImageFont.load_default(size=max(10, min(48, round(min(width, height) / 21))))
    color = (30, 220, 155)
    for shape in shapes[:limit]:
        x, y = shape.x, shape.y
        draw.rectangle((x, y, x + shape.width - 1, y + shape.height - 1), outline=color, width=thickness)
        text = f"#{shape.id}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        tx = max(0, min(x, width - tw - 4))
        ty = max(0, y - th - 6)
        draw.rectangle((tx, ty, min(width - 1, tx + tw + 4), min(height - 1, ty + th + 4)), fill=(15, 70, 55))
        draw.text((tx + 2 - left, ty + 2 - top), text, fill=(255, 255, 255), font=font)
    return np.array(image, dtype=np.uint8, copy=True)
