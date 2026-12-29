"""Image file I/O only. Learning algorithms live in processing.py."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


INPUT_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}
OUTPUT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def load_image(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read one image as an independent 8-bit grayscale or RGB array."""
    notes = []
    with Image.open(path) as source:
        if source.format not in INPUT_FORMATS:
            raise ValueError("Choose a JPG, PNG, BMP, or TIFF image.")
        if getattr(source, "n_frames", 1) > 1:
            notes.append("Only the first frame/page was loaded.")
        if source.mode in {"I", "F"} or source.mode.startswith("I;16"):
            raise ValueError(
                "This first version supports 8-bit images. "
                "Please use an 8-bit PNG, JPG, BMP, or TIFF."
            )
        oriented = ImageOps.exif_transpose(source)
        # Transparency is composited for an explicit, visible RGB background.
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            prepared = Image.alpha_composite(background, rgba).convert("RGB")
            notes.append("Transparency was placed on a white background.")
        elif oriented.mode in {"1", "L"}:
            prepared = oriented.convert("L")
        else:
            # Decoding palette/CMYK inputs is file handling, not RGB-to-gray.
            prepared = oriented.convert("RGB")
        pixels = np.array(prepared, dtype=np.uint8, copy=True)
    return pixels, notes


def save_image(path: str | Path, pixels: np.ndarray) -> None:
    """Export actual result pixels, without resizing them to the preview."""
    path = Path(path)
    image_format = OUTPUT_FORMATS.get(path.suffix.lower())
    if image_format is None:
        raise ValueError("Use a .png, .jpg, .jpeg, .bmp, .tif, or .tiff extension.")
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise ValueError("The exported image must contain uint8 pixels.")
    if pixels.ndim not in (2, 3) or (
        pixels.ndim == 3 and pixels.shape[2] != 3
    ):
        raise ValueError("The exported image must be grayscale or RGB.")
    if pixels.size == 0:
        raise ValueError("The exported image cannot be empty.")
    options = {"quality": 95, "subsampling": 0} if image_format == "JPEG" else {}
    Image.fromarray(pixels).save(path, format=image_format, **options)
