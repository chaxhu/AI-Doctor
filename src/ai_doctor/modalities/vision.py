"""Image ingestion and pre-processing.

Accepts whatever the UI, the API or the CLI happens to hand over - a Gradio PIL
image, an uploaded byte string, a NumPy array from a webcam, or a path - and
normalises it to a downscaled base64 JPEG data URL suitable for a vision model.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from ai_doctor.config import Settings, get_settings
from ai_doctor.exceptions import InvalidInputError, MissingDependencyError
from ai_doctor.logging_utils import get_logger

logger = get_logger(__name__)

ImageInput = Any
"""A PIL Image, NumPy array, bytes, file-like object, or path."""


def _require_pillow():
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError("pillow", "core", "Image analysis") from exc
    return Image


def load_image(source: ImageInput) -> Any:
    """Coerce any supported input into an RGB :class:`PIL.Image.Image`.

    Raises:
        InvalidInputError: if the payload is empty or not a decodable image.
    """
    Image = _require_pillow()

    if source is None:
        raise InvalidInputError("No image was supplied.")

    image: Any
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidInputError(f"Image file not found: {path}")
        image = Image.open(path)
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise InvalidInputError("The uploaded image is empty.")
        try:
            image = Image.open(io.BytesIO(data))
        except Exception as exc:  # noqa: BLE001 - Pillow raises many decode errors
            raise InvalidInputError(f"Could not decode the uploaded image: {exc}") from exc
    elif hasattr(source, "read"):
        return load_image(source.read())
    elif hasattr(source, "__array_interface__") or type(source).__name__ == "ndarray":
        try:
            import numpy as np

            array = np.asarray(source)
            if array.dtype != np.uint8:
                # Gradio webcam frames and float arrays arrive scaled 0-1 or 0-255.
                scale = 255.0 if array.max() <= 1.0 else 1.0
                array = (array.astype("float32") * scale).clip(0, 255).astype("uint8")
            image = Image.fromarray(array)
        except MissingDependencyError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise InvalidInputError(f"Could not read the image array: {exc}") from exc
    else:
        raise InvalidInputError(f"Unsupported image input of type {type(source).__name__}.")

    # Flatten transparency and palettes onto white so JPEG encoding is lossless in intent.
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
    elif image.mode != "RGB":
        image = image.convert("RGB")

    return image


def downscale(image: Any, max_edge: int) -> Any:
    """Shrink ``image`` so its longest edge is at most ``max_edge`` pixels.

    Uploading a 12-megapixel phone photo of a rash wastes tokens and latency for
    no diagnostic gain, so the longest edge is capped before encoding.
    """
    Image = _require_pillow()
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image

    ratio = max_edge / float(longest)
    new_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
    logger.debug("Downscaling image from %s to %s.", image.size, new_size)
    return image.resize(new_size, Image.LANCZOS)


def encode_image(source: ImageInput, settings: Settings | None = None) -> str:
    """Return a base64-encoded JPEG for ``source`` (no data-URL prefix)."""
    settings = settings or get_settings()
    image = downscale(load_image(source), settings.max_image_pixels)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=settings.jpeg_quality, optimize=True)
    payload = buffer.getvalue()
    logger.debug("Encoded image to %.1f KB of JPEG.", len(payload) / 1024)
    return base64.b64encode(payload).decode("utf-8")


def to_data_url(source: ImageInput, settings: Settings | None = None) -> str:
    """Return the ``data:image/jpeg;base64,...`` URL a vision model expects."""
    return f"data:image/jpeg;base64,{encode_image(source, settings)}"
