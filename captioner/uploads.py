"""Validate untrusted uploads and re-encode them in memory."""
import base64
import io
import warnings

from PIL import Image, ImageOps

ALLOWED_FORMATS = ("JPEG", "PNG")
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 25_000_000


class InvalidImage(ValueError):
    """Raised with a message that is safe to show to the user."""


def read_image(data):
    """Return an RGB image decoded from bytes, or raise InvalidImage."""
    if not data:
        raise InvalidImage("Choose an image first.")
    if len(data) > MAX_BYTES:
        raise InvalidImage("The image is larger than 5 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage("The image has too many pixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except InvalidImage:
        raise
    except Exception as error:
        raise InvalidImage("Only valid JPEG and PNG images are accepted.") from error


def preview_data_uri(image, size=640):
    """A small metadata-free JPEG preview, so nothing is written to disk."""
    preview = image.copy()
    preview.thumbnail((size, size))
    buffer = io.BytesIO()
    preview.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
