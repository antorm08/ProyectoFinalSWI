"""Decodificación y geometría compartidas por experimento y servicio M3."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 20_000_000
SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TAXONOMY = (
    (0, "Apple", "manzana", "Manzana"),
    (7, "Melon", "melon", "Melón"),
    (9, "Orange", "naranja", "Naranja"),
    (13, "Pear", "pera", "Pera"),
    (18, "Satsumas", "satsuma", "Mandarina tipo satsuma"),
    (38, "Pepper", "pimiento", "Pimiento morrón"),
    (39, "Potato", "papa", "Papa"),
    (41, "Tomato", "tomate", "Tomate"),
)


class ImageError(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def decode(data: bytes):
    if not data:
        raise ImageError(400, "El archivo está vacío.")
    if len(data) > MAX_BYTES:
        raise ImageError(413, "La imagen excede 5 MiB.")
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in {"JPEG", "PNG"}:
                raise ImageError(400, "Solo se admiten archivos JPEG y PNG reales.")
            if im.width * im.height > MAX_PIXELS:
                raise ImageError(413, "La imagen excede 20 megapíxeles.")
            if min(im.size) < 16 or getattr(im, "is_animated", False):
                raise ImageError(400, "Se requiere una imagen fija de al menos 16 × 16 píxeles.")
            im.verify()
        with Image.open(BytesIO(data)) as im:
            meta = im.mode, im.format, im.size
            image = ImageOps.exif_transpose(im)
            if "A" in image.getbands() or "transparency" in image.info:
                rgb = image.convert("RGBA")
                bg = Image.new("RGBA", rgb.size, (128, 128, 128, 255))
                image = Image.alpha_composite(bg, rgb)
            rgb = image.convert("RGB")
            rgb.load()
            return rgb, meta
    except Image.DecompressionBombError as exc:
        raise ImageError(413, "La imagen excede el límite de píxeles.") from exc
    except (OSError, UnidentifiedImageError, SyntaxError, OverflowError) as exc:
        raise ImageError(400, "La imagen no se pudo leer o está corrupta.") from exc


def resize(rgb):
    return ImageOps.pad(rgb, (SIZE, SIZE), Image.Resampling.BILINEAR, color=(128, 128, 128))


def tensor_array(rgb):
    x = np.asarray(resize(rgb), dtype=np.float32) / np.float32(255)
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
