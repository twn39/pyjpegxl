"""Pillow (PIL.Image) zero-copy bridge and official ImageFile plugin registration."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyjpegxl._pyjpegxl import (
    EncoderSpeed,
    decode_to_numpy,
    encode_from_numpy,
    jpeg_decode_to_numpy,
    probe,
)
from pyjpegxl._sniff import sniff_bytes


def _check_pillow() -> Any:
    """Ensure Pillow is installed."""
    try:
        from PIL import Image

        return Image
    except ImportError as e:
        raise ImportError(
            "Pillow is required for this operation. Install it with: pip install 'pyjpegxl[pillow]'"
        ) from e


def _decode_raw_bytes(raw: bytes) -> tuple[Any, np.ndarray]:
    fmt = sniff_bytes(raw[:32])
    if fmt == "jxl":
        return decode_to_numpy(raw)
    if fmt == "jpeg":
        return jpeg_decode_to_numpy(raw)
    raise ValueError("Unsupported or corrupted image format: neither JPEG nor JPEG XL magic header found")


def _downscale_to_uint8(arr: np.ndarray) -> np.ndarray:
    scale = 65535.0 if arr.dtype == np.uint16 else 1.0
    return (arr.astype(np.float32) / scale * 255.0).clip(0, 255).astype(np.uint8)


def to_pil(
    image_or_array: np.ndarray | bytes,
    metadata: Any = None,
    *,
    preserve_hdr: bool = True,
) -> Any:
    """Convert decoded NumPy array or raw image bytes to a PIL.Image.Image instance.

    Automatically handles channel mappings (L, LA, RGB, RGBA, I;16, F) and preserves
    ICC profile, EXIF, and XMP metadata in `pil_img.info`.

    Args:
        image_or_array: Decoded NumPy array of shape (H, W) or (H, W, C), or raw JXL/JPEG bytes.
        metadata: Optional Metadata or JpegInfo instance containing ICC, EXIF, and XMP info.
        preserve_hdr: Whether to keep high-bit-depth modes where Pillow supports them.

    Returns:
        PIL.Image.Image instance.
    """
    Image = _check_pillow()

    if isinstance(image_or_array, (bytes, bytearray, memoryview)):
        metadata, arr = _decode_raw_bytes(bytes(image_or_array))
    else:
        arr = np.ascontiguousarray(image_or_array)

    shape = arr.shape
    ndim = arr.ndim
    dtype = arr.dtype

    if ndim == 2 or (ndim == 3 and shape[2] == 1):
        if ndim == 3:
            arr = arr.squeeze(2)
        if dtype != np.uint8 and not (preserve_hdr and dtype in (np.uint16, np.float32)):
            arr = _downscale_to_uint8(arr)
    elif ndim == 3:
        channels = shape[2]
        if channels in (2, 3, 4):
            if dtype != np.uint8:
                arr = _downscale_to_uint8(arr)
        else:
            raise ValueError(f"Unsupported channel count for PIL conversion: {channels}")
    else:
        raise ValueError(f"Unsupported array shape for PIL conversion: {shape}")

    pil_img = Image.fromarray(arr)

    if metadata is not None:
        icc = getattr(metadata, "icc", None)
        if icc:
            pil_img.info["icc_profile"] = icc
        exif = getattr(metadata, "exif", None)
        if exif:
            pil_img.info["exif"] = exif
        xmp = getattr(metadata, "xmp", None)
        if xmp:
            pil_img.info["xmp"] = xmp
        boxes = getattr(metadata, "boxes", None)
        if boxes:
            pil_img.info["jxl_boxes"] = boxes

    return pil_img


def from_pil(image: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract contiguous NumPy pixel array and metadata dictionary from PIL.Image.

    Args:
        image: PIL.Image.Image instance.

    Returns:
        Tuple of (ndarray of shape (H, W) or (H, W, C), metadata_dict).
    """
    _check_pillow()
    arr = np.ascontiguousarray(np.array(image))
    meta = {
        "icc": image.info.get("icc_profile"),
        "exif": image.info.get("exif"),
        "xmp": image.info.get("xmp"),
        "boxes": image.info.get("jxl_boxes"),
    }
    return arr, meta


def _accept(prefix: bytes) -> bool:
    """Quick magic sniffing for Pillow Image.open."""
    return sniff_bytes(prefix[:16]) == "jxl"


_EFFORT_TO_SPEED = {
    1: EncoderSpeed.Lightning,
    2: EncoderSpeed.Thunder,
    3: EncoderSpeed.Falcon,
    4: EncoderSpeed.Cheetah,
    5: EncoderSpeed.Hare,
    6: EncoderSpeed.Wombat,
    7: EncoderSpeed.Squirrel,
    8: EncoderSpeed.Kitten,
    9: EncoderSpeed.Tortoise,
}


def _save(im: Any, fp: Any, filename: str | None = None) -> None:
    """Pillow save driver for JXL format."""
    arr, meta = from_pil(im)
    params = getattr(im, "encoderinfo", {})
    quality = params.get("quality", 1.0)
    lossless = params.get("lossless", False)
    if "speed" in params:
        speed = params["speed"]
    elif "effort" in params:
        effort = int(params["effort"])
        if effort not in _EFFORT_TO_SPEED:
            raise ValueError(f"Unsupported JXL effort: {effort}. Expected integer in 1..9")
        speed = _EFFORT_TO_SPEED[effort]
    else:
        speed = EncoderSpeed.Squirrel
    exif = params.get("exif", meta.get("exif"))
    xmp = params.get("xmp", meta.get("xmp"))
    icc = params.get("icc_profile", meta.get("icc"))
    intensity_target = params.get("intensity_target")
    boxes = params.get("boxes", meta.get("boxes"))

    encoded = encode_from_numpy(
        arr,
        quality=quality,
        lossless=lossless,
        speed=speed,
        exif=exif,
        xmp=xmp,
        icc=icc,
        intensity_target=intensity_target,
        boxes=boxes,
    )
    fp.write(encoded)


_registered = False


def register() -> None:
    """Register JXL plugin into Pillow's format registry.

    Enables standard `PIL.Image.open("pic.jxl")` and `img.save("pic.jxl", "JXL")`.
    """
    global _registered
    if _registered:
        return

    try:
        from PIL import Image, ImageFile
    except ImportError:
        return

    class JxlImageFile(ImageFile.ImageFile):
        format = "JXL"
        format_description = "JPEG XL image"

        def _open(self) -> None:
            raw_data = self.fp.read()
            meta = probe(raw_data)
            self._size = (meta.width, meta.height)
            total_channels = meta.num_color_channels + (1 if meta.has_alpha else 0)
            self._mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}.get(total_channels, "RGB")

            if meta.icc:
                self.info["icc_profile"] = meta.icc
            if meta.exif:
                self.info["exif"] = meta.exif
            if meta.xmp:
                self.info["xmp"] = meta.xmp
            if meta.boxes:
                self.info["jxl_boxes"] = meta.boxes

            # Defer full pixel decoding until load() is invoked.
            self._raw_data: bytes | None = raw_data
            self.tile = []

        def load(self) -> Any:
            if getattr(self, "_raw_data", None) is not None:
                raw_data = self._raw_data
                self._raw_data = None
                _, arr = decode_to_numpy(raw_data, dtype="uint8")
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr.squeeze(2)
                self.im = Image.fromarray(arr).im
            return super().load()

    Image.register_open(JxlImageFile.format, JxlImageFile, _accept)
    Image.register_save(JxlImageFile.format, _save)
    Image.register_extension(JxlImageFile.format, ".jxl")
    Image.register_mime(JxlImageFile.format, "image/jxl")
    _registered = True
