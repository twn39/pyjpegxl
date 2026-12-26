"""File-level read/write helpers for JXL images.

These are thin wrappers around the core encode/decode functions
that handle file I/O so users don't have to.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from pyjpegxl._pyjpegxl import (
    EncoderSpeed,
    Metadata,
    _probe_file,
    decode,
    decode_into,
    decode_to_numpy,
    encode,
    encode_from_numpy,
)


def probe_file(path: str | os.PathLike) -> Metadata:
    """Fast metadata inspection of a JXL file without decoding pixel data.

    Executes in sub-millisecond time and allocates zero pixel buffer memory.

    Args:
        path: Path to the .jxl file.

    Returns:
        Image Metadata (width, height, channels, alpha, bit depth, HDR nits, ICC/EXIF/XMP).
    """
    return _probe_file(os.fspath(path))


def read(path: str | os.PathLike, *, dtype: str | None = None) -> tuple[Metadata, bytes]:
    """Read a JXL file and decode it to raw pixel bytes.

    Args:
        path: Path to the .jxl file.
        dtype: Optional pixel type to decode to: "uint8", "uint16", or "float32".

    Returns:
        A tuple of (Metadata, pixel bytes).
    """
    with open(path, "rb") as f:
        return decode(f.read(), dtype=dtype)


def read_to_numpy(path: str | os.PathLike, *, dtype: str | None = None) -> tuple[Metadata, np.ndarray]:
    """Read a JXL file and decode it to a NumPy array.

    Args:
        path: Path to the .jxl file.
        dtype: Optional pixel type ("uint8", "uint16", "float32"). If None,
            automatically detects source image bit depth and returns uint8,
            uint16, or float32 ndarray.

    Returns:
        A tuple of (Metadata, ndarray of shape (H, W, C)).
    """
    with open(path, "rb") as f:
        return decode_to_numpy(f.read(), dtype=dtype)


def read_into(path: str | os.PathLike, out: np.ndarray) -> Metadata:
    """Read a JXL file and decode directly into a preallocated writable NumPy array.

    Zero-allocation: eliminates output buffer allocation by writing decoded pixels
    directly into the caller-provided array.

    Args:
        path: Path to the .jxl file.
        out: Preallocated writable C-contiguous ndarray of dtype uint8, uint16,
            or float32, with matching dimensions (H, W) or (H, W, C).

    Returns:
        Metadata of the decoded image.
    """
    with open(path, "rb") as f:
        return decode_into(f.read(), out)


def write(
    path: str | os.PathLike,
    data: bytes,
    width: int,
    height: int,
    *,
    lossless: bool = False,
    quality: float = 1.0,
    speed: EncoderSpeed = EncoderSpeed.Squirrel,
    num_channels: int = 4,
    exif: bytes | None = None,
    xmp: bytes | None = None,
    icc: bytes | None = None,
    intensity_target: float | None = None,
    boxes: Sequence[tuple[str, bytes] | tuple[str, bytes, bool]] | None = None,
) -> int:
    """Encode raw pixel data and write it to a JXL file.

    Args:
        path: Destination file path. Parent directories are created automatically.
        data: Raw pixel bytes (uint8).
        width: Image width in pixels.
        height: Image height in pixels.
        lossless: Use lossless compression.
        quality: Encoding quality (0.0–1.0). Ignored when lossless=True.
        speed: Encoder effort preset.
        num_channels: Number of channels (3=RGB, 4=RGBA, etc.).
        exif: Optional raw EXIF metadata bytes.
        xmp: Optional raw XMP metadata bytes.
        icc: Optional raw ICC color profile bytes.
        intensity_target: Optional HDR peak brightness in nits (cd/m²).
        boxes: Optional sequence of custom ISOBMFF/JUMBF box tuples ``(fourcc, data[, compress])``.

    Returns:
        Number of bytes written.
    """
    jxl = encode(
        data,
        width,
        height,
        lossless=lossless,
        quality=quality,
        speed=speed,
        num_channels=num_channels,
        exif=exif,
        xmp=xmp,
        icc=icc,
        intensity_target=intensity_target,
        boxes=boxes,
    )
    out = os.fspath(path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        return f.write(jxl)


def write_from_numpy(
    path: str | os.PathLike,
    array: np.ndarray,
    *,
    lossless: bool = False,
    quality: float = 1.0,
    speed: EncoderSpeed = EncoderSpeed.Squirrel,
    exif: bytes | None = None,
    xmp: bytes | None = None,
    icc: bytes | None = None,
    intensity_target: float | None = None,
    boxes: Sequence[tuple[str, bytes] | tuple[str, bytes, bool]] | None = None,
) -> int:
    """Encode a NumPy array and write it to a JXL file.

    Supports arrays with dtype uint8, uint16, and float32. Automatically
    converts non-contiguous arrays (e.g. slices, crops) to C-contiguous layout.

    Args:
        path: Destination file path. Parent directories are created automatically.
        array: Image as ndarray of shape (H, W) or (H, W, C), dtype uint8, uint16, or float32.
        lossless: Use lossless compression.
        quality: Encoding quality (0.0–1.0). Ignored when lossless=True.
        speed: Encoder effort preset.
        exif: Optional raw EXIF metadata bytes.
        xmp: Optional raw XMP metadata bytes.
        icc: Optional raw ICC color profile bytes.
        intensity_target: Optional HDR peak brightness in nits (cd/m²).
        boxes: Optional sequence of custom ISOBMFF/JUMBF box tuples ``(fourcc, data[, compress])``.

    Returns:
        Number of bytes written.
    """
    if not array.flags["C_CONTIGUOUS"]:
        array = np.ascontiguousarray(array)

    jxl = encode_from_numpy(
        array,
        lossless=lossless,
        quality=quality,
        speed=speed,
        exif=exif,
        xmp=xmp,
        icc=icc,
        intensity_target=intensity_target,
        boxes=boxes,
    )
    out = os.fspath(path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        return f.write(jxl)


# ---------------------------------------------------------------------------
# JPEG ↔ JXL lossless transcoding — file I/O
# ---------------------------------------------------------------------------

from pyjpegxl._pyjpegxl import jpeg_to_jxl, jxl_to_jpeg  # noqa: E402


def jpeg_file_to_jxl(jpeg_path: str | os.PathLike, jxl_path: str | os.PathLike) -> int:
    """Losslessly transcode a JPEG file to JXL.

    The original JPEG can be reconstructed bit-for-bit from the resulting JXL.

    Args:
        jpeg_path: Path to the source .jpg/.jpeg file.
        jxl_path: Destination path for the .jxl file.

    Returns:
        Number of bytes written.
    """
    with open(jpeg_path, "rb") as f:
        jpeg_data = f.read()
    jxl_data = jpeg_to_jxl(jpeg_data)
    out = os.fspath(jxl_path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        return f.write(jxl_data)


def jxl_file_to_jpeg(jxl_path: str | os.PathLike, jpeg_path: str | os.PathLike) -> int:
    """Reconstruct the original JPEG from a JXL created via lossless transcoding.

    Args:
        jxl_path: Path to the source .jxl file.
        jpeg_path: Destination path for the .jpg/.jpeg file.

    Returns:
        Number of bytes written.
    """
    with open(jxl_path, "rb") as f:
        jxl_data = f.read()
    jpeg_data = jxl_to_jpeg(jxl_data)
    out = os.fspath(jpeg_path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        return f.write(jpeg_data)
