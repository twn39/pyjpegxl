"""Async wrappers for pyjpegxl encode/decode functions.

These use `asyncio.to_thread` to run the GIL-released sync functions
in a separate thread, enabling true concurrent I/O and codec operations.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pyjpegxl._io import (
    jpeg_file_to_jxl,
    jxl_file_to_jpeg,
    probe_file,
    read,
    read_into,
    read_to_numpy,
    write,
    write_from_numpy,
)
from pyjpegxl._jpeg_io import (
    jpeg_probe_file,
    jpeg_read,
    jpeg_read_into,
    jpeg_read_to_numpy,
    jpeg_write,
    jpeg_write_from_numpy,
)
from pyjpegxl._pyjpegxl import (
    EncoderSpeed,
    JpegInfo,
    Metadata,
    decode,
    decode_into,
    decode_to_numpy,
    encode,
    encode_from_numpy,
    jpeg_decode,
    jpeg_decode_into,
    jpeg_decode_to_numpy,
    jpeg_encode,
    jpeg_encode_from_numpy,
    jpeg_probe,
    jpeg_to_jxl,
    jxl_to_jpeg,
    probe,
)

if TYPE_CHECKING:
    import numpy as np


# ---------------------------------------------------------------------------
# JXL async — codec
# ---------------------------------------------------------------------------


async def async_probe(data: bytes) -> Metadata:
    """Async fast metadata inspection without decoding pixel data."""
    return await asyncio.to_thread(probe, data)


async def async_decode(data: bytes, *, dtype: str | None = None) -> tuple[Metadata, bytes]:
    """Async decode JXL bytes → (Metadata, pixel bytes)."""
    return await asyncio.to_thread(decode, data, dtype=dtype)


async def async_decode_into(data: bytes, out: np.ndarray) -> Metadata:
    """Async decode JXL bytes directly into preallocated writable NumPy array."""
    return await asyncio.to_thread(decode_into, data, out)


async def async_encode(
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
) -> bytes:
    """Async encode pixel bytes → JXL bytes."""
    return await asyncio.to_thread(
        encode,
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


async def async_decode_to_numpy(data: bytes, *, dtype: str | None = None) -> tuple[Metadata, np.ndarray]:
    """Async decode JXL bytes → (Metadata, numpy.ndarray)."""
    return await asyncio.to_thread(decode_to_numpy, data, dtype=dtype)


async def async_encode_from_numpy(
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
) -> bytes:
    """Async encode numpy.ndarray → JXL bytes."""
    return await asyncio.to_thread(
        encode_from_numpy,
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


# ---------------------------------------------------------------------------
# JXL async — file I/O
# ---------------------------------------------------------------------------


async def async_probe_file(path: str | os.PathLike) -> Metadata:
    """Async probe a JXL file metadata without decoding pixel data."""
    return await asyncio.to_thread(probe_file, path)


async def async_read(path: str | os.PathLike, *, dtype: str | None = None) -> tuple[Metadata, bytes]:
    """Async read a JXL file → (Metadata, pixel bytes)."""
    return await asyncio.to_thread(read, path, dtype=dtype)


async def async_read_to_numpy(path: str | os.PathLike, *, dtype: str | None = None) -> tuple[Metadata, np.ndarray]:
    """Async read a JXL file → (Metadata, numpy.ndarray)."""
    return await asyncio.to_thread(read_to_numpy, path, dtype=dtype)


async def async_read_into(path: str | os.PathLike, out: np.ndarray) -> Metadata:
    """Async read a JXL file and decode directly into preallocated writable NumPy array."""
    return await asyncio.to_thread(read_into, path, out)


async def async_write(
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
    """Async encode pixel bytes and write to a JXL file."""
    return await asyncio.to_thread(
        write,
        path,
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


async def async_write_from_numpy(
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
    """Async encode numpy.ndarray and write to a JXL file."""
    return await asyncio.to_thread(
        write_from_numpy,
        path,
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


# ---------------------------------------------------------------------------
# JPEG async — codec
# ---------------------------------------------------------------------------


async def async_jpeg_probe(data: bytes) -> JpegInfo:
    """Async fast JPEG metadata inspection without decoding pixel data."""
    return await asyncio.to_thread(jpeg_probe, data)


async def async_jpeg_probe_file(path: str | os.PathLike) -> JpegInfo:
    """Async fast JPEG file metadata inspection without decoding pixel data."""
    return await asyncio.to_thread(jpeg_probe_file, path)


async def async_jpeg_decode(data: bytes, *, channels: int | None = None) -> tuple[JpegInfo, bytes]:
    """Async decode JPEG bytes → (JpegInfo, pixel bytes)."""
    return await asyncio.to_thread(jpeg_decode, data, channels=channels)


async def async_jpeg_decode_into(data: bytes, out: np.ndarray) -> JpegInfo:
    """Async decode JPEG bytes directly into preallocated NumPy array."""
    return await asyncio.to_thread(jpeg_decode_into, data, out)


async def async_jpeg_encode(
    data: bytes,
    width: int,
    height: int,
    *,
    quality: int = 95,
    num_channels: int = 3,
) -> bytes:
    """Async encode pixel bytes → JPEG bytes."""
    return await asyncio.to_thread(
        jpeg_encode,
        data,
        width,
        height,
        quality=quality,
        num_channels=num_channels,
    )


async def async_jpeg_decode_to_numpy(data: bytes, *, channels: int | None = None) -> tuple[JpegInfo, np.ndarray]:
    """Async decode JPEG bytes → (JpegInfo, numpy.ndarray)."""
    return await asyncio.to_thread(jpeg_decode_to_numpy, data, channels=channels)


async def async_jpeg_encode_from_numpy(
    array: np.ndarray,
    *,
    quality: int = 95,
) -> bytes:
    """Async encode numpy.ndarray → JPEG bytes."""
    return await asyncio.to_thread(
        jpeg_encode_from_numpy,
        array,
        quality=quality,
    )


# ---------------------------------------------------------------------------
# JPEG async — file I/O
# ---------------------------------------------------------------------------


async def async_jpeg_read(path: str | os.PathLike, *, channels: int | None = None) -> tuple[JpegInfo, bytes]:
    """Async read a JPEG file → (JpegInfo, pixel bytes)."""
    return await asyncio.to_thread(jpeg_read, path, channels=channels)


async def async_jpeg_read_to_numpy(
    path: str | os.PathLike, *, channels: int | None = None
) -> tuple[JpegInfo, np.ndarray]:
    """Async read a JPEG file → (JpegInfo, numpy.ndarray)."""
    return await asyncio.to_thread(jpeg_read_to_numpy, path, channels=channels)


async def async_jpeg_read_into(path: str | os.PathLike, out: np.ndarray) -> JpegInfo:
    """Async read a JPEG file directly into preallocated NumPy array."""
    return await asyncio.to_thread(jpeg_read_into, path, out)


async def async_jpeg_write(
    path: str | os.PathLike,
    data: bytes,
    width: int,
    height: int,
    *,
    quality: int = 95,
    num_channels: int = 3,
) -> int:
    """Async encode pixel bytes and write to a JPEG file."""
    return await asyncio.to_thread(
        jpeg_write,
        path,
        data,
        width,
        height,
        quality=quality,
        num_channels=num_channels,
    )


async def async_jpeg_write_from_numpy(
    path: str | os.PathLike,
    array: np.ndarray,
    *,
    quality: int = 95,
) -> int:
    """Async encode numpy.ndarray and write to a JPEG file."""
    return await asyncio.to_thread(
        jpeg_write_from_numpy,
        path,
        array,
        quality=quality,
    )


# ---------------------------------------------------------------------------
# JPEG ↔ JXL lossless transcoding — async
# ---------------------------------------------------------------------------


async def async_jpeg_to_jxl(data: bytes) -> bytes:
    """Async lossless transcode JPEG bytes → JXL bytes."""
    return await asyncio.to_thread(jpeg_to_jxl, data)


async def async_jxl_to_jpeg(data: bytes) -> bytes:
    """Async reconstruct JPEG bytes from JXL bytes."""
    return await asyncio.to_thread(jxl_to_jpeg, data)


async def async_jpeg_file_to_jxl(
    jpeg_path: str | os.PathLike,
    jxl_path: str | os.PathLike,
) -> int:
    """Async losslessly transcode a JPEG file to JXL."""
    return await asyncio.to_thread(jpeg_file_to_jxl, jpeg_path, jxl_path)


async def async_jxl_file_to_jpeg(
    jxl_path: str | os.PathLike,
    jpeg_path: str | os.PathLike,
) -> int:
    """Async reconstruct original JPEG from a JXL file."""
    return await asyncio.to_thread(jxl_file_to_jpeg, jxl_path, jpeg_path)
