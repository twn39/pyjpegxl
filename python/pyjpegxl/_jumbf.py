"""Minimal ISO/IEC 19566-5 (JUMBF) helpers for structured custom JXL metadata."""

from __future__ import annotations

import json
import struct
from typing import Any

# Standard ISO/IEC 19566-5 Content Type UUIDs
JUMBF_JSON_UUID = bytes.fromhex("6A736F6E00110010800000AA00389B71")
JUMBF_EMBEDDED_FILE_UUID = bytes.fromhex("40CB0C32BB8A489DA70B2AD6F47F4369")

_FORBIDDEN_LABEL_CHARS = frozenset("/;?#")


def _pack_bmff_box(box_type: bytes, payload: bytes) -> bytes:
    size = 8 + len(payload)
    if size <= 0xFFFFFFFF:
        return struct.pack(">I4s", size, box_type) + payload
    return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload


def _iter_bmff_boxes(data: bytes) -> list[tuple[bytes, bytes, int]]:
    boxes: list[tuple[bytes, bytes, int]] = []
    pos = 0
    total = len(data)
    while pos + 8 <= total:
        size32, box_type = struct.unpack_from(">I4s", data, pos)
        if size32 == 0:
            payload_start, next_pos = pos + 8, total
        elif size32 == 1:
            if pos + 16 > total:
                raise ValueError("Truncated extended-size JUMBF sub-box header")
            (size64,) = struct.unpack_from(">Q", data, pos + 8)
            if size64 < 16 or pos + size64 > total:
                raise ValueError("Invalid extended-size JUMBF sub-box length")
            payload_start, next_pos = pos + 16, pos + size64
        else:
            if size32 < 8 or pos + size32 > total:
                raise ValueError("Invalid JUMBF sub-box length")
            payload_start, next_pos = pos + 8, pos + size32
        boxes.append((box_type, data[payload_start:next_pos], next_pos))
        pos = next_pos
    return boxes


def _validate_label(label: str) -> bytes:
    if not label:
        raise ValueError("JUMBF label must be a non-empty string")
    for ch in label:
        code = ord(ch)
        if code <= 0x1F or (0x7F <= code <= 0x9F) or ch in _FORBIDDEN_LABEL_CHARS:
            raise ValueError(f"Invalid character {ch!r} in JUMBF label (disallowed by ISO/IEC 19566-5)")
    return label.encode("utf-8") + b"\x00"


def pack_jumbf(
    label: str,
    data: str | bytes | bytearray | memoryview | dict[str, Any] | list[Any],
    *,
    media_type: str | None = None,
) -> tuple[str, bytes]:
    """Pack a string, JSON value, or binary blob into a standard JUMBF ('jumb') box tuple.

    Returns a ``("jumb", payload)`` tuple ready to pass into ``encode(..., boxes=[...])``.
    """
    label_bytes = _validate_label(label)

    if isinstance(data, (dict, list)):
        content_uuid = JUMBF_JSON_UUID
        json_bytes = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        content_boxes = _pack_bmff_box(b"json", json_bytes)
    elif isinstance(data, str):
        content_uuid = JUMBF_EMBEDDED_FILE_UUID
        mt = (media_type or "text/plain; charset=utf-8").encode("utf-8") + b"\x00"
        content_boxes = _pack_bmff_box(b"bfdb", b"\x00" + mt) + _pack_bmff_box(b"bidb", data.encode("utf-8"))
    elif isinstance(data, (bytes, bytearray, memoryview)):
        content_uuid = JUMBF_EMBEDDED_FILE_UUID
        mt = (media_type or "application/octet-stream").encode("utf-8") + b"\x00"
        content_boxes = _pack_bmff_box(b"bfdb", b"\x00" + mt) + _pack_bmff_box(b"bidb", bytes(data))
    else:
        raise TypeError(f"Unsupported JUMBF data type: {type(data).__name__}. Expected str, bytes, dict, or list")

    # TOGGLES = 0x03 (Requestable | Label Present per ISO/IEC 19566-5 Table A.2)
    jumd = _pack_bmff_box(b"jumd", content_uuid + b"\x03" + label_bytes)
    return ("jumb", jumd + content_boxes)


def unpack_jumbf(box_data: bytes) -> tuple[str, Any, str]:
    """Unpack a standard JUMBF ('jumb') box payload into ``(label, value, content_type)``.

    JSON boxes decode to Python ``dict``/``list`` with ``content_type="application/json"``.
    Text embedded files decode to ``str``; binary embedded files return ``bytes``.
    Unrecognized JUMBF content types (e.g. C2PA manifests) return raw trailing bytes and UUID hex.
    """
    sub_boxes = _iter_bmff_boxes(box_data)
    if not sub_boxes or sub_boxes[0][0] != b"jumd":
        raise ValueError("Invalid JUMBF box: missing leading 'jumd' description box")

    _, jumd_payload, jumd_end = sub_boxes[0]
    if len(jumd_payload) < 17:
        raise ValueError("Invalid JUMBF 'jumd' box: shorter than 17 bytes")

    content_uuid = jumd_payload[:16]
    toggles = jumd_payload[16]
    label = ""
    if toggles & 0x02:
        nul = jumd_payload.find(b"\x00", 17)
        if nul == -1:
            raise ValueError("Invalid JUMBF 'jumd' box: unterminated UTF-8 label")
        label = jumd_payload[17:nul].decode("utf-8")

    rest = sub_boxes[1:]
    if content_uuid == JUMBF_JSON_UUID:
        for btype, payload, _ in rest:
            if btype == b"json":
                return label, json.loads(payload.decode("utf-8")), "application/json"
        raise ValueError("Invalid JUMBF JSON superbox: missing 'json' content box")

    if content_uuid == JUMBF_EMBEDDED_FILE_UUID:
        media_type = "application/octet-stream"
        raw_payload: bytes | None = None
        for btype, payload, _ in rest:
            if btype == b"bfdb" and len(payload) >= 2:
                nul = payload.find(b"\x00", 1)
                if nul != -1:
                    media_type = payload[1:nul].decode("utf-8")
            elif btype == b"bidb":
                raw_payload = payload
        if raw_payload is None:
            raise ValueError("Invalid JUMBF Embedded File superbox: missing 'bidb' content box")
        if media_type.startswith("text/"):
            return label, raw_payload.decode("utf-8"), media_type
        return label, raw_payload, media_type

    return label, box_data[jumd_end:], content_uuid.hex()
