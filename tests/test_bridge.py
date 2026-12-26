"""Tests for ecosystem convenience, data bridging, polymorphic I/O, and Pillow/PyTorch integrations."""

from __future__ import annotations

import ast
import inspect
import io
import os
import pathlib
import struct
import sys
import unittest.mock

import numpy as np
import pyjpegxl
import pytest
from PIL import Image
from pyjpegxl import (
    PrefixedStream,
    decode_into_tensor,
    from_pil,
    from_tensor,
    imread,
    imwrite,
    probe_image,
    read_batch,
    sniff_bytes,
    sniff_source,
    sniff_stream,
    to_pil,
    to_tensor,
    transcode_batch,
)


@pytest.fixture
def sample_rgb_image():
    """Deterministic 64x64 RGB uint8 image."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = np.arange(64, dtype=np.uint8)[:, None]
    arr[:, :, 1] = np.arange(64, dtype=np.uint8)[None, :]
    arr[:, :, 2] = 128
    return arr


@pytest.fixture
def sample_jxl_bytes(sample_rgb_image):
    return pyjpegxl.encode_from_numpy(sample_rgb_image, quality=1.0)


@pytest.fixture
def sample_jpeg_bytes(sample_rgb_image):
    return pyjpegxl.jpeg_encode_from_numpy(sample_rgb_image, quality=90)


# ===========================================================================
# 1. Sniffing and Stream Tests
# ===========================================================================


class TestSniffingAndStreams:
    def test_sniff_bytes(self, sample_jxl_bytes, sample_jpeg_bytes):
        assert sniff_bytes(sample_jpeg_bytes) == "jpeg"
        assert sniff_bytes(sample_jxl_bytes) == "jxl"
        assert sniff_bytes(b"\xff\x0a\x00\x00") == "jxl"  # bare codestream
        assert sniff_bytes(b"NOT_AN_IMAGE_HEADER") == "unknown"

    def test_prefixed_stream(self):
        prefix = b"12345"
        raw_io = io.BytesIO(b"67890")
        stream = PrefixedStream(prefix, raw_io)

        assert stream.readable() is True
        assert stream.seekable() is False
        assert stream.writable() is False

        # Read partial
        assert stream.read(3) == b"123"
        # Read past prefix
        assert stream.read(4) == b"4567"
        # Read rest
        assert stream.read() == b"890"
        assert stream.read(0) == b""

        # Readinto test
        raw2 = io.BytesIO(b"cd")
        s2 = PrefixedStream(b"ab", raw2)
        buf = bytearray(3)
        n = s2.readinto(buf)
        assert n == 3
        assert bytes(buf) == b"abc"
        s2.close()

    def test_sniff_stream_seekable(self, sample_jxl_bytes):
        bio = io.BytesIO(sample_jxl_bytes)
        fmt, stream = sniff_stream(bio)
        assert fmt == "jxl"
        assert stream.tell() == 0
        assert stream.read() == sample_jxl_bytes

    def test_sniff_stream_non_seekable(self, sample_jpeg_bytes):
        class NonSeekableStream(io.RawIOBase):
            def __init__(self, data: bytes):
                self._data = data
                self._pos = 0

            def read(self, size: int = -1) -> bytes:
                if size < 0:
                    chunk = self._data[self._pos :]
                    self._pos = len(self._data)
                    return chunk
                chunk = self._data[self._pos : self._pos + size]
                self._pos += len(chunk)
                return chunk

            def seekable(self) -> bool:
                return False

            def readable(self) -> bool:
                return True

        non_seek = NonSeekableStream(sample_jpeg_bytes)
        fmt, stream = sniff_stream(non_seek)
        assert fmt == "jpeg"
        # Reading from wrapped stream recovers full data
        recovered = stream.read()
        assert recovered == sample_jpeg_bytes

    def test_sniff_stream_buffered_peek(self, sample_jxl_bytes):
        # Test io.BufferedReader peek() path
        raw_io = io.BytesIO(sample_jxl_bytes)
        buf_reader = io.BufferedReader(raw_io)
        fmt, stream = sniff_stream(buf_reader)
        assert fmt == "jxl"
        assert stream.read() == sample_jxl_bytes

    def test_sniff_stream_seek_exception(self, sample_jpeg_bytes):
        # Test seekable() exception fallback path
        class ErrorStream(io.BytesIO):
            def seekable(self) -> bool:
                raise io.UnsupportedOperation("Not seekable")

        err_stream = ErrorStream(sample_jpeg_bytes)
        fmt, stream = sniff_stream(err_stream)
        assert fmt == "jpeg"
        assert stream.read() == sample_jpeg_bytes

    def test_sniff_source(self, tmp_path, sample_jxl_bytes, sample_jpeg_bytes):
        p_jxl = tmp_path / "test.jxl"
        p_jxl.write_bytes(sample_jxl_bytes)

        fmt, data = sniff_source(p_jxl)
        assert fmt == "jxl"
        assert data == sample_jxl_bytes

        fmt, data = sniff_source(memoryview(sample_jpeg_bytes))
        assert fmt == "jpeg"
        assert data == sample_jpeg_bytes

        # Test sniff_source with stream
        bio = io.BytesIO(sample_jxl_bytes)
        fmt, data = sniff_source(bio)
        assert fmt == "jxl"
        assert data == sample_jxl_bytes

        with pytest.raises(TypeError, match="Unsupported source type"):
            sniff_source(12345)  # type: ignore


# ===========================================================================
# 2. Unified Polymorphic I/O (imread / imwrite / probe_image)
# ===========================================================================


class TestUnifiedIO:
    def test_imread_jxl_and_jpeg(self, sample_jxl_bytes, sample_jpeg_bytes, sample_rgb_image):
        meta_jxl, arr_jxl = imread(sample_jxl_bytes)
        assert meta_jxl.width == 64
        assert meta_jxl.height == 64
        assert arr_jxl.shape == (64, 64, 3)

        info_jpeg, arr_jpeg = imread(sample_jpeg_bytes)
        assert info_jpeg.width == 64
        assert info_jpeg.height == 64
        assert arr_jpeg.shape == (64, 64, 3)

        with pytest.raises(ValueError, match="Unsupported or corrupted image format"):
            imread(b"corrupted_garbage_bytes")

    def test_imwrite_path_inference(self, tmp_path, sample_rgb_image):
        jxl_path = tmp_path / "subdir" / "out.jxl"
        imwrite(jxl_path, sample_rgb_image, quality=1.0)
        assert jxl_path.exists()
        meta, arr = imread(jxl_path)
        assert meta.width == 64

        jpg_path = tmp_path / "out.jpg"
        imwrite(jpg_path, sample_rgb_image, quality=85)
        assert jpg_path.exists()
        info, arr = imread(jpg_path)
        assert info.width == 64

        # Test writing to relative path with empty parent_dir
        local_tmp = "tmp_local_test.jxl"
        try:
            imwrite(local_tmp, sample_rgb_image, quality=1.0)
            assert os.path.exists(local_tmp)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

        with pytest.raises(ValueError, match="Cannot infer image format"):
            imwrite(tmp_path / "unknown.bin", sample_rgb_image)

    def test_imwrite_to_stream(self, sample_rgb_image):
        bio = io.BytesIO()
        imwrite(bio, sample_rgb_image, format="jxl", quality=1.0)
        assert sniff_bytes(bio.getvalue()[:16]) == "jxl"

        bio_jpg = io.BytesIO()
        imwrite(bio_jpg, sample_rgb_image, format="jpeg", quality=90)
        assert bio_jpg.getvalue().startswith(b"\xff\xd8\xff")

        with pytest.raises(ValueError, match="Must explicitly specify 'format'"):
            imwrite(io.BytesIO(), sample_rgb_image)

        with pytest.raises(ValueError, match="Unsupported format"):
            imwrite(io.BytesIO(), sample_rgb_image, format="png")

        with pytest.raises(TypeError, match="Unsupported destination type"):
            imwrite(12345, sample_rgb_image, format="jxl")  # type: ignore

    def test_probe_image(self, tmp_path, sample_jxl_bytes, sample_jpeg_bytes):
        meta = probe_image(sample_jxl_bytes)
        assert meta.width == 64
        assert meta.height == 64

        info = probe_image(sample_jpeg_bytes)
        assert info.width == 64
        assert info.height == 64

        with pytest.raises(ValueError, match="Unsupported or corrupted"):
            probe_image(b"invalid")


# ===========================================================================
# 3. Pillow Bridge & Plugin Tests
# ===========================================================================


class TestPillowBridge:
    def test_to_pil_and_from_pil_rgb(self, sample_rgb_image):
        pil_img = to_pil(sample_rgb_image)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.size == (64, 64)
        assert pil_img.mode == "RGB"

        arr, meta = from_pil(pil_img)
        assert arr.shape == (64, 64, 3)
        assert np.array_equal(arr, sample_rgb_image)

    def test_to_pil_grayscale(self):
        gray = np.zeros((32, 32), dtype=np.uint8)
        gray[10:20, 10:20] = 255
        pil_gray = to_pil(gray)
        assert pil_gray.mode == "L"

        gray_3d = gray[:, :, None]
        pil_gray_3d = to_pil(gray_3d)
        assert pil_gray_3d.mode == "L"

        gray_16 = np.zeros((16, 16), dtype=np.uint16)
        pil_16 = to_pil(gray_16, preserve_hdr=True)
        assert pil_16.mode == "I;16"

        pil_16_downscale = to_pil(gray_16, preserve_hdr=False)
        assert pil_16_downscale.mode == "L"

        gray_f32 = np.zeros((16, 16), dtype=np.float32)
        pil_f32 = to_pil(gray_f32, preserve_hdr=True)
        assert pil_f32.mode == "F"

    def test_to_pil_rgba_and_hdr_rgb(self):
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        pil_rgba = to_pil(rgba)
        assert pil_rgba.mode == "RGBA"

        # uint16 RGB downscaling
        rgb16 = np.zeros((16, 16, 3), dtype=np.uint16)
        pil_rgb16 = to_pil(rgb16)
        assert pil_rgb16.mode == "RGB"

        # uint16 RGBA downscaling
        rgba16 = np.zeros((16, 16, 4), dtype=np.uint16)
        pil_rgba16 = to_pil(rgba16)
        assert pil_rgba16.mode == "RGBA"

    def test_to_pil_from_bytes(self, sample_jxl_bytes):
        pil_img = to_pil(sample_jxl_bytes)
        assert pil_img.size == (64, 64)
        assert pil_img.mode == "RGB"

    def test_to_pil_metadata_attachment(self, sample_rgb_image):
        class DummyMeta:
            icc = b"DUMMY_ICC"
            exif = b"DUMMY_EXIF"

        pil_img = to_pil(sample_rgb_image, metadata=DummyMeta())
        assert pil_img.info.get("icc_profile") == b"DUMMY_ICC"
        assert pil_img.info.get("exif") == b"DUMMY_EXIF"

        class DummyIccOnly:
            icc = b"ONLY_ICC"
            exif = None

        class DummyExifOnly:
            icc = None
            exif = b"ONLY_EXIF"

        p1 = to_pil(sample_rgb_image, metadata=DummyIccOnly())
        assert p1.info.get("icc_profile") == b"ONLY_ICC"
        assert "exif" not in p1.info

        p2 = to_pil(sample_rgb_image, metadata=DummyExifOnly())
        assert "icc_profile" not in p2.info
        assert p2.info.get("exif") == b"ONLY_EXIF"

    def test_to_pil_errors(self):
        with pytest.raises(ValueError, match="Unsupported channel count"):
            to_pil(np.zeros((10, 10, 5), dtype=np.uint8))

        with pytest.raises(ValueError, match="Unsupported array shape"):
            to_pil(np.zeros((10, 10, 3, 2), dtype=np.uint8))

    def test_pillow_plugin_registration(self, tmp_path, sample_jxl_bytes):
        # Test duplicate register
        pyjpegxl.pillow.register()
        pyjpegxl.pillow.register()

        jxl_file = tmp_path / "test_plugin.jxl"
        jxl_file.write_bytes(sample_jxl_bytes)

        with Image.open(jxl_file) as img:
            assert img.format == "JXL"
            assert img.size == (64, 64)
            assert img.mode == "RGB"
            # Trigger load
            img.load()
            assert img.size == (64, 64)

            # Test saving via Pillow
            out_file = tmp_path / "saved_via_pil.jxl"
            img.save(out_file, "JXL", quality=1.0)
            assert out_file.exists()
            assert sniff_bytes(out_file.read_bytes()[:16]) == "jxl"

        # Test grayscale JXL opening via Pillow
        gray_arr = np.zeros((32, 32), dtype=np.uint8)
        gray_jxl = pyjpegxl.encode_from_numpy(gray_arr, quality=1.0)
        p_gray = tmp_path / "gray.jxl"
        p_gray.write_bytes(gray_jxl)
        with Image.open(p_gray) as img_g:
            assert img_g.mode == "L"
            img_g.load()

        # Test RGBA JXL opening with metadata via Pillow
        rgba_arr = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba_jxl = pyjpegxl.encode_from_numpy(rgba_arr, quality=1.0, exif=b"SAMPLE_EXIF", icc=b"SAMPLE_ICC")
        p_rgba = tmp_path / "rgba.jxl"
        p_rgba.write_bytes(rgba_jxl)
        with Image.open(p_rgba) as img_rgba:
            assert img_rgba.mode == "RGBA"
            assert img_rgba.info.get("exif") == b"SAMPLE_EXIF"
            assert img_rgba.info.get("icc_profile") == b"SAMPLE_ICC"
            img_rgba.load()

    def test_pillow_missing_import_error(self, monkeypatch):
        # Temporarily mock PIL import failure
        with unittest.mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            with pytest.raises(ImportError, match="Pillow is required"):
                pyjpegxl.pillow._check_pillow()


# ===========================================================================
# 4. PyTorch Bridge Tests
# ===========================================================================


class TestTorchBridge:
    def test_torch_missing_error(self):
        # PyTorch is not installed in current venv, should raise friendly ImportError
        with pytest.raises(ImportError, match="PyTorch is required"):
            to_tensor(np.zeros((10, 10, 3), dtype=np.uint8))

        with pytest.raises(ImportError, match="PyTorch is required"):
            from_tensor(None)

        with pytest.raises(ImportError, match="PyTorch is required"):
            decode_into_tensor(b"dummy", None)

    def test_torch_mocked_to_tensor_and_from_tensor(self, sample_rgb_image, sample_jxl_bytes):
        # Mock torch module to verify dimension handling and contiguous zero-copy
        class MockTensor:
            def __init__(self, arr, is_cuda=False, contiguous=True):
                self._arr = arr
                self.ndim = arr.ndim
                self.shape = arr.shape
                self._is_cuda = is_cuda
                self._contiguous = contiguous

            def permute(self, *dims):
                new_arr = np.transpose(self._arr, dims)
                return MockTensor(new_arr, self._is_cuda, contiguous=False)

            def contiguous(self):
                return MockTensor(np.ascontiguousarray(self._arr), self._is_cuda, contiguous=True)

            def is_contiguous(self):
                return self._contiguous

            def detach(self):
                return self

            def cpu(self):
                return MockTensor(self._arr, is_cuda=False, contiguous=self._contiguous)

            def numpy(self):
                return self._arr

            @property
            def is_cuda(self):
                return self._is_cuda

            def float(self):
                return MockTensor(self._arr.astype(np.float32), self._is_cuda, self._contiguous)

            def __truediv__(self, val):
                return MockTensor(self._arr / val, self._is_cuda, self._contiguous)

            def to(self, *args, **kwargs):
                return self

        mock_torch = unittest.mock.MagicMock()
        mock_torch.from_numpy.side_effect = lambda arr: MockTensor(arr)
        mock_torch.channels_last = "channels_last"

        with unittest.mock.patch("pyjpegxl.torch._check_torch", return_value=mock_torch):
            # 1. Standard HWC (default, zero-copy, contiguous)
            t = to_tensor(sample_rgb_image, permute_chw=False)
            assert t.shape == (64, 64, 3)
            assert t.is_contiguous() is True

            # 2. CHW permutation
            t_chw = to_tensor(sample_rgb_image, permute_chw=True)
            assert t_chw.shape == (3, 64, 64)

            # 3. from_tensor conversion back to HWC
            arr_back = from_tensor(t_chw)
            assert arr_back.shape == (64, 64, 3)

            # 4. Normalized tensor
            t_norm = to_tensor(sample_rgb_image, normalize=True)
            assert t_norm.shape == (64, 64, 3)

            # 5. to_tensor from raw bytes
            t_bytes = to_tensor(sample_jxl_bytes)
            assert t_bytes.shape == (64, 64, 3)

            # 6. to_tensor with 4D and channels_last
            arr_4d = np.zeros((2, 32, 32, 3), dtype=np.uint8)
            t_4d = to_tensor(arr_4d, channels_last=True)
            assert t_4d.ndim == 4

            # 7. to_tensor with device
            t_dev = to_tensor(sample_rgb_image, device="cpu")
            assert t_dev is not None

            # 8. from_tensor with 2D array and non-contiguous tensor
            t_2d_noncontig = MockTensor(np.zeros((32, 32), dtype=np.uint8), contiguous=False)
            arr_2d = from_tensor(t_2d_noncontig)
            assert arr_2d.shape == (32, 32)

    def test_torch_mocked_decode_into_tensor(self, sample_jxl_bytes, sample_jpeg_bytes):
        out_jxl = np.zeros((64, 64, 3), dtype=np.uint8)
        out_jpeg = np.zeros((64, 64, 3), dtype=np.uint8)

        class MockContiguousTensor:
            def __init__(self, arr, is_cuda=False, contiguous=True):
                self._arr = arr
                self.is_cuda = is_cuda
                self._contiguous = contiguous

            def is_contiguous(self):
                return self._contiguous

            def numpy(self):
                return self._arr

        mock_torch = unittest.mock.MagicMock()
        with unittest.mock.patch("pyjpegxl.torch._check_torch", return_value=mock_torch):
            # Target is not contiguous
            with pytest.raises(ValueError, match="Target tensor must be contiguous"):
                decode_into_tensor(sample_jxl_bytes, MockContiguousTensor(out_jxl, contiguous=False))

            # Target is on CUDA
            with pytest.raises(ValueError, match="Target tensor must be on CPU"):
                decode_into_tensor(sample_jxl_bytes, MockContiguousTensor(out_jxl, is_cuda=True))

            # Valid JXL decode into
            meta = decode_into_tensor(sample_jxl_bytes, MockContiguousTensor(out_jxl))
            assert meta.width == 64
            assert out_jxl.max() > 0

            # Valid JPEG decode into
            info = decode_into_tensor(sample_jpeg_bytes, MockContiguousTensor(out_jpeg))
            assert info.width == 64
            assert out_jpeg.max() > 0


# ===========================================================================
# 5. Batch Pipeline Tests
# ===========================================================================


class TestBatchPipeline:
    def test_read_batch(self, tmp_path, sample_rgb_image):
        p1 = tmp_path / "img1.jxl"
        p2 = tmp_path / "img2.jpg"
        p3 = tmp_path / "img3.jxl"

        imwrite(p1, sample_rgb_image, quality=1.0)
        imwrite(p2, sample_rgb_image, quality=90)
        imwrite(p3, sample_rgb_image, quality=1.0)

        results = read_batch([p1, p2, p3], max_workers=2)
        assert len(results) == 3
        for meta, arr in results:
            assert meta.width == 64
            assert arr.shape == (64, 64, 3)

    def test_transcode_batch(self, tmp_path, sample_rgb_image):
        in_dir = tmp_path / "inputs"
        in_dir.mkdir()
        jpg1 = in_dir / "pic1.jpg"
        jpg2 = in_dir / "pic2.jpg"

        imwrite(jpg1, sample_rgb_image, quality=90)
        imwrite(jpg2, sample_rgb_image, quality=90)

        out_dir = tmp_path / "outputs_jxl"
        jxl_files = transcode_batch([jpg1, jpg2], out_dir, target_format="jxl", max_workers=2)
        assert len(jxl_files) == 2
        for p in jxl_files:
            assert p.endswith(".jxl")
            assert os.path.exists(p)

        # Transcode back to JPEG
        back_dir = tmp_path / "outputs_jpeg"
        back_files = transcode_batch(jxl_files, back_dir, target_format="jpeg", max_workers=2)
        assert len(back_files) == 2
        for p in back_files:
            assert p.endswith(".jpg")
            assert os.path.exists(p)

        with pytest.raises(ValueError, match="Unsupported target format"):
            transcode_batch([jpg1], out_dir, target_format="gif")

    def test_batch_default_and_single_worker_preserves_global_threads(self, tmp_path, sample_jxl_bytes):
        orig_threads = pyjpegxl.get_num_threads()
        res_single = read_batch([sample_jxl_bytes], max_workers=1)
        assert len(res_single) == 1
        res_default = read_batch([sample_jxl_bytes])
        assert len(res_default) == 1
        assert pyjpegxl.get_num_threads() == orig_threads


class TestArchitectureHardening:
    def test_imwrite_non_contiguous_and_intensity_target(self, tmp_path, sample_rgb_image):
        cropped = sample_rgb_image[::2, ::2, :]
        assert not cropped.flags["C_CONTIGUOUS"]

        jxl_path = tmp_path / "cropped.jxl"
        imwrite(jxl_path, cropped, quality=1.0, intensity_target=1000.0)
        meta = probe_image(jxl_path)
        assert (meta.width, meta.height) == (32, 32)
        assert meta.intensity_target == pytest.approx(1000.0, rel=1e-2)

        jpg_path = tmp_path / "cropped.jpg"
        imwrite(jpg_path, cropped)
        info = probe_image(jpg_path)
        assert (info.width, info.height) == (32, 32)

    def test_pillow_lazy_decoding_la_and_xmp(self, tmp_path, sample_jxl_bytes, sample_jpeg_bytes):
        pyjpegxl.pillow.register()
        jxl_file = tmp_path / "lazy.jxl"
        jxl_file.write_bytes(sample_jxl_bytes)

        with unittest.mock.patch(
            "pyjpegxl.pillow.decode_to_numpy", wraps=pyjpegxl.pillow.decode_to_numpy
        ) as spy_decode:
            with Image.open(jxl_file) as img:
                assert img.size == (64, 64)
                assert img.mode == "RGB"
                assert spy_decode.call_count == 0
                img.load()
                assert spy_decode.call_count == 1
                img.load()
                assert spy_decode.call_count == 1

        # 2-channel LA + XMP + intensity_target roundtrip via Pillow
        la_arr = np.zeros((16, 16, 2), dtype=np.uint8)
        la_arr[:, :, 0] = 120
        la_arr[:, :, 1] = 255
        pil_la = to_pil(la_arr)
        assert pil_la.mode == "LA"

        la_path = tmp_path / "la_xmp.jxl"
        xmp_payload = b"<x:xmpmeta>test</x:xmpmeta>"
        pil_la.save(la_path, "JXL", lossless=True, xmp=xmp_payload, intensity_target=500.0)

        with Image.open(la_path) as opened_la:
            assert opened_la.mode == "LA"
            assert opened_la.info.get("xmp") == xmp_payload
            opened_la.load()
            arr_back, meta_back = from_pil(opened_la)
            assert arr_back.shape == (16, 16, 2)
            assert meta_back["xmp"] == xmp_payload

        # to_pil with JPEG bytes, XMP metadata, and invalid bytes
        pil_from_jpeg = to_pil(sample_jpeg_bytes)
        assert pil_from_jpeg.size == (64, 64)

        class DummyXmp:
            icc = None
            exif = None
            xmp = xmp_payload

        pil_xmp = to_pil(la_arr, metadata=DummyXmp())
        assert pil_xmp.info.get("xmp") == xmp_payload

        with pytest.raises(ValueError, match="Unsupported or corrupted image format"):
            to_pil(b"not_an_image_at_all")

    def test_torch_to_tensor_jpeg_and_invalid_bytes(self, sample_jpeg_bytes):
        mock_torch = unittest.mock.MagicMock()
        mock_torch.from_numpy.side_effect = lambda arr: arr
        with unittest.mock.patch("pyjpegxl.torch._check_torch", return_value=mock_torch):
            arr = to_tensor(sample_jpeg_bytes)
            assert arr.shape == (64, 64, 3)
            with pytest.raises(ValueError, match="Unsupported or corrupted image format"):
                to_tensor(b"not_an_image_at_all")

    def test_probe_open_ended_eof_exif_box(self, sample_rgb_image):
        # Construct an ISOBMFF JXL container whose trailing Exif box has size == 0 (extends to EOF)
        bare_jxl = pyjpegxl.encode_from_numpy(sample_rgb_image, quality=1.0)
        assert bare_jxl.startswith(b"\xff\x0a")
        sig_box = b"\x00\x00\x00\x0cJXL \r\n\x87\n"
        ftyp_body = b"jxl \x00\x00\x00\x00jxl "
        ftyp_box = struct.pack(">I4s", 8 + len(ftyp_body), b"ftyp") + ftyp_body
        jxlc_box = struct.pack(">I4s", 8 + len(bare_jxl), b"jxlc") + bare_jxl
        exif_payload = b"\x00\x00\x00\x00MM\x00*EOF_EXIF_PAYLOAD"
        eof_exif_box = struct.pack(">I4s", 0, b"Exif") + exif_payload
        container = sig_box + ftyp_box + jxlc_box + eof_exif_box

        meta = pyjpegxl.probe(container)
        assert (meta.width, meta.height) == (64, 64)
        assert meta.exif == exif_payload

    def test_async_signature_parity(self):
        import pyjpegxl._async as async_mod

        async_names = [n for n in dir(async_mod) if n.startswith("async_")]
        assert len(async_names) == 28
        for async_name in async_names:
            sync_name = async_name.removeprefix("async_")
            async_fn = getattr(async_mod, async_name)
            sync_fn = getattr(pyjpegxl, sync_name)
            async_params = list(inspect.signature(async_fn).parameters.values())
            sync_params = list(inspect.signature(sync_fn).parameters.values())
            assert [(p.name, p.kind) for p in async_params] == [(p.name, p.kind) for p in sync_params], (
                f"Parameter drift between {async_name} and {sync_name}"
            )
            for ap, sp in zip(async_params, sync_params, strict=True):
                if sp.default is Ellipsis:
                    assert ap.default is not inspect.Parameter.empty, f"Missing default for {async_name}.{ap.name}"
                else:
                    assert ap.default == sp.default, f"Default drift for {async_name}.{ap.name}"

    def test_standard_icc_profile_codestream_embedding(self, sample_rgb_image):
        from PIL import ImageCms

        srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        assert len(srgb_icc) >= 128 and srgb_icc[36:40] == b"acsp"

        exif_bytes = b"\x00\x00\x00\x00MM\x00*STD_ICC_EXIF"
        xmp_bytes = b"<x:xmpmeta>std_icc</x:xmpmeta>"
        jxl = pyjpegxl.encode_from_numpy(
            sample_rgb_image,
            lossless=True,
            speed=pyjpegxl.EncoderSpeed.Lightning,
            icc=srgb_icc,
            exif=exif_bytes,
            xmp=xmp_bytes,
        )
        assert b"prof" not in jxl
        meta = pyjpegxl.probe(jxl)
        assert meta.icc == srgb_icc
        assert meta.exif == exif_bytes
        assert meta.xmp == xmp_bytes
        assert meta.orientation == 1

        meta_dec, arr = pyjpegxl.decode_to_numpy(jxl)
        assert meta_dec.icc == srgb_icc
        assert np.array_equal(arr, sample_rgb_image)

    def test_large_file_safe_probing_paths(self, tmp_path):
        rng = np.random.default_rng(42)
        large_img = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)

        # 1. Large (>128KB) bare codestream JXL
        bare_jxl = pyjpegxl.encode_from_numpy(large_img, lossless=True, speed=pyjpegxl.EncoderSpeed.Lightning)
        assert len(bare_jxl) > 128 * 1024 and bare_jxl.startswith(b"\xff\x0a")
        bare_path = tmp_path / "large_bare.jxl"
        bare_path.write_bytes(bare_jxl)
        m_bare = probe_image(bare_path)
        assert (m_bare.width, m_bare.height, m_bare.orientation) == (512, 512, 1)

        # 2. Large ISOBMFF JXL container with brob-compressed EXIF & trailing EOF XMP
        exif_payload = b"\x00\x00\x00\x00MM\x00*LARGE_EXIF"
        xmp_payload = b"<x:xmpmeta>large_trailing</x:xmpmeta>"
        container_jxl = pyjpegxl.encode_from_numpy(
            large_img,
            lossless=True,
            speed=pyjpegxl.EncoderSpeed.Lightning,
            exif=exif_payload,
            xmp=xmp_payload,
        )
        assert len(container_jxl) > 128 * 1024
        container_path = tmp_path / "large_container.jxl"
        container_path.write_bytes(container_jxl)
        m_container = pyjpegxl.probe_file(container_path)
        assert (m_container.width, m_container.height) == (512, 512)
        assert m_container.exif == exif_payload
        assert m_container.xmp == xmp_payload

        # 3. Large (>64KB) JPEG chunked SOS probe
        jpg_bytes = pyjpegxl.jpeg_encode_from_numpy(large_img, quality=98)
        assert len(jpg_bytes) > 64 * 1024
        jpg_path = tmp_path / "large.jpg"
        jpg_path.write_bytes(jpg_bytes)
        j_info = probe_image(jpg_path)
        assert (j_info.width, j_info.height, j_info.num_channels) == (512, 512, 3)

        # 4. Invalid format path & missing file handling
        bad_path = tmp_path / "bad.bin"
        bad_path.write_bytes(b"not an image header at all")
        with pytest.raises(ValueError, match="Unsupported or corrupted image format"):
            probe_image(bad_path)
        with pytest.raises(FileNotFoundError):
            pyjpegxl.probe_file(tmp_path / "missing.jxl")
        with pytest.raises(FileNotFoundError):
            pyjpegxl.jpeg_probe_file(tmp_path / "missing.jpg")

    def test_dimension_overflow_rejected(self):
        # Previously wrapped u32 to 0 and accepted empty bytes
        with pytest.raises(RuntimeError, match="Data length mismatch"):
            pyjpegxl.encode(b"", 65536, 65536, num_channels=4)
        # True 64-bit usize multiplication overflow
        with pytest.raises(RuntimeError, match="overflow"):
            pyjpegxl.encode(b"", 0xFFFFFFFF, 0xFFFFFFFF, num_channels=4)

    def test_transcode_batch_duplicate_filename_rejected(self, tmp_path, sample_rgb_image):
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        p_a = dir_a / "same.jpg"
        p_b = dir_b / "same.jpg"
        imwrite(p_a, sample_rgb_image)
        imwrite(p_b, sample_rgb_image)

        with pytest.raises(ValueError, match="Duplicate output filename"):
            transcode_batch([p_a, p_b], tmp_path / "out", target_format="jxl")

    def test_pillow_effort_alias_and_validation(self, tmp_path, sample_rgb_image):
        pyjpegxl.pillow.register()
        pil_img = to_pil(sample_rgb_image)
        out_path = tmp_path / "effort1.jxl"
        pil_img.save(out_path, "JXL", effort=1, quality=1.0)
        assert probe_image(out_path).width == 64

        with pytest.raises(ValueError, match="Unsupported JXL effort"):
            pil_img.save(tmp_path / "bad_effort.jxl", "JXL", effort=99)

    def test_torch_layout_and_non_cpu_device_guards(self, sample_jxl_bytes):
        class FakeDevice:
            def __init__(self, device_type):
                self.type = device_type

        class FakeTensor:
            def __init__(self, arr, device_type="cpu", requires_grad=False):
                self._arr = arr
                self.device = FakeDevice(device_type)
                self.is_cuda = device_type == "cuda"
                self.requires_grad = requires_grad

            @property
            def ndim(self):
                return self._arr.ndim

            @property
            def shape(self):
                return self._arr.shape

            def detach(self):
                return self

            def cpu(self):
                return self

            def permute(self, *dims):
                return FakeTensor(np.transpose(self._arr, dims))

            def is_contiguous(self):
                return True

            def contiguous(self):
                return self

            def numpy(self):
                return self._arr

        mock_torch = unittest.mock.MagicMock()
        with unittest.mock.patch("pyjpegxl.torch._check_torch", return_value=mock_torch):
            # Explicit layout="hwc" prevents mis-transposing narrow (4, 64, 3) images
            narrow = np.zeros((4, 64, 3), dtype=np.uint8)
            assert from_tensor(FakeTensor(narrow), layout="hwc").shape == (4, 64, 3)
            # Explicit layout="chw" permutes 2-channel LA tensor cleanly
            la_chw = np.zeros((2, 16, 16), dtype=np.uint8)
            assert from_tensor(FakeTensor(la_chw), layout="chw").shape == (16, 16, 2)
            with pytest.raises(ValueError, match="Unsupported layout"):
                from_tensor(FakeTensor(narrow), layout="nchw")

            # MPS device and requires_grad rejected by decode_into_tensor
            out = np.zeros((64, 64, 3), dtype=np.uint8)
            with pytest.raises(ValueError, match="Target tensor must be on CPU"):
                decode_into_tensor(sample_jxl_bytes, FakeTensor(out, device_type="mps"))
            with pytest.raises(ValueError, match="must not require gradients"):
                decode_into_tensor(sample_jxl_bytes, FakeTensor(out, requires_grad=True))

    def test_pyi_stub_signature_parity(self):
        stub_path = pathlib.Path(pyjpegxl.__file__).with_name("__init__.pyi")
        tree = ast.parse(stub_path.read_text(encoding="utf-8"))
        stub_funcs: dict[str, list[str]] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
                stub_funcs[node.name] = params

        for name in ("encode", "write", "jpeg_decode", "async_encode", "async_write", "from_tensor"):
            runtime_params = [
                p.name
                for p in inspect.signature(getattr(pyjpegxl, name)).parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            assert stub_funcs[name] == runtime_params, f"Stub drift for {name}: {stub_funcs[name]} vs {runtime_params}"


class TestCustomMetadataAndJUMBF:
    def test_jumbf_strings_json_and_binary_blobs_roundtrip(self, tmp_path, sample_rgb_image):
        embedding = np.linspace(-1.0, 1.0, 128, dtype=np.float32).tobytes()
        workflow = {"sampler": "euler", "steps": 30, "tags": ["hdr", "landscape"]}
        boxes = [
            pyjpegxl.pack_jumbf("caption", "Sunset over Mt. Fuji — 富士山"),
            pyjpegxl.pack_jumbf("workflow", workflow),
            pyjpegxl.pack_jumbf("embedding", embedding),
            ("cust", b"raw-uncompressed-payload"),
            ("cmpr", b"highly compressible " * 200, True),
        ]

        jxl = pyjpegxl.encode_from_numpy(
            sample_rgb_image,
            lossless=True,
            speed=pyjpegxl.EncoderSpeed.Lightning,
            boxes=boxes,
        )

        # Verify decode and probe both return identical ordered boxes
        meta_dec, arr = pyjpegxl.decode_to_numpy(jxl)
        meta_probe = pyjpegxl.probe(jxl)
        assert np.array_equal(arr, sample_rgb_image)
        assert meta_dec.boxes == meta_probe.boxes
        assert [tag for tag, _ in meta_dec.boxes] == ["jumb", "jumb", "jumb", "cust", "cmpr"]

        # Unpack all three JUMBF superboxes
        l1, v1, ct1 = pyjpegxl.unpack_jumbf(meta_dec.boxes[0][1])
        assert (l1, v1, ct1) == ("caption", "Sunset over Mt. Fuji — 富士山", "text/plain; charset=utf-8")

        l2, v2, ct2 = pyjpegxl.unpack_jumbf(meta_dec.boxes[1][1])
        assert (l2, v2, ct2) == ("workflow", workflow, "application/json")

        l3, v3, ct3 = pyjpegxl.unpack_jumbf(meta_dec.boxes[2][1])
        assert (l3, v3, ct3) == ("embedding", embedding, "application/octet-stream")

        assert meta_dec.boxes[3][1] == b"raw-uncompressed-payload"
        assert meta_dec.boxes[4][1] == b"highly compressible " * 200

        # Also verify standard ICC path + boxes together + imwrite + Pillow roundtrip
        from PIL import ImageCms

        srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        out_path = tmp_path / "with_boxes.jxl"
        imwrite(out_path, sample_rgb_image, lossless=True, icc=srgb_icc, boxes=boxes[:2])
        m_file = probe_image(out_path)
        assert m_file.icc == srgb_icc
        assert len(m_file.boxes) == 2

        pyjpegxl.pillow.register()
        pil_img = to_pil(sample_rgb_image, metadata=m_file)
        assert pil_img.info["jxl_boxes"] == m_file.boxes
        pil_out = tmp_path / "pil_boxes.jxl"
        pil_img.save(pil_out, "JXL", lossless=True)
        with Image.open(pil_out) as reopened:
            assert reopened.info["jxl_boxes"] == m_file.boxes
            _, pil_meta = from_pil(reopened)
            assert pil_meta["boxes"] == m_file.boxes

    def test_large_file_seek_probe_preserves_custom_and_brob_boxes(self, tmp_path):
        rng = np.random.default_rng(123)
        large_img = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        boxes = [
            pyjpegxl.pack_jumbf("origin", "https://example.org/photo"),
            ("meta", b'{"cls":"cat"}' * 50, True),
        ]
        path = tmp_path / "large_custom.jxl"
        pyjpegxl.write_from_numpy(
            path,
            large_img,
            lossless=True,
            speed=pyjpegxl.EncoderSpeed.Lightning,
            boxes=boxes,
        )
        assert path.stat().st_size > 128 * 1024
        meta = pyjpegxl.probe_file(path)
        assert [tag for tag, _ in meta.boxes] == ["jumb", "meta"]
        assert pyjpegxl.unpack_jumbf(meta.boxes[0][1]) == (
            "origin",
            "https://example.org/photo",
            "text/plain; charset=utf-8",
        )
        assert meta.boxes[1][1] == b'{"cls":"cat"}' * 50

    def test_custom_box_validation_fail_fast(self, sample_rgb_image):
        for bad_tag in (
            "jxlc",
            "JXL ",
            "ftyp",
            "brob",
            "jbrd",
            "jhgm",
            "Exif",
            "xml ",
            "prof",
            "abc",
            "abcde",
            "ab\x00d",
        ):
            with pytest.raises(ValueError):
                pyjpegxl.encode_from_numpy(sample_rgb_image, boxes=[(bad_tag, b"123")])

        with pytest.raises(TypeError):
            pyjpegxl.encode_from_numpy(sample_rgb_image, boxes=["not_a_tuple"])
        with pytest.raises(ValueError):
            pyjpegxl.encode_from_numpy(sample_rgb_image, boxes=[("cust",)])

    def test_jumbf_edge_cases_and_unknown_uuid_passthrough(self):
        # Unknown UUID (e.g. C2PA manifest store) unpacks label + raw trailing bytes cleanly
        custom_uuid = bytes.fromhex("6332706100110010800000AA00389B71")  # c2pa
        jumd_payload = custom_uuid + b"\x03c2pa\x00"
        jumd_box = struct.pack(">I4s", 8 + len(jumd_payload), b"jumd") + jumd_payload
        inner_box = struct.pack(">I4s", 12, b"cbor") + b"DATA"
        label, raw, uuid_hex = pyjpegxl.unpack_jumbf(jumd_box + inner_box)
        assert label == "c2pa"
        assert raw == inner_box
        assert uuid_hex == custom_uuid.hex()

        # Unlabeled jumd (toggles=0x00)
        unlabeled_jumd = struct.pack(">I4s", 8 + 17, b"jumd") + custom_uuid + b"\x00"
        l_empty, _, _ = pyjpegxl.unpack_jumbf(unlabeled_jumd + inner_box)
        assert l_empty == ""

        # Open-ended size==0 and extended size==1 sub-box parsing
        eof_json = struct.pack(">I4s", 0, b"json") + b'{"ok":true}'
        json_jumd_payload = bytes.fromhex("6A736F6E00110010800000AA00389B71") + b"\x03k\x00"
        ext_jumd = struct.pack(">I4sQ", 1, b"jumd", 16 + len(json_jumd_payload)) + json_jumd_payload
        assert pyjpegxl.unpack_jumbf(ext_jumd + eof_json) == ("k", {"ok": True}, "application/json")

        # Label and type validation
        with pytest.raises(ValueError):
            pyjpegxl.pack_jumbf("", "x")
        with pytest.raises(ValueError):
            pyjpegxl.pack_jumbf("bad/label", "x")
        with pytest.raises(TypeError):
            pyjpegxl.pack_jumbf("badtype", 12345)  # type: ignore[arg-type]

        # Malformed unpack inputs
        with pytest.raises(ValueError, match="missing leading 'jumd'"):
            pyjpegxl.unpack_jumbf(b"")
        with pytest.raises(ValueError, match="shorter than 17"):
            pyjpegxl.unpack_jumbf(struct.pack(">I4s", 12, b"jumd") + b"1234")
        with pytest.raises(ValueError, match="unterminated"):
            pyjpegxl.unpack_jumbf(struct.pack(">I4s", 8 + 18, b"jumd") + custom_uuid + b"\x02X")
        with pytest.raises(ValueError, match="missing 'json'"):
            pyjpegxl.unpack_jumbf(ext_jumd)
        emb_jumd_payload = bytes.fromhex("40CB0C32BB8A489DA70B2AD6F47F4369") + b"\x03b\x00"
        emb_jumd = struct.pack(">I4s", 8 + len(emb_jumd_payload), b"jumd") + emb_jumd_payload
        with pytest.raises(ValueError, match="missing 'bidb'"):
            pyjpegxl.unpack_jumbf(emb_jumd)
        with pytest.raises(ValueError, match="Invalid JUMBF sub-box length"):
            pyjpegxl.unpack_jumbf(struct.pack(">I4s", 4, b"jumd"))
        with pytest.raises(ValueError, match="Truncated extended-size"):
            pyjpegxl.unpack_jumbf(struct.pack(">I4s", 1, b"jumd") + b"1234")
        with pytest.raises(ValueError, match="Invalid extended-size"):
            pyjpegxl.unpack_jumbf(struct.pack(">I4sQ", 1, b"jumd", 8))
