use crate::jpeg::markers::parse_jpeg_markers;
use crate::jpeg::types::JpegInfo;
use crate::jpeg::with_decompressor;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError};
use pyo3::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const HEADER_CHUNK_SIZE: usize = 64 * 1024;

pub fn jpeg_probe_internal(data: &[u8]) -> Result<JpegInfo, String> {
    with_decompressor(|decompressor| {
        let header = decompressor
            .read_header(data)
            .map_err(|e| format!("Failed to read JPEG header: {e}"))?;

        let (exif, icc) = parse_jpeg_markers(data);

        let num_channels = match header.subsamp {
            turbojpeg::Subsamp::Gray => 1,
            _ => 3,
        };

        Ok(JpegInfo {
            width: header.width as u32,
            height: header.height as u32,
            num_channels,
            exif,
            icc,
        })
    })
}

fn has_reached_sos(buf: &[u8]) -> bool {
    if buf.len() < 4 || buf[0] != 0xFF || buf[1] != 0xD8 {
        return false;
    }
    let mut i = 2usize;
    while i + 2 <= buf.len() {
        if buf[i] != 0xFF {
            return true;
        }
        while i < buf.len() && buf[i] == 0xFF {
            i += 1;
        }
        if i >= buf.len() {
            return false;
        }
        let marker = buf[i];
        i += 1;
        if marker == 0xDA || marker == 0xD9 {
            return true;
        }
        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > buf.len() {
            return false;
        }
        let length = u16::from_be_bytes([buf[i], buf[i + 1]]) as usize;
        if length < 2 {
            return true;
        }
        if i + length > buf.len() {
            return false;
        }
        i += length;
    }
    false
}

pub fn jpeg_probe_file_internal(path: &Path) -> Result<JpegInfo, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open JPEG file: {e}"))?;
    let mut buf = Vec::with_capacity(HEADER_CHUNK_SIZE);
    let mut chunk = [0u8; HEADER_CHUNK_SIZE];

    loop {
        let n = file
            .read(&mut chunk)
            .map_err(|e| format!("Failed to read JPEG file: {e}"))?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if has_reached_sos(&buf) {
            break;
        }
    }

    jpeg_probe_internal(&buf)
}

/// Fast metadata inspection of a JPEG image without decoding pixel data.
///
/// The GIL is released during probing.
#[pyfunction]
pub fn jpeg_probe<'py>(py: Python<'py>, data: &[u8]) -> PyResult<JpegInfo> {
    py.detach(|| jpeg_probe_internal(data))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
pub fn _jpeg_probe_file(py: Python<'_>, path: &str) -> PyResult<JpegInfo> {
    let path_buf = std::path::PathBuf::from(path);
    py.detach(move || jpeg_probe_file_internal(&path_buf))
        .map_err(|e| {
            if e.starts_with("Failed to open JPEG file:") {
                PyFileNotFoundError::new_err(e)
            } else {
                PyRuntimeError::new_err(e)
            }
        })
}
