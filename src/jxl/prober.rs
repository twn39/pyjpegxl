use crate::common::guards::DecoderGuard;
use crate::jxl::boxes::{read_decoder_icc, BoxCollector};
use crate::jxl::types::Metadata;
use jpegxl_sys::common::types::JxlBool;
use jpegxl_sys::decode::{
    JxlDecoderCloseInput, JxlDecoderCreate, JxlDecoderGetBasicInfo, JxlDecoderProcessInput,
    JxlDecoderReleaseInput, JxlDecoderSetDecompressBoxes, JxlDecoderSetInput, JxlDecoderStatus,
    JxlDecoderSubscribeEvents,
};
use jpegxl_sys::metadata::codestream_header::JxlBasicInfo;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr;

const SMALL_FILE_THRESHOLD: u64 = 128 * 1024;
const STREAM_CHUNK_SIZE: usize = 64 * 1024;
const JXL_CONTAINER_SIG: &[u8; 12] = b"\x00\x00\x00\x0cJXL \r\n\x87\n";

pub fn probe_internal(data: &[u8]) -> Result<Metadata, String> {
    unsafe {
        let dec = JxlDecoderCreate(ptr::null());
        if dec.is_null() {
            return Err("Failed to create JXL decoder".into());
        }
        let _dec_guard = DecoderGuard(dec);

        let events = (JxlDecoderStatus::BasicInfo as std::os::raw::c_int)
            | (JxlDecoderStatus::ColorEncoding as std::os::raw::c_int)
            | (JxlDecoderStatus::Box as std::os::raw::c_int)
            | (JxlDecoderStatus::BoxComplete as std::os::raw::c_int);
        if JxlDecoderSubscribeEvents(dec, events) != JxlDecoderStatus::Success {
            return Err("Failed to subscribe to decoder events".into());
        }

        JxlDecoderSetDecompressBoxes(dec, JxlBool::True);

        if JxlDecoderSetInput(dec, data.as_ptr(), data.len()) != JxlDecoderStatus::Success {
            return Err("Failed to set decoder input".into());
        }
        JxlDecoderCloseInput(dec);

        let mut width = 0u32;
        let mut height = 0u32;
        let mut num_color_channels = 3u32;
        let mut has_alpha = false;
        let mut bits_per_sample = 8u32;
        let mut intensity_target = 255.0f32;
        let mut min_nits = 0.0f32;
        let mut orientation = 1u32;

        let mut decoder_icc = None;
        let mut boxes = BoxCollector::new();

        loop {
            let status = JxlDecoderProcessInput(dec);
            match status {
                JxlDecoderStatus::BasicInfo => {
                    let mut basic_info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
                    if JxlDecoderGetBasicInfo(dec, basic_info.as_mut_ptr())
                        == JxlDecoderStatus::Success
                    {
                        let info = basic_info.assume_init();
                        width = info.xsize;
                        height = info.ysize;
                        num_color_channels = info.num_color_channels;
                        has_alpha = info.alpha_bits > 0;
                        bits_per_sample = info.bits_per_sample;
                        intensity_target = info.intensity_target;
                        min_nits = info.min_nits;
                        orientation = info.orientation as u32;
                    }
                }
                JxlDecoderStatus::ColorEncoding => {
                    decoder_icc = read_decoder_icc(dec);
                }
                JxlDecoderStatus::Box => {
                    boxes.on_box(dec);
                }
                JxlDecoderStatus::BoxNeedMoreOutput => {
                    boxes.on_need_more_output(dec);
                }
                JxlDecoderStatus::BoxComplete => {
                    boxes.on_box_complete(dec);
                }
                JxlDecoderStatus::Success
                | JxlDecoderStatus::Error
                | JxlDecoderStatus::NeedMoreInput => break,
                _ => {}
            }

            if width > 0 && boxes.has_all_metadata() {
                break;
            }
        }

        if width == 0 || height == 0 {
            return Err("Invalid or unreadable JPEG XL data".into());
        }

        let (exif, xmp, final_icc) = boxes.take_metadata(decoder_icc);

        Ok(Metadata {
            width,
            height,
            num_color_channels,
            has_alpha,
            exif,
            xmp,
            icc: final_icc,
            bits_per_sample,
            intensity_target,
            min_nits,
            orientation,
        })
    }
}

fn probe_bare_codestream_stream(file: &mut File) -> Result<Metadata, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Failed to seek JXL file: {e}"))?;

    unsafe {
        let dec = JxlDecoderCreate(ptr::null());
        if dec.is_null() {
            return Err("Failed to create JXL decoder".into());
        }
        let _dec_guard = DecoderGuard(dec);

        let events = (JxlDecoderStatus::BasicInfo as std::os::raw::c_int)
            | (JxlDecoderStatus::ColorEncoding as std::os::raw::c_int);
        if JxlDecoderSubscribeEvents(dec, events) != JxlDecoderStatus::Success {
            return Err("Failed to subscribe to decoder events".into());
        }

        let mut buf = Vec::with_capacity(STREAM_CHUNK_SIZE);
        let mut eof = false;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut num_color_channels = 3u32;
        let mut has_alpha = false;
        let mut bits_per_sample = 8u32;
        let mut intensity_target = 255.0f32;
        let mut min_nits = 0.0f32;
        let mut orientation = 1u32;
        let mut decoder_icc = None;
        let mut got_color = false;

        loop {
            let status = JxlDecoderProcessInput(dec);
            match status {
                JxlDecoderStatus::NeedMoreInput => {
                    let remaining = JxlDecoderReleaseInput(dec);
                    let consumed = buf.len().saturating_sub(remaining);
                    if consumed > 0 {
                        buf.drain(..consumed);
                    }
                    if eof {
                        break;
                    }
                    let old_len = buf.len();
                    buf.resize(old_len + STREAM_CHUNK_SIZE, 0);
                    let n = file
                        .read(&mut buf[old_len..])
                        .map_err(|e| format!("Failed to read JXL file: {e}"))?;
                    buf.truncate(old_len + n);
                    if n == 0 {
                        eof = true;
                        JxlDecoderCloseInput(dec);
                        continue;
                    }
                    if JxlDecoderSetInput(dec, buf.as_ptr(), buf.len()) != JxlDecoderStatus::Success
                    {
                        return Err("Failed to set decoder input".into());
                    }
                }
                JxlDecoderStatus::BasicInfo => {
                    let mut basic_info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
                    if JxlDecoderGetBasicInfo(dec, basic_info.as_mut_ptr())
                        == JxlDecoderStatus::Success
                    {
                        let info = basic_info.assume_init();
                        width = info.xsize;
                        height = info.ysize;
                        num_color_channels = info.num_color_channels;
                        has_alpha = info.alpha_bits > 0;
                        bits_per_sample = info.bits_per_sample;
                        intensity_target = info.intensity_target;
                        min_nits = info.min_nits;
                        orientation = info.orientation as u32;
                    }
                }
                JxlDecoderStatus::ColorEncoding => {
                    decoder_icc = read_decoder_icc(dec);
                    got_color = true;
                }
                JxlDecoderStatus::Success | JxlDecoderStatus::Error => break,
                _ => {}
            }
            if width > 0 && got_color {
                break;
            }
        }

        if width == 0 || height == 0 {
            return Err("Invalid or unreadable JPEG XL data".into());
        }

        Ok(Metadata {
            width,
            height,
            num_color_channels,
            has_alpha,
            exif: None,
            xmp: None,
            icc: decoder_icc,
            bits_per_sample,
            intensity_target,
            min_nits,
            orientation,
        })
    }
}

fn read_box_header(file: &mut File, pos: u64, file_len: u64) -> Option<([u8; 4], u64, u64)> {
    if pos + 8 > file_len {
        return None;
    }
    file.seek(SeekFrom::Start(pos)).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
    let box_type = [hdr[4], hdr[5], hdr[6], hdr[7]];
    let (payload_start, next_pos) = match size32 {
        0 => (pos + 8, file_len),
        1 => {
            if pos + 16 > file_len {
                return None;
            }
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext).ok()?;
            let size64 = u64::from_be_bytes(ext);
            if size64 < 16 || pos.checked_add(size64)? > file_len {
                return None;
            }
            (pos + 16, pos + size64)
        }
        s if s >= 8 && pos.checked_add(s)? <= file_len => (pos + 8, pos + s),
        _ => return None,
    };
    Some((box_type, payload_start, next_pos))
}

fn probe_container_with_seek(file: &mut File, file_len: u64) -> Result<Option<Metadata>, String> {
    let mut pos = 0u64;
    let mut codestream_prefix = Vec::new();
    let mut exif = None;
    let mut xmp = None;
    let mut icc_box = None;
    let mut brob_boxes: Vec<Vec<u8>> = Vec::new();

    while pos < file_len {
        let Some((box_type, payload_start, next_pos)) = read_box_header(file, pos, file_len) else {
            return Ok(None);
        };
        let payload_len = next_pos.saturating_sub(payload_start);

        match &box_type {
            b"jxlc" => {
                if codestream_prefix.len() < STREAM_CHUNK_SIZE * 2 {
                    let take = (payload_len as usize).min(STREAM_CHUNK_SIZE * 2);
                    let start = codestream_prefix.len();
                    codestream_prefix.resize(start + take, 0);
                    file.seek(SeekFrom::Start(payload_start))
                        .map_err(|e| format!("Failed to seek JXL file: {e}"))?;
                    file.read_exact(&mut codestream_prefix[start..])
                        .map_err(|e| format!("Failed to read JXL codestream header: {e}"))?;
                }
            }
            b"jxlp" => {
                if payload_len > 4 && codestream_prefix.len() < STREAM_CHUNK_SIZE * 2 {
                    let avail = (payload_len - 4) as usize;
                    let take = avail.min(STREAM_CHUNK_SIZE * 2 - codestream_prefix.len());
                    let start = codestream_prefix.len();
                    codestream_prefix.resize(start + take, 0);
                    file.seek(SeekFrom::Start(payload_start + 4))
                        .map_err(|e| format!("Failed to seek JXL file: {e}"))?;
                    file.read_exact(&mut codestream_prefix[start..])
                        .map_err(|e| format!("Failed to read JXL partial codestream: {e}"))?;
                }
            }
            b"Exif" | b"xml " | b"prof" => {
                if payload_len <= 64 * 1024 * 1024 {
                    let mut payload = vec![0u8; payload_len as usize];
                    file.seek(SeekFrom::Start(payload_start))
                        .map_err(|e| format!("Failed to seek JXL metadata box: {e}"))?;
                    file.read_exact(&mut payload)
                        .map_err(|e| format!("Failed to read JXL metadata box: {e}"))?;
                    match &box_type {
                        b"Exif" => exif = Some(payload),
                        b"xml " => xmp = Some(payload),
                        b"prof" => icc_box = Some(payload),
                        _ => {}
                    }
                }
            }
            b"brob" => {
                let raw_box_len = next_pos.saturating_sub(pos);
                if payload_len >= 4 && raw_box_len <= 64 * 1024 * 1024 {
                    let mut inner_type = [0u8; 4];
                    file.seek(SeekFrom::Start(payload_start))
                        .map_err(|e| format!("Failed to seek brob box: {e}"))?;
                    file.read_exact(&mut inner_type)
                        .map_err(|e| format!("Failed to read brob inner type: {e}"))?;
                    if matches!(&inner_type, b"Exif" | b"xml " | b"prof") {
                        let mut raw_box = vec![0u8; raw_box_len as usize];
                        file.seek(SeekFrom::Start(pos))
                            .map_err(|e| format!("Failed to seek brob box: {e}"))?;
                        file.read_exact(&mut raw_box)
                            .map_err(|e| format!("Failed to read brob box: {e}"))?;
                        brob_boxes.push(raw_box);
                    }
                }
            }
            _ => {}
        }

        if next_pos <= pos {
            return Ok(None);
        }
        pos = next_pos;
    }

    if codestream_prefix.is_empty() {
        return Ok(None);
    }

    let mut meta = if brob_boxes.is_empty() {
        match probe_internal(&codestream_prefix) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        }
    } else {
        // Synthesize a minimal ISOBMFF container so libjxl decompresses brob boxes cleanly.
        let mut synthetic = Vec::with_capacity(64 + codestream_prefix.len() + 65536);
        synthetic.extend_from_slice(JXL_CONTAINER_SIG);
        let ftyp_body = b"jxl \x00\x00\x00\x00jxl ";
        synthetic.extend_from_slice(&((8 + ftyp_body.len()) as u32).to_be_bytes());
        synthetic.extend_from_slice(b"ftyp");
        synthetic.extend_from_slice(ftyp_body);
        synthetic.extend_from_slice(&((8 + codestream_prefix.len()) as u32).to_be_bytes());
        synthetic.extend_from_slice(b"jxlc");
        synthetic.extend_from_slice(&codestream_prefix);
        for raw_box in brob_boxes {
            synthetic.extend_from_slice(&raw_box);
        }
        match probe_internal(&synthetic) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        }
    };

    if exif.is_some() {
        meta.exif = exif;
    }
    if xmp.is_some() {
        meta.xmp = xmp;
    }
    if icc_box.is_some() {
        meta.icc = icc_box;
    }

    Ok(Some(meta))
}

pub fn probe_file_internal(path: &Path) -> Result<Metadata, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open JXL file: {e}"))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);

    if file_len == 0 || file_len <= SMALL_FILE_THRESHOLD {
        let mut data = Vec::with_capacity(file_len as usize);
        file.read_to_end(&mut data)
            .map_err(|e| format!("Failed to read JXL file: {e}"))?;
        return probe_internal(&data);
    }

    let mut sig = [0u8; 12];
    if file.read_exact(&mut sig).is_ok() {
        if &sig == JXL_CONTAINER_SIG {
            if let Some(meta) = probe_container_with_seek(&mut file, file_len)? {
                return Ok(meta);
            }
        } else if sig.starts_with(b"\xff\x0a") {
            return probe_bare_codestream_stream(&mut file);
        }
    }

    // Safe fallback for non-standard or unseekable streams.
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Failed to seek JXL file: {e}"))?;
    let mut data = Vec::with_capacity(file_len as usize);
    file.read_to_end(&mut data)
        .map_err(|e| format!("Failed to read JXL file: {e}"))?;
    probe_internal(&data)
}

/// Probe a JPEG XL image to extract metadata without decoding pixel data.
///
/// Fast execution (< 0.5ms) with zero pixel buffer allocation.
/// The GIL is released during probing.
#[pyfunction]
pub fn probe<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Metadata> {
    py.detach(|| probe_internal(data))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
pub fn _probe_file(py: Python<'_>, path: &str) -> PyResult<Metadata> {
    let path_buf = std::path::PathBuf::from(path);
    py.detach(move || probe_file_internal(&path_buf))
        .map_err(|e| {
            if e.starts_with("Failed to open JXL file:") {
                pyo3::exceptions::PyFileNotFoundError::new_err(e)
            } else {
                PyRuntimeError::new_err(e)
            }
        })
}
