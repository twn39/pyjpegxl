use crate::common::guards::EncoderGuard;
use crate::common::runner::{get_shared_c_runner, ActiveCallGuard};
use crate::jxl::boxes::validate_custom_box_type;
use crate::jxl::types::EncoderSpeed;
use jpegxl_rs::encode::{ColorEncoding, EncoderFrame, Metadata as JxlMetadata};
use jpegxl_rs::encoder_builder;
use jpegxl_sys::common::types::{
    JxlBool, JxlBoxType, JxlDataType, JxlEndianness, JxlPixelFormat,
};
use jpegxl_sys::encoder::encode::{
    JxlEncoderAddBox, JxlEncoderAddImageFrame, JxlEncoderCloseBoxes, JxlEncoderCloseInput,
    JxlEncoderCreate, JxlEncoderDistanceFromQuality, JxlEncoderFrameSettingId,
    JxlEncoderFrameSettingsCreate, JxlEncoderFrameSettingsSetOption, JxlEncoderInitBasicInfo,
    JxlEncoderProcessOutput, JxlEncoderSetBasicInfo, JxlEncoderSetCodestreamLevel,
    JxlEncoderSetFrameDistance, JxlEncoderSetFrameLossless, JxlEncoderSetICCProfile,
    JxlEncoderSetParallelRunner, JxlEncoderStatus, JxlEncoderUseBoxes, JxlEncoderUseContainer,
};
use numpy::{Element, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;

pub type BoxSpec = ([u8; 4], Vec<u8>, bool);

fn parse_boxes_arg(boxes: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<BoxSpec>> {
    let Some(obj) = boxes else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::new();
    for item in obj.try_iter()? {
        let entry = item?;
        let tuple = entry.cast::<PyTuple>().map_err(|_| {
            PyTypeError::new_err(
                "Each box entry must be a (fourcc, data) or (fourcc, data, compress) tuple",
            )
        })?;
        let len = tuple.len();
        if len != 2 && len != 3 {
            return Err(PyValueError::new_err(format!(
                "Each box tuple must have 2 or 3 elements, got {len}"
            )));
        }
        let tag: String = tuple.get_item(0)?.extract()?;
        let fourcc = validate_custom_box_type(&tag).map_err(PyValueError::new_err)?;
        let data: Vec<u8> = tuple.get_item(1)?.extract()?;
        let compress: bool = if len == 3 {
            tuple.get_item(2)?.extract()?
        } else {
            false
        };
        parsed.push((fourcc, data, compress));
    }
    Ok(parsed)
}

fn checked_expected_len(width: u32, height: u32, num_channels: u32) -> Result<usize, String> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(num_channels as usize))
        .ok_or_else(|| {
            format!(
                "Image dimensions overflow buffer size calculation ({}x{}x{})",
                width, height, num_channels
            )
        })
}

fn is_valid_icc_profile(data: &[u8]) -> bool {
    data.len() >= 128 && &data[36..40] == b"acsp"
}

fn encode_with_standard_icc<T>(
    data: &[T],
    data_type: JxlDataType,
    bits_per_sample: u32,
    exponent_bits_per_sample: u32,
    width: u32,
    height: u32,
    lossless: bool,
    quality: f32,
    speed: EncoderSpeed,
    num_channels: u32,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    icc: &[u8],
    intensity_target: Option<f32>,
    boxes: &[BoxSpec],
) -> Result<Vec<u8>, String> {
    unsafe {
        let enc = JxlEncoderCreate(ptr::null());
        if enc.is_null() {
            return Err("Failed to create JXL encoder".into());
        }
        let _enc_guard = EncoderGuard(enc);

        let _runner_ref = get_shared_c_runner();
        if let Some(ref r) = _runner_ref {
            r.configure_for_image(width, height);
            if JxlEncoderSetParallelRunner(enc, r.runner_fn(), r.as_ptr())
                != JxlEncoderStatus::Success
            {
                return Err("Failed to set parallel runner on encoder".into());
            }
        }

        let has_boxes = exif.is_some() || xmp.is_some() || !boxes.is_empty();
        if has_boxes {
            if JxlEncoderUseContainer(enc, JxlBool::True) != JxlEncoderStatus::Success {
                return Err("Failed to enable JXL container".into());
            }
            if JxlEncoderUseBoxes(enc) != JxlEncoderStatus::Success {
                return Err("Failed to enable JXL metadata boxes".into());
            }
        }

        let mut basic_info = MaybeUninit::zeroed();
        JxlEncoderInitBasicInfo(basic_info.as_mut_ptr());
        let mut basic_info = basic_info.assume_init();
        basic_info.xsize = width;
        basic_info.ysize = height;
        basic_info.bits_per_sample = bits_per_sample;
        basic_info.exponent_bits_per_sample = exponent_bits_per_sample;
        let has_alpha = num_channels == 2 || num_channels == 4;
        basic_info.num_color_channels = if num_channels == 1 || num_channels == 2 {
            1
        } else {
            3
        };
        if has_alpha {
            basic_info.num_extra_channels = 1;
            basic_info.alpha_bits = bits_per_sample;
            basic_info.alpha_exponent_bits = exponent_bits_per_sample;
        }
        // Per libjxl specification, uses_original_profile controls internal RGB vs XYB
        // (true for lossless, false for lossy VarDCT), independent of ICC attachment.
        let use_orig = lossless || quality == 0.0;
        basic_info.uses_original_profile = JxlBool::from(use_orig);
        if let Some(it) = intensity_target {
            basic_info.intensity_target = it;
        }
        if bits_per_sample > 12 && use_orig {
            let _ = JxlEncoderSetCodestreamLevel(enc, 10);
        }

        if JxlEncoderSetBasicInfo(enc, &basic_info) != JxlEncoderStatus::Success {
            return Err("Failed to set JXL basic info".into());
        }
        if JxlEncoderSetICCProfile(enc, icc.as_ptr(), icc.len()) != JxlEncoderStatus::Success {
            return Err("Failed to set standard ICC profile on JXL encoder".into());
        }

        if let Some(e) = exif {
            let box_type = JxlBoxType([b'E' as i8, b'x' as i8, b'i' as i8, b'f' as i8]);
            if JxlEncoderAddBox(enc, &box_type, e.as_ptr(), e.len(), JxlBool::True)
                != JxlEncoderStatus::Success
            {
                return Err("Failed to add Exif box".into());
            }
        }
        if let Some(x) = xmp {
            let box_type = JxlBoxType([b'x' as i8, b'm' as i8, b'l' as i8, b' ' as i8]);
            if JxlEncoderAddBox(enc, &box_type, x.as_ptr(), x.len(), JxlBool::True)
                != JxlEncoderStatus::Success
            {
                return Err("Failed to add XMP box".into());
            }
        }
        for (fourcc, payload, compress) in boxes {
            let box_type = JxlBoxType([
                fourcc[0] as i8,
                fourcc[1] as i8,
                fourcc[2] as i8,
                fourcc[3] as i8,
            ]);
            if JxlEncoderAddBox(
                enc,
                &box_type,
                payload.as_ptr(),
                payload.len(),
                JxlBool::from(*compress),
            ) != JxlEncoderStatus::Success
            {
                return Err(format!(
                    "Failed to add custom box '{}'",
                    String::from_utf8_lossy(fourcc)
                ));
            }
        }

        let frame_settings = JxlEncoderFrameSettingsCreate(enc, ptr::null());
        if frame_settings.is_null() {
            return Err("Failed to create JXL frame settings".into());
        }
        if JxlEncoderFrameSettingsSetOption(
            frame_settings,
            JxlEncoderFrameSettingId::Effort,
            speed as i64,
        ) != JxlEncoderStatus::Success
        {
            return Err("Failed to set JXL encoder effort".into());
        }

        if lossless {
            if JxlEncoderSetFrameLossless(frame_settings, JxlBool::True)
                != JxlEncoderStatus::Success
            {
                return Err("Failed to set lossless frame setting".into());
            }
        } else {
            let dist = if quality > 15.0 {
                JxlEncoderDistanceFromQuality(quality.clamp(0.0, 100.0))
            } else {
                quality.max(0.0)
            };
            if JxlEncoderSetFrameDistance(frame_settings, dist) != JxlEncoderStatus::Success {
                return Err("Failed to set frame distance".into());
            }
        }

        let pixel_format = JxlPixelFormat {
            num_channels,
            data_type,
            endianness: JxlEndianness::Native,
            align: 0,
        };
        let byte_len = std::mem::size_of_val(data);
        if JxlEncoderAddImageFrame(
            frame_settings,
            &pixel_format,
            data.as_ptr() as *const c_void,
            byte_len,
        ) != JxlEncoderStatus::Success
        {
            return Err("Failed to add image frame to JXL encoder".into());
        }

        if has_boxes {
            JxlEncoderCloseBoxes(enc);
        }
        JxlEncoderCloseInput(enc);

        let mut output = Vec::with_capacity(65536);
        let chunk_size = 65536usize;
        loop {
            let offset = output.len();
            output.resize(offset + chunk_size, 0u8);
            let mut next_out = output.as_mut_ptr().add(offset);
            let mut avail_out = chunk_size;

            let status = JxlEncoderProcessOutput(enc, &mut next_out, &mut avail_out);
            let bytes_written = chunk_size - avail_out;
            output.truncate(offset + bytes_written);

            match status {
                JxlEncoderStatus::Success => break,
                JxlEncoderStatus::NeedMoreOutput => continue,
                JxlEncoderStatus::Error => {
                    return Err("JXL encoder error during output".into());
                }
            }
        }

        Ok(output)
    }
}

macro_rules! impl_encode_internal {
    ($fn_name:ident, $t:ty, $luma_encoding:expr, $jxl_dtype:expr, $bps:expr, $ebps:expr) => {
        pub fn $fn_name(
            data: &[$t],
            width: u32,
            height: u32,
            lossless: bool,
            quality: f32,
            speed: EncoderSpeed,
            num_channels: u32,
            exif: Option<&[u8]>,
            xmp: Option<&[u8]>,
            icc: Option<&[u8]>,
            intensity_target: Option<f32>,
            boxes: &[BoxSpec],
        ) -> Result<Vec<u8>, String> {
            let expected_len = checked_expected_len(width, height, num_channels)?;
            if data.len() != expected_len {
                return Err(format!(
                    "Data length mismatch: expected {} elements ({}x{}x{}), got {}",
                    expected_len,
                    width,
                    height,
                    num_channels,
                    data.len()
                ));
            }

            let _active_guard = ActiveCallGuard::enter();

            if let Some(i) = icc.filter(|b| is_valid_icc_profile(b)) {
                return encode_with_standard_icc(
                    data,
                    $jxl_dtype,
                    $bps,
                    $ebps,
                    width,
                    height,
                    lossless,
                    quality,
                    speed,
                    num_channels,
                    exif,
                    xmp,
                    i,
                    intensity_target,
                    boxes,
                );
            }

            let has_alpha = num_channels == 2 || num_channels == 4;
            let runner_ref = get_shared_c_runner();
            let mut encoder = if let Some(ref r) = runner_ref {
                r.configure_for_image(width, height);
                encoder_builder()
                    .parallel_runner(r.as_ref())
                    .speed(speed.into())
                    .has_alpha(has_alpha)
                    .build()
            } else {
                encoder_builder()
                    .speed(speed.into())
                    .has_alpha(has_alpha)
                    .build()
            }
            .map_err(|e| format!("Failed to create encoder: {e}"))?;

            if num_channels == 1 || num_channels == 2 {
                encoder.color_encoding = Some($luma_encoding);
            }

            if lossless {
                encoder.lossless = Some(true);
                encoder.uses_original_profile = true;
                encoder.quality = 0.0;
            } else {
                let dist = if quality > 15.0 {
                    unsafe { JxlEncoderDistanceFromQuality(quality.clamp(0.0, 100.0)) }
                } else {
                    quality.max(0.0)
                };
                encoder.quality = dist;
            }

            if let Some(it) = intensity_target {
                encoder.target_intensity = Some(it);
            }

            if let Some(e) = exif {
                encoder.add_metadata(&JxlMetadata::Exif(e), true);
            }
            if let Some(x) = xmp {
                encoder.add_metadata(&JxlMetadata::Xmp(x), true);
            }
            if let Some(i) = icc {
                encoder.add_metadata(&JxlMetadata::Custom(*b"prof", i), false);
            }
            for (fourcc, payload, compress) in boxes {
                if fourcc == b"jumb" {
                    encoder.add_metadata(&JxlMetadata::Jumb(payload), *compress);
                } else {
                    encoder.add_metadata(&JxlMetadata::Custom(*fourcc, payload), *compress);
                }
            }

            let frame = EncoderFrame::new(data).num_channels(num_channels);
            encoder
                .encode_frame::<$t>(&frame, width, height)
                .map_err(|e| format!("Failed to encode: {e}"))
        }
    };
}

impl_encode_internal!(encode_internal_u8, u8, ColorEncoding::SrgbLuma, JxlDataType::Uint8, 8, 0);
impl_encode_internal!(encode_internal_u16, u16, ColorEncoding::SrgbLuma, JxlDataType::Uint16, 16, 0);
impl_encode_internal!(encode_internal_f32, f32, ColorEncoding::LinearSrgbLuma, JxlDataType::Float, 32, 8);

/// Encode raw pixel data to JPEG XL format.
///
/// The GIL is released during encoding for concurrency.
#[pyfunction]
#[pyo3(signature = (data, width, height, *, lossless = false, quality = 1.0, speed = EncoderSpeed::Squirrel, num_channels = 4, exif = None, xmp = None, icc = None, intensity_target = None, boxes = None))]
pub fn encode<'py>(
    py: Python<'py>,
    data: &[u8],
    width: u32,
    height: u32,
    lossless: bool,
    quality: f32,
    speed: EncoderSpeed,
    num_channels: u32,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    icc: Option<&[u8]>,
    intensity_target: Option<f32>,
    boxes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let parsed_boxes = parse_boxes_arg(boxes)?;
    let jxl = py
        .detach(|| {
            encode_internal_u8(
                data,
                width,
                height,
                lossless,
                quality,
                speed,
                num_channels,
                exif,
                xmp,
                icc,
                intensity_target,
                &parsed_boxes,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &jxl))
}

/// Encode a NumPy array (H, W) or (H, W, C) to JPEG XL.
///
/// Supports arrays of uint8, uint16, and float32.
/// Array must be C-contiguous.
/// The GIL is released during encoding.
#[pyfunction]
#[pyo3(signature = (array, *, lossless = false, quality = 1.0, speed = EncoderSpeed::Squirrel, exif = None, xmp = None, icc = None, intensity_target = None, boxes = None))]
pub fn encode_from_numpy<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lossless: bool,
    quality: f32,
    speed: EncoderSpeed,
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    icc: Option<&[u8]>,
    intensity_target: Option<f32>,
    boxes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let parsed_boxes = parse_boxes_arg(boxes)?;
    if let Ok(arr_u8) = array.extract::<PyReadonlyArrayDyn<'py, u8>>() {
        encode_typed_array(py, arr_u8, |data, w, h, c| {
            encode_internal_u8(
                data,
                w,
                h,
                lossless,
                quality,
                speed,
                c,
                exif,
                xmp,
                icc,
                intensity_target,
                &parsed_boxes,
            )
        })
    } else if let Ok(arr_u16) = array.extract::<PyReadonlyArrayDyn<'py, u16>>() {
        encode_typed_array(py, arr_u16, |data, w, h, c| {
            encode_internal_u16(
                data,
                w,
                h,
                lossless,
                quality,
                speed,
                c,
                exif,
                xmp,
                icc,
                intensity_target,
                &parsed_boxes,
            )
        })
    } else if let Ok(arr_f32) = array.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        encode_typed_array(py, arr_f32, |data, w, h, c| {
            encode_internal_f32(
                data,
                w,
                h,
                lossless,
                quality,
                speed,
                c,
                exif,
                xmp,
                icc,
                intensity_target,
                &parsed_boxes,
            )
        })
    } else {
        Err(PyTypeError::new_err(
            "Unsupported array dtype. Supported dtypes are uint8, uint16, and float32.",
        ))
    }
}

fn encode_typed_array<'py, T: Element + Sync>(
    py: Python<'py>,
    arr: PyReadonlyArrayDyn<'py, T>,
    encode_fn: impl FnOnce(&[T], u32, u32, u32) -> Result<Vec<u8>, String> + Send,
) -> PyResult<Bound<'py, PyBytes>> {
    let (height, width, num_channels) = parse_array_shape(arr.shape())?;
    let view = arr.as_array();
    if !view.is_standard_layout() {
        return Err(PyRuntimeError::new_err(
            "Array must be C-contiguous. Use numpy.ascontiguousarray().",
        ));
    }
    let data = view.as_slice().ok_or_else(|| {
        PyRuntimeError::new_err(
            "Array is not contiguous or memory layout is invalid. Use numpy.ascontiguousarray().",
        )
    })?;
    let jxl = py
        .detach(|| encode_fn(data, width, height, num_channels))
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &jxl))
}

fn parse_array_shape(shape: &[usize]) -> PyResult<(u32, u32, u32)> {
    if shape.len() == 2 {
        Ok((shape[0] as u32, shape[1] as u32, 1u32))
    } else if shape.len() == 3 {
        Ok((shape[0] as u32, shape[1] as u32, shape[2] as u32))
    } else {
        Err(PyRuntimeError::new_err(format!(
            "Expected 2D (H, W) or 3D (H, W, C) array, got {}D",
            shape.len()
        )))
    }
}
