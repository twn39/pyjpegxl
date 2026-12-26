use crate::common::guards::DecoderGuard;
use crate::common::runner::{get_shared_c_runner, ActiveCallGuard};
use crate::jxl::boxes::{read_decoder_icc, BoxCollector};
use crate::jxl::types::Metadata;
use jpegxl_sys::common::types::{JxlBool, JxlDataType, JxlEndianness, JxlPixelFormat};
use jpegxl_sys::decode::{
    JxlDecoderCloseInput, JxlDecoderCreate, JxlDecoderGetBasicInfo, JxlDecoderImageOutBufferSize,
    JxlDecoderProcessInput, JxlDecoderSetDecompressBoxes, JxlDecoderSetImageOutBuffer,
    JxlDecoderSetInput, JxlDecoderSetParallelRunner, JxlDecoderSkipCurrentFrame, JxlDecoderStatus,
    JxlDecoderSubscribeEvents,
};
use jpegxl_sys::metadata::codestream_header::JxlBasicInfo;
use std::ffi::c_void;
use std::ptr;

pub enum DecodedPixels {
    Uint8(Vec<u8>),
    Uint16(Vec<u16>),
    Float(Vec<f32>),
}

impl DecodedPixels {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            DecodedPixels::Uint8(v) => v.as_slice(),
            DecodedPixels::Uint16(v) => unsafe {
                std::slice::from_raw_parts(
                    v.as_ptr() as *const u8,
                    v.len() * std::mem::size_of::<u16>(),
                )
            },
            DecodedPixels::Float(v) => unsafe {
                std::slice::from_raw_parts(
                    v.as_ptr() as *const u8,
                    v.len() * std::mem::size_of::<f32>(),
                )
            },
        }
    }
}

pub struct SinglePassResult {
    pub meta: Metadata,
    pub pixels: DecodedPixels,
    pub total_channels: u32,
}

enum BufferTarget {
    Allocated {
        pixels: Option<DecodedPixels>,
        pending_len: usize,
    },
    Preallocated {
        out_ptr: *mut c_void,
        out_byte_len: usize,
        expected_w: u32,
        expected_h: u32,
        expected_channels: u32,
    },
}

pub fn decode_jxl_single_pass(
    data: &[u8],
    requested_dtype: Option<&str>,
) -> Result<SinglePassResult, String> {
    let mut target = BufferTarget::Allocated {
        pixels: None,
        pending_len: 0,
    };
    let (meta, total_channels) = run_decoder_loop(data, requested_dtype, &mut target)?;

    let pixels = match target {
        BufferTarget::Allocated {
            pixels: Some(p), ..
        } => p,
        _ => return Err("Failed to retrieve decoded pixel data".into()),
    };

    Ok(SinglePassResult {
        meta,
        pixels,
        total_channels,
    })
}

pub fn decode_jxl_into(
    data: &[u8],
    out_ptr: *mut c_void,
    out_byte_len: usize,
    data_type: JxlDataType,
    expected_channels: u32,
    expected_w: u32,
    expected_h: u32,
) -> Result<Metadata, String> {
    let requested_dtype = match data_type {
        JxlDataType::Uint8 => Some("uint8"),
        JxlDataType::Uint16 => Some("uint16"),
        JxlDataType::Float => Some("float32"),
        _ => return Err("Unsupported data type for decode_into".into()),
    };

    let mut target = BufferTarget::Preallocated {
        out_ptr,
        out_byte_len,
        expected_w,
        expected_h,
        expected_channels,
    };

    let (meta, _) = run_decoder_loop(data, requested_dtype, &mut target)?;
    Ok(meta)
}

fn run_decoder_loop(
    data: &[u8],
    requested_dtype: Option<&str>,
    target: &mut BufferTarget,
) -> Result<(Metadata, u32), String> {
    let _active_guard = ActiveCallGuard::enter();

    unsafe {
        let dec = JxlDecoderCreate(ptr::null());
        if dec.is_null() {
            return Err("Failed to create JXL decoder".into());
        }
        let _dec_guard = DecoderGuard(dec);

        let _runner_ref = get_shared_c_runner();
        if let Some(ref r) = _runner_ref {
            if JxlDecoderSetParallelRunner(dec, r.runner_fn(), r.as_ptr())
                != JxlDecoderStatus::Success
            {
                return Err("Failed to set parallel runner on decoder".into());
            }
        }

        let events = (JxlDecoderStatus::BasicInfo as std::os::raw::c_int)
            | (JxlDecoderStatus::ColorEncoding as std::os::raw::c_int)
            | (JxlDecoderStatus::Box as std::os::raw::c_int)
            | (JxlDecoderStatus::BoxComplete as std::os::raw::c_int)
            | (JxlDecoderStatus::Frame as std::os::raw::c_int)
            | (JxlDecoderStatus::FullImage as std::os::raw::c_int);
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
        let mut total_channels = 4u32;

        let mut selected_dtype = JxlDataType::Uint8;
        let mut buffer_set = false;
        let mut image_decoded = false;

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
                        if let Some(ref r) = _runner_ref {
                            r.configure_for_image(width, height);
                        }
                        num_color_channels = info.num_color_channels;
                        has_alpha = info.alpha_bits > 0;
                        bits_per_sample = info.bits_per_sample;
                        intensity_target = info.intensity_target;
                        min_nits = info.min_nits;
                        orientation = info.orientation as u32;
                        total_channels = num_color_channels + u32::from(has_alpha);

                        selected_dtype = match requested_dtype {
                            Some("uint8") => JxlDataType::Uint8,
                            Some("uint16") => JxlDataType::Uint16,
                            Some("float32") => JxlDataType::Float,
                            _ => {
                                if bits_per_sample <= 8 {
                                    JxlDataType::Uint8
                                } else if bits_per_sample <= 16 {
                                    JxlDataType::Uint16
                                } else {
                                    JxlDataType::Float
                                }
                            }
                        };

                        if let BufferTarget::Preallocated {
                            expected_w,
                            expected_h,
                            expected_channels,
                            ..
                        } = target
                        {
                            if width != *expected_w || height != *expected_h {
                                return Err(format!(
                                    "Image dimensions ({}x{}) do not match buffer dimensions ({}x{})",
                                    width, height, expected_w, expected_h
                                ));
                            }
                            if total_channels != *expected_channels {
                                return Err(format!(
                                    "Image channels ({}) do not match buffer channels ({})",
                                    total_channels, expected_channels
                                ));
                            }
                        }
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
                JxlDecoderStatus::Frame => {
                    // For multi-frame/animated JXL, skip subsequent frames while keeping trailing boxes.
                    if image_decoded {
                        let _ = JxlDecoderSkipCurrentFrame(dec);
                    }
                }
                JxlDecoderStatus::NeedImageOutBuffer => {
                    if image_decoded {
                        let _ = JxlDecoderSkipCurrentFrame(dec);
                        continue;
                    }
                    let format = JxlPixelFormat {
                        num_channels: total_channels,
                        data_type: selected_dtype,
                        endianness: JxlEndianness::Native,
                        align: 0,
                    };
                    let mut required_size = 0usize;
                    if JxlDecoderImageOutBufferSize(dec, &format, &mut required_size)
                        != JxlDecoderStatus::Success
                    {
                        return Err("Failed to calculate image output buffer size".into());
                    }

                    match target {
                        BufferTarget::Preallocated {
                            out_ptr,
                            out_byte_len,
                            ..
                        } => {
                            if *out_byte_len < required_size {
                                return Err(format!(
                                    "Buffer size too small: provided {} bytes, need {} bytes",
                                    *out_byte_len, required_size
                                ));
                            }
                            if JxlDecoderSetImageOutBuffer(dec, &format, *out_ptr, *out_byte_len)
                                != JxlDecoderStatus::Success
                            {
                                return Err("Failed to set image output buffer".into());
                            }
                        }
                        BufferTarget::Allocated {
                            pixels: alloc_ref,
                            pending_len,
                        } => match selected_dtype {
                            JxlDataType::Uint8 => {
                                let mut buf = Vec::<u8>::with_capacity(required_size);
                                if JxlDecoderSetImageOutBuffer(
                                    dec,
                                    &format,
                                    buf.spare_capacity_mut().as_mut_ptr() as *mut c_void,
                                    required_size,
                                ) != JxlDecoderStatus::Success
                                {
                                    return Err("Failed to set image output buffer".into());
                                }
                                *pending_len = required_size;
                                *alloc_ref = Some(DecodedPixels::Uint8(buf));
                            }
                            JxlDataType::Uint16 => {
                                let num_elements = required_size / std::mem::size_of::<u16>();
                                let mut buf = Vec::<u16>::with_capacity(num_elements);
                                if JxlDecoderSetImageOutBuffer(
                                    dec,
                                    &format,
                                    buf.spare_capacity_mut().as_mut_ptr() as *mut c_void,
                                    required_size,
                                ) != JxlDecoderStatus::Success
                                {
                                    return Err("Failed to set image output buffer".into());
                                }
                                *pending_len = num_elements;
                                *alloc_ref = Some(DecodedPixels::Uint16(buf));
                            }
                            JxlDataType::Float => {
                                let num_elements = required_size / std::mem::size_of::<f32>();
                                let mut buf = Vec::<f32>::with_capacity(num_elements);
                                if JxlDecoderSetImageOutBuffer(
                                    dec,
                                    &format,
                                    buf.spare_capacity_mut().as_mut_ptr() as *mut c_void,
                                    required_size,
                                ) != JxlDecoderStatus::Success
                                {
                                    return Err("Failed to set image output buffer".into());
                                }
                                *pending_len = num_elements;
                                *alloc_ref = Some(DecodedPixels::Float(buf));
                            }
                            _ => return Err("Unsupported pixel data type".into()),
                        },
                    }
                    buffer_set = true;
                }
                JxlDecoderStatus::FullImage => {
                    if !image_decoded {
                        // SAFETY: libjxl has completely populated the output buffer up to pending_len.
                        if let BufferTarget::Allocated {
                            pixels: Some(ref mut p),
                            pending_len,
                        } = target
                        {
                            match p {
                                DecodedPixels::Uint8(v) => v.set_len(*pending_len),
                                DecodedPixels::Uint16(v) => v.set_len(*pending_len),
                                DecodedPixels::Float(v) => v.set_len(*pending_len),
                            }
                        }
                        image_decoded = true;
                    }
                }
                JxlDecoderStatus::Success => break,
                JxlDecoderStatus::Error => return Err("JXL decoder error encountered".into()),
                JxlDecoderStatus::NeedMoreInput => {
                    if image_decoded {
                        break;
                    }
                    return Err("Incomplete JXL data".into());
                }
                _ => {}
            }
        }

        if !buffer_set || !image_decoded {
            return Err("Decoder did not finish producing full image frame".into());
        }

        let (exif, xmp, final_icc, custom_boxes) = boxes.take_metadata(decoder_icc);

        let actual_bits = match selected_dtype {
            JxlDataType::Uint8 => 8,
            JxlDataType::Uint16 => 16,
            JxlDataType::Float => 32,
            _ => bits_per_sample,
        };

        Ok((
            Metadata {
                width,
                height,
                num_color_channels,
                has_alpha,
                exif,
                xmp,
                icc: final_icc,
                bits_per_sample: actual_bits,
                intensity_target,
                min_nits,
                orientation,
                boxes: custom_boxes,
            },
            total_channels,
        ))
    }
}
