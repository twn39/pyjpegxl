pub mod decoder;
pub mod encoder;
pub mod markers;
pub mod prober;
pub mod types;

pub use decoder::{jpeg_decode, jpeg_decode_into, jpeg_decode_to_numpy};
pub use encoder::{jpeg_encode, jpeg_encode_from_numpy};
pub use prober::{_jpeg_probe_file, jpeg_probe};
pub use types::JpegInfo;

use std::cell::RefCell;

thread_local! {
    static TLS_DECOMPRESSOR: RefCell<Option<turbojpeg::Decompressor>> = const { RefCell::new(None) };
    static TLS_COMPRESSOR: RefCell<Option<turbojpeg::Compressor>> = const { RefCell::new(None) };
}

pub(crate) fn with_decompressor<R>(
    f: impl FnOnce(&mut turbojpeg::Decompressor) -> Result<R, String>,
) -> Result<R, String> {
    TLS_DECOMPRESSOR.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let dec = turbojpeg::Decompressor::new()
                .map_err(|e| format!("Failed to create JPEG decompressor: {e}"))?;
            *borrow = Some(dec);
        }
        f(borrow.as_mut().expect("decompressor initialized"))
    })
}

pub(crate) fn with_compressor<R>(
    f: impl FnOnce(&mut turbojpeg::Compressor) -> Result<R, String>,
) -> Result<R, String> {
    TLS_COMPRESSOR.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let comp = turbojpeg::Compressor::new()
                .map_err(|e| format!("Failed to create JPEG compressor: {e}"))?;
            *borrow = Some(comp);
        }
        f(borrow.as_mut().expect("compressor initialized"))
    })
}
