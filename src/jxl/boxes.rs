use jpegxl_sys::common::types::{JxlBool, JxlBoxType};
use jpegxl_sys::decode::{
    JxlColorProfileTarget, JxlDecoder, JxlDecoderGetBoxSizeRaw, JxlDecoderGetBoxType,
    JxlDecoderGetColorAsICCProfile, JxlDecoderGetICCProfileSize, JxlDecoderReleaseBoxBuffer,
    JxlDecoderSetBoxBuffer, JxlDecoderStatus,
};

pub struct BoxCollector {
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
    pub icc_box: Option<Vec<u8>>,
    current_type: [u8; 4],
    buf: Vec<u8>,
    offset: usize,
    active: bool,
}

impl Default for BoxCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl BoxCollector {
    pub fn new() -> Self {
        Self {
            exif: None,
            xmp: None,
            icc_box: None,
            current_type: [0u8; 4],
            buf: Vec::new(),
            offset: 0,
            active: false,
        }
    }

    pub unsafe fn on_box(&mut self, dec: *mut JxlDecoder) {
        let mut box_type = JxlBoxType([0; 4]);
        if JxlDecoderGetBoxType(dec, &mut box_type, JxlBool::True) != JxlDecoderStatus::Success {
            return;
        }
        self.current_type = [
            box_type.0[0] as u8,
            box_type.0[1] as u8,
            box_type.0[2] as u8,
            box_type.0[3] as u8,
        ];
        if !matches!(&self.current_type, b"Exif" | b"xml " | b"prof") {
            return;
        }

        let mut size = 0u64;
        let initial_size = if JxlDecoderGetBoxSizeRaw(dec, &mut size) == JxlDecoderStatus::Success
            && size > 0
            && size <= 64 * 1024 * 1024
        {
            size as usize
        } else {
            65536
        };
        self.buf.resize(initial_size, 0);
        self.offset = 0;
        if JxlDecoderSetBoxBuffer(dec, self.buf.as_mut_ptr(), initial_size)
            == JxlDecoderStatus::Success
        {
            self.active = true;
        }
    }

    pub unsafe fn on_need_more_output(&mut self, dec: *mut JxlDecoder) {
        if !self.active {
            return;
        }
        let remaining = JxlDecoderReleaseBoxBuffer(dec);
        let written = (self.buf.len() - self.offset).saturating_sub(remaining);
        self.offset += written;
        let new_size = (self.buf.len() * 2).max(self.buf.len() + 65536);
        self.buf.resize(new_size, 0);
        let buf_ptr = self.buf.as_mut_ptr().add(self.offset);
        let buf_len = self.buf.len() - self.offset;
        if JxlDecoderSetBoxBuffer(dec, buf_ptr, buf_len) != JxlDecoderStatus::Success {
            self.active = false;
        }
    }

    pub unsafe fn on_box_complete(&mut self, dec: *mut JxlDecoder) {
        if !self.active {
            return;
        }
        let released = JxlDecoderReleaseBoxBuffer(dec);
        let written = (self.buf.len() - self.offset).saturating_sub(released);
        self.offset += written;
        self.buf.truncate(self.offset);
        let payload = std::mem::take(&mut self.buf);

        match &self.current_type {
            b"Exif" => self.exif = Some(payload),
            b"xml " => self.xmp = Some(payload),
            b"prof" => self.icc_box = Some(payload),
            _ => {}
        }
        self.offset = 0;
        self.active = false;
    }

    pub fn has_all_metadata(&self) -> bool {
        self.exif.is_some() && self.xmp.is_some() && self.icc_box.is_some()
    }

    pub fn take_metadata(
        &mut self,
        decoder_icc: Option<Vec<u8>>,
    ) -> (Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>) {
        (
            self.exif.take(),
            self.xmp.take(),
            self.icc_box.take().or(decoder_icc),
        )
    }
}

pub unsafe fn read_decoder_icc(dec: *mut JxlDecoder) -> Option<Vec<u8>> {
    let mut icc_size = 0usize;
    if JxlDecoderGetICCProfileSize(dec, JxlColorProfileTarget::Data, &mut icc_size)
        == JxlDecoderStatus::Success
        && icc_size > 0
    {
        let mut icc_buf = vec![0u8; icc_size];
        if JxlDecoderGetColorAsICCProfile(
            dec,
            JxlColorProfileTarget::Data,
            icc_buf.as_mut_ptr(),
            icc_size,
        ) == JxlDecoderStatus::Success
        {
            return Some(icc_buf);
        }
    }
    None
}
