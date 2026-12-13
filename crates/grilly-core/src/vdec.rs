//! A hardware video decoder: H.264 on the device's video decode queue
//! (Vulkan Video), as a resource beside the buffers, like
//! [`crate::SharedTexture`].
//!
//! The stream is parsed on the host (`grilly_video::h264`); this only holds
//! the card's session and turns one parsed picture into NV12 planes in two
//! int32 tensors, which `grilly_video::yuv420_to_rgb` reads.

use crate::device::{check, Device};
use crate::{DType, Error, Result, Tensor};
use grilly_sys as sys;

pub use sys::{gc_h264_lists, gc_h264_picture, gc_h264_pps, gc_h264_ref, gc_h264_sps};
pub use sys::{
    GC_PIC_IDR, GC_PIC_INTRA, GC_PIC_LONG_TERM, GC_PIC_REFERENCE, GC_PPS_BOTTOM_FIELD_POC,
    GC_PPS_CABAC, GC_PPS_CONSTRAINED_INTRA, GC_PPS_DEBLOCKING_CONTROL, GC_PPS_REDUNDANT_PIC_CNT,
    GC_PPS_SCALING, GC_PPS_TRANSFORM_8X8, GC_PPS_WEIGHTED_PRED, GC_SPS_CONSTRAINT_SHIFT,
    GC_SPS_CROPPING, GC_SPS_DELTA_POC_ZERO, GC_SPS_DIRECT_8X8, GC_SPS_FRAME_MBS_ONLY,
    GC_SPS_GAPS_ALLOWED, GC_SPS_SCALING, GC_SPS_TRANSFORM_BYPASS,
};

/// One stream's decoder: a video session, its DPB and bitstream buffer.
pub struct VideoDecoder {
    device: Device,
    handle: sys::gc_vdec,
}

impl Device {
    /// Whether this device decodes H.264 on a video decode queue.
    pub fn h264_decode_supported(&self) -> bool {
        let mut out = 0u32;
        let rc = unsafe { sys::gc_vdec_supported(self.ctx(), &mut out) };
        rc == sys::GC_OK && out != 0
    }

    /// A decoder for a stream of `profile_idc` (66, 77, 100) and
    /// `level_idc`, `width` x `height` coded samples, with `slots` DPB
    /// slots. Refused, with the card's reason, when it cannot take it.
    pub fn h264_decoder(
        &self,
        profile_idc: u32,
        level_idc: u32,
        width: u32,
        height: u32,
        slots: u32,
    ) -> Result<VideoDecoder> {
        let mut handle: sys::gc_vdec = 0;
        check(unsafe {
            sys::gc_vdec_create(
                self.ctx(),
                profile_idc,
                level_idc,
                width,
                height,
                slots,
                &mut handle,
            )
        })?;
        Ok(VideoDecoder {
            device: self.clone(),
            handle,
        })
    }
}

impl VideoDecoder {
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Replace the parameter sets the session decodes with.
    pub fn set_params(&self, sps: &[gc_h264_sps], pps: &[gc_h264_pps]) -> Result<()> {
        check(unsafe {
            sys::gc_vdec_params(
                self.device.ctx(),
                self.handle,
                sps.as_ptr(),
                sps.len() as u32,
                pps.as_ptr(),
                pps.len() as u32,
            )
        })
    }

    fn check_plane(&self, t: &Tensor, bytes: u64, what: &str) -> Result<()> {
        if t.dtype() != DType::I32 || t.numel() as u64 * 4 < bytes {
            return Err(Error::Shape(format!(
                "VideoDecoder::decode: the {what} plane needs an int32 tensor of {} words, got {:?} {:?}",
                bytes.div_ceil(4),
                t.dtype(),
                t.shape()
            )));
        }
        if !t.device().same(&self.device) {
            return Err(Error::Invalid(format!(
                "VideoDecoder::decode: the {what} tensor lives on another device"
            )));
        }
        Ok(())
    }

    /// Decode `pic` and write its visible rectangle (x, y, w, h) into
    /// `luma` (w * h bytes) and `chroma` (w * h / 2 bytes) as NV12. Runs
    /// what is recorded first, and returns once the planes are written.
    ///
    /// # Safety
    /// The pointers in `pic` (bitstream, slice offsets, references) must be
    /// valid for the lengths it gives.
    pub unsafe fn decode(
        &self,
        pic: &gc_h264_picture,
        luma: &Tensor,
        chroma: &Tensor,
        rect: (u32, u32, u32, u32),
    ) -> Result<()> {
        let (x, y, w, h) = rect;
        let n = u64::from(w) * u64::from(h);
        self.check_plane(luma, n, "luma")?;
        self.check_plane(chroma, n / 2, "chroma")?;
        if self.device.capturing() {
            return Err(Error::Invalid(
                "a video decode cannot be part of a captured graph".into(),
            ));
        }
        self.device.synchronize()?;
        check(unsafe {
            sys::gc_vdec_decode(
                self.device.ctx(),
                self.handle,
                pic,
                luma.storage().handle(),
                luma.byte_offset(),
                chroma.storage().handle(),
                chroma.byte_offset(),
                x,
                y,
                w,
                h,
            )
        })?;
        luma.storage().bump_version();
        chroma.storage().bump_version();
        Ok(())
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        unsafe {
            sys::gc_vdec_release(self.device.ctx(), self.handle);
        }
    }
}
