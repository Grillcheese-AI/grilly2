//! Decoding H.264 MP4 files on the card, end to end: the file is read and
//! parsed on the host (`mp4`, `h264`), each picture is decoded by the
//! device's video decode queue into NV12 planes, and the frames come out in
//! display order as (3, H, W) RGB tensors that never visit the host.

use crate::h264::sps::Sps;
use crate::h264::{pps::Pps, slice::Mmco, Sequencer, Step};
use crate::{mp4, yuv420_to_rgb, Format, Matrix, Range};
use grilly_core::vdec as sys;
use grilly_core::vdec::{gc_h264_lists, gc_h264_picture, gc_h264_pps, gc_h264_ref, gc_h264_sps};
use grilly_core::{DType, Device, Error, Result, Tensor, VideoDecoder};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;

/// One decoded frame.
pub struct Frame {
    /// (3, H, W) float32 RGB in [0, 1], on the device
    pub rgb: Tensor,
    /// presentation time, seconds from the start
    pub seconds: f64,
    /// its place in display order, from 0
    pub index: u64,
}

/// One decoded frame's NV12 planes, on the device.
pub struct Planes {
    pub luma: Tensor,
    pub chroma: Tensor,
    pub seconds: f64,
    pub index: u64,
}

/// How frames are turned into RGB, and which are.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// None: the stream's VUI, else BT.709 from 720 lines up, BT.601 below
    pub matrix: Option<Matrix>,
    /// None: the stream's VUI, else limited
    pub range: Option<Range>,
    /// convert every n-th frame in display order (0 or 1: all), from
    /// `first`; every frame is decoded either way, as later ones refer to it
    pub every: u32,
    /// the first frame converted (display index, from 0)
    pub first: u64,
}

fn gc_lists(l: &crate::h264::sps::ScalingLists) -> gc_h264_lists {
    gc_h264_lists {
        present: l.present,
        use_default: l.use_default,
        list4x4: l.list4x4,
        list8x8: l.list8x8,
    }
}

fn no_lists() -> gc_h264_lists {
    gc_h264_lists {
        present: 0,
        use_default: 0,
        list4x4: [[0; 16]; 6],
        list8x8: [[0; 64]; 6],
    }
}

fn gc_sps(s: &Sps) -> gc_h264_sps {
    let mut flags = u32::from(s.constraint_flags >> 2).reverse_bits() >> 26; // set0 in bit 0 .. set5 in bit 5
    if s.direct_8x8_inference {
        flags |= sys::GC_SPS_DIRECT_8X8;
    }
    if s.frame_mbs_only {
        flags |= sys::GC_SPS_FRAME_MBS_ONLY;
    }
    if s.delta_pic_order_always_zero {
        flags |= sys::GC_SPS_DELTA_POC_ZERO;
    }
    if s.gaps_in_frame_num_allowed {
        flags |= sys::GC_SPS_GAPS_ALLOWED;
    }
    if s.qpprime_y_zero_transform_bypass {
        flags |= sys::GC_SPS_TRANSFORM_BYPASS;
    }
    if s.crop.is_some() {
        flags |= sys::GC_SPS_CROPPING;
    }
    if s.scaling.is_some() {
        flags |= sys::GC_SPS_SCALING;
    }
    let crop = s.crop.unwrap_or([0; 4]);
    gc_h264_sps {
        flags,
        id: s.id,
        profile_idc: s.profile_idc,
        level_idc: s.level_idc,
        chroma_format_idc: s.chroma_format_idc,
        bit_depth_luma_minus8: s.bit_depth_luma - 8,
        bit_depth_chroma_minus8: s.bit_depth_chroma - 8,
        log2_max_frame_num_minus4: s.log2_max_frame_num - 4,
        poc_type: s.poc_type,
        log2_max_poc_lsb_minus4: s.log2_max_poc_lsb.saturating_sub(4),
        poc_cycle_length: s.offset_for_ref_frame.len() as u8,
        max_num_ref_frames: s.max_num_ref_frames,
        pad: 0,
        offset_for_non_ref_pic: s.offset_for_non_ref_pic,
        offset_for_top_to_bottom_field: s.offset_for_top_to_bottom_field,
        width_mbs_minus1: s.width_mbs - 1,
        height_map_units_minus1: s.height_map_units - 1,
        crop_left: crop[0],
        crop_right: crop[1],
        crop_top: crop[2],
        crop_bottom: crop[3],
        offset_for_ref_frame: s.offset_for_ref_frame.as_ptr(),
        lists: s.scaling.as_ref().map_or_else(no_lists, gc_lists),
    }
}

fn gc_pps(p: &Pps) -> gc_h264_pps {
    let bits = [
        (p.transform_8x8_mode, sys::GC_PPS_TRANSFORM_8X8),
        (p.redundant_pic_cnt_present, sys::GC_PPS_REDUNDANT_PIC_CNT),
        (p.constrained_intra_pred, sys::GC_PPS_CONSTRAINED_INTRA),
        (
            p.deblocking_filter_control_present,
            sys::GC_PPS_DEBLOCKING_CONTROL,
        ),
        (p.weighted_pred, sys::GC_PPS_WEIGHTED_PRED),
        (
            p.bottom_field_pic_order_in_frame_present,
            sys::GC_PPS_BOTTOM_FIELD_POC,
        ),
        (p.entropy_coding_mode, sys::GC_PPS_CABAC),
        (p.scaling.is_some(), sys::GC_PPS_SCALING),
    ];
    gc_h264_pps {
        flags: bits.iter().filter(|b| b.0).fold(0, |a, b| a | b.1),
        id: p.id,
        sps_id: p.sps_id,
        num_ref_idx_l0_default_active_minus1: p.num_ref_idx_l0_default_active - 1,
        num_ref_idx_l1_default_active_minus1: p.num_ref_idx_l1_default_active - 1,
        weighted_bipred_idc: p.weighted_bipred_idc,
        pic_init_qp_minus26: p.pic_init_qp_minus26,
        pic_init_qs_minus26: p.pic_init_qs_minus26,
        chroma_qp_index_offset: p.chroma_qp_index_offset,
        second_chroma_qp_index_offset: p.second_chroma_qp_index_offset,
        pad: [0; 3],
        lists: p.scaling.as_ref().map_or_else(no_lists, gc_lists),
    }
}

/// Decode one step's picture into fresh NV12 planes.
fn decode_step(
    dec: &VideoDecoder,
    generation: &mut u64,
    rect: (u32, u32, u32, u32),
    step: &Step,
) -> Result<(Tensor, Tensor)> {
    if step.params.generation != *generation {
        let sps: Vec<gc_h264_sps> = step.params.sps.values().map(gc_sps).collect();
        let pps: Vec<gc_h264_pps> = step.params.pps.values().map(gc_pps).collect();
        dec.set_params(&sps, &pps)?; // the SPS's offset tables outlive the call
        *generation = step.params.generation;
    }
    let (acc, pic, h) = (step.access, step.picture, &step.access.header);
    let refs: Vec<gc_h264_ref> = pic
        .refs
        .iter()
        .map(|r| gc_h264_ref {
            slot: i32::from(r.slot.expect("references passed on have slots")),
            frame_num: r.long_term.unwrap_or(r.frame_num),
            poc: r.poc,
            long_term: u32::from(r.long_term.is_some()),
        })
        .collect();
    let current_long = if h.idr && h.marking.long_term_reference {
        Some(0)
    } else {
        h.marking.adaptive.iter().flatten().find_map(|op| match op {
            Mmco::CurrentToLong(i) => Some(*i),
            _ => None,
        })
    };
    let mut flags = 0;
    if h.idr {
        flags |= sys::GC_PIC_IDR;
    }
    if pic.reference {
        flags |= sys::GC_PIC_REFERENCE;
    }
    if acc.intra {
        flags |= sys::GC_PIC_INTRA;
    }
    if current_long.is_some() {
        flags |= sys::GC_PIC_LONG_TERM;
    }
    let gc = gc_h264_picture {
        flags,
        sps_id: acc.sps_id,
        pps_id: h.pps_id,
        idr_pic_id: h.idr_pic_id as u16,
        frame_num: h.frame_num,
        long_term_idx: current_long.unwrap_or(0),
        poc: pic.poc,
        slot: i32::from(pic.slot),
        bitstream: acc.bitstream.as_ptr(),
        bitstream_bytes: acc.bitstream.len() as u64,
        slice_offsets: acc.slice_offsets.as_ptr(),
        slice_count: acc.slice_offsets.len() as u32,
        refs: refs.as_ptr(),
        ref_count: refs.len() as u32,
    };
    if std::env::var_os("GRILLY_VDEC_TRACE").is_some() {
        let r: Vec<_> = refs
            .iter()
            .map(|r| (r.slot, r.frame_num, r.poc, r.long_term))
            .collect();
        eprintln!(
            "vdec: frame_num {} poc {:?} slot {} flags {flags:#x} slices {} bytes {} refs {r:?}",
            h.frame_num,
            pic.poc,
            pic.slot,
            acc.slice_offsets.len(),
            acc.bitstream.len()
        );
    }
    let n = (rect.2 * rect.3) as usize;
    let y = Tensor::empty_typed(dec.device(), &[Format::Nv12.words(n)], DType::I32)?;
    let uv = Tensor::empty_typed(dec.device(), &[Format::Nv12.words(n / 2)], DType::I32)?;
    unsafe { dec.decode(&gc, &y, &uv, rect)? };
    Ok((y, uv))
}

/// An H.264 MP4 file, decoded on the card.
pub struct H264Decoder {
    file: File,
    track: mp4::Track,
    seq: Sequencer,
    dec: VideoDecoder,
    generation: u64,
    rect: (u32, u32, u32, u32),
    matrix: Matrix,
    range: Range,
    every: u64,
    first: u64,
    planes: HashMap<u64, (Tensor, Tensor)>,
    ready: VecDeque<u64>,
    next_sample: usize,
    shown: u64,
    flushed: bool,
}

impl H264Decoder {
    /// Open `path`; refused, with the reason, when the file, the stream or
    /// the card cannot be read this way.
    pub fn open(device: &Device, path: &Path, opts: Options) -> Result<Self> {
        if !device.h264_decode_supported() {
            return Err(Error::Invalid(
                "this device has no H.264 video decode queue".into(),
            ));
        }
        let (file, track) = mp4::open(path)?;
        let sps = {
            let parser = crate::h264::Parser::new(&track.avcc)?;
            parser.params.sps.values().next().cloned().ok_or_else(|| {
                Error::Invalid(
                    "mp4: no SPS in avcC (in-band parameter sets are not read yet)".into(),
                )
            })?
        };
        sps.check_supported()?;
        let slots = u32::from(sps.max_num_ref_frames) + 1;
        let seq = Sequencer::new(&track.avcc, slots as u8)?;
        let (cw, ch) = sps.coded_size();
        let dec = device.h264_decoder(
            u32::from(sps.profile_idc),
            u32::from(sps.level_idc),
            cw,
            ch,
            slots,
        )?;
        let rect = sps.display_rect();
        let matrix = opts.matrix.unwrap_or(match sps.vui.colour.map(|c| c[2]) {
            Some(1) => Matrix::Bt709,
            Some(5) | Some(6) => Matrix::Bt601,
            Some(9) => Matrix::Bt2020,
            _ if rect.3 >= 720 => Matrix::Bt709,
            _ => Matrix::Bt601,
        });
        let range = opts.range.unwrap_or(if sps.vui.full_range {
            Range::Full
        } else {
            Range::Limited
        });
        Ok(H264Decoder {
            file,
            track,
            seq,
            dec,
            generation: u64::MAX,
            rect,
            matrix,
            range,
            every: u64::from(opts.every.max(1)),
            first: opts.first,
            planes: HashMap::new(),
            ready: VecDeque::new(),
            next_sample: 0,
            shown: 0,
            flushed: false,
        })
    }

    /// The frame shown, (width, height).
    pub fn size(&self) -> (u32, u32) {
        (self.rect.2, self.rect.3)
    }

    /// Samples (frames) in the file.
    pub fn frames(&self) -> usize {
        self.track.samples.len()
    }

    /// Frames a second, from the samples' times.
    pub fn fps(&self) -> f64 {
        let s = &self.track.samples;
        match (s.first(), s.last()) {
            (Some(a), Some(b)) if s.len() > 1 && b.dts > a.dts => {
                (s.len() - 1) as f64 * f64::from(self.track.timescale) / (b.dts - a.dts) as f64
            }
            _ => 0.0,
        }
    }

    pub fn matrix(&self) -> Matrix {
        self.matrix
    }

    pub fn range(&self) -> Range {
        self.range
    }

    /// The next frame converted (every `every`-th in display order), or
    /// None at the end.
    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        let Some(p) = self.next_planes()? else {
            return Ok(None);
        };
        let (w, h) = (self.rect.2 as usize, self.rect.3 as usize);
        let rgb = yuv420_to_rgb(
            &p.luma,
            &p.chroma,
            w,
            h,
            Format::Nv12,
            self.matrix,
            self.range,
        )?;
        Ok(Some(Frame {
            rgb,
            seconds: p.seconds,
            index: p.index,
        }))
    }

    /// The next frame as decoded, before RGB: its NV12 planes as int32
    /// words (luma w * h samples, chroma w * h / 2 with U and V interleaved).
    pub fn next_planes(&mut self) -> Result<Option<Planes>> {
        loop {
            if let Some(id) = self.ready.pop_front() {
                let (luma, chroma) = self.planes.remove(&id).expect("a decoded frame's planes");
                let index = self.shown;
                self.shown += 1;
                if index < self.first || !(index - self.first).is_multiple_of(self.every) {
                    continue;
                }
                let seconds = self.track.seconds(&self.track.samples[id as usize]);
                return Ok(Some(Planes {
                    luma,
                    chroma,
                    seconds,
                    index,
                }));
            }
            if self.next_sample < self.track.samples.len() {
                let i = self.next_sample;
                self.next_sample += 1;
                let data = mp4::read(&mut self.file, &self.track.samples[i])?;
                let (dec, generation, rect) = (&self.dec, &mut self.generation, self.rect);
                let mut got = None;
                let out = self.seq.step(&data, i as u64, |step| {
                    got = Some(decode_step(dec, generation, rect, step)?);
                    Ok(())
                })?;
                if let Some(planes) = got {
                    self.planes.insert(i as u64, planes);
                }
                self.ready.extend(out);
            } else if !self.flushed {
                self.flushed = true;
                self.ready.extend(self.seq.flush());
            } else {
                return Ok(None);
            }
        }
    }
}
