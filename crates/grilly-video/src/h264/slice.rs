//! The slice header (H.264 7.3.3), read as far as the reference marking:
//! what decides picture order and the decoded picture buffer. The rest
//! (QP, deblocking, CABAC init) is read by the card's decoder itself.

use super::bits::Bits;
use super::pps::Pps;
use super::sps::Sps;
use grilly_core::{Error, Result};

/// slice_type % 5
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceKind {
    P,
    B,
    I,
}

/// One memory_management_control_operation (7.4.3.3), frames only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mmco {
    /// 1: a short-term frame, by difference_of_pic_nums_minus1 + 1, unused
    ForgetShort(u32),
    /// 2: a long-term frame, by LongTermPicNum, unused
    ForgetLong(u32),
    /// 3: a short-term frame (difference + 1) made long-term with an index
    ShortToLong(u32, u32),
    /// 4: MaxLongTermFrameIdx = value - 1 (0: none)
    MaxLong(u32),
    /// 5: every reference unused, frame_num and POC start again
    ForgetAll,
    /// 6: the current frame long-term with an index
    CurrentToLong(u32),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Marking {
    pub no_output_of_prior_pics: bool,
    pub long_term_reference: bool,
    /// None: the sliding window (adaptive_ref_pic_marking_mode_flag = 0)
    pub adaptive: Option<Vec<Mmco>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceHeader {
    pub first_mb: u32,
    pub kind: SliceKind,
    pub pps_id: u8,
    pub frame_num: u32,
    pub idr: bool,
    pub nal_ref_idc: u8,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    pub marking: Marking,
}

impl SliceHeader {
    pub fn has_mmco5(&self) -> bool {
        matches!(&self.marking.adaptive, Some(ops) if ops.contains(&Mmco::ForgetAll))
    }
}

fn skip_list_modification(b: &mut Bits) -> Result<()> {
    if b.flag()? {
        loop {
            match b.ue()? {
                0..=2 => {
                    b.ue()?;
                }
                3 => break,
                v => {
                    return Err(Error::Invalid(format!(
                        "h264: modification_of_pic_nums_idc {v}"
                    )))
                }
            }
        }
    }
    Ok(())
}

fn skip_weights(b: &mut Bits, count: u32, chroma: bool) -> Result<()> {
    for _ in 0..count {
        if b.flag()? {
            b.se()?;
            b.se()?;
        }
        if chroma && b.flag()? {
            for _ in 0..4 {
                b.se()?;
            }
        }
    }
    Ok(())
}

/// Parse a slice header from its NAL unit's RBSP. `nal_unit_type` is 1 or 5.
pub fn parse<'a>(
    rbsp: &[u8],
    nal_unit_type: u8,
    nal_ref_idc: u8,
    pps_of: impl Fn(u8) -> Option<&'a Pps>,
    sps_of: impl Fn(u8) -> Option<&'a Sps>,
) -> Result<SliceHeader> {
    let mut b = Bits::new(rbsp);
    let first_mb = b.ue()?;
    let slice_type = b.ue_max(9, "slice_type")?;
    let kind = match slice_type % 5 {
        0 => SliceKind::P,
        1 => SliceKind::B,
        2 => SliceKind::I,
        _ => {
            return Err(Error::Invalid(
                "h264: SP and SI slices (the Extended profile) are not taken".into(),
            ))
        }
    };
    let pps_id = b.ue_max(255, "pic_parameter_set_id")? as u8;
    let pps = pps_of(pps_id)
        .ok_or_else(|| Error::Invalid(format!("h264: a slice names PPS {pps_id}, not seen")))?;
    let sps = sps_of(pps.sps_id).ok_or_else(|| {
        Error::Invalid(format!(
            "h264: PPS {pps_id} names SPS {}, not seen",
            pps.sps_id
        ))
    })?;
    if sps.separate_colour_plane {
        b.skip(2)?;
    }
    let idr = nal_unit_type == 5;
    let mut h = SliceHeader {
        first_mb,
        kind,
        pps_id,
        frame_num: b.u(u32::from(sps.log2_max_frame_num))?,
        idr,
        nal_ref_idc,
        idr_pic_id: 0,
        poc_lsb: 0,
        delta_poc_bottom: 0,
        delta_poc: [0, 0],
        marking: Marking::default(),
    };
    if !sps.frame_mbs_only && b.flag()? {
        return Err(Error::Invalid(
            "h264: field pictures (interlaced) are out of scope".into(),
        ));
    }
    if idr {
        h.idr_pic_id = b.ue_max(65535, "idr_pic_id")?;
    }
    if sps.poc_type == 0 {
        h.poc_lsb = b.u(u32::from(sps.log2_max_poc_lsb))?;
        if pps.bottom_field_pic_order_in_frame_present {
            h.delta_poc_bottom = b.se()?;
        }
    }
    if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        h.delta_poc[0] = b.se()?;
        if pps.bottom_field_pic_order_in_frame_present {
            h.delta_poc[1] = b.se()?;
        }
    }
    if pps.redundant_pic_cnt_present && b.ue()? > 0 {
        return Err(Error::Invalid(
            "h264: redundant pictures are not taken".into(),
        ));
    }
    if kind == SliceKind::B {
        b.skip(1)?; // direct_spatial_mv_pred_flag
    }
    let (mut l0, mut l1) = (
        u32::from(pps.num_ref_idx_l0_default_active),
        u32::from(pps.num_ref_idx_l1_default_active),
    );
    if kind != SliceKind::I && b.flag()? {
        l0 = b.ue_max(31, "num_ref_idx_l0_active_minus1")? + 1;
        if kind == SliceKind::B {
            l1 = b.ue_max(31, "num_ref_idx_l1_active_minus1")? + 1;
        }
    }
    if kind != SliceKind::I {
        skip_list_modification(&mut b)?;
        if kind == SliceKind::B {
            skip_list_modification(&mut b)?;
        }
    }
    if (pps.weighted_pred && kind == SliceKind::P)
        || (pps.weighted_bipred_idc == 1 && kind == SliceKind::B)
    {
        b.ue()?; // luma_log2_weight_denom
        let chroma = sps.chroma_format_idc != 0;
        if chroma {
            b.ue()?;
        }
        skip_weights(&mut b, l0, chroma)?;
        if kind == SliceKind::B {
            skip_weights(&mut b, l1, chroma)?;
        }
    }
    if nal_ref_idc != 0 {
        if idr {
            h.marking.no_output_of_prior_pics = b.flag()?;
            h.marking.long_term_reference = b.flag()?;
        } else if b.flag()? {
            let mut ops = Vec::new();
            loop {
                let op = match b.ue()? {
                    0 => break,
                    1 => Mmco::ForgetShort(b.ue()? + 1),
                    2 => Mmco::ForgetLong(b.ue()?),
                    3 => {
                        let d = b.ue()? + 1;
                        Mmco::ShortToLong(d, b.ue()?)
                    }
                    4 => Mmco::MaxLong(b.ue()?),
                    5 => Mmco::ForgetAll,
                    6 => Mmco::CurrentToLong(b.ue()?),
                    v => {
                        return Err(Error::Invalid(format!(
                            "h264: memory_management_control_operation {v}"
                        )))
                    }
                };
                ops.push(op);
                if ops.len() > 66 {
                    return Err(Error::Invalid("h264: an endless list of MMCOs".into()));
                }
            }
            h.marking.adaptive = Some(ops);
        }
    }
    Ok(h)
}
