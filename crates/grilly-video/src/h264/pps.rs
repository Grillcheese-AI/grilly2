//! The picture parameter set (H.264 7.3.2.2).

use super::bits::Bits;
use super::sps::{read_scaling, ScalingLists};
use grilly_core::{Error, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pps {
    pub id: u8,
    pub sps_id: u8,
    pub entropy_coding_mode: bool,
    pub bottom_field_pic_order_in_frame_present: bool,
    pub num_ref_idx_l0_default_active: u8,
    pub num_ref_idx_l1_default_active: u8,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub deblocking_filter_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8_mode: bool,
    pub scaling: Option<ScalingLists>,
    pub second_chroma_qp_index_offset: i8,
}

/// Parse a PPS RBSP. `chroma_format_idc` is its SPS's (it decides how many
/// 8x8 scaling lists follow); a PPS whose SPS is unknown cannot be read.
pub fn parse(rbsp: &[u8], chroma_format_idc_of: impl Fn(u8) -> Option<u8>) -> Result<Pps> {
    let mut b = Bits::new(rbsp);
    let id = b.ue_max(255, "pic_parameter_set_id")? as u8;
    let sps_id = b.ue_max(31, "seq_parameter_set_id")? as u8;
    let chroma = chroma_format_idc_of(sps_id).ok_or_else(|| {
        Error::Invalid(format!(
            "h264: PPS {id} names SPS {sps_id}, which has not been seen"
        ))
    })?;
    let mut p = Pps {
        id,
        sps_id,
        entropy_coding_mode: b.flag()?,
        bottom_field_pic_order_in_frame_present: b.flag()?,
        ..Pps::default()
    };
    let slice_groups = b.ue()? + 1;
    if slice_groups > 1 {
        return Err(Error::Invalid(format!(
            "h264: PPS {id} has {slice_groups} slice groups (FMO), which this decoder does not take"
        )));
    }
    p.num_ref_idx_l0_default_active =
        b.ue_max(31, "num_ref_idx_l0_default_active_minus1")? as u8 + 1;
    p.num_ref_idx_l1_default_active =
        b.ue_max(31, "num_ref_idx_l1_default_active_minus1")? as u8 + 1;
    p.weighted_pred = b.flag()?;
    p.weighted_bipred_idc = b.u(2)? as u8;
    p.pic_init_qp_minus26 = b.se()?.clamp(-128, 127) as i8;
    p.pic_init_qs_minus26 = b.se()?.clamp(-128, 127) as i8;
    p.chroma_qp_index_offset = b.se()?.clamp(-12, 12) as i8;
    p.deblocking_filter_control_present = b.flag()?;
    p.constrained_intra_pred = b.flag()?;
    p.redundant_pic_cnt_present = b.flag()?;
    p.second_chroma_qp_index_offset = p.chroma_qp_index_offset;
    if b.more_rbsp_data() {
        p.transform_8x8_mode = b.flag()?;
        if b.flag()? {
            let eights = if p.transform_8x8_mode {
                if chroma != 3 {
                    2
                } else {
                    6
                }
            } else {
                0
            };
            p.scaling = Some(read_scaling(&mut b, 6 + eights)?);
        }
        p.second_chroma_qp_index_offset = b.se()?.clamp(-12, 12) as i8;
    }
    Ok(p)
}
