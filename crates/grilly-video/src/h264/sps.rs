//! The sequence parameter set (H.264 7.3.2.1.1), with the scaling lists and
//! the VUI fields a decoder uses (E.1.1): colour, range and reordering.

use super::bits::Bits;
use grilly_core::{Error, Result};

/// Scaling lists as transmitted (in scan order), with their flags: bit i of
/// `present` is `*_scaling_list_present_flag[i]`, bit i of `use_default` is
/// `UseDefaultScalingMatrixFlag[i]` (lists 0-5 are 4x4, 6-11 are 8x8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalingLists {
    pub present: u16,
    pub use_default: u16,
    pub list4x4: [[u8; 16]; 6],
    pub list8x8: [[u8; 64]; 6],
}

impl Default for ScalingLists {
    fn default() -> Self {
        ScalingLists {
            present: 0,
            use_default: 0,
            list4x4: [[0; 16]; 6],
            list8x8: [[0; 64]; 6],
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sps {
    pub profile_idc: u8,
    pub constraint_flags: u8, // constraint_set0_flag in bit 7 .. set5 in bit 2
    pub level_idc: u8,
    pub id: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane: bool,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub qpprime_y_zero_transform_bypass: bool,
    pub scaling: Option<ScalingLists>,
    pub log2_max_frame_num: u8,
    pub poc_type: u8,
    pub log2_max_poc_lsb: u8,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_allowed: bool,
    pub width_mbs: u32,
    pub height_map_units: u32,
    pub frame_mbs_only: bool,
    pub mb_adaptive_frame_field: bool,
    pub direct_8x8_inference: bool,
    /// left, right, top, bottom, in crop units (frame_crop_*_offset)
    pub crop: Option<[u32; 4]>,
    pub vui: Vui,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vui {
    pub present: bool,
    pub full_range: bool,
    /// colour_primaries, transfer_characteristics, matrix_coefficients
    pub colour: Option<[u8; 3]>,
    /// max_num_reorder_frames, max_dec_frame_buffering
    pub reorder: Option<(u32, u32)>,
}

impl Sps {
    /// The decoded frame in samples, before cropping.
    pub fn coded_size(&self) -> (u32, u32) {
        let h = (2 - u32::from(self.frame_mbs_only)) * self.height_map_units * 16;
        (self.width_mbs * 16, h)
    }

    /// (left, top, width, height) of the picture to show (7.4.2.1.1).
    pub fn display_rect(&self) -> (u32, u32, u32, u32) {
        let (w, h) = self.coded_size();
        let Some([l, r, t, b]) = self.crop else {
            return (0, 0, w, h);
        };
        let (sub_w, sub_h) = if self.chroma_format_idc == 0 {
            (1, 1)
        } else {
            (2, 2)
        };
        let (ux, uy) = (sub_w, sub_h * (2 - u32::from(self.frame_mbs_only)));
        (
            l * ux,
            t * uy,
            w.saturating_sub((l + r) * ux),
            h.saturating_sub((t + b) * uy),
        )
    }

    /// MaxFrameNum.
    pub fn max_frame_num(&self) -> u32 {
        1 << self.log2_max_frame_num
    }

    /// MaxDpbFrames for this level and size (A.3.1 item h, Table A-1).
    pub fn max_dpb_frames(&self) -> u32 {
        let level = if self.level_idc == 11
            && self.constraint_flags & 0x10 != 0
            && self.profile_idc == 66
        {
            9 // level 1b
        } else {
            self.level_idc
        };
        let max_dpb_mbs: u32 = match level {
            9 | 10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320, // 6.x
        };
        let (w, h) = self.coded_size();
        let frame_mbs = (w / 16) * (h / 16);
        (max_dpb_mbs / frame_mbs.max(1))
            .clamp(1, 16)
            .max(u32::from(self.max_num_ref_frames))
    }

    /// How many frames may wait for output in decode order before the
    /// earliest must be shown: the VUI's max_num_reorder_frames, else the
    /// DPB size (C.4.5.3), which is always safe.
    pub fn reorder_depth(&self) -> u32 {
        match self.vui.reorder {
            Some((reorder, _)) => reorder,
            None if self.profile_idc == 66 => 0, // baseline has no B slices
            None => self.max_dpb_frames(),
        }
    }

    /// Refuse what this decoder does not take, by name.
    pub fn check_supported(&self) -> Result<()> {
        let refuse = |why: String| Err(Error::Invalid(format!("h264: {why}")));
        if !matches!(self.profile_idc, 66 | 77 | 100) {
            return refuse(format!(
                "profile_idc {} is not Baseline (66), Main (77) or High (100)",
                self.profile_idc
            ));
        }
        if self.chroma_format_idc != 1 || self.separate_colour_plane {
            return refuse(format!(
                "chroma_format_idc {} is not 4:2:0",
                self.chroma_format_idc
            ));
        }
        if self.bit_depth_luma != 8 || self.bit_depth_chroma != 8 {
            return refuse(format!("{}-bit video is not 8-bit", self.bit_depth_luma));
        }
        if self.mb_adaptive_frame_field {
            return refuse("MBAFF (interlaced) streams are out of scope".into());
        }
        Ok(())
    }
}

fn scaling_list(b: &mut Bits, out: &mut [u8]) -> Result<bool> {
    // 7.3.2.1.1.1; returns useDefaultScalingMatrixFlag
    let (mut last, mut next) = (8i32, 8i32);
    let mut use_default = false;
    for (j, o) in out.iter_mut().enumerate() {
        if next != 0 {
            let delta = b.se()?;
            next = (last + delta + 256).rem_euclid(256);
            use_default = j == 0 && next == 0;
        }
        let v = if next == 0 { last } else { next };
        *o = v as u8;
        last = v;
    }
    Ok(use_default)
}

/// Read scaling lists into `s` for `count` lists (6 4x4, then 8x8).
pub(crate) fn read_scaling(b: &mut Bits, count: usize) -> Result<ScalingLists> {
    let mut s = ScalingLists::default();
    for i in 0..count {
        if !b.flag()? {
            continue;
        }
        s.present |= 1 << i;
        let def = if i < 6 {
            scaling_list(b, &mut s.list4x4[i])?
        } else {
            scaling_list(b, &mut s.list8x8[i - 6])?
        };
        if def {
            s.use_default |= 1 << i;
        }
    }
    // absent lists stay zero: the fall-back rules (Table 7-2) are the
    // decoder's, read from `present` and `use_default`
    Ok(s)
}

fn hrd(b: &mut Bits) -> Result<()> {
    let cpb_cnt = b.ue_max(31, "cpb_cnt_minus1")? + 1;
    b.skip(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..cpb_cnt {
        b.ue()?;
        b.ue()?;
        b.skip(1)?;
    }
    b.skip(20) // the four delay and offset lengths
}

fn vui(b: &mut Bits) -> Result<Vui> {
    let mut v = Vui {
        present: true,
        ..Vui::default()
    };
    if b.flag()? && b.u(8)? == 255 {
        b.skip(32)?; // aspect_ratio_idc is Extended_SAR: sar_width, sar_height
    }
    if b.flag()? {
        b.skip(1)?; // overscan_appropriate_flag
    }
    if b.flag()? {
        b.skip(3)?; // video_format
        v.full_range = b.flag()?;
        if b.flag()? {
            v.colour = Some([b.u(8)? as u8, b.u(8)? as u8, b.u(8)? as u8]);
        }
    }
    if b.flag()? {
        b.ue()?;
        b.ue()?; // chroma sample locations
    }
    if b.flag()? {
        b.skip(65)?; // num_units_in_tick, time_scale, fixed_frame_rate_flag
    }
    let nal_hrd = b.flag()?;
    if nal_hrd {
        hrd(b)?;
    }
    let vcl_hrd = b.flag()?;
    if vcl_hrd {
        hrd(b)?;
    }
    if nal_hrd || vcl_hrd {
        b.skip(1)?; // low_delay_hrd_flag
    }
    b.skip(1)?; // pic_struct_present_flag
    if b.flag()? {
        b.skip(1)?; // motion_vectors_over_pic_boundaries_flag
        for _ in 0..4 {
            b.ue()?;
        }
        let reorder = b.ue()?;
        let buffering = b.ue()?;
        v.reorder = Some((reorder, buffering));
    }
    Ok(v)
}

/// Parse an SPS RBSP (the NAL payload after its header byte, emulation
/// prevention removed).
pub fn parse(rbsp: &[u8]) -> Result<Sps> {
    let mut b = Bits::new(rbsp);
    let mut s = Sps {
        profile_idc: b.u(8)? as u8,
        constraint_flags: b.u(8)? as u8,
        level_idc: b.u(8)? as u8,
        id: b.ue_max(31, "seq_parameter_set_id")? as u8,
        chroma_format_idc: 1,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        ..Sps::default()
    };
    if matches!(
        s.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        s.chroma_format_idc = b.ue_max(3, "chroma_format_idc")? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane = b.flag()?;
        }
        s.bit_depth_luma = b.ue_max(6, "bit_depth_luma_minus8")? as u8 + 8;
        s.bit_depth_chroma = b.ue_max(6, "bit_depth_chroma_minus8")? as u8 + 8;
        s.qpprime_y_zero_transform_bypass = b.flag()?;
        if b.flag()? {
            let count = if s.chroma_format_idc != 3 { 8 } else { 12 };
            s.scaling = Some(read_scaling(&mut b, count)?);
        }
    }
    s.log2_max_frame_num = b.ue_max(12, "log2_max_frame_num_minus4")? as u8 + 4;
    s.poc_type = b.ue_max(2, "pic_order_cnt_type")? as u8;
    match s.poc_type {
        0 => s.log2_max_poc_lsb = b.ue_max(12, "log2_max_pic_order_cnt_lsb_minus4")? as u8 + 4,
        1 => {
            s.delta_pic_order_always_zero = b.flag()?;
            s.offset_for_non_ref_pic = b.se()?;
            s.offset_for_top_to_bottom_field = b.se()?;
            let n = b.ue_max(255, "num_ref_frames_in_pic_order_cnt_cycle")?;
            s.offset_for_ref_frame = (0..n).map(|_| b.se()).collect::<Result<_>>()?;
        }
        _ => {}
    }
    s.max_num_ref_frames = b.ue_max(16, "max_num_ref_frames")? as u8;
    s.gaps_in_frame_num_allowed = b.flag()?;
    s.width_mbs = b.ue()? + 1;
    s.height_map_units = b.ue()? + 1;
    s.frame_mbs_only = b.flag()?;
    if !s.frame_mbs_only {
        s.mb_adaptive_frame_field = b.flag()?;
    }
    s.direct_8x8_inference = b.flag()?;
    if b.flag()? {
        s.crop = Some([b.ue()?, b.ue()?, b.ue()?, b.ue()?]);
    }
    if b.flag()? {
        s.vui = vui(&mut b)?;
    }
    Ok(s)
}
