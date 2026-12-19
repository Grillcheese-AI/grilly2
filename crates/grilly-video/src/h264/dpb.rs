//! Picture order counts (H.264 8.2.1), reference marking (8.2.5) and the
//! decoded picture buffer's slots, for progressive frames; and the output
//! order (C.4.5.3's bumping, by picture order count).

use super::slice::{Mmco, SliceHeader};
use super::sps::Sps;
use grilly_core::{Error, Result};

/// A frame held for reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefFrame {
    /// The DPB slot holding its samples; None for a frame inferred from a
    /// gap in frame_num (8.2.5.2), which has none.
    pub slot: Option<u8>,
    pub frame_num: u32,
    /// TopFieldOrderCnt, BottomFieldOrderCnt
    pub poc: [i32; 2],
    /// LongTermFrameIdx, when long-term
    pub long_term: Option<u32>,
}

/// What decoding one picture needs to know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// The slot it is decoded into.
    pub slot: u8,
    pub frame_num: u32,
    pub poc: [i32; 2],
    pub reference: bool,
    /// The frames it may predict from (each with a slot).
    pub refs: Vec<RefFrame>,
}

impl Picture {
    /// PicOrderCnt of the frame, the order it is shown in.
    pub fn order(&self) -> i32 {
        self.poc[0].min(self.poc[1])
    }
}

#[derive(Default)]
pub struct Dpb {
    slots: u8,
    refs: Vec<RefFrame>,
    max_long_idx: Option<u32>,
    prev_msb: i32,
    prev_lsb: i32,
    prev_frame_num_offset: i64,
    prev_frame_num: u32,
    prev_ref_frame_num: u32,
    /// frames inferred from gaps in frame_num, for the record
    pub gap_frames: u64,
}

impl Dpb {
    /// A buffer of `slots` slots (the session's maxDpbSlots).
    pub fn new(slots: u8) -> Self {
        Dpb {
            slots,
            ..Dpb::default()
        }
    }

    pub fn references(&self) -> &[RefFrame] {
        &self.refs
    }

    fn frame_num_offset(&self, sps: &Sps, idr: bool, frame_num: u32) -> i64 {
        if idr {
            0
        } else if self.prev_frame_num > frame_num {
            self.prev_frame_num_offset + i64::from(sps.max_frame_num())
        } else {
            self.prev_frame_num_offset
        }
    }

    fn poc(&mut self, sps: &Sps, h: &SliceHeader) -> [i32; 2] {
        match sps.poc_type {
            0 => {
                let (lsb, max) = (h.poc_lsb as i32, 1i32 << sps.log2_max_poc_lsb);
                if h.idr {
                    self.prev_msb = 0;
                    self.prev_lsb = 0;
                }
                let msb = if lsb < self.prev_lsb && self.prev_lsb - lsb >= max / 2 {
                    self.prev_msb + max
                } else if lsb > self.prev_lsb && lsb - self.prev_lsb > max / 2 {
                    self.prev_msb - max
                } else {
                    self.prev_msb
                };
                if h.nal_ref_idc != 0 {
                    self.prev_msb = msb; // replaced below if this picture has MMCO 5
                    self.prev_lsb = lsb;
                }
                let top = msb + lsb;
                [top, top + h.delta_poc_bottom]
            }
            1 => {
                let offset = self.frame_num_offset(sps, h.idr, h.frame_num);
                let n = sps.offset_for_ref_frame.len() as i64;
                let mut abs = if n != 0 {
                    offset + i64::from(h.frame_num)
                } else {
                    0
                };
                if h.nal_ref_idc == 0 && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0i64;
                if abs > 0 {
                    let per_cycle: i64 =
                        sps.offset_for_ref_frame.iter().map(|&v| i64::from(v)).sum();
                    let (cycle, within) = ((abs - 1) / n, (abs - 1) % n);
                    expected = cycle * per_cycle
                        + sps.offset_for_ref_frame[..=within as usize]
                            .iter()
                            .map(|&v| i64::from(v))
                            .sum::<i64>();
                }
                if h.nal_ref_idc == 0 {
                    expected += i64::from(sps.offset_for_non_ref_pic);
                }
                self.prev_frame_num_offset = offset;
                let top = (expected + i64::from(h.delta_poc[0])) as i32;
                [
                    top,
                    top + sps.offset_for_top_to_bottom_field + h.delta_poc[1],
                ]
            }
            _ => {
                let offset = self.frame_num_offset(sps, h.idr, h.frame_num);
                let t = if h.idr {
                    0
                } else if h.nal_ref_idc == 0 {
                    2 * (offset + i64::from(h.frame_num)) - 1
                } else {
                    2 * (offset + i64::from(h.frame_num))
                };
                self.prev_frame_num_offset = offset;
                [t as i32, t as i32]
            }
        }
    }

    fn wrap(&self, sps: &Sps, frame_num: u32, current: u32) -> i64 {
        if frame_num > current {
            i64::from(frame_num) - i64::from(sps.max_frame_num())
        } else {
            i64::from(frame_num)
        }
    }

    /// 8.2.5.3: drop the short-term frame with the smallest FrameNumWrap
    /// when the references are full.
    fn sliding_window(&mut self, sps: &Sps, current: u32) {
        let limit = usize::from(sps.max_num_ref_frames.max(1));
        while self.refs.len() >= limit {
            let oldest = self
                .refs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.long_term.is_none())
                .min_by_key(|(_, r)| self.wrap(sps, r.frame_num, current))
                .map(|(i, _)| i);
            match oldest {
                Some(i) => {
                    self.refs.remove(i);
                }
                None => break,
            }
        }
    }

    /// 8.2.5.2: frames inferred for the frame_num values skipped.
    fn fill_gap(&mut self, sps: &Sps, h: &SliceHeader) {
        let max = sps.max_frame_num();
        let mut unused = (self.prev_ref_frame_num + 1) % max;
        while unused != h.frame_num && self.gap_frames < u64::from(max) * 4 {
            self.sliding_window(sps, unused);
            let offset = self.frame_num_offset(sps, false, unused);
            self.prev_frame_num_offset = offset;
            self.prev_frame_num = unused;
            self.refs.push(RefFrame {
                slot: None,
                frame_num: unused,
                poc: [0, 0],
                long_term: None,
            });
            self.prev_ref_frame_num = unused;
            self.gap_frames += 1;
            unused = (unused + 1) % max;
        }
    }

    /// Start a picture from its first slice: its order count, the slot it
    /// is decoded into and the frames it may refer to.
    pub fn begin(&mut self, sps: &Sps, h: &SliceHeader) -> Result<Picture> {
        if h.idr {
            self.refs.clear();
            self.prev_ref_frame_num = 0;
            self.prev_frame_num = 0;
        } else if h.frame_num != self.prev_ref_frame_num
            && h.frame_num != (self.prev_ref_frame_num + 1) % sps.max_frame_num()
        {
            self.fill_gap(sps, h);
        }
        let poc = self.poc(sps, h);
        let taken: Vec<u8> = self.refs.iter().filter_map(|r| r.slot).collect();
        let slot = (0..self.slots)
            .find(|s| !taken.contains(s))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "h264: no free DPB slot of {} ({} references held)",
                    self.slots,
                    self.refs.len()
                ))
            })?;
        Ok(Picture {
            slot,
            frame_num: h.frame_num,
            poc,
            reference: h.nal_ref_idc != 0,
            refs: self
                .refs
                .iter()
                .copied()
                .filter(|r| r.slot.is_some())
                .collect(),
        })
    }

    /// Mark references once the picture is decoded (8.2.5.1). Returns the
    /// picture's order count, which MMCO 5 rewrites (8.2.1).
    pub fn finish(&mut self, sps: &Sps, h: &SliceHeader, pic: &mut Picture) {
        let mmco5 = h.has_mmco5();
        if !pic.reference {
            self.prev_frame_num = h.frame_num;
            return;
        }
        let mut long_term = None;
        if h.idr {
            self.refs.clear();
            if h.marking.long_term_reference {
                long_term = Some(0);
                self.max_long_idx = Some(0);
            } else {
                self.max_long_idx = None;
            }
        } else if let Some(ops) = &h.marking.adaptive {
            let current = i64::from(h.frame_num);
            for op in ops {
                match *op {
                    Mmco::ForgetShort(d) => {
                        let x = current - i64::from(d);
                        let found = self.refs.iter().position(|r| {
                            r.long_term.is_none() && self.wrap(sps, r.frame_num, h.frame_num) == x
                        });
                        if let Some(i) = found {
                            self.refs.remove(i);
                        }
                    }
                    Mmco::ForgetLong(n) => self.refs.retain(|r| r.long_term != Some(n)),
                    Mmco::ShortToLong(d, idx) => {
                        let x = current - i64::from(d);
                        self.refs.retain(|r| r.long_term != Some(idx));
                        let found = self.refs.iter().position(|r| {
                            r.long_term.is_none() && self.wrap(sps, r.frame_num, h.frame_num) == x
                        });
                        if let Some(i) = found {
                            self.refs[i].long_term = Some(idx);
                        }
                    }
                    Mmco::MaxLong(v) => {
                        self.max_long_idx = v.checked_sub(1);
                        let max = self.max_long_idx;
                        self.refs.retain(|r| match (r.long_term, max) {
                            (Some(i), Some(m)) => i <= m,
                            (Some(_), None) => false,
                            _ => true,
                        });
                    }
                    Mmco::ForgetAll => {
                        self.refs.clear();
                        self.max_long_idx = None;
                    }
                    Mmco::CurrentToLong(idx) => {
                        self.refs.retain(|r| r.long_term != Some(idx));
                        long_term = Some(idx);
                    }
                }
            }
        } else {
            self.sliding_window(sps, h.frame_num);
        }
        let mut frame_num = h.frame_num;
        if mmco5 {
            let t = pic.poc[0].min(pic.poc[1]);
            pic.poc = [pic.poc[0] - t, pic.poc[1] - t];
            frame_num = 0;
            self.prev_msb = 0;
            self.prev_lsb = pic.poc[0];
            self.prev_frame_num_offset = 0;
        }
        // a stream that holds more than it may: the oldest short-term goes
        if long_term.is_none() {
            self.sliding_window(sps, frame_num);
        }
        self.refs.push(RefFrame {
            slot: Some(pic.slot),
            frame_num,
            poc: pic.poc,
            long_term,
        });
        self.prev_ref_frame_num = frame_num;
        self.prev_frame_num = frame_num;
    }
}

/// Frames in decode order in, frames in display order out (C.4.5.3): a
/// frame is shown once more than `depth` frames wait, the lowest order
/// count first; an IDR or MMCO 5 shows everything waiting first.
pub struct Reorder<T> {
    depth: usize,
    waiting: Vec<(i32, u64, T)>,
    count: u64,
}

impl<T> Reorder<T> {
    pub fn new(depth: u32) -> Self {
        Reorder {
            depth: depth as usize,
            waiting: Vec::new(),
            count: 0,
        }
    }

    fn pop(&mut self) -> Option<T> {
        let i = (0..self.waiting.len()).min_by_key(|&i| (self.waiting[i].0, self.waiting[i].1))?;
        Some(self.waiting.remove(i).2)
    }

    /// Add a decoded frame; returns the frames now due, in display order.
    pub fn push(&mut self, order: i32, frame: T, flush_first: bool) -> Vec<T> {
        let mut out = Vec::new();
        if flush_first {
            out.extend(self.flush());
        }
        self.waiting.push((order, self.count, frame));
        self.count += 1;
        while self.waiting.len() > self.depth {
            out.extend(self.pop());
        }
        out
    }

    /// Everything still waiting, in display order.
    pub fn flush(&mut self) -> Vec<T> {
        let mut out = Vec::new();
        while let Some(f) = self.pop() {
            out.push(f);
        }
        out
    }
}
