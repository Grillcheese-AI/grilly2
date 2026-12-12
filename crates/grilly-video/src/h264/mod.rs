//! H.264 on the host, as far as a hardware decoder needs it: NAL units,
//! parameter sets, slice headers, picture order and the decoded picture
//! buffer. The card decodes the slices themselves.
//!
//! Scope: Baseline, Main and High; 8-bit 4:2:0; progressive frames. A
//! stream outside it is refused with its reason.

pub mod bits;
pub mod dpb;
pub mod pps;
pub mod slice;
pub mod sps;

use crate::mp4::{nal_units, Avcc};
use dpb::{Dpb, Picture, Reorder};
use grilly_core::{Error, Result};
use pps::Pps;
use slice::{SliceHeader, SliceKind};
use sps::Sps;
use std::collections::HashMap;

/// One picture's coded data, ready for a decoder.
#[derive(Clone, Debug)]
pub struct Access {
    pub header: SliceHeader,
    pub sps_id: u8,
    /// every slice NAL unit, each behind a 00 00 01 start code
    pub bitstream: Vec<u8>,
    /// where each slice starts in `bitstream` (at its start code)
    pub slice_offsets: Vec<u32>,
    /// every slice is an I slice
    pub intra: bool,
}

/// The parameter sets seen so far.
#[derive(Default)]
pub struct Params {
    pub sps: HashMap<u8, Sps>,
    pub pps: HashMap<u8, Pps>,
    /// bumped whenever a set arrives with new content
    pub generation: u64,
}

impl Params {
    fn add(&mut self, nal: &[u8]) -> Result<()> {
        let rbsp = bits::rbsp(&nal[1..]);
        match nal[0] & 31 {
            7 => {
                let s = sps::parse(&rbsp)?;
                if self.sps.get(&s.id) != Some(&s) {
                    self.sps.insert(s.id, s);
                    self.generation += 1;
                }
            }
            8 => {
                let p = pps::parse(&rbsp, |id| self.sps.get(&id).map(|s| s.chroma_format_idc))?;
                if self.pps.get(&p.id) != Some(&p) {
                    self.pps.insert(p.id, p);
                    self.generation += 1;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Turns MP4 samples into access units.
pub struct Parser {
    pub params: Params,
    length_size: usize,
}

impl Parser {
    pub fn new(avcc: &Avcc) -> Result<Self> {
        let mut params = Params::default();
        for nal in avcc.sps.iter().chain(&avcc.pps) {
            if !nal.is_empty() {
                params.add(nal)?;
            }
        }
        Ok(Parser {
            params,
            length_size: avcc.length_size,
        })
    }

    /// The access unit in one sample; None if it holds no slice.
    pub fn access(&mut self, sample: &[u8]) -> Result<Option<Access>> {
        let mut acc: Option<Access> = None;
        for nal in nal_units(sample, self.length_size)? {
            let (ref_idc, kind) = ((nal[0] >> 5) & 3, nal[0] & 31);
            match kind {
                7 | 8 => self.params.add(nal)?,
                1 | 5 => {
                    let rbsp = bits::rbsp(&nal[1..]);
                    let p = &self.params;
                    let h = slice::parse(
                        &rbsp,
                        kind,
                        ref_idc,
                        |id| p.pps.get(&id),
                        |id| p.sps.get(&id),
                    )?;
                    let a = acc.get_or_insert_with(|| Access {
                        sps_id: p.pps[&h.pps_id].sps_id,
                        header: h.clone(),
                        bitstream: Vec::with_capacity(sample.len() + 16),
                        slice_offsets: Vec::new(),
                        intra: true,
                    });
                    if h.pps_id != a.header.pps_id || h.frame_num != a.header.frame_num {
                        return Err(Error::Invalid(
                            "h264: one MP4 sample holds slices of two pictures".into(),
                        ));
                    }
                    a.intra &= h.kind == SliceKind::I;
                    a.slice_offsets.push(a.bitstream.len() as u32);
                    a.bitstream.extend_from_slice(&[0, 0, 1]);
                    a.bitstream.extend_from_slice(nal);
                }
                2..=4 => {
                    return Err(Error::Invalid(
                        "h264: data partitioning is not taken".into(),
                    ))
                }
                20 | 21 => {
                    return Err(Error::Invalid(
                        "h264: MVC / SVC streams are not taken".into(),
                    ))
                }
                _ => {} // SEI, AUD, end of sequence, filler
            }
        }
        Ok(acc)
    }
}

/// One step of decoding: the access unit, the picture it makes and the
/// parameter sets in force.
pub struct Step<'a> {
    pub access: &'a Access,
    pub picture: &'a Picture,
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub params: &'a Params,
}

/// Samples in, decode steps out, and the order to show the frames in.
/// The decode itself is the caller's (`decode` in [`Sequencer::step`]).
pub struct Sequencer {
    pub parser: Parser,
    dpb: Dpb,
    reorder: Reorder<u64>,
    size: Option<(u32, u32)>,
    pub slots: u8,
}

impl Sequencer {
    /// `slots`: the DPB slots the decoder has (at least max_num_ref_frames + 1).
    pub fn new(avcc: &Avcc, slots: u8) -> Result<Self> {
        let parser = Parser::new(avcc)?;
        let depth = match parser.params.sps.values().next() {
            Some(s) => {
                s.check_supported()?;
                s.reorder_depth()
            }
            None => 16,
        };
        Ok(Sequencer {
            parser,
            dpb: Dpb::new(slots),
            reorder: Reorder::new(depth),
            size: None,
            slots,
        })
    }

    /// Decode one sample (its frame's id is `id`) through `decode`; returns
    /// the ids of the frames now due to be shown, in display order.
    pub fn step(
        &mut self,
        sample: &[u8],
        id: u64,
        decode: impl FnOnce(&Step) -> Result<()>,
    ) -> Result<Vec<u64>> {
        let Some(acc) = self.parser.access(sample)? else {
            return Ok(Vec::new());
        };
        let p = &self.parser.params;
        let pps = &p.pps[&acc.header.pps_id];
        let sps = p
            .sps
            .get(&acc.sps_id)
            .ok_or_else(|| Error::Invalid("h264: an unknown SPS".into()))?;
        sps.check_supported()?;
        let size = sps.coded_size();
        if *self.size.get_or_insert(size) != size {
            return Err(Error::Invalid(format!(
                "h264: the picture size changes mid-stream ({:?} to {size:?})",
                self.size.unwrap()
            )));
        }
        if usize::from(sps.max_num_ref_frames) + 1 > usize::from(self.slots) {
            return Err(Error::Invalid(format!(
                "h264: {} reference frames need more than the decoder's {} slots",
                sps.max_num_ref_frames, self.slots
            )));
        }
        let mut pic = self.dpb.begin(sps, &acc.header)?;
        decode(&Step {
            access: &acc,
            picture: &pic,
            sps,
            pps,
            params: p,
        })?;
        let sps = sps.clone();
        self.dpb.finish(&sps, &acc.header, &mut pic);
        let flush = acc.header.idr || acc.header.has_mmco5();
        Ok(self.reorder.push(pic.order(), id, flush))
    }

    /// The frames still waiting, in display order.
    pub fn flush(&mut self) -> Vec<u64> {
        self.reorder.flush()
    }

    pub fn gap_frames(&self) -> u64 {
        self.dpb.gap_frames
    }
}
