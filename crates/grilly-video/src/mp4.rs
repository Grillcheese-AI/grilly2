//! A reader for progressive MP4 (ISO/IEC 14496-12 and -15): the first video
//! track's H.264 access units, in decode order, with their times and the
//! parameter sets from `avcC`.
//!
//! What it does not read it refuses by name rather than guess at:
//! fragmented MP4 (`moof`, `mvex`), Matroska and WebM, and any sample
//! entry but `avc1` / `avc3`.

use grilly_core::{Error, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

fn refuse<T>(why: String) -> Result<T> {
    Err(Error::Invalid(format!("mp4: {why}")))
}

/// `avcC` (14496-15 5.3.3.1).
#[derive(Clone, Debug, Default)]
pub struct Avcc {
    /// bytes in each NAL unit's length prefix (1, 2 or 4)
    pub length_size: usize,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub offset: u64,
    pub size: u32,
    /// decode and presentation times, in the track's timescale; the
    /// presentation time has the edit list's start removed
    pub dts: i64,
    pub pts: i64,
    pub sync: bool,
}

#[derive(Clone, Debug)]
pub struct Track {
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub avcc: Avcc,
    pub samples: Vec<Sample>,
}

impl Track {
    /// A sample's presentation time in seconds.
    pub fn seconds(&self, s: &Sample) -> f64 {
        s.pts as f64 / f64::from(self.timescale.max(1))
    }
}

/// One box: its type and its payload's place in the buffer.
struct Boxed<'a> {
    kind: [u8; 4],
    body: &'a [u8],
}

fn boxes(mut data: &[u8]) -> Result<Vec<Boxed<'_>>> {
    let mut out = Vec::new();
    while data.len() >= 8 {
        let size32 = u32::from_be_bytes(data[0..4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = data[4..8].try_into().unwrap();
        let (header, size) = match size32 {
            1 if data.len() >= 16 => (16, u64::from_be_bytes(data[8..16].try_into().unwrap())),
            0 => (8, data.len() as u64),
            n => (8, n),
        };
        if size < header as u64 || size > data.len() as u64 {
            return refuse(format!(
                "box '{}' runs past its parent",
                String::from_utf8_lossy(&kind)
            ));
        }
        out.push(Boxed {
            kind,
            body: &data[header..size as usize],
        });
        data = &data[size as usize..];
    }
    Ok(out)
}

fn find<'a>(list: &'a [Boxed<'a>], kind: &[u8; 4]) -> Option<&'a Boxed<'a>> {
    list.iter().find(|b| &b.kind == kind)
}

fn need<'a>(list: &'a [Boxed<'a>], kind: &[u8; 4], within: &str) -> Result<&'a [u8]> {
    match find(list, kind) {
        Some(b) => Ok(b.body),
        None => refuse(format!(
            "no '{}' in '{within}'",
            String::from_utf8_lossy(kind)
        )),
    }
}

/// A big-endian cursor over a full box's payload.
struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(d: &'a [u8]) -> Self {
        Cur { d, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.d.len() {
            return refuse("a table ends early".into());
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// version and flags of a full box
    fn full(&mut self) -> Result<u8> {
        let v = self.u8()?;
        self.take(3)?;
        Ok(v)
    }
    /// a table's entry count, checked against what is left
    fn count(&mut self, entry: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(entry) > self.d.len() - self.p {
            return refuse("a table claims more entries than it holds".into());
        }
        Ok(n)
    }
}

fn avcc(body: &[u8]) -> Result<Avcc> {
    let mut c = Cur::new(body);
    c.take(4)?; // version, profile, compatibility, level
    let length_size = usize::from(c.u8()? & 3) + 1;
    if length_size == 3 {
        return refuse("avcC: a 3-byte NAL length".into());
    }
    let mut a = Avcc {
        length_size,
        ..Avcc::default()
    };
    for _ in 0..(c.u8()? & 31) {
        let n = usize::from(c.u16()?);
        a.sps.push(c.take(n)?.to_vec());
    }
    for _ in 0..c.u8()? {
        let n = usize::from(c.u16()?);
        a.pps.push(c.take(n)?.to_vec());
    }
    Ok(a)
}

fn codec_name(kind: &[u8; 4]) -> String {
    let what = match kind {
        b"mp4v" => " (MPEG-4 Part 2)",
        b"hvc1" | b"hev1" => " (H.265)",
        b"av01" => " (AV1)",
        b"vp09" => " (VP9)",
        b"encv" => " (encrypted)",
        _ => "",
    };
    format!("'{}'{what}", String::from_utf8_lossy(kind))
}

/// The sample entry: `avc1`/`avc3` with its size and `avcC`.
fn sample_entry(stsd: &[u8]) -> Result<(u32, u32, Avcc)> {
    let mut c = Cur::new(stsd);
    c.full()?;
    if c.u32()? == 0 {
        return refuse("an empty sample description".into());
    }
    let size = c.u32()? as usize;
    let kind: [u8; 4] = c.take(4)?.try_into().unwrap();
    if &kind != b"avc1" && &kind != b"avc3" {
        return refuse(format!(
            "the video is {}, not H.264 ('avc1')",
            codec_name(&kind)
        ));
    }
    let entry = c.take(size.saturating_sub(8))?;
    // VisualSampleEntry: 6 reserved, 2 index, 16 pre-defined, then size
    if entry.len() < 78 {
        return refuse("a short avc1 entry".into());
    }
    let w = u32::from(u16::from_be_bytes([entry[24], entry[25]]));
    let h = u32::from(u16::from_be_bytes([entry[26], entry[27]]));
    let inner = boxes(&entry[78..])?;
    let a = match find(&inner, b"avcC") {
        Some(b) => avcc(b.body)?,
        None if &kind == b"avc3" => Avcc {
            length_size: 4,
            ..Avcc::default()
        },
        None => return refuse("avc1 without avcC".into()),
    };
    Ok((w, h, a))
}

/// The edit list's start (media time of the first real edit), if any.
fn edit_start(trak: &[Boxed]) -> Result<i64> {
    let Some(edts) = find(trak, b"edts") else {
        return Ok(0);
    };
    let inner = boxes(edts.body)?;
    let Some(elst) = find(&inner, b"elst") else {
        return Ok(0);
    };
    let mut c = Cur::new(elst.body);
    let v = c.full()?;
    for _ in 0..c.count(if v == 1 { 20 } else { 12 })? {
        let media = if v == 1 {
            c.u64()?;
            c.u64()? as i64
        } else {
            c.u32()?;
            i64::from(c.u32()? as i32)
        };
        c.u32()?; // rate
        if media >= 0 {
            return Ok(media);
        }
    }
    Ok(0)
}

fn samples(stbl: &[Boxed], shift: i64) -> Result<Vec<Sample>> {
    // sizes
    let mut c = Cur::new(need(stbl, b"stsz", "stbl")?);
    c.full()?;
    let fixed = c.u32()?;
    let n = c.u32()? as usize;
    let sizes: Vec<u32> = if fixed != 0 {
        vec![fixed; n]
    } else {
        if n * 4 > c.d.len() - c.p {
            return refuse("stsz claims more entries than it holds".into());
        }
        (0..n).map(|_| c.u32()).collect::<Result<_>>()?
    };
    // chunk offsets
    let chunks: Vec<u64> = if let Some(b) = find(stbl, b"stco") {
        let mut c = Cur::new(b.body);
        c.full()?;
        (0..c.count(4)?)
            .map(|_| c.u32().map(u64::from))
            .collect::<Result<_>>()?
    } else {
        let mut c = Cur::new(need(stbl, b"co64", "stbl")?);
        c.full()?;
        (0..c.count(8)?).map(|_| c.u64()).collect::<Result<_>>()?
    };
    // samples per chunk
    let mut c = Cur::new(need(stbl, b"stsc", "stbl")?);
    c.full()?;
    let stsc: Vec<(u32, u32)> = (0..c.count(12)?)
        .map(|_| {
            let first = c.u32()?;
            let per = c.u32()?;
            c.u32()?;
            Ok((first, per))
        })
        .collect::<Result<_>>()?;
    let mut offsets = Vec::with_capacity(n);
    for (ci, &base) in chunks.iter().enumerate() {
        let chunk = ci as u32 + 1;
        let per = stsc
            .iter()
            .rev()
            .find(|(f, _)| *f <= chunk)
            .map_or(0, |e| e.1);
        let mut at = base;
        for _ in 0..per {
            if offsets.len() == n {
                break;
            }
            offsets.push(at);
            at += u64::from(sizes[offsets.len() - 1]);
        }
    }
    if offsets.len() != n {
        return refuse(format!(
            "the chunk tables place {} of {n} samples",
            offsets.len()
        ));
    }
    // times
    let mut c = Cur::new(need(stbl, b"stts", "stbl")?);
    c.full()?;
    let mut dts = Vec::with_capacity(n);
    let mut t = 0i64;
    for _ in 0..c.count(8)? {
        let (count, delta) = (c.u32()?, c.u32()?);
        for _ in 0..count {
            dts.push(t);
            t += i64::from(delta);
        }
    }
    dts.resize(n, t);
    let mut cts = vec![0i64; n];
    if let Some(b) = find(stbl, b"ctts") {
        let mut c = Cur::new(b.body);
        let v = c.full()?;
        let mut i = 0usize;
        for _ in 0..c.count(8)? {
            let count = c.u32()?;
            let raw = c.u32()?;
            let off = if v == 0 {
                i64::from(raw)
            } else {
                i64::from(raw as i32)
            };
            for _ in 0..count {
                if i < n {
                    cts[i] = off;
                    i += 1;
                }
            }
        }
    }
    let sync: Option<Vec<u32>> = match find(stbl, b"stss") {
        Some(b) => {
            let mut c = Cur::new(b.body);
            c.full()?;
            Some((0..c.count(4)?).map(|_| c.u32()).collect::<Result<_>>()?)
        }
        None => None,
    };
    Ok((0..n)
        .map(|i| Sample {
            offset: offsets[i],
            size: sizes[i],
            dts: dts[i],
            pts: dts[i] + cts[i] - shift,
            sync: sync
                .as_ref()
                .map_or(true, |s| s.binary_search(&(i as u32 + 1)).is_ok()),
        })
        .collect())
}

/// Open `path` and read its first video track's tables.
pub fn open(path: &Path) -> Result<(File, Track)> {
    let io = |e: std::io::Error| Error::Invalid(format!("mp4: {}: {e}", path.display()));
    let mut f = File::open(path).map_err(io)?;
    let len = f.metadata().map_err(io)?.len();
    let mut head = [0u8; 16];
    let mut moov = None;
    let mut pos = 0u64;
    while pos + 8 <= len {
        f.seek(SeekFrom::Start(pos)).map_err(io)?;
        let got = f.read(&mut head).map_err(io)?;
        if pos == 0 && got >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
            return refuse("Matroska / WebM is not read here; only MP4".into());
        }
        let size32 = u64::from(u32::from_be_bytes(head[0..4].try_into().unwrap()));
        let kind: [u8; 4] = head[4..8].try_into().unwrap();
        let (header, size) = match size32 {
            1 => (16, u64::from_be_bytes(head[8..16].try_into().unwrap())),
            0 => (8, len - pos),
            n => (8, n),
        };
        if pos == 0 && &kind != b"ftyp" && &kind != b"moov" && &kind != b"mdat" && &kind != b"free"
        {
            return refuse("not an ISO BMFF (MP4) file".into());
        }
        if size < header {
            return refuse("a top-level box with a broken size".into());
        }
        match &kind {
            b"moof" => return refuse("fragmented MP4 ('moof') is not read here".into()),
            b"moov" => {
                let mut body = vec![0u8; (size - header) as usize];
                f.seek(SeekFrom::Start(pos + header)).map_err(io)?;
                f.read_exact(&mut body).map_err(io)?;
                moov = Some(body);
            }
            _ => {}
        }
        pos += size;
    }
    let Some(moov) = moov else {
        return refuse("no 'moov' box".into());
    };
    let top = boxes(&moov)?;
    if find(&top, b"mvex").is_some() {
        return refuse("fragmented MP4 ('mvex') is not read here".into());
    }
    for trak in top.iter().filter(|b| &b.kind == b"trak") {
        let tb = boxes(trak.body)?;
        let mdia = boxes(need(&tb, b"mdia", "trak")?)?;
        let hdlr = need(&mdia, b"hdlr", "mdia")?;
        if hdlr.len() < 12 || &hdlr[8..12] != b"vide" {
            continue;
        }
        let mut c = Cur::new(need(&mdia, b"mdhd", "mdia")?);
        let v = c.full()?;
        c.take(if v == 1 { 16 } else { 8 })?;
        let timescale = c.u32()?;
        let minf = boxes(need(&mdia, b"minf", "mdia")?)?;
        let stbl = boxes(need(&minf, b"stbl", "minf")?)?;
        let (width, height, avcc) = sample_entry(need(&stbl, b"stsd", "stbl")?)?;
        let samples = samples(&stbl, edit_start(&tb)?)?;
        return Ok((
            f,
            Track {
                width,
                height,
                timescale,
                avcc,
                samples,
            },
        ));
    }
    refuse("no video track".into())
}

/// A sample's bytes.
pub fn read(f: &mut File, s: &Sample) -> Result<Vec<u8>> {
    let io = |e: std::io::Error| Error::Invalid(format!("mp4: reading a sample: {e}"));
    let mut buf = vec![0u8; s.size as usize];
    f.seek(SeekFrom::Start(s.offset)).map_err(io)?;
    f.read_exact(&mut buf).map_err(io)?;
    Ok(buf)
}

/// The NAL units of a length-prefixed sample.
pub fn nal_units(data: &[u8], length_size: usize) -> Result<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + length_size <= data.len() {
        let n = data[p..p + length_size]
            .iter()
            .fold(0usize, |a, &b| (a << 8) | usize::from(b));
        p += length_size;
        if n == 0 || p + n > data.len() {
            return refuse(format!("a NAL unit of {n} bytes runs past its sample"));
        }
        out.push(&data[p..p + n]);
        p += n;
    }
    Ok(out)
}
