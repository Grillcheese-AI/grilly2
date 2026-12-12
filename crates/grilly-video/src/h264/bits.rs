//! Bit reading for H.264 syntax: emulation prevention removed, then
//! fixed-width fields and exp-Golomb codes (ITU-T H.264 7.2, 7.4.1, 9.1).

use grilly_core::{Error, Result};

/// The RBSP of a NAL unit: its payload (after the one-byte header) with
/// every emulation-prevention byte (the 0x03 of 0x000003) removed.
pub fn rbsp(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len());
    let mut zeros = 0usize;
    for &b in payload {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

fn short(what: &str) -> Error {
    Error::Invalid(format!("h264: the bitstream ends inside {what}"))
}

/// A reader over an RBSP, most significant bit first.
pub struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0 }
    }

    /// Bits read so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    fn bit(&mut self) -> Result<u32> {
        let byte = *self
            .data
            .get(self.pos / 8)
            .ok_or_else(|| short("a field"))?;
        let b = (byte >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Ok(u32::from(b))
    }

    /// u(n), n <= 32.
    pub fn u(&mut self, n: u32) -> Result<u32> {
        let mut v: u64 = 0;
        for _ in 0..n {
            v = (v << 1) | u64::from(self.bit()?);
        }
        Ok(v as u32)
    }

    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? == 1)
    }

    /// ue(v): unsigned exp-Golomb, up to 2^32 - 2.
    pub fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0u32;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(Error::Invalid(
                    "h264: an exp-Golomb code longer than 32 bits".into(),
                ));
            }
        }
        let rest = u64::from(self.u(zeros)?);
        Ok(((1u64 << zeros) - 1 + rest) as u32)
    }

    /// se(v): signed exp-Golomb (9.1.1: 1, -1, 2, -2, ...).
    pub fn se(&mut self) -> Result<i32> {
        let k = i64::from(self.ue()?);
        Ok(if k % 2 == 1 {
            ((k + 1) / 2) as i32
        } else {
            (-(k / 2)) as i32
        })
    }

    /// ue(v) that must not exceed `max`, named for the error.
    pub fn ue_max(&mut self, max: u32, what: &str) -> Result<u32> {
        let v = self.ue()?;
        if v > max {
            return Err(Error::Invalid(format!(
                "h264: {what} is {v}, above its limit {max}"
            )));
        }
        Ok(v)
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        if self.pos + n > self.data.len() * 8 {
            return Err(short("a skipped field"));
        }
        self.pos += n;
        Ok(())
    }

    /// more_rbsp_data() (7.2): bits remain before the rbsp_stop_one_bit.
    pub fn more_rbsp_data(&self) -> bool {
        let total = self.data.len() * 8;
        if self.pos >= total {
            return false;
        }
        // the last 1 bit of the payload is the stop bit
        let mut last = total;
        for (i, &b) in self.data.iter().enumerate().rev() {
            if b != 0 {
                last = i * 8 + (7 - b.trailing_zeros() as usize);
                break;
            }
        }
        self.pos < last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emulation_prevention_is_removed() {
        assert_eq!(
            rbsp(&[0, 0, 3, 1, 0, 0, 3, 0, 7]),
            vec![0, 0, 1, 0, 0, 0, 7]
        );
        // a 0x03 not after two zeros stays
        assert_eq!(rbsp(&[0, 3, 0, 0, 3]), vec![0, 3, 0, 0]);
    }

    #[test]
    fn exp_golomb_codes_read_as_the_table_says() {
        // 1 | 010 | 011 | 00100 | 00101 -> ue 0, 1, 2, 3, 4
        let data = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut b = Bits::new(&data);
        let got: Vec<u32> = (0..5).map(|_| b.ue().unwrap()).collect();
        assert_eq!(got, vec![0, 1, 2, 3, 4]);
        // se: 1 -> 0, 010 -> 1, 011 -> -1, 00100 -> 2, 00101 -> -2
        let mut b = Bits::new(&data);
        let got: Vec<i32> = (0..5).map(|_| b.se().unwrap()).collect();
        assert_eq!(got, vec![0, 1, -1, 2, -2]);
    }

    #[test]
    fn more_rbsp_data_stops_at_the_stop_bit() {
        let data = [0b1100_0000];
        let mut b = Bits::new(&data);
        assert!(b.more_rbsp_data());
        b.u(1).unwrap();
        assert!(!b.more_rbsp_data());
    }
}
