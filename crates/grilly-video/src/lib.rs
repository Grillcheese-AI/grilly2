//! Video frames on the GPU: 4:2:0 YUV, as hardware decoders emit it, to and
//! from the planar RGB tensors image models take.
//!
//! A domain module, like grilly-vsa and grilly-snn: torch has no name for
//! any of this, so none of it is in the core.
//!
//! Frames are (3, H, W) float32 in [0, 1]. The YUV planes travel as int32
//! words, grilly's 32-bit integer, little-endian: NV12 holds 8-bit samples
//! four to a word, P010 16-bit samples (10 significant bits at the top) two
//! to a word. The luma plane is W*H samples. The chroma plane interleaves U
//! and V, one pair per 2x2 block, so it is W*H/2 samples. W and H must be
//! even. Each plane's tensor is just its words, padded to whole words, with
//! no row padding (a decoder's stride is removed on the host).
//!
//! Chroma is nearest on the way in (each pixel takes its block's pair) and
//! the block's mean on the way out. That is simple and exact enough to
//! round-trip, but it is not a resampling filter. A model that cares about
//! chroma siting should take the planes itself.

use grilly_core::{Arg, DType, Error, Kernel, MemClass, Result, Tensor};

pub mod framegen;
pub mod rife;

/// Bindings: luma words, chroma words, out. Push: see g2-yuv420-to-rgb.
const TO_RGB: Kernel = Kernel {
    shader: "g2-yuv420-to-rgb",
    bindings: 3,
    push_words: 14,
    local_size: [256, 1, 1],
};
/// Bindings: rgb, out words. Push: see g2-rgb-to-yuv420.
const FROM_RGB: Kernel = Kernel {
    shader: "g2-rgb-to-yuv420",
    bindings: 2,
    push_words: 17,
    local_size: [256, 1, 1],
};

/// Bindings: BGRA words, out. Push: {W, H, pitch, OW, OH}.
const BGRA_TO_RGB: Kernel = Kernel {
    shader: "g2-bgra-to-rgb",
    bindings: 2,
    push_words: 5,
    local_size: [256, 1, 1],
};
/// Bindings: rgb, out BGRA words. Push: {W, H, IW, IH}.
const RGB_TO_BGRA: Kernel = Kernel {
    shader: "g2-rgb-to-bgra",
    bindings: 2,
    push_words: 4,
    local_size: [256, 1, 1],
};

pub const KERNELS: &[Kernel] = &[TO_RGB, FROM_RGB, BGRA_TO_RGB, RGB_TO_BGRA];

/// How the samples are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 8-bit samples.
    Nv12,
    /// 10-bit samples in the top bits of 16.
    P010,
}

impl Format {
    fn bits(self) -> u32 {
        match self {
            Format::Nv12 => 8,
            Format::P010 => 10,
        }
    }
    fn wide(self) -> bool {
        self == Format::P010
    }
    fn shift(self) -> u32 {
        match self {
            Format::Nv12 => 0,
            Format::P010 => 6,
        }
    }
    fn bytes_per_sample(self) -> usize {
        if self.wide() {
            2
        } else {
            1
        }
    }
    /// Words holding `samples` samples, the last one padded.
    pub fn words(self, samples: usize) -> usize {
        (samples * self.bytes_per_sample()).div_ceil(4)
    }
}

/// The YCbCr matrix: which RGB weights make luma.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

impl Matrix {
    /// (Kr, Kb); Kg = 1 - Kr - Kb.
    fn weights(self) -> (f64, f64) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// Code range. Limited ("TV", 16-235 at 8 bits) is what video almost
/// always uses; full ("PC", 0-255) is what JPEG and screen capture use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Range {
    Limited,
    Full,
}

/// (y_bias, y_scale, c_bias, c_scale): code -> Y in [0, 1], C in [-0.5, 0.5].
fn levels(format: Format, range: Range) -> (f64, f64, f64, f64) {
    let bits = format.bits();
    let m = f64::from(1u32 << (bits - 8));
    match range {
        Range::Limited => (16.0 * m, 1.0 / (219.0 * m), 128.0 * m, 1.0 / (224.0 * m)),
        Range::Full => {
            let max = f64::from((1u32 << bits) - 1);
            (0.0, 1.0 / max, f64::from(1u32 << (bits - 1)), 1.0 / max)
        }
    }
}

fn check_size(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::Shape(format!(
            "4:2:0 frames need an even, non-zero width and height, got {width}x{height}"
        )));
    }
    Ok(())
}

fn check_plane(t: &Tensor, what: &str, words: usize) -> Result<()> {
    if t.dtype() != DType::I32 {
        return Err(Error::Invalid(format!(
            "{what}: planes are int32 words, got {:?}",
            t.dtype()
        )));
    }
    if t.numel() < words {
        return Err(Error::Shape(format!(
            "{what}: needs {words} words for this frame size, got {}",
            t.numel()
        )));
    }
    Ok(())
}

fn f(v: f64) -> u32 {
    (v as f32).to_bits()
}

/// A (3, height, width) RGB frame in [0, 1] from its luma and chroma planes.
pub fn yuv420_to_rgb(
    y: &Tensor,
    uv: &Tensor,
    width: usize,
    height: usize,
    format: Format,
    matrix: Matrix,
    range: Range,
) -> Result<Tensor> {
    check_size(width, height)?;
    let n = width * height;
    check_plane(y, "luma", format.words(n))?;
    check_plane(uv, "chroma", format.words(n / 2))?;
    let (kr, kb) = matrix.weights();
    let kg = 1.0 - kr - kb;
    let (y_bias, y_scale, c_bias, c_scale) = levels(format, range);
    let out = Tensor::empty_typed(y.device(), &[3, height, width], DType::F32)?;
    TO_RGB.launch_flat(
        y.device(),
        &[Arg::Storage(y), Arg::Storage(uv), Arg::Storage(&out)],
        n,
        &[
            width as u32,
            height as u32,
            u32::from(format.wide()),
            format.shift(),
            y.offset() as u32,
            uv.offset() as u32,
            f(y_bias),
            f(y_scale),
            f(c_bias),
            f(c_scale),
            f(2.0 * (1.0 - kr)),
            f(-2.0 * kb * (1.0 - kb) / kg),
            f(-2.0 * kr * (1.0 - kr) / kg),
            f(2.0 * (1.0 - kb)),
        ],
    )?;
    Ok(out)
}

/// The luma and chroma planes, as int32 words, of a (3, H, W) RGB frame.
pub fn rgb_to_yuv420(
    rgb: &Tensor,
    format: Format,
    matrix: Matrix,
    range: Range,
) -> Result<(Tensor, Tensor)> {
    if rgb.dtype() != DType::F32 || rgb.dim() != 3 || rgb.shape()[0] != 3 {
        return Err(Error::Shape(format!(
            "rgb_to_yuv420: expected a float32 (3, H, W) frame, got {:?} {:?}",
            rgb.dtype(),
            rgb.shape()
        )));
    }
    let (height, width) = (rgb.shape()[1], rgb.shape()[2]);
    check_size(width, height)?;
    let (kr, kb) = matrix.weights();
    let kg = 1.0 - kr - kb;
    let (y_bias, y_scale, c_bias, c_scale) = levels(format, range);
    let max_code = (1u32 << format.bits()) - 1;
    let mut planes = Vec::with_capacity(2);
    for (plane, samples) in [(0u32, width * height), (1, width * height / 2)] {
        let words = format.words(samples);
        let out = Tensor::empty_typed(rgb.device(), &[words], DType::I32)?;
        FROM_RGB.launch_flat(
            rgb.device(),
            &[Arg::Storage(rgb), Arg::Storage(&out)],
            words,
            &[
                width as u32,
                height as u32,
                u32::from(format.wide()),
                format.shift(),
                plane,
                words as u32,
                rgb.offset() as u32,
                max_code,
                f(kr),
                f(kg),
                f(kb),
                f(1.0 / (2.0 * (1.0 - kb))),
                f(1.0 / (2.0 * (1.0 - kr))),
                f(1.0 / y_scale),
                f(y_bias),
                f(1.0 / c_scale),
                f(c_bias),
            ],
        )?;
        planes.push(out);
    }
    let uv = planes.pop().unwrap();
    let y = planes.pop().unwrap();
    Ok((y, uv))
}

// ── screen frames: BGRA8 ─────────────────────────────────────────────────

fn dim(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Shape(format!("{what} = {v} exceeds u32")))
}

/// A (3, `out_height`, `out_width`) RGB frame in [0, 1] from a BGRA8 screen
/// frame, as Windows captures it: `words` holds one int32 per pixel (B in
/// the low byte), `pitch` of them to a row (at least `width`; a mapped
/// texture's rows are often longer than the image). The output may be
/// larger than the image: the image sits in the top-left corner and the
/// rest is zeros, which is how a network with a size multiple is padded.
pub fn bgra_to_rgb(
    words: &Tensor,
    width: usize,
    height: usize,
    pitch: usize,
    out_width: usize,
    out_height: usize,
) -> Result<Tensor> {
    if width == 0 || height == 0 || pitch < width || out_width < width || out_height < height {
        return Err(Error::Shape(format!(
            "bgra_to_rgb: a {width}x{height} image with pitch {pitch} into {out_width}x{out_height}"
        )));
    }
    if words.dtype() != DType::I32 || words.numel() < pitch * (height - 1) + width {
        return Err(Error::Shape(format!(
            "bgra_to_rgb: expected int32 words covering {height} rows of pitch {pitch}, got {:?} {:?}",
            words.dtype(),
            words.shape()
        )));
    }
    dim(3 * out_width * out_height, "bgra_to_rgb: output elements")?;
    let out = Tensor::empty_typed(words.device(), &[3, out_height, out_width], DType::F32)?;
    BGRA_TO_RGB.launch_flat(
        words.device(),
        &[Arg::Tensor(words), Arg::Tensor(&out)],
        out_width * out_height,
        &[
            dim(width, "width")?,
            dim(height, "height")?,
            dim(pitch, "pitch")?,
            dim(out_width, "output width")?,
            dim(out_height, "output height")?,
        ],
    )?;
    Ok(out)
}

/// The top-left `width` x `height` of a (3, H, W) RGB frame as BGRA8: a
/// (`height`, `width`) int32 tensor, one word per pixel (B in the low
/// byte, alpha 255). Values are clamped to [0, 1].
pub fn rgb_to_bgra(rgb: &Tensor, width: usize, height: usize) -> Result<Tensor> {
    rgb_to_bgra_in(rgb, width, height, MemClass::Device)
}

/// [`rgb_to_bgra`] into memory of class `mem`. A frame that is only going
/// to be read back wants [`MemClass::Readback`]: the kernel writes where
/// the host can read, and the read-back is one copy instead of two.
pub fn rgb_to_bgra_in(rgb: &Tensor, width: usize, height: usize, mem: MemClass) -> Result<Tensor> {
    let s = rgb.shape();
    if rgb.dtype() != DType::F32 || s.len() != 3 || s[0] != 3 {
        return Err(Error::Shape(format!(
            "rgb_to_bgra: expected a float32 (3, H, W) frame, got {:?} {s:?}",
            rgb.dtype()
        )));
    }
    if width == 0 || height == 0 || width > s[2] || height > s[1] {
        return Err(Error::Shape(format!(
            "rgb_to_bgra: a {width}x{height} image from a {}x{} frame",
            s[2], s[1]
        )));
    }
    dim(rgb.numel(), "rgb_to_bgra: input elements")?;
    let out = Tensor::empty_in(rgb.device(), &[height, width], DType::I32, mem)?;
    RGB_TO_BGRA.launch_flat(
        rgb.device(),
        &[Arg::Tensor(rgb), Arg::Tensor(&out)],
        width * height,
        &[
            dim(width, "width")?,
            dim(height, "height")?,
            dim(s[2], "frame width")?,
            dim(s[1], "frame height")?,
        ],
    )?;
    Ok(out)
}
