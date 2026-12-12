//! Captured frames in, generated frames out.
//!
//! [`Generator`] holds the previous frame on the GPU. Each captured frame
//! is converted once, and the frames between it and the previous one are
//! made from the two. The newer source frame itself is not returned: the
//! caller already has it.
//!
//! Two ways in and out. [`Generator::push_gpu`] takes the frame as a GPU
//! tensor of BGRA8 words and leaves the generated frames on the GPU: what
//! the program uses when frames arrive in textures shared with Direct3D.
//! [`Generator::push`] takes BGRA8 bytes and returns bytes, one upload
//! and one read-back each: the way through system memory, where textures
//! cannot be shared. Both generate the same pixels.

use std::path::{Path, PathBuf};

use grilly_core::{DType, Device, Error, MemClass, Result, Tensor};
use grilly_infer::safetensors::SafeTensorsFile;
use grilly_video::{bgra_to_rgb, framegen, rgb_to_bgra_in, rife};

/// Where grilly.video.rife.default_weights() looks: `GRILLY_RIFE_WEIGHTS`,
/// else `rife/rife-v4.26.safetensors` under `GRILLY_CACHE`, else under
/// `.cache/grilly` in the home directory.
pub fn default_weights() -> PathBuf {
    if let Some(path) = std::env::var_os("GRILLY_RIFE_WEIGHTS") {
        return path.into();
    }
    let cache = std::env::var_os("GRILLY_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
            PathBuf::from(home.unwrap_or_default())
                .join(".cache")
                .join("grilly")
        });
    cache.join("rife").join("rife-v4.26.safetensors")
}

/// The RIFE flow scale a generator that cannot keep up steps down to, and
/// no further: the default, which keeps up with 1080p at 30 fps.
const LOWEST_SCALE: f64 = 0.5;

/// How far the network's flow may move a pixel that is the same in both
/// frames before it is warped rather than copied ([`rife::Model::still`]),
/// at flow scale `scale`, in pixels. The network gives text that is not
/// moving flow it does not have, more the coarser the flow is estimated.
/// Measured on rows of thin strokes beside a moving picture, and on page
/// text rendered beside a playing video, the least that left all of it
/// alone was 1 pixel at scale 1, 4 at 0.5 and 8 at 0.25. No more than
/// that: a pixel that is the same in both frames because a scroll moved
/// a stroke onto it is copied too, and 2 at scale 1 doubled the wrong
/// pixels of a 4-pixel scroll (0.37% to 0.85%).
fn still_pixels(scale: f64) -> f32 {
    if scale >= 1.0 {
        1.0
    } else {
        (2.0 / scale) as f32
    }
}

/// The flow scale one step below `scale`: half of it, but not below
/// [`LOWEST_SCALE`]. None when it is already there or below.
fn lower(scale: f64) -> Option<f64> {
    (scale > LOWEST_SCALE).then(|| (scale / 2.0).max(LOWEST_SCALE))
}

/// How in-between frames are made.
pub enum Method {
    /// Block matching (grilly_video::framegen): fast, no weights.
    Motion {
        block: usize,
        radius: u32,
        occlusion: f32,
    },
    /// RIFE v4.26, with the flow estimated at `scale` of the resolution.
    Rife { model: Box<rife::Model>, scale: f64 },
}

impl Method {
    /// Block matching with the defaults of `grilly.video.interpolate`.
    pub fn motion() -> Method {
        Method::Motion {
            block: 16,
            radius: 24,
            occlusion: 0.3,
        }
    }

    /// RIFE from its safetensors weights (tools/fetch_rife.py).
    pub fn rife(device: &Device, weights: &Path, scale: f64) -> Result<Method> {
        rife::size_multiple(scale)?;
        let file = SafeTensorsFile::open(weights)
            .map_err(|e| Error::Invalid(format!("RIFE weights {}: {e}", weights.display())))?;
        let names = file.keys();
        let mut model = rife::Model::load(|name| {
            // the authors' file says `block0.`; other releases of the same
            // weights say `blocks.0.`
            let other = name
                .strip_prefix("block")
                .and_then(|rest| rest.split_once('.'))
                .map(|(index, rest)| format!("blocks.{index}.{rest}"));
            let stored = match other {
                Some(other) if !names.iter().any(|n| n == name) => other,
                _ => name.to_string(),
            };
            file.tensor(device, &stored)
                .map_err(|e| Error::Invalid(format!("RIFE weights: {name}: {e}")))
        })?;
        // a window is mostly text and interface that is not moving: copy it,
        // do not resample it (see rife::Model::still)
        model.still = still_pixels(scale);
        Ok(Method::Rife {
            model: Box::new(model),
            scale,
        })
    }

    /// The multiple a frame is padded to, each way.
    fn size_multiple(&self) -> usize {
        match self {
            Method::Motion { block, .. } => *block,
            Method::Rife { scale, .. } => rife::size_multiple(*scale).unwrap_or(64),
        }
    }
}

/// A captured frame: BGRA8, `height` rows of `pitch` bytes, of which the
/// first `width * 4` are the image. `bytes` holds all `height * pitch`.
#[derive(Clone, Copy)]
pub struct Captured<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub pitch: usize,
}

/// A frame on the GPU, as the method wants it.
struct Held {
    width: usize,
    height: usize,
    /// (3, padded height, padded width), zeros around the image.
    rgb: Tensor,
    /// For RIFE: the frame as a batch of one, with its encoder features.
    prepared: Option<rife::Prepared>,
}

/// Generates the frames between consecutive captured frames.
pub struct Generator {
    device: Device,
    method: Method,
    factor: usize,
    previous: Option<Held>,
    /// The RIFE flow scale the generator was made with, which
    /// [`Generator::restore_scale`] goes back to.
    chosen_scale: Option<f64>,
}

impl Generator {
    /// `factor` is the frame-rate multiple: 2 makes one frame per pair.
    pub fn new(device: Device, method: Method, factor: usize) -> Result<Generator> {
        if factor < 2 {
            return Err(Error::Invalid(format!(
                "factor must be at least 2, got {factor}"
            )));
        }
        let chosen_scale = Generator::scale_of(&method);
        Ok(Generator {
            device,
            method,
            factor,
            previous: None,
            chosen_scale,
        })
    }

    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Forget the previous frame: the next one starts a new sequence.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    fn scale_of(method: &Method) -> Option<f64> {
        match method {
            Method::Rife { scale, .. } => Some(*scale),
            Method::Motion { .. } => None,
        }
    }

    /// The RIFE flow scale in use; None for block matching.
    pub fn scale(&self) -> Option<f64> {
        Generator::scale_of(&self.method)
    }

    /// Make generating cheaper: halve the RIFE flow scale, down to 0.5 and
    /// no further. Returns the new scale, or None when there is no lower
    /// one (or the method is block matching), in which case nothing
    /// changes. The next frame starts a new sequence: how far a frame is
    /// padded depends on the scale.
    pub fn lower_scale(&mut self) -> Option<f64> {
        let Method::Rife { model, scale } = &mut self.method else {
            return None;
        };
        let lower = lower(*scale)?;
        *scale = lower;
        model.still = still_pixels(lower);
        self.previous = None;
        Some(lower)
    }

    /// Go back to the flow scale the generator was made with. Returns
    /// whether that changed anything; if it did, the next frame starts a
    /// new sequence.
    pub fn restore_scale(&mut self) -> bool {
        match (&mut self.method, self.chosen_scale) {
            (Method::Rife { model, scale }, Some(chosen)) if *scale != chosen => {
                *scale = chosen;
                model.still = still_pixels(chosen);
                self.previous = None;
                true
            }
            _ => false,
        }
    }

    fn hold(&self, frame: Captured<'_>) -> Result<Held> {
        let Captured {
            bytes,
            width,
            height,
            pitch,
        } = frame;
        if width == 0 || height == 0 || pitch < width * 4 || pitch % 4 != 0 {
            return Err(Error::Shape(format!(
                "captured frame: {width}x{height} with a pitch of {pitch} bytes"
            )));
        }
        if bytes.len() != height * pitch {
            return Err(Error::Shape(format!(
                "captured frame: {height} rows of {pitch} bytes need {}, got {}",
                height * pitch,
                bytes.len()
            )));
        }
        // host-visible memory: the captured frame is written where the GPU
        // can read it, with no staging copy (measured: a fifth off the
        // round trip)
        let words = Tensor::from_bytes_in(
            &self.device,
            bytes,
            &[height, pitch / 4],
            DType::I32,
            MemClass::Upload,
        )?;
        self.hold_words(&words, width, height, pitch / 4)
    }

    /// A frame already on the GPU: `words` holds `height` rows of `pitch`
    /// BGRA8 pixels, one int32 each.
    fn hold_words(
        &self,
        words: &Tensor,
        width: usize,
        height: usize,
        pitch: usize,
    ) -> Result<Held> {
        let multiple = self.method.size_multiple();
        let (pw, ph) = (
            width.next_multiple_of(multiple),
            height.next_multiple_of(multiple),
        );
        let rgb = bgra_to_rgb(words, width, height, pitch, pw, ph)?;
        let prepared = match &self.method {
            Method::Rife { model, .. } => Some(model.prepare(rgb.reshape(&[1, 3, ph, pw])?)?),
            Method::Motion { .. } => None,
        };
        Ok(Held {
            width,
            height,
            rgb,
            prepared,
        })
    }

    /// The frames between the held frame and `current`, which becomes the
    /// held frame, as (height, width) int32 BGRA tensors in memory of class
    /// `mem`. Nothing for the first frame, or when the size changed.
    fn generate(&mut self, current: Held, mem: MemClass) -> Result<Vec<Tensor>> {
        let previous = self.previous.replace(current);
        let (Some(a), Some(b)) = (previous, self.previous.as_ref()) else {
            return Ok(Vec::new());
        };
        if (a.width, a.height) != (b.width, b.height) {
            return Ok(Vec::new());
        }
        let (w, h) = (b.width, b.height);
        let times = (1..self.factor).map(|k| k as f32 / self.factor as f32);
        let mut frames = Vec::with_capacity(self.factor - 1);
        match &self.method {
            Method::Motion {
                block,
                radius,
                occlusion,
            } => {
                let (vectors, _) = framegen::motion(&a.rgb, &b.rgb, *block, *radius)?;
                for t in times {
                    let rgb =
                        framegen::interpolate(&a.rgb, &b.rgb, &vectors, t, *block, *occlusion)?;
                    frames.push(rgb_to_bgra_in(&rgb, w, h, mem)?);
                }
            }
            Method::Rife { model, scale } => {
                let (pa, pb) = (
                    a.prepared.as_ref().expect("held for rife"),
                    b.prepared.as_ref().expect("held for rife"),
                );
                for t in times {
                    let rgb = model.interpolate(pa, pb, t, *scale, h, w)?;
                    frames.push(rgb_to_bgra_in(&rgb.reshape(&[3, h, w])?, w, h, mem)?);
                }
            }
        }
        Ok(frames)
    }

    /// Take the next captured frame. Returns the `factor - 1` frames
    /// between the previous frame and this one, oldest first, each as
    /// `width * height * 4` bytes of BGRA8 with no row padding. Returns
    /// nothing for the first frame, or when the size changed.
    pub fn push(&mut self, frame: Captured<'_>) -> Result<Vec<Vec<u8>>> {
        let current = self.hold(frame)?;
        let frames = self.generate(current, MemClass::Readback)?;
        // one read-back each; the first one submits everything recorded above
        frames.iter().map(Tensor::to_bytes).collect()
    }

    /// [`Generator::push`] for a frame already on the GPU, with the
    /// generated frames left there: `words` is a (height, width) int32
    /// tensor of BGRA8 pixels, and so is each frame returned. Nothing is
    /// submitted; the caller records what it does with the frames (a copy
    /// into a shared texture) and submits when it wants them.
    pub fn push_gpu(&mut self, words: &Tensor) -> Result<Vec<Tensor>> {
        let s = words.shape();
        if words.dtype() != DType::I32 || s.len() != 2 || s[0] == 0 || s[1] == 0 {
            return Err(Error::Shape(format!(
                "a frame on the GPU must be a (height, width) int32 tensor, got {:?} {s:?}",
                words.dtype()
            )));
        }
        let current = self.hold_words(words, s[1], s[0], s[1])?;
        self.generate(current, MemClass::Device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured BGRA frame, `pitch` bytes to a row, moved `dx` to the right.
    fn frame(width: usize, height: usize, pitch: usize, dx: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; height * pitch];
        for y in 0..height {
            for x in 0..width {
                let u = (x + width - dx) % width;
                let v = ((u / 8 + y / 8) % 2) as u8 * 160 + ((u * 3 + y * 5) % 64) as u8;
                bytes[y * pitch + x * 4..][..4].copy_from_slice(&[v, v / 2 + 40, 255 - v, 255]);
            }
        }
        bytes
    }

    /// Rows of dark 1- and 2-pixel strokes on white, like lines of small
    /// text: `width` x `height` BGRA, tightly packed, the same every time.
    fn strokes(width: usize, height: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n) as usize
        };
        let mut grey = vec![255u8; width * height];
        let mut dark = |x: usize, y: usize| {
            if x < width && y < height {
                grey[y * width + x] = 30;
            }
        };
        for top in (4..height.saturating_sub(12)).step_by(16) {
            let mut x = 2;
            while x + 40 < width {
                for _ in 0..2 + next(4) {
                    // a word of glyphs, a glyph of strokes
                    for _ in 0..2 + next(3) {
                        match next(3) {
                            0 => (0..10).for_each(|k| dark(x, top + k)),
                            1 => {
                                let y = top + next(10);
                                (0..5).for_each(|k| dark(x + k, y));
                            }
                            _ => (0..8).for_each(|k| dark(x + k / 2, top + k)),
                        }
                        x += 2;
                    }
                    x += 3;
                }
                x += 6;
            }
        }
        grey.iter().flat_map(|&v| [v, v, v, 255]).collect()
    }

    fn tight(bytes: &[u8], width: usize, height: usize, pitch: usize) -> Vec<u8> {
        (0..height)
            .flat_map(|y| bytes[y * pitch..][..width * 4].to_vec())
            .collect()
    }

    #[test]
    fn a_still_picture_generates_itself_and_the_first_frame_generates_nothing() {
        // 70 x 50 is not a multiple of the block, and the rows are padded:
        // both must come out the other end as the same 70 x 50 image
        let (w, h, pitch) = (70, 50, 304);
        let bytes = frame(w, h, pitch, 0);
        let captured = Captured {
            bytes: &bytes,
            width: w,
            height: h,
            pitch,
        };
        let device = Device::default_device().expect("a GPU");
        let mut g = Generator::new(device, Method::motion(), 3).unwrap();
        assert!(g.push(captured).unwrap().is_empty());
        let between = g.push(captured).unwrap();
        assert_eq!(between.len(), 2);
        for image in &between {
            assert_eq!(image, &tight(&bytes, w, h, pitch));
        }
        g.reset();
        assert!(g.push(captured).unwrap().is_empty());
    }

    #[test]
    fn frames_on_the_gpu_give_the_same_frames_as_bytes() {
        // the zero-copy path (push_gpu) and the host path (push) must
        // generate the same pixels from the same frames
        let device = Device::default_device().expect("a GPU");
        let (w, h) = (96usize, 64usize);
        let (first, second) = (frame(w, h, w * 4, 0), frame(w, h, w * 4, 6));
        let mut by_bytes = Generator::new(device.clone(), Method::motion(), 3).unwrap();
        let mut on_gpu = Generator::new(device.clone(), Method::motion(), 3).unwrap();
        let captured = |bytes: &[u8]| -> Vec<Vec<u8>> {
            let c = Captured {
                bytes,
                width: w,
                height: h,
                pitch: w * 4,
            };
            by_bytes.push(c).unwrap()
        };
        let mut captured = captured;
        assert!(captured(&first).is_empty());
        let want = captured(&second);
        let words = |bytes: &[u8]| Tensor::from_bytes(&device, bytes, &[h, w], DType::I32).unwrap();
        assert!(on_gpu.push_gpu(&words(&first)).unwrap().is_empty());
        let got: Vec<Vec<u8>> = on_gpu
            .push_gpu(&words(&second))
            .unwrap()
            .iter()
            .map(|t| t.to_bytes().unwrap())
            .collect();
        assert_eq!(got.len(), 2);
        assert_eq!(got, want);
        assert!(on_gpu
            .push_gpu(&Tensor::zeros(&device, &[4]).unwrap())
            .is_err());
    }

    #[test]
    fn the_scale_steps_down_by_halves_to_one_half_and_no_further() {
        assert_eq!(lower(4.0), Some(2.0));
        assert_eq!(lower(2.0), Some(1.0));
        assert_eq!(lower(1.0), Some(0.5));
        assert_eq!(lower(0.5), None);
        assert_eq!(lower(0.25), None);
        // block matching has no scale to lower
        let device = Device::default_device().expect("a GPU");
        let mut g = Generator::new(device, Method::motion(), 2).unwrap();
        assert_eq!(
            (g.lower_scale(), g.scale(), g.restore_scale()),
            (None, None, false)
        );
    }

    /// A lowered generator makes, bit for bit, the frames a generator made
    /// at the lower scale makes, and a restored one those of the scale it
    /// was made with: the scale is all that changes. Grilly against
    /// grilly, same kernels and order, so exact. Needs the RIFE weights
    /// (tools/fetch_rife.py); without them it says so and passes.
    #[test]
    fn a_lowered_scale_generates_what_that_scale_generates() {
        let weights = default_weights();
        if !weights.exists() {
            eprintln!("skipped: no RIFE weights at {}", weights.display());
            return;
        }
        let device = Device::default_device().expect("a GPU");
        let rife = |scale| {
            let method = Method::rife(&device, &weights, scale).unwrap();
            Generator::new(device.clone(), method, 2).unwrap()
        };
        let (w, h) = (160, 96);
        let (a, b) = (frame(w, h, w * 4, 0), frame(w, h, w * 4, 5));
        let push = |g: &mut Generator, bytes: &[u8]| {
            g.push(Captured {
                bytes,
                width: w,
                height: h,
                pitch: w * 4,
            })
            .unwrap()
        };
        let (mut full, mut half) = (rife(1.0), rife(0.5));
        push(&mut full, &a);
        push(&mut half, &a);
        let (want_full, want_half) = (push(&mut full, &b), push(&mut half, &b));
        assert_eq!(want_full.len(), 1);
        // the two scales must differ, or the comparisons below prove nothing
        assert_ne!(want_full, want_half);

        let mut g = rife(1.0);
        assert!(push(&mut g, &a).is_empty());
        assert_eq!(g.lower_scale(), Some(0.5));
        assert_eq!(g.scale(), Some(0.5));
        // the frame held at the old scale is not paired with
        assert!(push(&mut g, &a).is_empty());
        assert_eq!(push(&mut g, &b), want_half);
        assert_eq!(g.lower_scale(), None);
        assert!(g.restore_scale());
        assert_eq!(g.scale(), Some(1.0));
        assert!(!g.restore_scale());
        assert!(push(&mut g, &a).is_empty());
        assert_eq!(push(&mut g, &b), want_full);
    }

    /// Text that is not moving comes out of a generated frame exactly as it
    /// went in, beside a picture that is moving, at every flow scale. The
    /// network gives such text a pixel or more of flow it does not have
    /// (up to 3 at scale 0.5, more at 0.25); warped by that, the strokes
    /// break up in every generated frame and the text flickers against the
    /// frames shown as they are. Needs the RIFE weights (tools/fetch_rife.py);
    /// without them it says so and passes.
    #[test]
    fn static_text_beside_motion_comes_out_exactly_as_it_went_in() {
        let weights = default_weights();
        if !weights.exists() {
            eprintln!("skipped: no RIFE weights at {}", weights.display());
            return;
        }
        let device = Device::default_device().expect("a GPU");
        let mut wrong = Vec::new();
        for (scale, w, h) in [
            (1.0, 320, 192),
            (0.5, 320, 192),
            (0.5, 640, 384),
            (0.25, 512, 256),
        ] {
            // the left half moves 5 pixels; the right half is text that does not
            let half = w / 2;
            let text = strokes(half, h);
            let pair: Vec<Vec<u8>> = [0, 5]
                .iter()
                .map(|&dx| {
                    let moving = frame(half, h, half * 4, dx);
                    (0..h)
                        .flat_map(|y| {
                            let row = y * half * 4..(y + 1) * half * 4;
                            [&moving[row.clone()], &text[row]].concat()
                        })
                        .collect()
                })
                .collect();
            let method = Method::rife(&device, &weights, scale).unwrap();
            let mut g = Generator::new(device.clone(), method, 2).unwrap();
            let mut push = |bytes: &[u8]| {
                g.push(Captured {
                    bytes,
                    width: w,
                    height: h,
                    pitch: w * 4,
                })
                .unwrap()
            };
            push(&pair[0]);
            let between = push(&pair[1]).remove(0);
            // the text from 32 pixels clear of the moving half
            let changed = (0..h)
                .flat_map(|y| (half + 32..w).map(move |x| (y * w + x) * 4))
                .filter(|&at| between[at..at + 3] != pair[0][at..at + 3])
                .count();
            if changed > 0 {
                wrong.push(format!("scale {scale} at {w}x{h}: {changed} pixels"));
            }
        }
        assert!(
            wrong.is_empty(),
            "static text changed: {}",
            wrong.join("; ")
        );
    }

    #[test]
    fn a_size_change_starts_over() {
        let device = Device::default_device().expect("a GPU");
        let mut g = Generator::new(device, Method::motion(), 2).unwrap();
        let (a, b) = (frame(64, 48, 256, 0), frame(80, 48, 320, 0));
        let first = Captured {
            bytes: &a,
            width: 64,
            height: 48,
            pitch: 256,
        };
        let second = Captured {
            bytes: &b,
            width: 80,
            height: 48,
            pitch: 320,
        };
        assert!(g.push(first).unwrap().is_empty());
        assert!(g.push(second).unwrap().is_empty());
        assert_eq!(g.push(second).unwrap().len(), 1);
    }

    /// Not a test: prints what the bridge costs for each memory class.
    /// `cargo test --release -p grilly-live -- --ignored --nocapture bridge_timing`
    #[test]
    #[ignore = "a measurement; needs an idle GPU"]
    fn bridge_timing() {
        use std::time::Instant;

        let device = Device::default_device().expect("a GPU");
        for (w, h) in [(1282usize, 752usize), (1602, 932), (1920, 1080)] {
            let bytes = frame(w, h, w * 4, 3);
            for (up, down) in [
                (MemClass::Device, MemClass::Device),
                (MemClass::Upload, MemClass::Device),
                (MemClass::Device, MemClass::Readback),
                (MemClass::Upload, MemClass::Readback),
            ] {
                let mut times = Vec::new();
                let mut out = Vec::new();
                for _ in 0..40 {
                    let start = Instant::now();
                    let words =
                        Tensor::from_bytes_in(&device, &bytes, &[h, w], DType::I32, up).unwrap();
                    let rgb = bgra_to_rgb(&words, w, h, w, w, h).unwrap();
                    out = rgb_to_bgra_in(&rgb, w, h, down)
                        .unwrap()
                        .to_bytes()
                        .unwrap();
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                }
                assert_eq!(out.len(), bytes.len());
                assert!(out
                    .chunks(4)
                    .zip(bytes.chunks(4))
                    .all(|(a, b)| a[..3] == b[..3]));
                times.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "{w}x{h}: upload to {up:?}, read back from {down:?}: {:.2} ms (median of 40)",
                    times[20]
                );
            }
        }
    }

    #[test]
    fn bad_frames_are_refused() {
        let device = Device::default_device().expect("a GPU");
        let mut g = Generator::new(device.clone(), Method::motion(), 2).unwrap();
        let bytes = vec![0u8; 100];
        for (width, height, pitch) in [(0, 5, 20), (5, 5, 16), (5, 5, 22), (5, 6, 20)] {
            let bad = Captured {
                bytes: &bytes,
                width,
                height,
                pitch,
            };
            assert!(g.push(bad).is_err(), "{width}x{height} pitch {pitch}");
        }
        assert!(Generator::new(device, Method::motion(), 1).is_err());
    }
}
