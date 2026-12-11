//! Captured frames in, generated frames out.
//!
//! [`Generator`] holds the previous frame on the GPU. Each captured frame
//! (BGRA8 bytes, as a mapped Direct3D texture gives them) is uploaded and
//! converted once; the frames between it and the previous one come back as
//! BGRA8 bytes ready for a swap chain. The newer source frame itself is
//! not returned: the caller already has its bytes.
//!
//! This is the CPU bridge: one upload per captured frame and one read-back
//! per generated frame. It is the seam the zero-copy bridge (docs/video.md,
//! stage 3) replaces; nothing above it changes.

use std::path::Path;

use grilly_core::{DType, Device, Error, MemClass, Result, Tensor};
use grilly_infer::safetensors::SafeTensorsFile;
use grilly_video::{bgra_to_rgb, framegen, rgb_to_bgra_in, rife};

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
        model.still = 1.0;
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
}

impl Generator {
    /// `factor` is the frame-rate multiple: 2 makes one frame per pair.
    pub fn new(device: Device, method: Method, factor: usize) -> Result<Generator> {
        if factor < 2 {
            return Err(Error::Invalid(format!(
                "factor must be at least 2, got {factor}"
            )));
        }
        Ok(Generator {
            device,
            method,
            factor,
            previous: None,
        })
    }

    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Forget the previous frame: the next one starts a new sequence.
    pub fn reset(&mut self) {
        self.previous = None;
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
        let multiple = self.method.size_multiple();
        let (pw, ph) = (
            width.next_multiple_of(multiple),
            height.next_multiple_of(multiple),
        );
        // host-visible memory for the two crossings: the captured frame is
        // written where the GPU can read it, and generated frames are
        // written where the host can read them, with no staging copy
        // between (measured: a fifth off the round trip)
        let words = Tensor::from_bytes_in(
            &self.device,
            bytes,
            &[height, pitch / 4],
            DType::I32,
            MemClass::Upload,
        )?;
        let rgb = bgra_to_rgb(&words, width, height, pitch / 4, pw, ph)?;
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

    /// Take the next captured frame. Returns the `factor - 1` frames
    /// between the previous frame and this one, oldest first, each as
    /// `width * height * 4` bytes of BGRA8 with no row padding. Returns
    /// nothing for the first frame, or when the size changed.
    pub fn push(&mut self, frame: Captured<'_>) -> Result<Vec<Vec<u8>>> {
        let current = self.hold(frame)?;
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
                    frames.push(rgb_to_bgra_in(&rgb, w, h, MemClass::Readback)?);
                }
            }
            Method::Rife { model, scale } => {
                let (pa, pb) = (
                    a.prepared.as_ref().expect("held for rife"),
                    b.prepared.as_ref().expect("held for rife"),
                );
                for t in times {
                    let rgb = model.interpolate(pa, pb, t, *scale, h, w)?;
                    frames.push(rgb_to_bgra_in(
                        &rgb.reshape(&[3, h, w])?,
                        w,
                        h,
                        MemClass::Readback,
                    )?);
                }
            }
        }
        // one read-back each; the first one submits everything recorded above
        frames.iter().map(Tensor::to_bytes).collect()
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
