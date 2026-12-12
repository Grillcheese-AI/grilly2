//! The three kernels that carry RIFE's state between its blocks.
//!
//! RIFE (python/grilly/video/rife.py) refines a flow, a mask and a few
//! feature channels over five blocks. Each block is convolutions at a
//! reduced resolution; between blocks the plain network does a long run
//! of full-resolution elementwise work (warps, concatenations, resizes,
//! slices). These kernels do that work in one pass each, reading only
//! what a block actually needs:
//!
//! - [`assemble`]: a block's input, from the frames, their features and
//!   the state;
//! - [`update`]: a block's output folded into the state;
//! - [`blend`]: the final frame from the state.
//!
//! The state is one (N, 13, H, W) tensor: flow (4 channels: x and y for
//! each frame), mask (1), features (8). Every kernel repeats the plain
//! network's arithmetic step for step, so the fused path gives its bits.
//!
//! [`Model`] is the whole fused network: the weights, by the checkpoint's
//! names, and the forward pass over these kernels and `conv2d_fused`. It
//! is what both the Python wrapper and a program without Python run.

use std::sync::Mutex;

use grilly_core::{autograd, Arg, DType, Device, Error, Kernel, Result, Tensor};
use grilly_torch::conv::{conv2d_fused, conv_transpose2d, Epilogue};

const ASSEMBLE: Kernel = Kernel {
    shader: "g2-rife-assemble",
    bindings: 8,
    push_words: 11,
    local_size: [256, 1, 1],
};
const UPDATE: Kernel = Kernel {
    shader: "g2-rife-update",
    bindings: 2,
    push_words: 8,
    local_size: [256, 1, 1],
};
const BLEND: Kernel = Kernel {
    shader: "g2-rife-blend",
    bindings: 6,
    push_words: 8,
    local_size: [256, 1, 1],
};

pub const KERNELS: &[Kernel] = &[ASSEMBLE, UPDATE, BLEND];

/// Channels of the state tensor: flow 4, mask 1, features 8.
pub const STATE_CHANNELS: usize = 13;
/// Channels a block's last layer produces before the pixel shuffle.
const RAW_CHANNELS: usize = 4 * STATE_CHANNELS;

fn word(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Shape(format!("rife: {what} = {v} exceeds u32")))
}

fn images(t: &Tensor, channels: usize, what: &str) -> Result<[usize; 4]> {
    let s = t.shape();
    if t.dtype() != DType::F32 || s.len() != 4 || s[1] != channels {
        return Err(Error::Shape(format!(
            "rife: {what} must be float32 (N, {channels}, H, W), got {:?} {s:?}",
            t.dtype()
        )));
    }
    Ok([s[0], s[1], s[2], s[3]])
}

/// The frames, their features and the grid they are warped on, checked to
/// agree in size.
pub struct Sources<'a> {
    pub img0: &'a Tensor,
    pub img1: &'a Tensor,
    pub feat0: &'a Tensor,
    pub feat1: &'a Tensor,
    /// `linspace(-1, 1, W)` and `linspace(-1, 1, H)`, as the plain network holds them.
    pub base_x: &'a Tensor,
    pub base_y: &'a Tensor,
    /// `2 / (W - 1)` and `2 / (H - 1)`: one pixel of flow in grid units.
    pub per_pixel: [f32; 2],
}

impl Sources<'_> {
    fn dims(&self) -> Result<(usize, usize, usize)> {
        let [n, _, h, w] = images(self.img0, 3, "frame 0")?;
        for (t, c, what) in [
            (self.img1, 3, "frame 1"),
            (self.feat0, 4, "features 0"),
            (self.feat1, 4, "features 1"),
        ] {
            if images(t, c, what)? != [n, c, h, w] {
                return Err(Error::Shape(format!(
                    "rife: {what} {:?} does not match frame 0 {:?}",
                    t.shape(),
                    self.img0.shape()
                )));
            }
        }
        if self.base_x.dtype() != DType::F32
            || self.base_y.dtype() != DType::F32
            || self.base_x.shape() != [w]
            || self.base_y.shape() != [h]
        {
            return Err(Error::Shape(format!(
                "rife: the grid must be float32 ({w},) and ({h},), got {:?} and {:?}",
                self.base_x.shape(),
                self.base_y.shape()
            )));
        }
        word(n * STATE_CHANNELS * h * w, "state elements")?;
        Ok((n, h, w))
    }
}

fn check_state(state: &Tensor, n: usize, h: usize, w: usize) -> Result<()> {
    if images(state, STATE_CHANNELS, "state")? != [n, STATE_CHANNELS, h, w] {
        return Err(Error::Shape(format!(
            "rife: state {:?} does not match the frames ({n}, _, {h}, {w})",
            state.shape()
        )));
    }
    Ok(())
}

/// A block's input at (`hs`, `ws`), the frame resized by `1 / s`: 28
/// channels from the sources warped by `state`'s flow, or 15 for the first
/// block (`state` is None). `t` is the timestep.
pub fn assemble(
    src: &Sources<'_>,
    state: Option<&Tensor>,
    hs: usize,
    ws: usize,
    s: f64,
    t: f32,
) -> Result<Tensor> {
    let (n, h, w) = src.dims()?;
    if let Some(state) = state {
        check_state(state, n, h, w)?;
    }
    if hs == 0 || ws == 0 {
        return Err(Error::Shape("rife: empty block resolution".into()));
    }
    let channels = if state.is_some() { 28 } else { 15 };
    let out = Tensor::empty(src.img0.device(), &[n, channels, hs, ws])?;
    // interpolate(scale_factor = 1 / s): torch maps coordinates by
    // 1 / scale_factor, and the flow is then multiplied by 1 / s
    let factor = 1.0 / s;
    let push = [
        word(n, "N")?,
        word(h, "H")?,
        word(w, "W")?,
        word(hs, "block height")?,
        word(ws, "block width")?,
        state.is_none() as u32,
        ((1.0 / factor) as f32).to_bits(),
        t.to_bits(),
        src.per_pixel[0].to_bits(),
        src.per_pixel[1].to_bits(),
        (factor as f32).to_bits(),
    ];
    ASSEMBLE.launch_flat(
        src.img0.device(),
        &[
            Arg::Tensor(src.img0),
            Arg::Tensor(src.img1),
            Arg::Tensor(src.feat0),
            Arg::Tensor(src.feat1),
            Arg::Tensor(state.unwrap_or(src.img0)),
            Arg::Tensor(src.base_x),
            Arg::Tensor(src.base_y),
            Arg::Tensor(&out),
        ],
        n * hs * ws,
        &push,
    )?;
    Ok(out)
}

/// Fold a block's last layer `raw` (N, 52, hs / 2, ws / 2) into the state
/// at (`h`, `w`): pixel shuffle, resize by `s`, and add the scaled flow.
/// With `state` None (the first block) a new state is returned; otherwise
/// `state` is updated in place and returned.
pub fn update(raw: &Tensor, state: Option<&Tensor>, h: usize, w: usize, s: f64) -> Result<Tensor> {
    let [n, _, h2, w2] = images(raw, RAW_CHANNELS, "a block's last layer")?;
    if h2 == 0 || w2 == 0 || h == 0 || w == 0 {
        return Err(Error::Shape("rife: empty block output".into()));
    }
    let first = state.is_none();
    let state = match state {
        Some(state) => {
            check_state(state, n, h, w)?;
            state.clone()
        }
        None => Tensor::empty(raw.device(), &[n, STATE_CHANNELS, h, w])?,
    };
    word(n * STATE_CHANNELS * h * w, "state elements")?;
    // interpolate(scale_factor = s) maps coordinates by 1 / s; the flow
    // update is then multiplied by s
    let push = [
        word(n, "N")?,
        word(h, "H")?,
        word(w, "W")?,
        word(h2 * 2, "block height")?,
        word(w2 * 2, "block width")?,
        first as u32,
        ((1.0 / s) as f32).to_bits(),
        (s as f32).to_bits(),
    ];
    UPDATE.launch_flat(
        raw.device(),
        &[Arg::Tensor(raw), Arg::Tensor(&state)],
        n * h * w,
        &push,
    )?;
    Ok(state)
}

/// The generated frame at (`out_h`, `out_w`), the top-left of the padded
/// frame the network ran on: both frames warped by the state's flow and
/// blended by its mask.
///
/// With `still` > 0, a pixel identical in both frames whose flows are
/// under `still` pixels is copied rather than warped (see
/// [`Model::still`]). 0 is the network as published.
pub fn blend(
    src: &Sources<'_>,
    state: &Tensor,
    out_h: usize,
    out_w: usize,
    still: f32,
) -> Result<Tensor> {
    let (n, h, w) = src.dims()?;
    check_state(state, n, h, w)?;
    if out_h == 0 || out_w == 0 || out_h > h || out_w > w {
        return Err(Error::Shape(format!(
            "rife: output size ({out_h}, {out_w}) must be within the frame ({h}, {w})"
        )));
    }
    let out = Tensor::empty(src.img0.device(), &[n, 3, out_h, out_w])?;
    let push = [
        word(n, "N")?,
        word(h, "H")?,
        word(w, "W")?,
        word(out_h, "output height")?,
        word(out_w, "output width")?,
        src.per_pixel[0].to_bits(),
        src.per_pixel[1].to_bits(),
        still.max(0.0).to_bits(),
    ];
    BLEND.launch_flat(
        src.img0.device(),
        &[
            Arg::Tensor(src.img0),
            Arg::Tensor(src.img1),
            Arg::Tensor(state),
            Arg::Tensor(src.base_x),
            Arg::Tensor(src.base_y),
            Arg::Tensor(&out),
        ],
        n * out_h * out_w,
        &push,
    )?;
    Ok(out)
}

// ── the network ──────────────────────────────────────────────────────────

/// `leaky_relu`'s slope everywhere in the network.
const SLOPE: f32 = 0.2;
/// Block i estimates the flow at 1 / (BLOCK_SCALES[i] / scale) of the frame.
const BLOCK_SCALES: [f64; 5] = [16.0, 8.0, 4.0, 2.0, 1.0];
/// Flow scales the network's size arithmetic is exact for.
pub const SCALES: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// The multiple a frame's height and width must be of at flow scale
/// `scale`: the coarsest block works at 1/16 of the scaled frame, and its
/// first two convolutions halve that twice more.
pub fn size_multiple(scale: f64) -> Result<usize> {
    if !SCALES.contains(&scale) {
        return Err(Error::Invalid(format!(
            "rife: scale must be one of {SCALES:?}, got {scale}"
        )));
    }
    Ok((64.0 / scale).round() as usize)
}

struct Conv {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
}

impl Conv {
    fn load(
        get: &mut dyn FnMut(&str) -> Result<Tensor>,
        name: &str,
        stride: usize,
    ) -> Result<Conv> {
        Ok(Conv {
            weight: get(&format!("{name}.weight"))?,
            bias: get(&format!("{name}.bias"))?,
            stride,
        })
    }

    /// `leaky_relu(conv(x) * beta + residual)`, 3x3 with padding 1.
    fn run(&self, x: &Tensor, beta: Option<&Tensor>, residual: Option<&Tensor>) -> Result<Tensor> {
        conv2d_fused(
            x,
            &self.weight,
            Some(&self.bias),
            &[self.stride],
            &[1],
            &[1],
            1,
            Epilogue {
                scale: beta,
                residual,
                negative_slope: Some(SLOPE),
            },
        )
    }
}

struct Block {
    conv0: [Conv; 2],
    /// Eight residual convolutions, each with its per-channel `beta`.
    residual: Vec<(Conv, Tensor)>,
    /// The transposed convolution to 52 channels.
    last: (Tensor, Tensor),
}

/// A frame as the network takes it: padded to the size multiple, with its
/// encoder features. Both depend on the frame alone, so a stream prepares
/// each frame once and uses it in two pairs.
pub struct Prepared {
    /// (N, 3, H, W), H and W multiples of [`size_multiple`].
    pub frame: Tensor,
    /// (N, 4, H, W), from [`Model::encode`].
    pub features: Tensor,
}

/// The warp grid for one frame size: `linspace(-1, 1, n)` along each axis
/// and one pixel of flow in grid units.
struct Grid {
    h: usize,
    w: usize,
    base_x: Tensor,
    base_y: Tensor,
    per_pixel: [f32; 2],
}

/// numpy's `linspace(-1, 1, n, dtype=float32)`: computed in float64 as
/// `i * step - 1`, the last element exactly 1, then rounded to float32.
/// The plain network builds its grid with numpy, and this must give the
/// same bits.
fn linspace(n: usize) -> Vec<f32> {
    let step = 2.0f64 / (n as f64 - 1.0);
    (0..n)
        .map(|i| {
            if i + 1 == n && n > 1 {
                1.0
            } else {
                (i as f64 * step - 1.0) as f32
            }
        })
        .collect()
}

/// RIFE v4.26's fused forward pass.
pub struct Model {
    encoder: [Conv; 3],
    encoder_last: (Tensor, Tensor),
    blocks: Vec<Block>,
    grid: Mutex<Option<Grid>>,
    /// Pixels that are identical in both frames and that the network's
    /// flows move by less than this many pixels are copied to the output
    /// instead of warped. 0, the default, is the network as published. A
    /// captured window wants it: most of it is text and interface that
    /// is not moving, and resampling it makes it shimmer against the
    /// frames shown as they are. How much depends on the flow scale, as
    /// the network gives static text more false motion the coarser it
    /// estimates the flow: 1 is enough at scale 1, 0.5 needs 4.
    pub still: f32,
}

impl Model {
    /// Build the network from its weights. `get` returns the tensor of a
    /// checkpoint name (`encode.cnn0.weight`, `block3.convblock.5.beta`,
    /// ...); the names are the authors'.
    pub fn load(mut get: impl FnMut(&str) -> Result<Tensor>) -> Result<Model> {
        let get: &mut dyn FnMut(&str) -> Result<Tensor> = &mut get;
        let encoder = [
            Conv::load(get, "encode.cnn0", 2)?,
            Conv::load(get, "encode.cnn1", 1)?,
            Conv::load(get, "encode.cnn2", 1)?,
        ];
        let encoder_last = (get("encode.cnn3.weight")?, get("encode.cnn3.bias")?);
        let mut blocks = Vec::with_capacity(BLOCK_SCALES.len());
        for i in 0..BLOCK_SCALES.len() {
            let name = format!("block{i}");
            let conv0 = [
                Conv::load(get, &format!("{name}.conv0.0.0"), 2)?,
                Conv::load(get, &format!("{name}.conv0.1.0"), 2)?,
            ];
            let mut residual = Vec::with_capacity(8);
            for j in 0..8 {
                let conv = Conv::load(get, &format!("{name}.convblock.{j}.conv"), 1)?;
                residual.push((conv, get(&format!("{name}.convblock.{j}.beta"))?));
            }
            let last = (
                get(&format!("{name}.lastconv.0.weight"))?,
                get(&format!("{name}.lastconv.0.bias"))?,
            );
            blocks.push(Block {
                conv0,
                residual,
                last,
            });
        }
        Ok(Model {
            encoder,
            encoder_last,
            blocks,
            grid: Mutex::new(None),
            still: 0.0,
        })
    }

    /// The encoder features (N, 4, H, W) of a padded frame (N, 3, H, W).
    pub fn encode(&self, frame: &Tensor) -> Result<Tensor> {
        let _no_grad = autograd::no_grad();
        images(frame, 3, "a frame")?;
        let mut x = self.encoder[0].run(frame, None, None)?;
        x = self.encoder[1].run(&x, None, None)?;
        x = self.encoder[2].run(&x, None, None)?;
        conv_transpose2d(
            &x,
            &self.encoder_last.0,
            Some(&self.encoder_last.1),
            &[2],
            &[1],
            &[0],
            1,
            &[1],
        )
    }

    /// Pad nothing, encode: a frame already at the size multiple, made ready.
    pub fn prepare(&self, frame: Tensor) -> Result<Prepared> {
        let features = self.encode(&frame)?;
        Ok(Prepared { frame, features })
    }

    fn with_grid<T>(
        &self,
        device: &Device,
        h: usize,
        w: usize,
        f: impl FnOnce(&Grid) -> Result<T>,
    ) -> Result<T> {
        let mut slot = self.grid.lock().unwrap_or_else(|e| e.into_inner());
        if !slot.as_ref().is_some_and(|g| g.h == h && g.w == w) {
            *slot = Some(Grid {
                h,
                w,
                base_x: Tensor::from_slice(device, &linspace(w), &[w])?,
                base_y: Tensor::from_slice(device, &linspace(h), &[h])?,
                per_pixel: [
                    (2.0f64 / (w as f64 - 1.0)) as f32,
                    (2.0f64 / (h as f64 - 1.0)) as f32,
                ],
            });
        }
        f(slot.as_ref().expect("just set"))
    }

    /// The frame at time `t` between `a` (0) and `b` (1), with the flow
    /// estimated at `scale` of the resolution, written at (`out_h`,
    /// `out_w`): the top-left of the padded frames.
    pub fn interpolate(
        &self,
        a: &Prepared,
        b: &Prepared,
        t: f32,
        scale: f64,
        out_h: usize,
        out_w: usize,
    ) -> Result<Tensor> {
        let _no_grad = autograd::no_grad();
        let step = size_multiple(scale)?;
        let [_, _, h, w] = images(&a.frame, 3, "frame 0")?;
        if h % step != 0 || w % step != 0 || h == 0 || w == 0 {
            return Err(Error::Shape(format!(
                "rife: frame size {w}x{h} must be a multiple of {step} at scale {scale}"
            )));
        }
        self.with_grid(a.frame.device(), h, w, |grid| {
            let src = Sources {
                img0: &a.frame,
                img1: &b.frame,
                feat0: &a.features,
                feat1: &b.features,
                base_x: &grid.base_x,
                base_y: &grid.base_y,
                per_pixel: grid.per_pixel,
            };
            let mut state: Option<Tensor> = None;
            for (block, block_scale) in self.blocks.iter().zip(BLOCK_SCALES) {
                let s = block_scale / scale;
                // interpolate(scale_factor = 1 / s)'s output size
                let (hs, ws) = (
                    (h as f64 * (1.0 / s)).floor() as usize,
                    (w as f64 * (1.0 / s)).floor() as usize,
                );
                let mut x = assemble(&src, state.as_ref(), hs, ws, s, t)?;
                for conv in &block.conv0 {
                    x = conv.run(&x, None, None)?;
                }
                for (conv, beta) in &block.residual {
                    x = conv.run(&x, Some(beta), Some(&x))?;
                }
                let raw = conv_transpose2d(
                    &x,
                    &block.last.0,
                    Some(&block.last.1),
                    &[2],
                    &[1],
                    &[0],
                    1,
                    &[1],
                )?;
                state = Some(update(&raw, state.as_ref(), h, w, s)?);
            }
            let state = state.as_ref().expect("five blocks ran");
            blend(&src, state, out_h, out_w, self.still)
        })
    }
}

#[cfg(test)]
mod profile {
    //! Not a test: where a frame's time goes, stage by stage.
    //! `cargo test --release -p grilly-video rife_stages -- --ignored --nocapture`
    //! Needs the converted weights (GRILLY_RIFE_WEIGHTS or the default cache)
    //! and an idle GPU.
    use super::*;
    use std::time::Instant;

    fn weights() -> std::path::PathBuf {
        if let Some(p) = std::env::var_os("GRILLY_RIFE_WEIGHTS") {
            return p.into();
        }
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
        std::path::PathBuf::from(home.unwrap_or_default())
            .join(".cache/grilly/rife/rife-v4.26.safetensors")
    }

    #[test]
    #[ignore = "a measurement; needs the weights and an idle GPU"]
    fn rife_stages() {
        let device = Device::default_device().unwrap();
        let file =
            grilly_infer::safetensors::SafeTensorsFile::open(weights()).expect("RIFE weights");
        let names = file.keys();
        let get = |name: &str| -> Result<Tensor> {
            // the authors' names, or blocks.N. for blockN.
            let other = name
                .strip_prefix("block")
                .and_then(|rest| rest.split_once('.'))
                .map(|(index, rest)| format!("blocks.{index}.{rest}"));
            let stored = match other {
                Some(other) if !names.iter().any(|n| n == name) => other,
                _ => name.to_string(),
            };
            file.tensor(&device, &stored)
                .map_err(|e| Error::Invalid(format!("{name}: {e}")))
        };
        let model = Model::load(get).unwrap();
        let (h, w, scale) = (1088usize, 1920usize, 1.0f64);
        let frame = |seed: u32| {
            let mut x = seed.wrapping_mul(2654435761).wrapping_add(7);
            let v: Vec<f32> = (0..3 * h * w)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x >> 8) as f32 / (1u32 << 24) as f32
                })
                .collect();
            Tensor::from_slice(&device, &v, &[1, 3, h, w]).unwrap()
        };
        let sync = || device.synchronize().unwrap();
        let (a, b) = (
            model.prepare(frame(1)).unwrap(),
            model.prepare(frame(2)).unwrap(),
        );
        model.interpolate(&a, &b, 0.5, scale, h, w).unwrap();
        sync();

        let mut times: Vec<(String, f64)> = Vec::new();
        let reps = 5;
        for rep in 0..reps {
            let _ng = autograd::no_grad();
            let mut add = |name: String, t: Instant| {
                sync();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if let Some(e) = times.iter_mut().find(|(n, _)| *n == name) {
                    e.1 += ms / reps as f64;
                } else {
                    times.push((name, ms / reps as f64));
                }
                let _ = rep;
            };
            let t = Instant::now();
            model.encode(&a.frame).unwrap();
            add("encoder (once per new frame)".into(), t);
            model
                .with_grid(&device, h, w, |grid| {
                    let src = Sources {
                        img0: &a.frame,
                        img1: &b.frame,
                        feat0: &a.features,
                        feat1: &b.features,
                        base_x: &grid.base_x,
                        base_y: &grid.base_y,
                        per_pixel: grid.per_pixel,
                    };
                    let mut state: Option<Tensor> = None;
                    for (i, (block, bs)) in model.blocks.iter().zip(BLOCK_SCALES).enumerate() {
                        let s = bs / scale;
                        let (hs, ws) = (
                            (h as f64 * (1.0 / s)).floor() as usize,
                            (w as f64 * (1.0 / s)).floor() as usize,
                        );
                        let t = Instant::now();
                        let mut x = assemble(&src, state.as_ref(), hs, ws, s, 0.5)?;
                        add(format!("block{i} assemble"), t);
                        for (j, conv) in block.conv0.iter().enumerate() {
                            let t = Instant::now();
                            x = conv.run(&x, None, None)?;
                            add(format!("block{i} conv0.{j} -> {:?}", x.shape()), t);
                        }
                        let t = Instant::now();
                        for (conv, beta) in &block.residual {
                            x = conv.run(&x, Some(beta), Some(&x))?;
                        }
                        add(format!("block{i} 8 residual convs at {:?}", x.shape()), t);
                        let t = Instant::now();
                        let raw = conv_transpose2d(
                            &x,
                            &block.last.0,
                            Some(&block.last.1),
                            &[2],
                            &[1],
                            &[0],
                            1,
                            &[1],
                        )?;
                        add(format!("block{i} transpose -> {:?}", raw.shape()), t);
                        let t = Instant::now();
                        state = Some(update(&raw, state.as_ref(), h, w, s)?);
                        add(format!("block{i} update"), t);
                    }
                    let t = Instant::now();
                    blend(&src, state.as_ref().unwrap(), h, w, 0.0)?;
                    add("blend".into(), t);
                    Ok(())
                })
                .unwrap();
        }
        let total: f64 = times.iter().skip(1).map(|(_, ms)| ms).sum();
        println!("{w}x{h} at scale {scale}, stage by stage (synchronised after each):");
        for (name, ms) in &times {
            println!("  {ms:6.2} ms  {name}");
        }
        println!("  {total:6.2} ms  per generated frame, without the encoder");
    }
}
