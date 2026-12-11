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

use grilly_core::{Arg, DType, Error, Kernel, Result, Tensor};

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
    push_words: 7,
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
pub fn blend(src: &Sources<'_>, state: &Tensor, out_h: usize, out_w: usize) -> Result<Tensor> {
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
