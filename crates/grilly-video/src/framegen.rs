//! Frame generation by motion compensation: no model, kernels only.
//!
//! [`motion`] estimates a block vector field between two frames by block
//! matching, coarse to fine: a wide one-sided search on half-resolution
//! luma (whose motion m, in half-resolution pixels, is the full-resolution
//! symmetric d), then a narrow symmetric one at full resolution around it,
//! then a 3x3 median. [`interpolate`] warps both frames to time t
//! along that field and blends them, taking the nearer frame where they
//! disagree (occlusion).
//!
//! Each block's vector d is symmetric about the in-between frame: the
//! block's content is at p - d in A and p + d in B, so the motion from A to
//! B is 2d, in whole pixels. That keeps every output pixel covered, which a
//! forward warp from A alone would not.

use grilly_core::{Arg, DType, Error, Kernel, Result, Tensor};

const LUMA: Kernel = Kernel {
    shader: "g2-mc-luma",
    bindings: 2,
    push_words: 4,
    local_size: [256, 1, 1],
};
const SEARCH: Kernel = Kernel {
    shader: "g2-mc-search",
    bindings: 5,
    push_words: 8,
    local_size: [64, 1, 1],
};
const SMOOTH: Kernel = Kernel {
    shader: "g2-mc-smooth",
    bindings: 2,
    push_words: 2,
    local_size: [256, 1, 1],
};
const WARP: Kernel = Kernel {
    shader: "g2-mc-warp",
    bindings: 4,
    push_words: 9,
    local_size: [256, 1, 1],
};

pub const KERNELS: &[Kernel] = &[LUMA, SEARCH, SMOOTH, WARP];

/// The full-resolution refinement searches this far around the coarse answer.
const REFINE: u32 = 2;

fn frame_dims(t: &Tensor, what: &str) -> Result<(usize, usize)> {
    if t.dtype() != DType::F32 || t.dim() != 3 || t.shape()[0] != 3 {
        return Err(Error::Shape(format!(
            "{what}: expected a float32 (3, H, W) frame, got {:?} {:?}",
            t.dtype(),
            t.shape()
        )));
    }
    Ok((t.shape()[1], t.shape()[2]))
}

fn check_pair(a: &Tensor, b: &Tensor, block: usize) -> Result<(usize, usize)> {
    let (h, w) = frame_dims(a, "a")?;
    if frame_dims(b, "b")? != (h, w) {
        return Err(Error::Shape(format!(
            "frames differ in size: {:?} and {:?}",
            a.shape(),
            b.shape()
        )));
    }
    if block < 4 || !block.is_multiple_of(2) {
        return Err(Error::Invalid(format!(
            "block must be even and at least 4, got {block}"
        )));
    }
    if h < block || w < block {
        return Err(Error::Shape(format!(
            "a {w}x{h} frame is smaller than one {block}x{block} block"
        )));
    }
    Ok((h, w))
}

fn luma(frame: &Tensor, w: usize, h: usize, scale: usize) -> Result<Tensor> {
    let (lw, lh) = (w / scale, h / scale);
    let out = Tensor::empty_typed(frame.device(), &[lh, lw], DType::F32)?;
    LUMA.launch_flat(
        frame.device(),
        &[Arg::Storage(frame), Arg::Storage(&out)],
        lw * lh,
        &[w as u32, h as u32, scale as u32, frame.offset() as u32],
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn search(
    la: &Tensor,
    lb: &Tensor,
    init: &Tensor,
    init_mul: u32,
    forward: bool,
    bw: usize,
    nbx: usize,
    nby: usize,
    radius: u32,
) -> Result<(Tensor, Tensor)> {
    let dev = la.device();
    let (lh, lw) = (la.shape()[0], la.shape()[1]);
    let vectors = Tensor::empty_typed(dev, &[nby, nbx, 2], DType::I32)?;
    let cost = Tensor::empty_typed(dev, &[nby, nbx], DType::F32)?;
    SEARCH.launch_flat(
        dev,
        &[
            Arg::Storage(la),
            Arg::Storage(lb),
            Arg::Storage(init),
            Arg::Storage(&vectors),
            Arg::Storage(&cost),
        ],
        nbx * nby * 64,
        &[
            lw as u32,
            lh as u32,
            bw as u32,
            nbx as u32,
            nby as u32,
            radius,
            init_mul,
            u32::from(forward),
        ],
    )?;
    Ok((vectors, cost))
}

/// The block vector field between frames `a` and `b`, (H/block, W/block, 2)
/// int32 (x, y): each block's content is at p - d in `a` and p + d in `b`.
/// Also returns each block's matching cost, the mean absolute luma
/// difference at the chosen vector (0 is a perfect match).
///
/// `radius` bounds the coarse search, in half-resolution pixels: motion
/// from `a` to `b` of up to about 2 * radius pixels each way is found.
pub fn motion(a: &Tensor, b: &Tensor, block: usize, radius: u32) -> Result<(Tensor, Tensor)> {
    let (h, w) = check_pair(a, b, block)?;
    if radius == 0 || radius > 64 {
        return Err(Error::Invalid(format!(
            "radius must be 1..=64, got {radius}"
        )));
    }
    let (nbx, nby) = (w / block, h / block);
    let dev = a.device();
    let zero = Tensor::empty_typed(dev, &[2], DType::I32)?;
    let (ha, hb) = (luma(a, w, h, 2)?, luma(b, w, h, 2)?);
    let (coarse, _) = search(&ha, &hb, &zero, 0, true, block / 2, nbx, nby, radius)?;
    let (fa, fb) = (luma(a, w, h, 1)?, luma(b, w, h, 1)?);
    let (fine, cost) = search(&fa, &fb, &coarse, 1, false, block, nbx, nby, REFINE)?;
    let smooth = Tensor::empty_typed(dev, &[nby, nbx, 2], DType::I32)?;
    SMOOTH.launch_flat(
        dev,
        &[Arg::Storage(&fine), Arg::Storage(&smooth)],
        nbx * nby,
        &[nbx as u32, nby as u32],
    )?;
    Ok((smooth, cost))
}

/// The frame at time `t` in [0, 1] between `a` (t = 0) and `b` (t = 1),
/// along a field from [`motion`] made with the same `block`.
pub fn interpolate(
    a: &Tensor,
    b: &Tensor,
    vectors: &Tensor,
    t: f32,
    block: usize,
    occlusion: f32,
) -> Result<Tensor> {
    let (h, w) = check_pair(a, b, block)?;
    let (nbx, nby) = (w / block, h / block);
    if vectors.dtype() != DType::I32 || vectors.shape() != [nby, nbx, 2] {
        return Err(Error::Shape(format!(
            "vectors: expected int32 ({nby}, {nbx}, 2) for {block}-pixel blocks, got {:?} {:?}",
            vectors.dtype(),
            vectors.shape()
        )));
    }
    if !(0.0..=1.0).contains(&t) {
        return Err(Error::Invalid(format!("t must be in [0, 1], got {t}")));
    }
    let out = Tensor::empty_typed(a.device(), &[3, h, w], DType::F32)?;
    WARP.launch_flat(
        a.device(),
        &[
            Arg::Storage(a),
            Arg::Storage(b),
            Arg::Storage(vectors),
            Arg::Storage(&out),
        ],
        w * h,
        &[
            w as u32,
            h as u32,
            block as u32,
            nbx as u32,
            nby as u32,
            a.offset() as u32,
            b.offset() as u32,
            t.to_bits(),
            occlusion.to_bits(),
        ],
    )?;
    Ok(out)
}
