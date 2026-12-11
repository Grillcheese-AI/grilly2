//! `F.interpolate` (nearest, bilinear) and `F.grid_sample` on 4-d inputs.

use grilly_core::{Arg, DType, Error, Result, Tensor};

use crate::kernels;
use crate::math::record;

fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Shape(format!("{what} = {v} exceeds u32")))
}

fn check_4d(op: &str, what: &str, t: &Tensor) -> Result<()> {
    if t.dtype() != DType::F32 {
        return Err(Error::NotImplemented(format!(
            "{op}: {what} of dtype {}",
            t.dtype().name()
        )));
    }
    if t.dim() != 4 {
        return Err(Error::Shape(format!(
            "{op}: expected a 4-d {what}, got shape {:?}",
            t.shape()
        )));
    }
    Ok(())
}

// ── interpolate ──────────────────────────────────────────────────────────

/// `F.interpolate`'s `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resize {
    Nearest,
    Bilinear,
}

/// The source step per output index along one axis, in float32 as torch
/// computes it (`area_pixel_compute_scale`, `compute_scales_value`).
fn axis_scale(input: usize, output: usize, factor: Option<f64>, align_corners: bool) -> f32 {
    if align_corners {
        if output > 1 {
            (input - 1) as f32 / (output - 1) as f32
        } else {
            0.0
        }
    } else {
        match factor {
            Some(f) if f > 0.0 => (1.0 / f) as f32,
            _ => input as f32 / output as f32,
        }
    }
}

/// `F.interpolate(input, size=(out_h, out_w), mode, align_corners)` on a
/// (N, C, H, W) input. `scale_factor` is the pair torch would use for the
/// coordinate map when the caller gave `scale_factor` rather than `size`
/// (`None` uses in / out). `align_corners` applies to bilinear only.
pub fn interpolate(
    input: &Tensor,
    out_h: usize,
    out_w: usize,
    mode: Resize,
    align_corners: bool,
    scale_factor: Option<[f64; 2]>,
) -> Result<Tensor> {
    check_4d("interpolate", "input", input)?;
    let s = input.shape();
    let (n, c, h, w) = (s[0], s[1], s[2], s[3]);
    if h == 0 || w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Shape(format!(
            "interpolate: input {s:?} and output size ({out_h}, {out_w}) must be non-empty"
        )));
    }
    let align = align_corners && mode == Resize::Bilinear;
    let push = [
        u32_of(n * c, "planes")?,
        u32_of(h, "height")?,
        u32_of(w, "width")?,
        u32_of(out_h, "output height")?,
        u32_of(out_w, "output width")?,
        (mode == Resize::Bilinear) as u32,
        align as u32,
        0,
        axis_scale(h, out_h, scale_factor.map(|f| f[0]), align).to_bits(),
        axis_scale(w, out_w, scale_factor.map(|f| f[1]), align).to_bits(),
    ];
    for t in [n * c * h * w, n * c * out_h * out_w] {
        u32_of(t, "interpolate: element count")?;
    }
    let mut out = Tensor::empty(input.device(), &[n, c, out_h, out_w])?;
    kernels::RESIZE.launch_flat(
        input.device(),
        &[Arg::Tensor(input), Arg::Tensor(&out)],
        out.numel(),
        &push,
    )?;
    let in_shape = [n, c, h, w];
    let name = match mode {
        Resize::Nearest => "UpsampleNearest2DBackward0",
        Resize::Bilinear => "UpsampleBilinear2DBackward0",
    };
    record(name, &[input], &mut out, &[], false, move |gy, _, _| {
        let dx = Tensor::empty(gy.device(), &in_shape)?;
        let mut back = push;
        back[7] = 1;
        kernels::RESIZE.launch_flat(
            gy.device(),
            &[Arg::Tensor(gy), Arg::Tensor(&dx)],
            dx.numel(),
            &back,
        )?;
        Ok(vec![Some(dx)])
    })?;
    Ok(out)
}

// ── grid_sample ──────────────────────────────────────────────────────────

/// `F.grid_sample`'s `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample {
    Bilinear,
    Nearest,
}

/// `F.grid_sample`'s `padding_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    Zeros,
    Border,
}

/// `F.grid_sample(input, grid, mode, padding_mode, align_corners)`: input
/// (N, C, H, W), grid (N, OH, OW, 2) of (x, y) in [-1, 1].
///
/// Differentiable with respect to `grid`. The gradient with respect to
/// `input` scatters each output into four input pixels, which this
/// backend has no deterministic kernel for yet; asking for it is an error
/// at `backward`, not a silent zero.
pub fn grid_sample(
    input: &Tensor,
    grid: &Tensor,
    mode: Sample,
    padding: Padding,
    align_corners: bool,
) -> Result<Tensor> {
    check_4d("grid_sample", "input", input)?;
    check_4d("grid_sample", "grid", grid)?;
    let (s, g) = (input.shape(), grid.shape());
    if g[0] != s[0] || g[3] != 2 {
        return Err(Error::Shape(format!(
            "grid_sample: grid {g:?} must be (N, H_out, W_out, 2) with N = {} to match input {s:?}",
            s[0]
        )));
    }
    if s[2] == 0 || s[3] == 0 {
        return Err(Error::Shape(format!(
            "grid_sample: input {s:?} has no pixels"
        )));
    }
    let (n, c, oh, ow) = (s[0], s[1], g[1], g[2]);
    for t in [input.numel(), n * c * oh * ow, grid.numel()] {
        u32_of(t, "grid_sample: element count")?;
    }
    let push = [
        u32_of(n, "N")?,
        u32_of(c, "C")?,
        u32_of(s[2], "H")?,
        u32_of(s[3], "W")?,
        u32_of(oh, "H_out")?,
        u32_of(ow, "W_out")?,
        (mode == Sample::Nearest) as u32,
        (padding == Padding::Border) as u32,
        align_corners as u32,
        0,
    ];
    let mut out = Tensor::empty(input.device(), &[n, c, oh, ow])?;
    kernels::GRID_SAMPLE.launch_flat(
        input.device(),
        &[
            Arg::Tensor(input),
            Arg::Tensor(grid),
            Arg::Tensor(input),
            Arg::Tensor(&out),
        ],
        out.numel(),
        &push,
    )?;
    let grid_shape = g.to_vec();
    record(
        "GridSampler2DBackward0",
        &[input, grid],
        &mut out,
        &[input, grid],
        false,
        move |gy, saved, needs| {
            if needs[0] {
                return Err(Error::NotImplemented(
                    "grid_sample: the gradient with respect to input (only the gradient with \
                     respect to grid is implemented; detach the input, or keep it out of the graph)"
                        .into(),
                ));
            }
            if !needs[1] {
                return Ok(vec![None, None]);
            }
            let dgrid = Tensor::empty(gy.device(), &grid_shape)?;
            let mut back = push;
            back[9] = 1;
            kernels::GRID_SAMPLE.launch_flat(
                gy.device(),
                &[
                    Arg::Tensor(&saved[0]),
                    Arg::Tensor(&saved[1]),
                    Arg::Tensor(gy),
                    Arg::Tensor(&dgrid),
                ],
                dgrid.numel() / 2,
                &back,
            )?;
            Ok(vec![None, Some(dgrid)])
        },
    )?;
    Ok(out)
}
