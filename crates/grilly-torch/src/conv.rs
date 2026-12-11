//! `F.conv2d` and `F.conv_transpose2d`, on three kernels.
//!
//! A transposed convolution is a convolution's input gradient, so the two
//! ops share one geometry and trade kernels between forward and backward:
//!
//! | | conv2d | conv_transpose2d |
//! |---|---|---|
//! | forward | g2-conv2d | g2-conv2d-dgrad |
//! | input gradient | g2-conv2d-dgrad | g2-conv2d |
//! | weight gradient | g2-conv2d-wgrad(x, gy) | g2-conv2d-wgrad(gy, x) |
//!
//! Throughout, the geometry is the convolution's: "input" is the larger
//! side (C, H, W) and "output" the side the stride shrinks (K, OH, OW). For
//! conv_transpose2d the roles of its own input and output are swapped.

use grilly_core::generic::{self as k, Reduce};
use grilly_core::{Arg, DType, Error, Result, Tensor};

use crate::kernels;
use crate::math::record;

/// A convolution's shape: everything the three kernels' push block holds.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
}

impl Geometry {
    fn push(&self, has_bias: bool) -> Result<Vec<u32>> {
        let words = [
            self.n,
            self.c,
            self.h,
            self.w,
            self.k,
            self.oh,
            self.ow,
            self.kh,
            self.kw,
            self.stride[0],
            self.stride[1],
            self.padding[0],
            self.padding[1],
            self.dilation[0],
            self.dilation[1],
            self.groups,
            has_bias as usize,
        ];
        words
            .iter()
            .map(|&v| {
                u32::try_from(v)
                    .map_err(|_| Error::Shape(format!("conv2d: dimension {v} exceeds u32")))
            })
            .collect()
    }

    fn input_shape(&self) -> [usize; 4] {
        [self.n, self.c, self.h, self.w]
    }

    fn output_shape(&self) -> [usize; 4] {
        [self.n, self.k, self.oh, self.ow]
    }

    fn weight_shape(&self) -> [usize; 4] {
        [self.k, self.c / self.groups, self.kh, self.kw]
    }

    /// The kernels index with 32-bit arithmetic.
    fn check_size(&self) -> Result<()> {
        for (what, s) in [
            ("input", self.input_shape()),
            ("output", self.output_shape()),
            ("weight", self.weight_shape()),
        ] {
            let n: usize = s.iter().product();
            if n > u32::MAX as usize {
                return Err(Error::Shape(format!(
                    "conv2d: {what} of {n} elements exceeds the kernels' 32-bit indexing"
                )));
            }
        }
        Ok(())
    }
}

fn pair(name: &str, v: &[usize]) -> Result<[usize; 2]> {
    match *v {
        [a] => Ok([a, a]),
        [a, b] => Ok([a, b]),
        _ => Err(Error::Invalid(format!(
            "{name} must be one or two values, got {}",
            v.len()
        ))),
    }
}

fn check_input(op: &str, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<()> {
    for (what, t) in [("input", x), ("weight", w)] {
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
    }
    if let Some(b) = bias {
        if b.dtype() != DType::F32 || b.dim() != 1 {
            return Err(Error::Shape(format!(
                "{op}: bias must be a 1-d float32 tensor, got shape {:?}",
                b.shape()
            )));
        }
    }
    Ok(())
}

// ── the three kernels, untracked ─────────────────────────────────────────

fn bias_arg<'a>(bias: Option<&'a Tensor>, fallback: &'a Tensor) -> Arg<'a> {
    Arg::Tensor(bias.unwrap_or(fallback))
}

/// Which forward kernel runs a convolution. The two give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    /// Tiled when the tiles would be reasonably full, else direct.
    Auto,
    /// g2-conv2d: one invocation per output element.
    Direct,
    /// g2-conv2d-tiled: 64-pixel by 64-channel tiles.
    Tiled,
}

const TILE: usize = 64;
/// Workgroup counts per dimension that every Vulkan device allows.
const MAX_GROUPS: usize = 65_535;

impl Geometry {
    fn tiles(&self) -> (usize, usize) {
        let pixels = self.n * self.oh * self.ow;
        let per_group = (self.k / self.groups).div_ceil(TILE);
        (pixels.div_ceil(TILE), per_group * self.groups)
    }

    /// Whether the tiled kernel can run this shape at all.
    fn tiled_fits(&self) -> bool {
        let (px, ch) = self.tiles();
        px > 0 && ch > 0 && px <= MAX_GROUPS && ch <= MAX_GROUPS
    }

    /// Whether it should: a tile is 64 channels of one group and the
    /// reduction runs in chunks of 16 taps, so narrow groups (depthwise)
    /// and tiny reductions leave the tiles mostly padding.
    fn tiled_pays(&self) -> bool {
        let (kg, taps) = (
            self.k / self.groups,
            self.c / self.groups * self.kh * self.kw,
        );
        kg >= 16 && taps >= 16 && self.n * self.oh * self.ow >= TILE
    }
}

/// out (N, K, OH, OW) = conv(x, w) + bias[k].
fn forward_raw(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    g: &Geometry,
    algo: Algo,
) -> Result<Tensor> {
    let out = Tensor::empty(x.device(), &g.output_shape())?;
    let args = [
        Arg::Tensor(x),
        Arg::Tensor(w),
        bias_arg(bias, w),
        Arg::Tensor(&out),
    ];
    let push = g.push(bias.is_some())?;
    let tiled = match algo {
        Algo::Direct => false,
        Algo::Auto => g.tiled_fits() && g.tiled_pays(),
        Algo::Tiled if g.tiled_fits() => true,
        Algo::Tiled => {
            return Err(Error::Invalid(format!(
                "conv2d: the tiled kernel cannot run {:?} -> {:?} (too many tiles for one launch)",
                g.input_shape(),
                g.output_shape()
            )))
        }
    };
    if out.numel() == 0 {
        return Ok(out);
    }
    if tiled {
        let (px, ch) = g.tiles();
        let local = kernels::CONV2D_TILED.local_size;
        kernels::CONV2D_TILED.launch(
            x.device(),
            &args,
            [px as u32 * local[0], ch as u32 * local[1], 1],
            &push,
        )?;
    } else {
        kernels::CONV2D.launch_flat(x.device(), &args, out.numel(), &push)?;
    }
    Ok(out)
}

/// dx (N, C, H, W) from gy (N, K, OH, OW), plus bias[c].
fn dgrad_raw(gy: &Tensor, w: &Tensor, bias: Option<&Tensor>, g: &Geometry) -> Result<Tensor> {
    let dx = Tensor::empty(gy.device(), &g.input_shape())?;
    kernels::CONV2D_DGRAD.launch_flat(
        gy.device(),
        &[
            Arg::Tensor(gy),
            Arg::Tensor(w),
            bias_arg(bias, w),
            Arg::Tensor(&dx),
        ],
        dx.numel(),
        &g.push(bias.is_some())?,
    )?;
    Ok(dx)
}

/// dw (K, C/G, KH, KW) from x (N, C, H, W) and gy (N, K, OH, OW).
fn wgrad_raw(x: &Tensor, gy: &Tensor, g: &Geometry) -> Result<Tensor> {
    let dw = Tensor::empty(x.device(), &g.weight_shape())?;
    kernels::CONV2D_WGRAD.launch_flat(
        x.device(),
        &[Arg::Tensor(x), Arg::Tensor(gy), Arg::Tensor(&dw)],
        dw.numel() * kernels::CONV2D_WGRAD.local_size[0] as usize,
        &g.push(false)?,
    )?;
    Ok(dw)
}

/// The bias gradient: `t` (N, CH, h, w) summed over everything but CH.
fn channel_sum(t: &Tensor) -> Result<Tensor> {
    let s = t.shape();
    let per = k::reduce(
        &t.reshape(&[s[0], s[1], s[2] * s[3]])?,
        2,
        Reduce::Sum,
        false,
    )?;
    k::reduce(&per, 0, Reduce::Sum, false)
}

// ── conv2d ───────────────────────────────────────────────────────────────

/// `F.conv2d(input, weight, bias, stride, padding, dilation, groups)` on a
/// batched (N, C, H, W) input with zero padding. `stride`, `padding` and
/// `dilation` take one value or (height, width).
pub fn conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
) -> Result<Tensor> {
    conv2d_with(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        Algo::Auto,
    )
}

/// [`conv2d`] with the forward kernel chosen by the caller (for tests and
/// measurements; the result does not depend on it).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_with(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
    algo: Algo,
) -> Result<Tensor> {
    check_input("conv2d", input, weight, bias)?;
    let (stride, padding, dilation) = (
        pair("stride", stride)?,
        pair("padding", padding)?,
        pair("dilation", dilation)?,
    );
    let (xs, ws) = (input.shape(), weight.shape());
    if groups == 0 || stride.contains(&0) || dilation.contains(&0) {
        return Err(Error::Invalid(
            "conv2d: groups, stride and dilation must be positive".into(),
        ));
    }
    if xs[1] % groups != 0 || ws[0] % groups != 0 || ws[1] * groups != xs[1] {
        return Err(Error::Shape(format!(
            "conv2d: input {xs:?} and weight {ws:?} do not match groups={groups} \
             (expected weight[1] * groups == input channels, and both channel counts divisible)"
        )));
    }
    if let Some(b) = bias {
        if b.shape()[0] != ws[0] {
            return Err(Error::Shape(format!(
                "conv2d: bias of {} elements for {} output channels",
                b.shape()[0],
                ws[0]
            )));
        }
    }
    if ws[2..].contains(&0) {
        return Err(Error::Shape(format!("conv2d: empty kernel {ws:?}")));
    }
    let out_size = |d: usize| -> Result<usize> {
        let span = dilation[d] * (ws[2 + d] - 1) + 1;
        let padded = xs[2 + d] + 2 * padding[d];
        if padded < span {
            return Err(Error::Shape(format!(
                "conv2d: kernel {:?} (dilated {span}) is larger than the padded input {padded}",
                &ws[2..]
            )));
        }
        Ok((padded - span) / stride[d] + 1)
    };
    let g = Geometry {
        n: xs[0],
        c: xs[1],
        h: xs[2],
        w: xs[3],
        k: ws[0],
        oh: out_size(0)?,
        ow: out_size(1)?,
        kh: ws[2],
        kw: ws[3],
        stride,
        padding,
        dilation,
        groups,
    };
    g.check_size()?;

    let mut out = forward_raw(input, weight, bias, &g, algo)?;
    let mut inputs = vec![input, weight];
    inputs.extend(bias);
    let has_bias = bias.is_some();
    record(
        "ConvolutionBackward0",
        &inputs,
        &mut out,
        &[input, weight],
        false,
        move |gy, s, needs| {
            let mut grads = vec![
                if needs[0] {
                    Some(dgrad_raw(gy, &s[1], None, &g)?)
                } else {
                    None
                },
                if needs[1] {
                    Some(wgrad_raw(&s[0], gy, &g)?)
                } else {
                    None
                },
            ];
            if has_bias {
                grads.push(if needs[2] {
                    Some(channel_sum(gy)?)
                } else {
                    None
                });
            }
            Ok(grads)
        },
    )?;
    Ok(out)
}

// ── conv_transpose2d ─────────────────────────────────────────────────────

/// `F.conv_transpose2d(input, weight, bias, stride, padding,
/// output_padding, groups, dilation)` on a batched (N, Cin, H, W) input;
/// weight is (Cin, Cout / groups, KH, KW), as in torch.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    output_padding: &[usize],
    groups: usize,
    dilation: &[usize],
) -> Result<Tensor> {
    check_input("conv_transpose2d", input, weight, bias)?;
    let (stride, padding, output_padding, dilation) = (
        pair("stride", stride)?,
        pair("padding", padding)?,
        pair("output_padding", output_padding)?,
        pair("dilation", dilation)?,
    );
    let (xs, ws) = (input.shape(), weight.shape());
    if groups == 0 || stride.contains(&0) || dilation.contains(&0) {
        return Err(Error::Invalid(
            "conv_transpose2d: groups, stride and dilation must be positive".into(),
        ));
    }
    if ws[0] != xs[1] || xs[1] % groups != 0 {
        return Err(Error::Shape(format!(
            "conv_transpose2d: input {xs:?} and weight {ws:?} do not match groups={groups} \
             (expected weight[0] == input channels, divisible by groups)"
        )));
    }
    for d in 0..2 {
        if output_padding[d] >= stride[d].max(dilation[d]) {
            return Err(Error::Invalid(format!(
                "conv_transpose2d: output_padding {output_padding:?} must be smaller than \
                 stride or dilation"
            )));
        }
    }
    if xs[2..].contains(&0) || ws[2..].contains(&0) {
        return Err(Error::Shape(format!(
            "conv_transpose2d: empty input {xs:?} or kernel {ws:?}"
        )));
    }
    let cout = ws[1] * groups;
    if let Some(b) = bias {
        if b.shape()[0] != cout {
            return Err(Error::Shape(format!(
                "conv_transpose2d: bias of {} elements for {cout} output channels",
                b.shape()[0]
            )));
        }
    }
    let out_size = |d: usize| -> Result<usize> {
        let full =
            (xs[2 + d] - 1) * stride[d] + dilation[d] * (ws[2 + d] - 1) + output_padding[d] + 1;
        full.checked_sub(2 * padding[d])
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                Error::Shape(format!(
                    "conv_transpose2d: padding {padding:?} leaves no output for input {xs:?}"
                ))
            })
    };
    // the convolution this is the transpose of: its input is our output
    let g = Geometry {
        n: xs[0],
        c: cout,
        h: out_size(0)?,
        w: out_size(1)?,
        k: xs[1],
        oh: xs[2],
        ow: xs[3],
        kh: ws[2],
        kw: ws[3],
        stride,
        padding,
        dilation,
        groups,
    };
    g.check_size()?;

    let mut out = dgrad_raw(input, weight, bias, &g)?;
    let mut inputs = vec![input, weight];
    inputs.extend(bias);
    let has_bias = bias.is_some();
    record(
        "ConvolutionBackward0",
        &inputs,
        &mut out,
        &[input, weight],
        false,
        move |gy, s, needs| {
            let mut grads = vec![
                if needs[0] {
                    Some(forward_raw(gy, &s[1], None, &g, Algo::Auto)?)
                } else {
                    None
                },
                if needs[1] {
                    Some(wgrad_raw(gy, &s[0], &g)?)
                } else {
                    None
                },
            ];
            if has_bias {
                grads.push(if needs[2] {
                    Some(channel_sum(gy)?)
                } else {
                    None
                });
            }
            Ok(grads)
        },
    )?;
    Ok(out)
}
