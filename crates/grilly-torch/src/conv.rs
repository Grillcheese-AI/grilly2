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
//! g2-conv2d and g2-conv2d-dgrad each have a tiled form, an implicit GEMM
//! through shared memory in three tile shapes, which gives the same bits
//! several times faster and is what runs whenever a layer fills a tile.
//!
//! Throughout, the geometry is the convolution's: "input" is the larger
//! side (C, H, W) and "output" the side the stride shrinks (K, OH, OW). For
//! conv_transpose2d the roles of its own input and output are swapped.

use grilly_core::autograd;
use grilly_core::generic::{self as k, Reduce};
use grilly_core::{Arg, DType, Error, Kernel, Result, Tensor};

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
    /// The 16 geometry words and `last` (has_bias, or the forward kernels'
    /// epilogue flags).
    fn push(&self, last: u32) -> Result<Vec<u32>> {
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
            last as usize,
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

// ── the kernels, untracked ───────────────────────────────────────────────

fn or<'a>(t: Option<&'a Tensor>, fallback: &'a Tensor) -> Arg<'a> {
    Arg::Tensor(t.unwrap_or(fallback))
}

/// Which kernel runs a convolution or a transposed convolution. The
/// choice never changes the result: the tiled kernels give the direct
/// kernels' bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    /// Tiled when the tiles would be reasonably full, else direct.
    Auto,
    /// One invocation per output element (g2-conv2d, g2-conv2d-dgrad).
    Direct,
    /// An implicit GEMM in shared-memory tiles (g2-conv2d-tiled*,
    /// g2-conv2d-dgrad-tiled*).
    Tiled,
    /// An input patch in shared memory, for the shapes a video network
    /// uses most: 3x3 convolutions at stride 1, padding 1 (g2-conv2d-3x3 and
    /// g2-conv2d-3x3-small),
    /// and 4x4 transposed convolutions at stride 2, padding 1
    /// (g2-conv-transpose-4x4s2).
    Patch,
}

/// What a convolution's forward kernel applies after the sum, in this
/// order: `+ bias[k]`, `* scale[k]`, `+ residual`, `leaky_relu`. Each step
/// is rounded on its own, so the result equals the separate ops' bit for
/// bit.
#[derive(Clone, Copy, Default)]
pub struct Epilogue<'a> {
    /// One factor per output channel (K elements, any shape).
    pub scale: Option<&'a Tensor>,
    /// A tensor of the output's shape.
    pub residual: Option<&'a Tensor>,
    /// `leaky_relu`'s slope.
    pub negative_slope: Option<f32>,
}

/// A tile of the tiled kernels: written pixels by `channels` written
/// channels. A layer takes the narrowest tile that holds one group's
/// channels, so its tiles are not mostly padding; a narrower tile is a
/// smaller workgroup. The forward and transposed kernels tile pixels
/// differently (`pixels` and `transposed_pixels`).
struct Tile {
    channels: usize,
    pixels: usize,
    forward: Kernel,
    /// The same tile with 64 pixels, for layers with too few tiles of
    /// `pixels` to fill the GPU.
    narrow: Option<Kernel>,
    transposed_pixels: usize,
    transposed: Kernel,
}

/// Pixels in a narrow forward tile.
const NARROW_PIXELS: usize = 64;
/// Below this many workgroups a layer takes narrow tiles: the GPU has 40
/// compute units, and each wants a few workgroups to hide its waits.
const MIN_WIDE_GROUPS: usize = 160;
/// Transposed layers with fewer written pixels than this stay on the tiled
/// kernel: there the patch kernel's workgroups are too few to fill the GPU.
const MIN_PATCH_PIXELS: usize = 1024;
/// Nor with fewer channels than this, which would leave most of a tile
/// empty (16 is still faster: 0.59 against 0.79 ms on 960x544).
const MIN_PATCH_CHANNELS: usize = 16;

/// A tile of the forward 3x3 patch kernels (g2-conv2d-3x3.inc): written
/// columns, rows and channels per workgroup.
struct PatchTile {
    kernel: Kernel,
    width: usize,
    height: usize,
    channels: usize,
}

impl PatchTile {
    fn groups(&self, g: &Geometry) -> [usize; 3] {
        [
            g.ow.div_ceil(self.width),
            g.oh.div_ceil(self.height),
            g.n * g.k.div_ceil(self.channels),
        ]
    }
}

const PATCH_WIDE: PatchTile = PatchTile {
    kernel: kernels::CONV2D_3X3,
    width: 32,
    height: 8,
    channels: 32,
};
const PATCH_SMALL: PatchTile = PatchTile {
    kernel: kernels::CONV2D_3X3_SMALL,
    width: 16,
    height: 4,
    channels: 16,
};
/// A 3x3 layer that [`PATCH_WIDE`] would cover in fewer workgroups than
/// this takes [`PATCH_SMALL`]. Measured on RX 6750 XT, 8 layers in a row,
/// wide-tile workgroups in brackets: small tiles win at 192 channels on
/// 30x17 [18] (1.35 ms against 1.65 tiled, 1.90 wide), 256 on 15x9 [16]
/// and 32 on 60x34 [10]; wide tiles win at 96 channels on 60x34 [30]
/// (1.08 against 1.42 small, 1.28 tiled) and everything larger. Below the
/// line the small tiles also beat the tiled kernel, so no layer this
/// shape needs it.
const MIN_WIDE_PATCH_GROUPS: usize = 24;

const TILES: [Tile; 3] = [
    Tile {
        channels: 16,
        pixels: 64,
        forward: kernels::CONV2D_TILED_K16,
        narrow: None,
        transposed_pixels: 64,
        transposed: kernels::CONV2D_DGRAD_TILED_K16,
    },
    Tile {
        channels: 32,
        pixels: 128,
        forward: kernels::CONV2D_TILED_K32,
        narrow: Some(kernels::CONV2D_TILED_K32N),
        transposed_pixels: 64,
        transposed: kernels::CONV2D_DGRAD_TILED_K32,
    },
    Tile {
        channels: 64,
        pixels: 128,
        forward: kernels::CONV2D_TILED,
        narrow: Some(kernels::CONV2D_TILED_K64N),
        transposed_pixels: 64,
        transposed: kernels::CONV2D_DGRAD_TILED,
    },
];

fn tile_for(channels_per_group: usize) -> &'static Tile {
    TILES
        .iter()
        .find(|t| channels_per_group <= t.channels)
        .unwrap_or(&TILES[2])
}

/// Workgroup counts per dimension that every Vulkan device allows.
const MAX_GROUPS: usize = 65_535;
/// Below this many terms per output a tile's chunks of 16 are mostly
/// padding, and below this many channels per group so are its columns.
const MIN_TERMS: usize = 16;
const MIN_CHANNELS: usize = 4;

/// The tiled launch for `pixels` written pixels and `per_group` written
/// channels per group: the tile and its workgroup counts, or None when
/// the counts exceed a launch.
fn tiling(
    pixels: usize,
    per_group: usize,
    groups: usize,
    transposed: bool,
) -> Option<(&'static Tile, [u32; 2])> {
    let tile = tile_for(per_group);
    let tile_pixels = if transposed {
        tile.transposed_pixels
    } else {
        tile.pixels
    };
    let (px, ch) = (
        pixels.div_ceil(tile_pixels),
        per_group.div_ceil(tile.channels) * groups,
    );
    (px > 0 && ch > 0 && px <= MAX_GROUPS && ch <= MAX_GROUPS)
        .then_some((tile, [px as u32, ch as u32]))
}

fn choose(algo: Algo, fits: bool, pays: bool, what: &str) -> Result<bool> {
    match algo {
        Algo::Direct => Ok(false),
        Algo::Patch => Err(Error::Invalid(format!(
            "{what}: no patch kernel for this shape"
        ))),
        Algo::Auto => Ok(fits && pays),
        Algo::Tiled if fits => Ok(true),
        Algo::Tiled => Err(Error::Invalid(format!(
            "{what}: the tiled kernel cannot run this shape"
        ))),
    }
}

/// out (N, K, OH, OW) = epilogue(conv(x, w)).
fn forward_raw(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    g: &Geometry,
    algo: Algo,
    epilogue: Epilogue<'_>,
) -> Result<Tensor> {
    let out = Tensor::empty(x.device(), &g.output_shape())?;
    let args = [
        Arg::Tensor(x),
        Arg::Tensor(w),
        or(bias, w),
        Arg::Tensor(&out),
        or(epilogue.scale, w),
        or(epilogue.residual, w),
    ];
    let flags = bias.is_some() as u32
        | (epilogue.scale.is_some() as u32) << 1
        | (epilogue.residual.is_some() as u32) << 2
        | (epilogue.negative_slope.is_some() as u32) << 3;
    let mut push = g.push(flags)?;
    push.push(epilogue.negative_slope.unwrap_or(0.0).to_bits());

    // 3x3, stride 1, padding 1: an input patch in shared memory. (A stride-2
    // version was measured slower than the tiled kernel on every layer of
    // RIFE it applied to, and is not kept.)
    let patch_fits = g.kh == 3
        && g.kw == 3
        && g.stride == [1, 1]
        && g.padding == [1, 1]
        && g.dilation == [1, 1]
        && g.groups == 1;
    let tile = if PATCH_WIDE.groups(g).iter().product::<usize>() >= MIN_WIDE_PATCH_GROUPS {
        &PATCH_WIDE
    } else {
        &PATCH_SMALL
    };
    let patch_groups = tile.groups(g);
    let patch_launchable = patch_groups.iter().all(|&n| n > 0 && n <= MAX_GROUPS);
    let use_patch = match algo {
        Algo::Patch if patch_fits && patch_launchable => true,
        Algo::Patch => {
            return Err(Error::Invalid(
                "conv2d: the patch kernel is for 3x3 convolutions at stride 1, padding 1, \
                 no dilation and no groups"
                    .into(),
            ))
        }
        // where there are channels to fill a tile
        Algo::Auto => patch_fits && patch_launchable && g.k >= MIN_PATCH_CHANNELS,
        _ => false,
    };
    if use_patch {
        if out.numel() > 0 {
            let local = tile.kernel.local_size;
            let threads = [
                patch_groups[0] as u32 * local[0],
                patch_groups[1] as u32 * local[1],
                patch_groups[2] as u32 * local[2],
            ];
            tile.kernel.launch(x.device(), &args, threads, &push)?;
        }
        return Ok(out);
    }

    let (pixels, kg) = (g.n * g.oh * g.ow, g.k / g.groups);
    let terms = g.c / g.groups * g.kh * g.kw;
    let plan = tiling(pixels, kg, g.groups, false);
    let pays = kg >= MIN_CHANNELS
        && terms >= MIN_TERMS
        && plan.is_some_and(|(tile, _)| pixels >= tile.pixels);
    let tiled = choose(algo, plan.is_some(), pays, "conv2d")?;
    if out.numel() == 0 {
        return Ok(out);
    }
    match plan {
        Some((tile, [px, ch])) if tiled => {
            // a layer too small for wide tiles to fill the GPU takes narrow ones
            let (kernel, px) = match tile.narrow {
                Some(narrow) if (px as usize) * (ch as usize) < MIN_WIDE_GROUPS => {
                    (narrow, pixels.div_ceil(NARROW_PIXELS) as u32)
                }
                _ => (tile.forward, px),
            };
            let local = kernel.local_size;
            kernel.launch(x.device(), &args, [px * local[0], ch * local[1], 1], &push)?;
        }
        _ => kernels::CONV2D.launch_flat(x.device(), &args, out.numel(), &push)?,
    }
    Ok(out)
}

/// dx (N, C, H, W) from gy (N, K, OH, OW), plus bias[c].
fn dgrad_raw(
    gy: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    g: &Geometry,
    algo: Algo,
) -> Result<Tensor> {
    let dx = Tensor::empty(gy.device(), &g.input_shape())?;
    let args = [
        Arg::Tensor(gy),
        Arg::Tensor(w),
        or(bias, w),
        Arg::Tensor(&dx),
    ];
    let push = g.push(bias.is_some() as u32)?;

    // 4x4, stride 2, padding 1, no output padding: an input patch in shared memory
    let patch_fits = g.kh == 4
        && g.kw == 4
        && g.stride == [2, 2]
        && g.padding == [1, 1]
        && g.dilation == [1, 1]
        && g.groups == 1
        && g.h == 2 * g.oh
        && g.w == 2 * g.ow;
    let patch_groups = [g.w.div_ceil(32), g.h.div_ceil(8), g.n * g.c.div_ceil(32)];
    let patch_launchable = patch_groups.iter().all(|&n| n > 0 && n <= MAX_GROUPS);
    let use_patch =
        match algo {
            Algo::Patch if patch_fits && patch_launchable => true,
            Algo::Patch => return Err(Error::Invalid(
                "conv_transpose2d: the patch kernel is for 4x4 kernels at stride 2, padding 1, \
                 no output padding, dilation or groups"
                    .into(),
            )),
            Algo::Auto => {
                patch_fits
                    && patch_launchable
                    && g.c >= MIN_PATCH_CHANNELS
                    && g.n * g.h * g.w >= MIN_PATCH_PIXELS
            }
            _ => false,
        };
    if use_patch {
        if dx.numel() > 0 {
            let local = kernels::CONV_TRANSPOSE_4X4S2.local_size;
            let threads = [
                patch_groups[0] as u32 * local[0],
                patch_groups[1] as u32 * local[1],
                patch_groups[2] as u32 * local[2],
            ];
            kernels::CONV_TRANSPOSE_4X4S2.launch(gy.device(), &args, threads, &push)?;
        }
        return Ok(dx);
    }

    // one launch per stride class; the largest class decides whether a
    // launch fits, and a class's share of the taps whether tiling pays
    let (cg, kg) = (g.c / g.groups, g.k / g.groups);
    let class = |d: usize, size: usize, r: usize| (size + g.stride[d] - 1 - r) / g.stride[d];
    let largest = g.n * class(0, g.h, 0) * class(1, g.w, 0);
    let plan = tiling(largest, cg, g.groups, true);
    let terms = kg * g.kh.div_ceil(g.stride[0]) * g.kw.div_ceil(g.stride[1]);
    let unit_dilation = g.dilation == [1, 1];
    let pays = cg >= MIN_CHANNELS
        && terms >= MIN_TERMS
        && plan.is_some_and(|(tile, _)| largest >= tile.transposed_pixels);
    let tiled = choose(
        algo,
        unit_dilation && plan.is_some(),
        pays,
        "conv_transpose2d",
    )?;
    if dx.numel() == 0 {
        return Ok(dx);
    }
    let Some((tile, _)) = plan.filter(|_| tiled) else {
        kernels::CONV2D_DGRAD.launch_flat(gy.device(), &args, dx.numel(), &push)?;
        return Ok(dx);
    };
    let local = tile.transposed.local_size;
    for py in 0..g.stride[0].min(g.h) {
        for px in 0..g.stride[1].min(g.w) {
            let pixels = g.n * class(0, g.h, py) * class(1, g.w, px);
            let tiles = pixels.div_ceil(tile.transposed_pixels) as u32;
            let channels = (cg.div_ceil(tile.channels) * g.groups) as u32;
            let mut class_push = push.clone();
            class_push.extend([py as u32, px as u32]);
            tile.transposed.launch(
                gy.device(),
                &args,
                [tiles * local[0], channels * local[1], 1],
                &class_push,
            )?;
        }
    }
    Ok(dx)
}

/// dw (K, C/G, KH, KW) from x (N, C, H, W) and gy (N, K, OH, OW).
fn wgrad_raw(x: &Tensor, gy: &Tensor, g: &Geometry) -> Result<Tensor> {
    let dw = Tensor::empty(x.device(), &g.weight_shape())?;
    kernels::CONV2D_WGRAD.launch_flat(
        x.device(),
        &[Arg::Tensor(x), Arg::Tensor(gy), Arg::Tensor(&dw)],
        dw.numel() * kernels::CONV2D_WGRAD.local_size[0] as usize,
        &g.push(0)?,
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
    let g = conv2d_geometry(input, weight, bias, stride, padding, dilation, groups)?;
    let mut out = forward_raw(input, weight, bias, &g, algo, Epilogue::default())?;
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
                    Some(dgrad_raw(gy, &s[1], None, &g, Algo::Auto)?)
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

/// `leaky_relu(conv2d(input, weight, bias) * scale + residual)` in one
/// kernel pass, each part optional ([`Epilogue`]): a convolution with the
/// elementwise ops that follow it in a residual block folded in. The
/// result is the separate ops' bit for bit.
///
/// For inference: it records nothing for autograd, and refuses inputs
/// that would need a gradient.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_fused(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
    epilogue: Epilogue<'_>,
) -> Result<Tensor> {
    let g = conv2d_geometry(input, weight, bias, stride, padding, dilation, groups)?;
    let operands = [
        Some(input),
        Some(weight),
        bias,
        epilogue.scale,
        epilogue.residual,
    ];
    if autograd::is_grad_enabled() && operands.iter().flatten().any(|t| t.requires_grad()) {
        return Err(Error::NotImplemented(
            "conv2d_fused with an input that requires grad (it is an inference kernel;              use conv2d and the separate ops, or run under no_grad)"
                .into(),
        ));
    }
    if let Some(scale) = epilogue.scale {
        if scale.dtype() != DType::F32 || scale.numel() != g.k {
            return Err(Error::Shape(format!(
                "conv2d_fused: scale {:?} must hold one float32 per output channel ({})",
                scale.shape(),
                g.k
            )));
        }
    }
    if let Some(residual) = epilogue.residual {
        if residual.dtype() != DType::F32 || residual.shape() != g.output_shape() {
            return Err(Error::Shape(format!(
                "conv2d_fused: residual {:?} must be float32 of the output's shape {:?}",
                residual.shape(),
                g.output_shape()
            )));
        }
    }
    forward_raw(input, weight, bias, &g, Algo::Auto, epilogue)
}

/// Check a convolution's arguments and work out its geometry.
fn conv2d_geometry(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
) -> Result<Geometry> {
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
    Ok(g)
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
    conv_transpose2d_with(
        input,
        weight,
        bias,
        stride,
        padding,
        output_padding,
        groups,
        dilation,
        Algo::Auto,
    )
}

/// [`conv_transpose2d`] with the forward kernel chosen by the caller (for
/// tests and measurements; the result does not depend on it).
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d_with(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: &[usize],
    padding: &[usize],
    output_padding: &[usize],
    groups: usize,
    dilation: &[usize],
    algo: Algo,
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

    let mut out = dgrad_raw(input, weight, bias, &g, algo)?;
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
                    Some(forward_raw(
                        gy,
                        &s[1],
                        None,
                        &g,
                        Algo::Auto,
                        Epilogue::default(),
                    )?)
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
