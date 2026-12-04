//! A LoRA layer's forward in one launch, given its low-rank input (docs/decode.md, section 3).
//!
//! `linear_lora(x, W, b, u, Bl, scale) = linear(x, W, b) + linear(u, Bl) * scale`, with `u = x @ A^T`
//! computed by the caller (one `linear`). The base product and the low-rank term are one launch of
//! `g2-gemv-lora` or `g2-linear-lora`: the kernel `linear` would take for the base (`kernels::use_gemv`),
//! with the low-rank dot, its scale and the add in the epilogue. A LoRA layer is then two launches
//! instead of five (the base, A, B, the scale, the add).
//!
//! The epilogue rounds as the unfused layer does: the low-rank dot summed serially from zero, then
//! multiplied by `scale`, then added. So the result is bit-identical to the unfused layer wherever its
//! `linear(u, Bl)` runs the tiled kernel, which sums a K of 16 or less in that same order; under
//! `gemv_by_shape` it always does (a short input never takes gemv).
//!
//! Inference only: nothing is recorded for autograd. The caller uses it where no gradient is wanted.

use grilly_core::{require_float, Arg, Error, Result, Tensor};

use crate::kernels;

fn u32_dim(n: usize, what: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Shape(format!("{what} = {n} exceeds u32")))
}

pub fn linear_lora(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    u: &Tensor,
    lora_b: &Tensor,
    scale: f32,
) -> Result<Tensor> {
    for t in [Some(input), Some(weight), bias, Some(u), Some(lora_b)].into_iter().flatten() {
        require_float("linear_lora", t.dtype())?;
    }
    let (Some(&in_features), [out_features, w_in]) = (input.shape().last(), weight.shape()) else {
        return Err(Error::Shape(format!(
            "linear_lora: expected input (*, in_features) and weight (out_features, in_features), got {:?} and {:?}",
            input.shape(),
            weight.shape()
        )));
    };
    let out_features = *out_features;
    let rows: usize = input.shape()[..input.dim() - 1].iter().product();
    let [b_out, rank] = lora_b.shape() else {
        return Err(Error::Shape(format!("linear_lora: Bl must be (out_features, rank), got {:?}", lora_b.shape())));
    };
    let rank = *rank;
    let u_rows: usize = u.shape()[..u.dim().max(1) - 1].iter().product();
    if *w_in != in_features
        || *b_out != out_features
        || u.shape().last() != Some(&rank)
        || u_rows != rows
        || rows == 0
        || in_features == 0
        || out_features == 0
        || rank == 0
    {
        return Err(Error::Shape(format!(
            "linear_lora: input {:?}, weight {:?}, u {:?}, Bl {:?} do not agree (u is (*, rank) with input's rows)",
            input.shape(),
            weight.shape(),
            u.shape(),
            lora_b.shape()
        )));
    }
    if let Some(b) = bias {
        if b.shape() != [out_features] {
            return Err(Error::Shape(format!("linear_lora: bias must be ({out_features},), got {:?}", b.shape())));
        }
    }
    let mut out_shape = input.shape().to_vec();
    *out_shape.last_mut().unwrap() = out_features;
    let out = Tensor::empty(input.device(), &out_shape)?;
    let (r, k, n, rk) = (
        u32_dim(rows, "rows")?,
        u32_dim(in_features, "in_features")?,
        u32_dim(out_features, "out_features")?,
        u32_dim(rank, "rank")?,
    );
    let args = [
        Arg::Tensor(input),
        Arg::Tensor(weight),
        Arg::Tensor(bias.unwrap_or(weight)), // unread without a bias
        Arg::Tensor(u),
        Arg::Tensor(lora_b),
        Arg::Tensor(&out),
    ];
    let push = [r, k, n, bias.is_some() as u32, rk, scale.to_bits()];
    if kernels::use_gemv(rows, in_features, out_features) {
        let gx = out_features.min(65_535);
        let threads = [
            u32_dim(gx * 64, "workgroups")?,
            u32_dim(out_features.div_ceil(gx), "workgroups")?,
            1,
        ];
        kernels::GEMV_LORA.launch(input.device(), &args, threads, &push)?;
    } else {
        kernels::LINEAR_LORA.launch(input.device(), &args, [n, r, 1], &push)?;
    }
    Ok(out)
}
