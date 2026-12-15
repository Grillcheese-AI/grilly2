//! A generalized integrate-and-fire neuron through a run of steps, forward
//! only.
//!
//! ```text
//! v     = v * decay + x
//! v     = clamp(v, -2 L theta, 2 L theta)
//! s     = clamp(floor(v / (theta + 1e-6)), 0, L)       up to L spikes a step
//! v     = v - s * theta                                soft reset
//! theta = theta + alpha * s - alpha * (theta - threshold)     (alpha > 0)
//! ```
//!
//! Unlike the LIF step, which is one dispatch a timestep, this is one
//! dispatch a **run**: GIF neurons do not talk to each other, so a thread
//! carries its neuron through every step. The input is time-first,
//! `(pieces, ...)`, and each piece can be **held** for several steps with
//! only its spike count kept, which is how a spiking front end presents a
//! frame or a word: the `(pieces x hold, ...)` array of repeated currents
//! is never built.
//!
//! A long run is split into launches of at most [`STEPS_PER_LAUNCH`] steps,
//! with the state carried in `v` and `theta` between them, so no single
//! dispatch runs long enough to trip a display driver's watchdog.
//!
//! **Tolerance.** The kernel is the float32 recurrence above in the same
//! order with no contraction and a correctly rounded division, so it
//! matches a float32 CPU loop bit for bit; tests assert `==`.
//!
//! **No backward.** The multi-bit spike has no gradient here; an input that
//! wants one is refused.

use grilly_core::autograd;
use grilly_core::{require_float, Arg, Error, Kernel, Result, Tensor};

/// Bindings: x, v_in, theta_in, v, theta, out. Push: n, p0, p1, hold, L,
/// decay, threshold, alpha, x_off, v_off, theta_off, first.
const RUN: Kernel = Kernel {
    shader: "g2-snn-gif",
    bindings: 6,
    push_words: 12,
    local_size: [256, 1, 1],
};

pub const KERNELS: &[Kernel] = &[RUN];

/// The most steps (pieces x hold) one launch runs.
pub const STEPS_PER_LAUNCH: usize = 2048;

/// The neuron's constants. `decay` is `exp(-dt / tau)`, computed by the
/// caller (in float64 and rounded, as numpy does it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GifConfig {
    pub levels: u32,
    pub decay: f32,
    pub threshold: f32,
    pub alpha: f32,
    pub hold: u32,
}

/// `x` (pieces, ...) through the neurons from state `(v, theta)` (shaped
/// `x.shape()[1..]`) -> (out (pieces, ...), v', theta'). `out` holds each
/// piece's spikes summed over its `hold` steps.
pub fn run(
    x: &Tensor,
    v: &Tensor,
    theta: &Tensor,
    c: GifConfig,
) -> Result<(Tensor, Tensor, Tensor)> {
    for (what, t) in [("input", x), ("membrane", v), ("threshold", theta)] {
        require_float("snn gif", t.dtype())?;
        if autograd::is_grad_enabled() && t.requires_grad() {
            return Err(Error::Invalid(format!(
                "snn gif: the {what} requires a gradient, and the GIF neuron is forward only"
            )));
        }
    }
    if x.shape().is_empty() || v.shape() != &x.shape()[1..] || theta.shape() != v.shape() {
        return Err(Error::Shape(format!(
            "snn gif: the input is {:?} (pieces first), the membrane {:?} and the threshold {:?}; \
             the state must be the input's shape without its first dimension",
            x.shape(),
            v.shape(),
            theta.shape()
        )));
    }
    if c.hold == 0 {
        return Err(Error::Invalid("snn gif: hold must be at least 1".into()));
    }
    let dev = x.device();
    let n = v.numel();
    let pieces = x.shape()[0];
    let out = Tensor::empty(dev, x.shape())?;
    let v_next = Tensor::empty(dev, v.shape())?;
    let th_next = Tensor::empty(dev, v.shape())?;
    if n == 0 {
        return Ok((out, v_next, th_next));
    }
    let per = (STEPS_PER_LAUNCH / c.hold as usize).max(1);
    let mut p0 = 0usize;
    loop {
        let p1 = (p0 + per).min(pieces);
        RUN.launch_flat(
            dev,
            &[
                Arg::Storage(x),
                Arg::Storage(v),
                Arg::Storage(theta),
                Arg::Tensor(&v_next),
                Arg::Tensor(&th_next),
                Arg::Tensor(&out),
            ],
            n,
            &[
                n as u32,
                p0 as u32,
                p1 as u32,
                c.hold,
                c.levels,
                c.decay.to_bits(),
                c.threshold.to_bits(),
                c.alpha.to_bits(),
                x.offset() as u32,
                v.offset() as u32,
                theta.offset() as u32,
                u32::from(p0 == 0),
            ],
        )?;
        if p1 >= pieces {
            break;
        }
        p0 = p1;
    }
    Ok((out, v_next, th_next))
}
