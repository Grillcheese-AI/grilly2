//! Bindings for grilly-snn. The Python-facing API is python/grilly/snn/.

use grilly_snn::gif::{self, GifConfig};
use grilly_snn::lif::{self, Reset, StepConfig, Surrogate};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{err, wrap, PyTensor};

fn surrogate(kind: &str) -> PyResult<Surrogate> {
    match kind {
        "atan" => Ok(Surrogate::ATan),
        "sigmoid" => Ok(Surrogate::Sigmoid),
        "fast_sigmoid" => Ok(Surrogate::FastSigmoid),
        other => Err(PyValueError::new_err(format!(
            "unknown surrogate {other:?}; the fused step has atan, sigmoid and fast_sigmoid"
        ))),
    }
}

/// One integrate-and-fire timestep: charge, fire and reset in one dispatch.
/// Returns `(spikes, next membrane)`.
#[pyfunction]
#[pyo3(signature = (v, x, decay, in_scale, rest, threshold, soft, detach_reset, kind, alpha))]
#[allow(clippy::too_many_arguments)]
fn snn_lif_step(
    py: Python<'_>,
    v: &PyTensor,
    x: &PyTensor,
    decay: f32,
    in_scale: f32,
    rest: f32,
    threshold: f32,
    soft: bool,
    detach_reset: bool,
    kind: &str,
    alpha: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let config = StepConfig {
        decay,
        in_scale,
        rest,
        threshold,
        reset: if soft { Reset::Soft } else { Reset::Hard },
        detach_reset,
        surrogate: surrogate(kind)?,
        alpha,
    };
    py.detach(|| lif::step(&v.inner, &x.inner, config))
        .map(|(s, n)| (wrap(s), wrap(n)))
        .map_err(err)
}

/// A GIF neuron through a time-first run: `x` (pieces, ...) from state
/// `(v, theta)`, each piece held `hold` steps. Returns `(spikes summed over
/// each piece's steps, v', theta')`. Forward only.
#[pyfunction]
#[pyo3(signature = (x, v, theta, levels, decay, threshold, alpha, hold))]
#[allow(clippy::too_many_arguments)]
fn snn_gif_run(
    py: Python<'_>,
    x: &PyTensor,
    v: &PyTensor,
    theta: &PyTensor,
    levels: u32,
    decay: f32,
    threshold: f32,
    alpha: f32,
    hold: u32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let config = GifConfig {
        levels,
        decay,
        threshold,
        alpha,
        hold,
    };
    py.detach(|| gif::run(&x.inner, &v.inner, &theta.inner, config))
        .map(|(o, v, t)| (wrap(o), wrap(v), wrap(t)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(snn_gif_run, m)?)?;
    m.add_function(wrap_pyfunction!(snn_lif_step, m)?)?;
    Ok(())
}
