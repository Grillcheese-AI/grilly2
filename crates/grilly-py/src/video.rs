//! Bindings for grilly-video. The Python-facing API is python/grilly/video/.

use grilly_video::{Format, Matrix, Range};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{err, wrap, PyTensor};

fn parse(format: &str, matrix: &str, full_range: bool) -> PyResult<(Format, Matrix, Range)> {
    let format = match format {
        "nv12" => Format::Nv12,
        "p010" => Format::P010,
        other => {
            return Err(PyValueError::new_err(format!(
                "format must be 'nv12' or 'p010', got {other:?}"
            )))
        }
    };
    let matrix = match matrix {
        "bt601" => Matrix::Bt601,
        "bt709" => Matrix::Bt709,
        "bt2020" => Matrix::Bt2020,
        other => {
            return Err(PyValueError::new_err(format!(
                "matrix must be 'bt601', 'bt709' or 'bt2020', got {other:?}"
            )))
        }
    };
    Ok((
        format,
        matrix,
        if full_range {
            Range::Full
        } else {
            Range::Limited
        },
    ))
}

/// A (3, H, W) RGB frame in [0, 1] from 4:2:0 luma and chroma planes held
/// as int32 words.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn yuv420_to_rgb(
    py: Python<'_>,
    y: &PyTensor,
    uv: &PyTensor,
    width: usize,
    height: usize,
    format: &str,
    matrix: &str,
    full_range: bool,
) -> PyResult<PyTensor> {
    let (format, matrix, range) = parse(format, matrix, full_range)?;
    py.detach(|| {
        grilly_video::yuv420_to_rgb(&y.inner, &uv.inner, width, height, format, matrix, range)
    })
    .map(wrap)
    .map_err(err)
}

/// The luma and chroma planes, as int32 words, of a (3, H, W) RGB frame.
#[pyfunction]
fn rgb_to_yuv420(
    py: Python<'_>,
    rgb: &PyTensor,
    format: &str,
    matrix: &str,
    full_range: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let (format, matrix, range) = parse(format, matrix, full_range)?;
    py.detach(|| grilly_video::rgb_to_yuv420(&rgb.inner, format, matrix, range))
        .map(|(y, uv)| (wrap(y), wrap(uv)))
        .map_err(err)
}

/// The block vector field and per-block cost between two (3, H, W) frames.
#[pyfunction]
fn video_motion(
    py: Python<'_>,
    a: &PyTensor,
    b: &PyTensor,
    block: usize,
    radius: u32,
) -> PyResult<(PyTensor, PyTensor)> {
    py.detach(|| grilly_video::framegen::motion(&a.inner, &b.inner, block, radius))
        .map(|(v, c)| (wrap(v), wrap(c)))
        .map_err(err)
}

/// The frame at time t between two frames, along a motion field.
#[pyfunction]
fn video_interpolate(
    py: Python<'_>,
    a: &PyTensor,
    b: &PyTensor,
    vectors: &PyTensor,
    t: f32,
    block: usize,
    occlusion: f32,
) -> PyResult<PyTensor> {
    py.detach(|| {
        grilly_video::framegen::interpolate(&a.inner, &b.inner, &vectors.inner, t, block, occlusion)
    })
    .map(wrap)
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(video_motion, m)?)?;
    m.add_function(wrap_pyfunction!(video_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(yuv420_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(rgb_to_yuv420, m)?)?;
    Ok(())
}
