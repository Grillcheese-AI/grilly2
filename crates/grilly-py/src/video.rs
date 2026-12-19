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

/// RIFE v4.26's fused forward pass (grilly_video::rife::Model).
#[pyclass(name = "RifeModel", module = "grilly._C", frozen)]
pub struct PyRifeModel {
    model: grilly_video::rife::Model,
}

#[pymethods]
impl PyRifeModel {
    /// `names` and `tensors` are the network's state dict; `still` is
    /// grilly_video::rife::Model::still.
    #[new]
    #[pyo3(signature = (names, tensors, still=0.0))]
    fn new(names: Vec<String>, tensors: Vec<PyRef<'_, PyTensor>>, still: f32) -> PyResult<Self> {
        if names.len() != tensors.len() {
            return Err(PyValueError::new_err("names and tensors differ in length"));
        }
        let table: std::collections::HashMap<&str, grilly_core::Tensor> = names
            .iter()
            .map(String::as_str)
            .zip(tensors.iter().map(|t| t.inner.clone()))
            .collect();
        let mut model = grilly_video::rife::Model::load(|name| {
            table.get(name).cloned().ok_or_else(|| {
                grilly_core::Error::Invalid(format!("rife: the state dict has no {name:?}"))
            })
        })
        .map_err(err)?;
        model.still = still;
        Ok(PyRifeModel { model })
    }

    /// Encoder features of a padded (N, 3, H, W) frame.
    fn encode(&self, py: Python<'_>, frame: &PyTensor) -> PyResult<PyTensor> {
        let frame = frame.inner.clone();
        py.detach(|| self.model.encode(&frame))
            .map(wrap)
            .map_err(err)
    }

    /// The frame at `t` between two padded frames with their features.
    #[allow(clippy::too_many_arguments)]
    fn interpolate(
        &self,
        py: Python<'_>,
        frame0: &PyTensor,
        features0: &PyTensor,
        frame1: &PyTensor,
        features1: &PyTensor,
        t: f32,
        scale: f64,
        out_h: usize,
        out_w: usize,
    ) -> PyResult<PyTensor> {
        let a = grilly_video::rife::Prepared {
            frame: frame0.inner.clone(),
            features: features0.inner.clone(),
        };
        let b = grilly_video::rife::Prepared {
            frame: frame1.inner.clone(),
            features: features1.inner.clone(),
        };
        py.detach(|| self.model.interpolate(&a, &b, t, scale, out_h, out_w))
            .map(wrap)
            .map_err(err)
    }
}

/// A (3, out_h, out_w) RGB frame from BGRA8 words (see grilly_video::bgra_to_rgb).
#[pyfunction]
fn video_bgra_to_rgb(
    py: Python<'_>,
    words: &PyTensor,
    width: usize,
    height: usize,
    pitch: usize,
    out_width: usize,
    out_height: usize,
) -> PyResult<PyTensor> {
    let words = words.inner.clone();
    py.detach(|| grilly_video::bgra_to_rgb(&words, width, height, pitch, out_width, out_height))
        .map(wrap)
        .map_err(err)
}

/// BGRA8 words from the top-left of a (3, H, W) RGB frame (see grilly_video::rgb_to_bgra).
#[pyfunction]
fn video_rgb_to_bgra(
    py: Python<'_>,
    rgb: &PyTensor,
    width: usize,
    height: usize,
) -> PyResult<PyTensor> {
    let rgb = rgb.inner.clone();
    py.detach(|| grilly_video::rgb_to_bgra(&rgb, width, height))
        .map(wrap)
        .map_err(err)
}

/// The frames, their features and the warp grid, as the RIFE kernels take them.
#[pyclass(name = "RifeSources", module = "grilly._C", frozen)]
pub struct PyRifeSources {
    img0: grilly_core::Tensor,
    img1: grilly_core::Tensor,
    feat0: grilly_core::Tensor,
    feat1: grilly_core::Tensor,
    base_x: grilly_core::Tensor,
    base_y: grilly_core::Tensor,
    per_pixel: [f32; 2],
}

#[pymethods]
impl PyRifeSources {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        img0: &PyTensor,
        img1: &PyTensor,
        feat0: &PyTensor,
        feat1: &PyTensor,
        base_x: &PyTensor,
        base_y: &PyTensor,
        ppx: f32,
        ppy: f32,
    ) -> Self {
        PyRifeSources {
            img0: img0.inner.clone(),
            img1: img1.inner.clone(),
            feat0: feat0.inner.clone(),
            feat1: feat1.inner.clone(),
            base_x: base_x.inner.clone(),
            base_y: base_y.inner.clone(),
            per_pixel: [ppx, ppy],
        }
    }
}

impl PyRifeSources {
    fn borrow(&self) -> grilly_video::rife::Sources<'_> {
        grilly_video::rife::Sources {
            img0: &self.img0,
            img1: &self.img1,
            feat0: &self.feat0,
            feat1: &self.feat1,
            base_x: &self.base_x,
            base_y: &self.base_y,
            per_pixel: self.per_pixel,
        }
    }
}

/// One RIFE block's input (g2-rife-assemble).
#[pyfunction]
#[pyo3(signature = (src, state, hs, ws, s, t))]
fn video_rife_assemble(
    py: Python<'_>,
    src: &PyRifeSources,
    state: Option<&PyTensor>,
    hs: usize,
    ws: usize,
    s: f64,
    t: f32,
) -> PyResult<PyTensor> {
    let state = state.map(|t| t.inner.clone());
    py.detach(|| grilly_video::rife::assemble(&src.borrow(), state.as_ref(), hs, ws, s, t))
        .map(wrap)
        .map_err(err)
}

/// A RIFE block's output folded into the state (g2-rife-update).
#[pyfunction]
#[pyo3(signature = (raw, state, h, w, s))]
fn video_rife_update(
    py: Python<'_>,
    raw: &PyTensor,
    state: Option<&PyTensor>,
    h: usize,
    w: usize,
    s: f64,
) -> PyResult<PyTensor> {
    let (raw, state) = (raw.inner.clone(), state.map(|t| t.inner.clone()));
    py.detach(|| grilly_video::rife::update(&raw, state.as_ref(), h, w, s))
        .map(wrap)
        .map_err(err)
}

/// RIFE's generated frame from the final state (g2-rife-blend).
#[pyfunction]
fn video_rife_blend(
    py: Python<'_>,
    src: &PyRifeSources,
    state: &PyTensor,
    out_h: usize,
    out_w: usize,
) -> PyResult<PyTensor> {
    let state = state.inner.clone();
    py.detach(|| grilly_video::rife::blend(&src.borrow(), &state, out_h, out_w, 0.0))
        .map(wrap)
        .map_err(err)
}

/// An H.264 MP4 file decoded on the card's video decode queue
/// (grilly_video::decode). Refused, with the reason, when the file, the
/// stream or the card cannot be read this way.
#[pyclass(name = "VideoDecoder", module = "grilly._C")]
struct PyVideoDecoder {
    inner: grilly_video::decode::H264Decoder,
}

#[pymethods]
impl PyVideoDecoder {
    #[new]
    #[pyo3(signature = (path, matrix=None, full_range=None, every=1, first=0))]
    fn new(
        py: Python<'_>,
        path: std::path::PathBuf,
        matrix: Option<&str>,
        full_range: Option<bool>,
        every: u32,
        first: u64,
    ) -> PyResult<Self> {
        let matrix = match matrix {
            None => None,
            Some(m) => Some(parse("nv12", m, false)?.1),
        };
        let range = full_range.map(|f| if f { Range::Full } else { Range::Limited });
        let opts = grilly_video::decode::Options {
            matrix,
            range,
            every,
            first,
        };
        let dev = crate::device()?;
        py.detach(|| grilly_video::decode::H264Decoder::open(&dev, &path, opts))
            .map(|inner| PyVideoDecoder { inner })
            .map_err(err)
    }

    /// (width, height) of the frames shown.
    #[getter]
    fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    /// Frames (samples) in the file.
    #[getter]
    fn frames(&self) -> usize {
        self.inner.frames()
    }

    #[getter]
    fn fps(&self) -> f64 {
        self.inner.fps()
    }

    /// The matrix and range the frames are converted with.
    #[getter]
    fn colour(&self) -> (String, bool) {
        let m = match self.inner.matrix() {
            Matrix::Bt601 => "bt601",
            Matrix::Bt709 => "bt709",
            Matrix::Bt2020 => "bt2020",
        };
        (m.into(), self.inner.range() == Range::Full)
    }

    /// The next (rgb, seconds, index), or None at the end.
    fn next_frame(&mut self, py: Python<'_>) -> PyResult<Option<(PyTensor, f64, u64)>> {
        let inner = &mut self.inner;
        let f = py.detach(|| inner.next_frame()).map_err(err)?;
        Ok(f.map(|f| (wrap(f.rgb), f.seconds, f.index)))
    }

    /// The next (luma words, chroma words, seconds, index) as decoded, or None.
    fn next_planes(&mut self, py: Python<'_>) -> PyResult<Option<(PyTensor, PyTensor, f64, u64)>> {
        let inner = &mut self.inner;
        let p = py.detach(|| inner.next_planes()).map_err(err)?;
        Ok(p.map(|p| (wrap(p.luma), wrap(p.chroma), p.seconds, p.index)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVideoDecoder>()?;
    m.add_class::<PyRifeSources>()?;
    m.add_class::<PyRifeModel>()?;
    m.add_function(wrap_pyfunction!(video_bgra_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(video_rgb_to_bgra, m)?)?;
    m.add_function(wrap_pyfunction!(video_rife_assemble, m)?)?;
    m.add_function(wrap_pyfunction!(video_rife_update, m)?)?;
    m.add_function(wrap_pyfunction!(video_rife_blend, m)?)?;
    m.add_function(wrap_pyfunction!(video_motion, m)?)?;
    m.add_function(wrap_pyfunction!(video_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(yuv420_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(rgb_to_yuv420, m)?)?;
    Ok(())
}
