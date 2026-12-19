//! grilly-core: the device, GPU memory, the single kernel-dispatch path,
//! tensor storage and autograd. Everything a module (`grilly-torch`,
//! `grilly-vsa`, ...) needs from the GPU, and nothing more.
//!
//! Execution model: work is recorded into an open command batch on the
//! device and runs when the host next needs data (a download, an upload, or
//! an explicit [`Device::synchronize`]). Consecutive commands are separated
//! by a full barrier, so they observe each other's writes in order.

pub mod autograd;
mod device;
mod dtype;
mod error;
pub mod fault;
pub mod fusion;
pub mod generic;
pub mod graph;
mod kernel;
pub mod ops;
pub mod rng;
#[cfg(test)]
mod shared_memory;
mod tensor;
pub mod vdec;

pub use device::{Buffer, Caps, Device, MemClass, SharedTexture, SubmitStats};
pub use dtype::{require_float, DType};
pub use error::{Error, Result};
pub use kernel::{Arg, Kernel};
pub use ops::add;
pub use tensor::Tensor;
pub use vdec::VideoDecoder;
