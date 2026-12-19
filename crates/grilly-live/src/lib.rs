//! Frame generation for any window.
//!
//! `grilly-live` captures a window with Windows' capture API, generates
//! the frames between the ones it captures on the GPU, and shows the
//! result in a borderless, click-through window on top of the original.
//! The program being watched is not touched: nothing is injected into it,
//! and what it will not let be captured (protected video) stays black.
//!
//! - [`pacing`]: the source's frame rate, estimated from arrival times,
//!   and when each output frame is due. Plain arithmetic.
//! - [`generator`]: captured BGRA frames in, generated BGRA frames out,
//!   over grilly-video's block matching or RIFE.
//! - `windows` (Windows only): the capture session, the overlay window
//!   and its swap chain, and the loop that ties them together.
//!
//! docs/live.md describes how it behaves and what it cannot do.

pub mod generator;
pub mod pacing;

#[cfg(windows)]
pub mod windows;
