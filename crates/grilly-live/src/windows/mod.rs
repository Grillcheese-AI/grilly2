//! The Windows side: capture, overlay, and the loop between them.
//!
//! Three threads. The main thread owns the overlay window and keeps it
//! over the target. A worker captures frames and generates between them.
//! A presenter shows each frame when it is due. They share one Direct3D 11
//! device for capture and presentation; grilly's own Vulkan device does
//! the generating. Frames cross between the two in textures both devices
//! use in place (`bridge`), or, where the driver cannot share them,
//! through system memory (`crate::generator`'s byte interface).

mod app;
mod bridge;
mod capture;
mod d3d;
mod overlay;
mod target;

pub use app::{run, MethodChoice, Options, Target};

use ::windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

/// Seconds on the performance counter: the clock capture timestamps are on.
pub(crate) fn now() -> f64 {
    let (mut ticks, mut frequency) = (0i64, 0i64);
    // SAFETY: both calls only write the integers passed to them; they do
    // not fail on any supported Windows.
    unsafe {
        let _ = QueryPerformanceCounter(&mut ticks);
        let _ = QueryPerformanceFrequency(&mut frequency);
    }
    ticks as f64 / frequency.max(1) as f64
}

/// A windows-rs error as text, with what was being attempted.
pub(crate) fn describe(what: &str, error: ::windows::core::Error) -> String {
    format!("{what}: {error}")
}
