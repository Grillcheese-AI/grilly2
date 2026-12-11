//! The loop: follow the target window, capture it, generate, present.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use ::windows::core::BOOL;
use ::windows::Win32::Graphics::Gdi::{EnumDisplaySettingsW, DEVMODEW, ENUM_CURRENT_SETTINGS};
use ::windows::Win32::System::Console::SetConsoleCtrlHandler;
use ::windows::Win32::System::WinRT::{RoInitialize, RO_INIT_MULTITHREADED};
use ::windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use ::windows::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT,
};
use ::windows::Win32::UI::WindowsAndMessaging::{
    DestroyWindow, DispatchMessageW, GetMessageW, KillTimer, SetTimer, MSG, WM_HOTKEY, WM_TIMER,
};
use grilly_core::{DType, Device, Tensor};

use super::bridge::{self, Ring, Slot, KEY};
use super::capture::Capture;
use super::d3d::{D3d, Readback};
use super::overlay::{Overlay, Presenter};
use super::target::{self, hwnd, Handle};
use super::{describe, now};
use crate::generator::{Captured, Generator, Method};
use crate::pacing::{Load, Pacer, Schedule, Step};

/// Which window to watch.
#[derive(Clone, Debug)]
pub enum Target {
    /// The first visible window whose title contains this text.
    Title(String),
    /// A window handle.
    Handle(isize),
    /// Whatever window is in front after this many seconds.
    Foreground { after_secs: u64 },
}

/// How to generate.
#[derive(Clone, Debug)]
pub enum MethodChoice {
    Motion,
    Rife { weights: PathBuf, scale: f64 },
}

#[derive(Clone, Debug)]
pub struct Options {
    pub target: Target,
    pub method: MethodChoice,
    /// The frame-rate multiple.
    pub factor: usize,
    /// Show the overlay. Off, frames are captured and generated but not shown.
    pub overlay: bool,
    /// Show the overlay even when the target is not the foreground window.
    pub always_show: bool,
    /// Stop after this many captured frames.
    pub frames: Option<u64>,
    /// Stop after this long.
    pub seconds: Option<f64>,
    /// Print a line of statistics every second.
    pub verbose: bool,
    /// Stamp a square in the top-left corner of every frame shown:
    /// magenta on generated frames, green on source frames. For seeing
    /// that the overlay is what is on screen, and which frames are which.
    pub mark: bool,
    /// Cross between Direct3D and grilly through system memory even where
    /// the driver can share textures (for comparing the two).
    pub via_memory: bool,
}

/// What a run did.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub title: String,
    pub seconds: f64,
    pub captured: u64,
    pub generated: u64,
    pub presented: u64,
    /// Frames shown more than 5 ms after they were due.
    pub late: u64,
    /// Generated frames not shown because the presenter was behind.
    pub dropped: u64,
    /// Mean time to read back, upload and generate for one captured frame, in ms.
    pub work_ms: f64,
    /// The last captured frame's size.
    pub width: u32,
    pub height: u32,
    /// Whether frames crossed in shared textures rather than system memory.
    pub zero_copy: bool,
}

/// Set by Ctrl+C.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn on_console_event(_: u32) -> BOOL {
    INTERRUPTED.store(true, Ordering::SeqCst);
    BOOL(1)
}

#[derive(Default)]
struct Shared {
    quit: AtomicBool,
    /// The time (f64 bits) of the last generated frame: the overlay shows
    /// only while generation is recent.
    generating_at: AtomicU64,
    captured: AtomicU64,
    generated: AtomicU64,
    presented: AtomicU64,
    late: AtomicU64,
    dropped: AtomicU64,
    work_us: AtomicU64,
    /// Frames queued for the presenter.
    pending: AtomicUsize,
    size: AtomicU64,
    zero_copy: AtomicBool,
    error: Mutex<Option<String>>,
}

impl Shared {
    fn fail(&self, message: String) {
        self.error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert(message);
        self.quit.store(true, Ordering::SeqCst);
    }
}

/// Where a frame's pixels are.
enum Picture {
    /// In system memory: `height` rows of `pitch` bytes.
    Pixels { bytes: Vec<u8>, pitch: usize },
    /// In a texture shared with Direct3D.
    Slot(Arc<Slot>),
}

/// A frame for the presenter.
struct Item {
    due: f64,
    picture: Picture,
    width: u32,
    height: u32,
    generated: bool,
}

const MAGENTA: [u8; 4] = [255, 0, 255, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// The presenter may hold this many frames before generated ones are dropped.
const MAX_PENDING: usize = 6;
/// A frame shown this long after it was due counts as late.
const LATE: f64 = 0.005;
/// The overlay hides when nothing has been generated for this long.
const IDLE: f64 = 0.5;
/// After generating was given up as too slow, it is tried again when the
/// window changes size, or after this long.
const RETRY: f64 = 30.0;

fn refresh_rate() -> f64 {
    let mut mode = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    // SAFETY: `mode` is a DEVMODEW with its size set, as the call requires.
    let ok = unsafe { EnumDisplaySettingsW(None, ENUM_CURRENT_SETTINGS, &mut mode).as_bool() };
    if ok && mode.dmDisplayFrequency > 1 {
        mode.dmDisplayFrequency as f64
    } else {
        60.0
    }
}

fn resolve(target: &Target, not: Handle) -> Result<Handle, String> {
    let found = match target {
        Target::Handle(h) => Some(*h),
        Target::Title(text) => target::find_by_title(text, not),
        Target::Foreground { after_secs } => {
            eprintln!("bring the window to the front; taking it in {after_secs} s");
            thread::sleep(Duration::from_secs(*after_secs));
            Some(target::foreground())
        }
    };
    match found {
        Some(h) if h != 0 && h != not && target::is_alive(h) => Ok(h),
        _ => Err(format!("no window found for {target:?}")),
    }
}

/// Capture, generate and hand frames to the presenter, until told to quit.
fn work(
    shared: &Shared,
    d3d: &D3d,
    target: Handle,
    options: &Options,
    refresh: f64,
    frames: &Sender<Item>,
) -> Result<(), String> {
    // SAFETY: initialises the Windows Runtime for this thread; no pointers.
    unsafe { RoInitialize(RO_INIT_MULTITHREADED) }.map_err(|e| describe("Windows Runtime", e))?;
    let device = Device::default_device().map_err(|e| format!("GPU: {e}"))?;
    let method = match &options.method {
        MethodChoice::Motion => Method::motion(),
        MethodChoice::Rife { weights, scale } => {
            Method::rife(&device, weights, *scale).map_err(|e| e.to_string())?
        }
    };
    // frames cross in shared textures where the driver allows
    let zero_copy = !options.via_memory && device.d3d11_supported();
    shared.zero_copy.store(zero_copy, Ordering::Relaxed);
    let mut ring = zero_copy.then(|| Ring::new(d3d, &device));
    let mut generator =
        Generator::new(device.clone(), method, options.factor).map_err(|e| e.to_string())?;
    let mut capture = Capture::start(d3d, hwnd(target)).map_err(|e| describe("capture", e))?;
    let (mut pacer, mut schedule) = (Pacer::new(refresh, options.factor), Schedule::new());
    let (mut readback, mut bytes) = (Readback::default(), Vec::new());

    let send = |due: f64, picture: Picture, size: (u32, u32), generated: bool| {
        let (width, height) = size;
        shared.pending.fetch_add(1, Ordering::SeqCst);
        let _ = frames.send(Item {
            due,
            picture,
            width,
            height,
            generated,
        });
    };
    let gpu = |e: grilly_core::Error| e.to_string();

    // Overload (see pacing::Load): once generating is found too slow, frames
    // pass through untouched until the window changes size or RETRY passes.
    let mut load = Load::new();
    // GRILLY_LIVE_TRACE=1 prints every captured frame's work time
    let trace = std::env::var_os("GRILLY_LIVE_TRACE").is_some();
    let (mut traced, mut generated_at) = (0.0f64, 0.0f64);
    let mut resting: Option<((u32, u32), f64)> = None;

    while !shared.quit.load(Ordering::SeqCst) {
        match capture.arrived.recv_timeout(Duration::from_millis(100)) {
            Ok(()) => {}
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
        while let Some(frame) = capture.next().map_err(|e| describe("capture", e))? {
            if shared.quit.load(Ordering::SeqCst) {
                return Ok(());
            }
            let started = now();
            let (width, height, time) = (frame.width, frame.height, frame.time);
            // the captured frame, in a shared texture or in system memory
            let (source, pitch) = match ring.as_mut() {
                Some(ring) => {
                    let slot = ring.free(width, height)?;
                    bridge::fill(d3d, &slot, &frame.texture, width, height)
                        .map_err(|e| describe("copying the captured frame", e))?;
                    (Some(slot), 0)
                }
                None => {
                    let pitch = readback
                        .read(d3d, &frame.texture, width, height, &mut bytes)
                        .map_err(|e| describe("read-back", e))?;
                    (None, pitch)
                }
            };
            drop(frame); // its texture goes back to the pool
            let read = now();
            shared
                .size
                .store((width as u64) << 32 | height as u64, Ordering::Relaxed);
            let size = (width, height);
            let source_picture = |bytes: &Vec<u8>| match &source {
                Some(slot) => Picture::Slot(slot.clone()),
                None => Picture::Pixels {
                    bytes: bytes.clone(),
                    pitch,
                },
            };
            // the captured frame as a tensor, read from its shared texture
            let words = |slot: &Slot| -> Result<Tensor, String> {
                let words =
                    Tensor::empty_typed(&device, &[height as usize, width as usize], DType::I32)
                        .map_err(gpu)?;
                slot.imported.read_into(&words, KEY, KEY).map_err(gpu)?;
                Ok(words)
            };
            let captured = Captured {
                bytes: &bytes,
                width: width as usize,
                height: height as usize,
                pitch,
            };
            if resting.is_some_and(|(size, until)| size != (width, height) || started >= until) {
                resting = None;
                load.reset();
            }
            let step = match pacer.on_frame(time) {
                Step::Generate { .. } if resting.is_some() => Step::Fast,
                step => step,
            };
            let mut budget = None;
            match step {
                Step::Generate { interval } => {
                    budget = Some(interval);
                    let behind = shared.pending.load(Ordering::SeqCst) > MAX_PENDING;
                    let (between, made) = match (&source, ring.as_mut()) {
                        (Some(slot), Some(ring)) => {
                            let frames = generator.push_gpu(&words(slot)?).map_err(gpu)?;
                            let made = frames.len();
                            let mut out = Vec::new();
                            for t in frames.iter().take(if behind { 0 } else { made }) {
                                let target = ring.free(width, height)?;
                                target.imported.write_from(t, KEY, KEY).map_err(gpu)?;
                                out.push(Picture::Slot(target));
                            }
                            // run it all: the shared textures are handed on below
                            device.synchronize().map_err(gpu)?;
                            (out, made)
                        }
                        _ => {
                            let frames = generator.push(captured).map_err(gpu)?;
                            let made = frames.len();
                            let out = frames
                                .into_iter()
                                .take(if behind { 0 } else { made })
                                .map(|bytes| Picture::Pixels {
                                    bytes,
                                    pitch: width as usize * 4,
                                })
                                .collect::<Vec<_>>();
                            (out, made)
                        }
                    };
                    let ready = now();
                    generated_at = ready;
                    let spacing = interval / options.factor as f64;
                    let shown = between.len();
                    shared
                        .dropped
                        .fetch_add((made - shown) as u64, Ordering::Relaxed);
                    let mut due = schedule.place(ready, spacing, shown + 1).into_iter();
                    for picture in between {
                        send(due.next().expect("one each"), picture, size, true);
                        shared.generated.fetch_add(1, Ordering::Relaxed);
                    }
                    let due = due.next().expect("one each");
                    send(due, source_picture(&bytes), size, false);
                    if shown > 0 {
                        shared
                            .generating_at
                            .store(ready.to_bits(), Ordering::Relaxed);
                    }
                }
                step => {
                    // nothing to pair it with, or nothing to gain: show it as it is
                    generator.reset();
                    if step == Step::Hold {
                        match &source {
                            Some(slot) => {
                                generator.push_gpu(&words(slot)?).map_err(gpu)?;
                                // the slot is handed on below; its read must have run
                                device.synchronize().map_err(gpu)?;
                            }
                            None => {
                                generator.push(captured).map_err(gpu)?;
                            }
                        }
                    }
                    send(schedule.now(now()), source_picture(&bytes), size, false);
                }
            }
            let work = now() - started;
            shared
                .work_us
                .fetch_add((work * 1e6) as u64, Ordering::Relaxed);
            if trace {
                eprintln!(
                    "frame {:4}: {:5.1} ms after the last; capture copy {:4.1} ms, generate {:5.1} ms, \
                     hand-over {:4.1} ms; frame time {:5.1} ms",
                    shared.captured.load(Ordering::Relaxed),
                    (time - traced) * 1e3,
                    (read - started) * 1e3,
                    (generated_at - read).max(0.0) * 1e3,
                    (now() - generated_at.max(read)) * 1e3,
                    budget.unwrap_or(0.0) * 1e3
                );
                traced = time;
            }
            if budget.is_some_and(|interval| load.record(work, interval)) {
                eprintln!(
                    "too slow to keep up at {width}x{height}: generating takes {:.0}% of the time between \
                     frames. Showing the window as it is. A smaller window, --method motion or a lower \
                     --scale would fit; it is tried again when the window changes size.",
                    load.ratio() * 100.0
                );
                resting = Some(((width, height), now() + RETRY));
                generator.reset();
                schedule.reset();
            }
            let n = shared.captured.fetch_add(1, Ordering::SeqCst) + 1;
            if options.frames.is_some_and(|limit| n >= limit) {
                shared.quit.store(true, Ordering::SeqCst);
            }
        }
    }
    Ok(())
}

/// Show each frame when it is due.
fn present(
    shared: &Shared,
    mut presenter: Option<Presenter>,
    frames: Receiver<Item>,
    mark: bool,
) -> Result<(), String> {
    let mut queue: VecDeque<Item> = VecDeque::new();
    loop {
        if shared.quit.load(Ordering::SeqCst) {
            return Ok(()); // whatever is still queued is never shown
        }
        let wait = match queue.front() {
            Some(front) => (front.due - now()).clamp(0.0, 0.1),
            None => 0.1,
        };
        match frames.recv_timeout(Duration::from_secs_f64(wait)) {
            Ok(item) => {
                queue.push_back(item);
                continue; // take everything waiting before looking at the clock
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) if queue.is_empty() => return Ok(()),
            // the worker is gone: nothing more will arrive, so just wait out the queue
            Err(RecvTimeoutError::Disconnected) => thread::sleep(Duration::from_secs_f64(wait)),
        }
        while queue
            .front()
            .is_some_and(|front| front.due <= now() + 0.0005)
        {
            let item = queue.pop_front().expect("checked");
            shared.pending.fetch_sub(1, Ordering::SeqCst);
            if let Some(presenter) = presenter.as_mut() {
                let colour = mark.then_some(if item.generated { MAGENTA } else { GREEN });
                match &item.picture {
                    Picture::Pixels { bytes, pitch } => {
                        presenter.present(bytes, item.width, item.height, *pitch, colour)
                    }
                    Picture::Slot(slot) => presenter.present_slot(slot, colour),
                }
                .map_err(|e| describe("present", e))?;
            }
            shared.presented.fetch_add(1, Ordering::Relaxed);
            if now() - item.due > LATE {
                shared.late.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Watch a window until it closes, the limits in `options` are reached, or
/// Ctrl+Alt+G or Ctrl+C is pressed.
pub fn run(options: Options) -> Result<Summary, String> {
    if options.factor < 2 {
        return Err(format!("factor must be at least 2, got {}", options.factor));
    }
    // SAFETY: process-wide settings with no pointers; failure (already set) is harmless.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = SetConsoleCtrlHandler(Some(on_console_event), true);
    }
    let overlay = Overlay::create().map_err(|e| describe("overlay window", e))?;
    let target = resolve(&options.target, overlay.window)?;
    let title = target::title(target);
    let refresh = refresh_rate();
    let d3d = D3d::new().map_err(|e| describe("Direct3D", e))?;
    let bounds = target::bounds(target).ok_or("the target window has no visible area")?;
    let presenter = if options.overlay {
        let (w, h) = (
            (bounds.right - bounds.left) as u32,
            (bounds.bottom - bounds.top) as u32,
        );
        Some(Presenter::new(&d3d, overlay.window, w, h).map_err(|e| describe("swap chain", e))?)
    } else {
        None
    };
    if options.verbose {
        eprintln!(
            "watching {title:?} ({}x{}) on a {refresh:.0} Hz display; Ctrl+Alt+G or Ctrl+C stops",
            bounds.right - bounds.left,
            bounds.bottom - bounds.top
        );
    }

    let shared = Arc::new(Shared::default());
    let (to_presenter, from_worker) = channel();
    let worker = {
        let (shared, d3d, options) = (shared.clone(), d3d.clone(), options.clone());
        thread::spawn(move || {
            if let Err(e) = work(&shared, &d3d, target, &options, refresh, &to_presenter) {
                shared.fail(e);
            }
            shared.quit.store(true, Ordering::SeqCst);
        })
    };
    let shower = {
        let (shared, mark) = (shared.clone(), options.mark);
        thread::spawn(move || {
            if let Err(e) = present(&shared, presenter, from_worker, mark) {
                shared.fail(e);
            }
        })
    };

    // The main thread owns the overlay: every 50 ms it puts it back over the
    // target and decides whether it should be seen.
    let started = now();
    let (mut visible, mut last_report, mut last_counts) = (false, started, (0u64, 0u64));
    // SAFETY: a standard message loop on the thread that created the window.
    // The hotkey and timer are released before the window is destroyed.
    unsafe {
        let window = hwnd(overlay.window);
        let hotkey = RegisterHotKey(
            None,
            1,
            MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
            u32::from(b'G'),
        )
        .is_ok();
        SetTimer(Some(window), 1, 50, None);
        let mut message = MSG::default();
        while GetMessageW(&mut message, None, 0, 0).0 > 0 {
            if message.message == WM_HOTKEY {
                shared.quit.store(true, Ordering::SeqCst);
            }
            if message.message == WM_TIMER {
                let t = now();
                let over = options.seconds.is_some_and(|limit| t - started >= limit);
                if over || INTERRUPTED.load(Ordering::SeqCst) || !target::is_alive(target) {
                    shared.quit.store(true, Ordering::SeqCst);
                }
                if shared.quit.load(Ordering::SeqCst) {
                    let _ = KillTimer(Some(window), 1);
                    break;
                }
                let generating =
                    t - f64::from_bits(shared.generating_at.load(Ordering::Relaxed)) < IDLE;
                let in_front = options.always_show || target::foreground() == target;
                let want =
                    options.overlay && generating && in_front && !target::is_minimized(target);
                if let Some(rect) = target::bounds(target).filter(|_| want) {
                    overlay.place(rect);
                }
                if want != visible {
                    overlay.show(want);
                    visible = want;
                }
                if options.verbose && t - last_report >= 1.0 {
                    let now_counts = (
                        shared.captured.load(Ordering::Relaxed),
                        shared.presented.load(Ordering::Relaxed),
                    );
                    let span = t - last_report;
                    eprintln!(
                        "source {:5.1} fps, shown {:5.1} fps, generated {}, late {}, dropped {}{}",
                        (now_counts.0 - last_counts.0) as f64 / span,
                        (now_counts.1 - last_counts.1) as f64 / span,
                        shared.generated.load(Ordering::Relaxed),
                        shared.late.load(Ordering::Relaxed),
                        shared.dropped.load(Ordering::Relaxed),
                        if visible { "" } else { "  (overlay hidden)" },
                    );
                    (last_report, last_counts) = (t, now_counts);
                }
            }
            DispatchMessageW(&message);
        }
        if hotkey {
            let _ = UnregisterHotKey(None, 1);
        }
    }
    // the threads first: the presenter's swap chain is on the window
    shared.quit.store(true, Ordering::SeqCst);
    let _ = worker.join();
    let _ = shower.join();
    overlay.show(false);
    // SAFETY: the window was created on this thread and nothing uses it now.
    unsafe {
        let _ = DestroyWindow(hwnd(overlay.window));
    }
    if let Some(error) = shared
        .error
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        return Err(error);
    }

    let captured = shared.captured.load(Ordering::Relaxed);
    let size = shared.size.load(Ordering::Relaxed);
    Ok(Summary {
        title,
        seconds: now() - started,
        captured,
        generated: shared.generated.load(Ordering::Relaxed),
        presented: shared.presented.load(Ordering::Relaxed),
        late: shared.late.load(Ordering::Relaxed),
        dropped: shared.dropped.load(Ordering::Relaxed),
        work_ms: shared.work_us.load(Ordering::Relaxed) as f64 / 1e3 / captured.max(1) as f64,
        width: (size >> 32) as u32,
        height: size as u32,
        zero_copy: shared.zero_copy.load(Ordering::Relaxed),
    })
}
