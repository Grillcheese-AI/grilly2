//! The window being watched: finding it and following it.

use ::windows::core::BOOL;
use ::windows::Win32::Foundation::{HWND, LPARAM, RECT};
use ::windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use ::windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetAncestor, GetClassNameW, GetForegroundWindow, GetWindowTextW, IsIconic,
    IsWindow, IsWindowVisible, GA_ROOT,
};

/// A window handle as a plain number, so it can cross threads.
pub type Handle = isize;

pub fn hwnd(handle: Handle) -> HWND {
    HWND(handle as *mut core::ffi::c_void)
}

pub fn handle(hwnd: HWND) -> Handle {
    hwnd.0 as Handle
}

pub fn title(handle: Handle) -> String {
    let mut buffer = [0u16; 256];
    // SAFETY: writes at most `buffer.len()` UTF-16 units into `buffer`.
    let n = unsafe { GetWindowTextW(hwnd(handle), &mut buffer) };
    String::from_utf16_lossy(&buffer[..n.max(0) as usize])
}

pub fn is_alive(handle: Handle) -> bool {
    // SAFETY: IsWindow accepts any value.
    unsafe { IsWindow(Some(hwnd(handle))).as_bool() }
}

pub fn is_minimized(handle: Handle) -> bool {
    // SAFETY: fails cleanly on a stale handle.
    unsafe { IsIconic(hwnd(handle)).as_bool() }
}

fn class(handle: Handle) -> String {
    let mut buffer = [0u16; 128];
    // SAFETY: writes at most `buffer.len()` UTF-16 units into `buffer`.
    let n = unsafe { GetClassNameW(hwnd(handle), &mut buffer) };
    String::from_utf16_lossy(&buffer[..n.max(0) as usize])
}

/// Windows of the shell itself: the desktop and the taskbars. Never worth
/// following.
const SHELL: [&str; 4] = [
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
];

/// Whether `handle` is a window `--follow` should switch to: a visible,
/// top-level window with an area, not minimised, not part of the shell,
/// and not `not` (the overlay).
pub fn is_candidate(handle: Handle, not: Handle) -> bool {
    if handle == 0 || handle == not || !is_alive(handle) || is_minimized(handle) {
        return false;
    }
    // SAFETY: both accept any live handle.
    let (visible, root) = unsafe {
        (
            IsWindowVisible(hwnd(handle)).as_bool(),
            GetAncestor(hwnd(handle), GA_ROOT),
        )
    };
    visible
        && self::handle(root) == handle
        && !SHELL.contains(&class(handle).as_str())
        && bounds(handle).is_some()
}

pub fn foreground() -> Handle {
    // SAFETY: no arguments.
    handle(unsafe { GetForegroundWindow() })
}

/// The window's visible rectangle on screen, in pixels: what the capture
/// API captures, without the invisible resize border a window rectangle
/// includes.
pub fn bounds(handle: Handle) -> Option<RECT> {
    let mut rect = RECT::default();
    // SAFETY: writes one RECT, whose size is passed.
    unsafe {
        DwmGetWindowAttribute(
            hwnd(handle),
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut rect as *mut RECT as *mut core::ffi::c_void,
            size_of::<RECT>() as u32,
        )
        .ok()?;
    }
    (rect.right > rect.left && rect.bottom > rect.top).then_some(rect)
}

/// The first visible top-level window whose title contains `text`
/// (ignoring case), other than `not`.
pub fn find_by_title(text: &str, not: Handle) -> Option<Handle> {
    struct Search {
        needle: String,
        not: Handle,
        found: Option<Handle>,
    }
    unsafe extern "system" fn visit(window: HWND, param: LPARAM) -> BOOL {
        // SAFETY: `param` is the `Search` passed to EnumWindows below, which
        // outlives the enumeration.
        let search = unsafe { &mut *(param.0 as *mut Search) };
        let candidate = handle(window);
        // SAFETY: `window` is a live handle during enumeration.
        let visible = unsafe { IsWindowVisible(window).as_bool() };
        if visible
            && candidate != search.not
            && title(candidate).to_lowercase().contains(&search.needle)
        {
            search.found = Some(candidate);
            return BOOL(0); // stop
        }
        BOOL(1)
    }
    let mut search = Search {
        needle: text.to_lowercase(),
        not,
        found: None,
    };
    // SAFETY: the callback only touches `search`, alive for the whole call.
    // EnumWindows reports "stopped early" as an error; the result is in `search`.
    unsafe {
        let _ = EnumWindows(Some(visit), LPARAM(&mut search as *mut Search as isize));
    }
    search.found
}
