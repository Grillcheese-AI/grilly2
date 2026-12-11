//! The overlay: a borderless, click-through, topmost window, and the swap
//! chain that shows frames in it.

use ::windows::core::{w, Interface, Result};
use ::windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use ::windows::Win32::Graphics::Direct3D11::{ID3D11Texture2D, D3D11_BOX};
use ::windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use ::windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use ::windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, IDXGIFactory2, IDXGISwapChain1, DXGI_PRESENT, DXGI_SCALING_STRETCH,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT,
};
use ::windows::Win32::System::LibraryLoader::GetModuleHandleW;
use ::windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, PostQuitMessage, RegisterClassExW, SetLayeredWindowAttributes,
    SetWindowPos, ShowWindow, HWND_TOPMOST, LWA_ALPHA, SWP_NOACTIVATE, SW_HIDE, SW_SHOWNOACTIVATE,
    WM_DESTROY, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP,
};

use super::d3d::D3d;
use super::target::{handle, hwnd, Handle};

unsafe extern "system" fn window_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_DESTROY {
        // SAFETY: called on the thread that owns the window.
        unsafe { PostQuitMessage(0) };
        return LRESULT(0);
    }
    // SAFETY: forwards the arguments this procedure was given.
    unsafe { DefWindowProcW(window, message, wparam, lparam) }
}

/// The overlay window. It never takes focus or input: clicks, keys and the
/// wheel all go to the window underneath (`WS_EX_TRANSPARENT` on a layered
/// window), and it stays out of the taskbar and Alt+Tab.
pub struct Overlay {
    pub window: Handle,
}

impl Overlay {
    /// Create the window, hidden. The calling thread must run its message loop.
    pub fn create() -> Result<Overlay> {
        // SAFETY: plain window creation; every pointer passed is valid for
        // the call, and the class name and procedure are static.
        unsafe {
            let instance = GetModuleHandleW(None)?;
            let class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(window_proc),
                hInstance: instance.into(),
                lpszClassName: w!("GrillyLiveOverlay"),
                ..Default::default()
            };
            RegisterClassExW(&class);
            let window = CreateWindowExW(
                WS_EX_TOPMOST
                    | WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_NOACTIVATE
                    | WS_EX_TOOLWINDOW,
                w!("GrillyLiveOverlay"),
                w!("grilly-live"),
                WS_POPUP,
                0,
                0,
                16,
                16,
                None,
                None,
                Some(instance.into()),
                None,
            )?;
            // a layered window shows nothing until its attributes are set; fully opaque
            SetLayeredWindowAttributes(window, Default::default(), 255, LWA_ALPHA)?;
            // match the rounded corners Windows 11 gives the window underneath
            let round = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                window,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                &round as *const _ as *const core::ffi::c_void,
                size_of_val(&round) as u32,
            );
            Ok(Overlay {
                window: handle(window),
            })
        }
    }

    /// Move the overlay over `rect`, above every other window.
    pub fn place(&self, rect: RECT) {
        // SAFETY: fails cleanly if the window is gone.
        unsafe {
            let _ = SetWindowPos(
                hwnd(self.window),
                Some(HWND_TOPMOST),
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
                SWP_NOACTIVATE,
            );
        }
    }

    pub fn show(&self, visible: bool) {
        // SAFETY: fails cleanly if the window is gone.
        unsafe {
            let _ = ShowWindow(
                hwnd(self.window),
                if visible { SW_SHOWNOACTIVATE } else { SW_HIDE },
            );
        }
    }
}

/// Shows BGRA frames in the overlay through a flip-model swap chain.
pub struct Presenter {
    d3d: D3d,
    chain: IDXGISwapChain1,
    size: (u32, u32),
}

// SAFETY: a swap chain may be used from any one thread at a time; the
// presenter thread is its only user after creation.
unsafe impl Send for Presenter {}

impl Presenter {
    pub fn new(d3d: &D3d, window: Handle, width: u32, height: u32) -> Result<Presenter> {
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            // the window follows the target; a frame of another size is stretched over it
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            ..Default::default()
        };
        let dxgi: IDXGIDevice = d3d.device.cast()?;
        // SAFETY: COM calls on live interfaces; `desc` outlives the call.
        let chain = unsafe {
            let factory: IDXGIFactory2 = dxgi.GetAdapter()?.GetParent()?;
            factory.CreateSwapChainForHwnd(&d3d.device, hwnd(window), &desc, None, None)?
        };
        Ok(Presenter {
            d3d: d3d.clone(),
            chain,
            size: (width, height),
        })
    }

    /// The back buffer, at `width` x `height`.
    fn back_buffer(&mut self, width: u32, height: u32) -> Result<ID3D11Texture2D> {
        // SAFETY: no reference to a buffer is held across ResizeBuffers.
        unsafe {
            if self.size != (width, height) {
                self.chain.ResizeBuffers(
                    0,
                    width,
                    height,
                    DXGI_FORMAT_B8G8R8A8_UNORM,
                    DXGI_SWAP_CHAIN_FLAG(0),
                )?;
                self.size = (width, height);
            }
            self.chain.GetBuffer(0)
        }
    }

    /// Stamp a square of `bgra` in the back buffer's top-left corner.
    fn mark(&self, back: &ID3D11Texture2D, bgra: [u8; 4]) {
        const MARK: u32 = 24;
        let (w, h) = (MARK.min(self.size.0), MARK.min(self.size.1));
        let pixels: Vec<u8> = bgra
            .iter()
            .copied()
            .cycle()
            .take((w * h * 4) as usize)
            .collect();
        let region = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: w,
            bottom: h,
            back: 1,
        };
        // SAFETY: `pixels` holds h rows of w * 4 bytes, the region's size.
        unsafe {
            self.d3d.context.UpdateSubresource(
                back,
                0,
                Some(&region),
                pixels.as_ptr() as *const _,
                w * 4,
                0,
            );
        }
    }

    /// Show one frame: `height` rows of `pitch` bytes of BGRA8, with a
    /// square of `mark` in its corner if given.
    pub fn present(
        &mut self,
        bytes: &[u8],
        width: u32,
        height: u32,
        pitch: usize,
        mark: Option<[u8; 4]>,
    ) -> Result<()> {
        assert!(
            pitch >= width as usize * 4
                && bytes.len() >= pitch * (height as usize - 1) + width as usize * 4
        );
        let back = self.back_buffer(width, height)?;
        // SAFETY: the back buffer is exactly width x height and `bytes`
        // covers `height` rows of `pitch` (asserted above).
        unsafe {
            self.d3d.context.UpdateSubresource(
                &back,
                0,
                None,
                bytes.as_ptr() as *const _,
                pitch as u32,
                0,
            );
        }
        if let Some(bgra) = mark {
            self.mark(&back, bgra);
        }
        drop(back);
        // SAFETY: a plain present of the chain's own buffer.
        unsafe { self.chain.Present(1, DXGI_PRESENT(0)).ok() }
    }

    /// Show one frame held in a shared texture, copied on the GPU.
    pub fn present_slot(
        &mut self,
        slot: &super::bridge::Slot,
        mark: Option<[u8; 4]>,
    ) -> Result<()> {
        let (width, height) = (slot.shared.width, slot.shared.height);
        let back = self.back_buffer(width, height)?;
        slot.shared
            .acquire(super::bridge::KEY, super::bridge::WAIT_MS)?;
        // SAFETY: the slot and the back buffer are the same size and format.
        unsafe { self.d3d.context.CopyResource(&back, &slot.shared.texture) };
        slot.shared.release(super::bridge::KEY)?;
        if let Some(bgra) = mark {
            self.mark(&back, bgra);
        }
        drop(back);
        // SAFETY: a plain present of the chain's own buffer.
        unsafe { self.chain.Present(1, DXGI_PRESENT(0)).ok() }
    }
}
