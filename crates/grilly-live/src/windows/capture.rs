//! A capture session on one window.

use std::sync::mpsc::{channel, Receiver};

use ::windows::core::{factory, Interface, Result};
use ::windows::Foundation::TypedEventHandler;
use ::windows::Graphics::Capture::{
    Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use ::windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use ::windows::Graphics::DirectX::DirectXPixelFormat;
use ::windows::Graphics::SizeInt32;
use ::windows::Win32::Foundation::HWND;
use ::windows::Win32::Graphics::Direct3D11::{ID3D11Texture2D, D3D11_TEXTURE2D_DESC};
use ::windows::Win32::System::WinRT::Direct3D11::IDirect3DDxgiInterfaceAccess;
use ::windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;

use super::d3d::D3d;

/// Frames the pool keeps: the one being read and the next.
const BUFFERS: i32 = 2;
const FORMAT: DirectXPixelFormat = DirectXPixelFormat::B8G8R8A8UIntNormalized;

/// One captured frame. Dropping it returns its texture to the pool.
pub struct Frame {
    pub texture: ID3D11Texture2D,
    /// The image's size: the top-left of `texture`, which can be larger
    /// while the window is being resized.
    pub width: u32,
    pub height: u32,
    /// When the frame was composed, in seconds on the performance counter.
    pub time: f64,
    _frame: Direct3D11CaptureFrame,
}

pub struct Capture {
    pool: Direct3D11CaptureFramePool,
    device: IDirect3DDevice,
    size: SizeInt32,
    token: i64,
    /// Signalled once for every frame that arrives.
    pub arrived: Receiver<()>,
    _session: GraphicsCaptureSession,
    _item: GraphicsCaptureItem,
}

impl Capture {
    /// Start capturing `window`. The calling thread must have initialised
    /// the Windows Runtime.
    pub fn start(d3d: &D3d, window: HWND) -> Result<Capture> {
        let interop = factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
        // SAFETY: `window` is a window handle; the call fails cleanly if it is stale.
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(window)? };
        let size = item.Size()?;
        let device = d3d.winrt()?;
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&device, FORMAT, BUFFERS, size)?;
        let (signal, arrived) = channel();
        let token = pool.FrameArrived(&TypedEventHandler::new(move |_, _| {
            let _ = signal.send(());
            Ok(())
        }))?;
        let session = pool.CreateCaptureSession(&item)?;
        // Neither exists on older Windows 10 builds; the capture works without them
        // (with the cursor drawn into frames, and a border around the window).
        let _ = session.SetIsCursorCaptureEnabled(false);
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture()?;
        Ok(Capture {
            pool,
            device,
            size,
            token,
            arrived,
            _session: session,
            _item: item,
        })
    }

    /// The next frame waiting in the pool, if any.
    pub fn next(&mut self) -> Result<Option<Frame>> {
        let frame = match self.pool.TryGetNextFrame() {
            Ok(frame) => frame,
            // "no frame" comes back as a null object: an error whose code is success
            Err(e) if e.code().is_ok() => return Ok(None),
            Err(e) => return Err(e),
        };
        let content = frame.ContentSize()?;
        if content != self.size && content.Width > 0 && content.Height > 0 {
            // the window changed size: later frames come in textures of the new size
            self.size = content;
            self.pool.Recreate(&self.device, FORMAT, BUFFERS, content)?;
        }
        let access: IDirect3DDxgiInterfaceAccess = frame.Surface()?.cast()?;
        // SAFETY: a capture frame's surface is a Direct3D 11 texture.
        let texture: ID3D11Texture2D = unsafe { access.GetInterface()? };
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: writes the description of a live texture.
        unsafe { texture.GetDesc(&mut desc) };
        let time = frame.SystemRelativeTime()?.duration as f64 * 1e-7;
        Ok(Some(Frame {
            width: (content.Width.max(1) as u32).min(desc.Width),
            height: (content.Height.max(1) as u32).min(desc.Height),
            texture,
            time,
            _frame: frame,
        }))
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = self.pool.RemoveFrameArrived(self.token);
        let _ = self.pool.Close();
    }
}
