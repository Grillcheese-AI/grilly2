//! The Direct3D 11 device capture and presentation share, and reading a
//! captured texture back to system memory.

use ::windows::core::{Interface, Result};
use ::windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use ::windows::Win32::Foundation::HMODULE;
use ::windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use ::windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use ::windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use ::windows::Win32::Graphics::Dxgi::IDXGIDevice;
use ::windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11DeviceFromDXGIDevice;

/// The device and its immediate context.
#[derive(Clone)]
pub struct D3d {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
}

// SAFETY: a Direct3D 11 device is free-threaded. Its immediate context is
// not, so `D3d::new` switches it to multithread-protected mode, in which
// Direct3D itself serialises calls from different threads. That is the
// only state the worker and presenter threads share.
unsafe impl Send for D3d {}
unsafe impl Sync for D3d {}

impl D3d {
    pub fn new() -> Result<D3d> {
        let (mut device, mut context) = (None, None);
        // SAFETY: the out-pointers are valid for the call, and are checked below.
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )?;
        }
        let (device, context): (ID3D11Device, ID3D11DeviceContext) = (
            device.expect("D3D11CreateDevice succeeded"),
            context.expect("D3D11CreateDevice succeeded"),
        );
        let protect: ID3D11Multithread = context.cast()?;
        // SAFETY: a plain COM call on a live interface.
        unsafe {
            let _ = protect.SetMultithreadProtected(true);
        }
        Ok(D3d { device, context })
    }

    /// The device as the capture API takes it.
    pub fn winrt(&self) -> Result<IDirect3DDevice> {
        let dxgi: IDXGIDevice = self.device.cast()?;
        // SAFETY: `dxgi` is a live DXGI device.
        unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi)?.cast() }
    }
}

/// Copies captured textures to system memory through a staging texture,
/// which is kept while the size stays the same.
#[derive(Default)]
pub struct Readback {
    staging: Option<(ID3D11Texture2D, u32, u32)>,
}

impl Readback {
    /// Copy the top-left `width` x `height` of `texture` (BGRA8) into
    /// `out` as `height` rows of the returned pitch in bytes.
    pub fn read(
        &mut self,
        d3d: &D3d,
        texture: &ID3D11Texture2D,
        width: u32,
        height: u32,
        out: &mut Vec<u8>,
    ) -> Result<usize> {
        if !matches!(self.staging, Some((_, w, h)) if (w, h) == (width, height)) {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            // SAFETY: `desc` is a valid description and the out-pointer is live.
            unsafe {
                d3d.device
                    .CreateTexture2D(&desc, None, Some(&mut staging))?
            };
            self.staging = Some((staging.expect("CreateTexture2D succeeded"), width, height));
        }
        let (staging, _, _) = self.staging.as_ref().expect("just set");
        let region = D3D11_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: width,
            bottom: height,
            back: 1,
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        // SAFETY: the region lies inside both textures (the caller clamps
        // it to the source; the staging texture is exactly this size). A
        // mapped BGRA8 staging texture holds `RowPitch` bytes for every row
        // but the last, which holds at least `width * 4`; exactly that much
        // is read. `out` is resized to hold it first.
        unsafe {
            d3d.context
                .CopySubresourceRegion(staging, 0, 0, 0, 0, texture, 0, Some(&region));
            d3d.context
                .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let pitch = mapped.RowPitch as usize;
            let (rows, last) = (height as usize, width as usize * 4);
            out.resize(pitch * rows, 0);
            std::ptr::copy_nonoverlapping(
                mapped.pData as *const u8,
                out.as_mut_ptr(),
                pitch * (rows - 1) + last,
            );
            d3d.context.Unmap(staging, 0);
            Ok(pitch)
        }
    }
}
