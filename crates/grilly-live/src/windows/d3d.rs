//! The Direct3D 11 device capture and presentation share, and reading a
//! captured texture back to system memory.

use ::windows::core::{Error, Interface, Result, HRESULT, PCWSTR};
use ::windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use ::windows::Win32::Foundation::{CloseHandle, HANDLE, HMODULE};
use ::windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use ::windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_CPU_ACCESS_READ,
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ,
    D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
};
use ::windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use ::windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, IDXGIKeyedMutex, IDXGIResource1, DXGI_SHARED_RESOURCE_READ,
    DXGI_SHARED_RESOURCE_WRITE,
};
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

/// A BGRA8 texture both Direct3D and grilly's Vulkan device use in place:
/// the zero-copy way across (`grilly_core::SharedTexture` is its other
/// end). The two own it in turn through its keyed mutex; whoever holds the
/// mutex may read and write the texture.
pub struct Shared {
    pub texture: ID3D11Texture2D,
    mutex: IDXGIKeyedMutex,
    handle: HANDLE,
    pub width: u32,
    pub height: u32,
}

// SAFETY: a Direct3D texture is free-threaded, and the keyed mutex exists
// to be taken from whichever thread needs the texture; the handle is a
// plain kernel handle.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(d3d: &D3d, width: u32, height: u32) -> Result<Shared> {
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
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0
                | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0) as u32,
        };
        let mut texture = None;
        // SAFETY: `desc` is a valid description; the out-pointer is live.
        unsafe {
            d3d.device
                .CreateTexture2D(&desc, None, Some(&mut texture))?
        };
        let texture: ID3D11Texture2D = texture.expect("CreateTexture2D succeeded");
        let resource: IDXGIResource1 = texture.cast()?;
        // SAFETY: a live resource; no security attributes and no name.
        let handle = unsafe {
            resource.CreateSharedHandle(
                None,
                DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0,
                PCWSTR::null(),
            )?
        };
        Ok(Shared {
            mutex: texture.cast()?,
            texture,
            handle,
            width,
            height,
        })
    }

    /// The handle the other device imports the texture from.
    pub fn handle(&self) -> *mut core::ffi::c_void {
        self.handle.0
    }

    /// Take the texture with `key`, waiting up to `milliseconds` for the
    /// other side to give it back with that key.
    pub fn acquire(&self, key: u64, milliseconds: u32) -> Result<()> {
        // AcquireSync reports a timeout as WAIT_TIMEOUT, which is a success
        // code: the generated wrapper would call it Ok. Ask for the HRESULT.
        // SAFETY: a plain COM call on a live interface.
        let code: HRESULT = unsafe {
            (Interface::vtable(&self.mutex).AcquireSync)(
                Interface::as_raw(&self.mutex),
                key,
                milliseconds,
            )
        };
        if code == HRESULT(0) {
            Ok(())
        } else if code.is_err() {
            Err(Error::from(code))
        } else {
            // WAIT_TIMEOUT or WAIT_ABANDONED: the texture is not ours
            Err(Error::new(
                HRESULT(0x8007_05B4_u32 as i32),
                "the shared texture was not released in time",
            ))
        }
    }

    /// Give the texture back, for the other side to take with `key`.
    pub fn release(&self, key: u64) -> Result<()> {
        // SAFETY: a plain COM call on a live interface.
        unsafe { self.mutex.ReleaseSync(key) }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the handle was created by `new` and is closed once.
        unsafe {
            let _ = CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use grilly_core::{DType, Device, Tensor};

    use super::*;

    /// A BGRA pattern in which every pixel differs from its neighbours.
    fn pattern(width: u32, height: u32, seed: u8) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [x as u8 ^ seed, y as u8, (x + 3 * y) as u8, 255]
            })
            .collect()
    }

    /// The round trip the zero-copy bridge rests on: Direct3D writes a
    /// texture and Vulkan reads those bytes; Vulkan writes it and
    /// Direct3D reads those. Odd sizes, so nothing depends on a row pitch.
    #[test]
    fn a_shared_texture_carries_bytes_both_ways() {
        let device = Device::default_device().expect("a GPU");
        if !device.d3d11_supported() {
            eprintln!("skipped: this driver cannot import Direct3D 11 textures");
            return;
        }
        let d3d = D3d::new().expect("Direct3D 11");
        let (width, height) = (67u32, 41u32);
        let shared = Shared::new(&d3d, width, height).expect("a shared texture");
        // SAFETY: the handle is this texture's, of this size, BGRA8, keyed mutex.
        let imported = unsafe { device.import_d3d11_texture(shared.handle(), width, height) }
            .expect("import into Vulkan");

        // Direct3D writes, Vulkan reads
        let from_d3d = pattern(width, height, 0x5a);
        shared
            .acquire(0, 1000)
            .expect("the texture is free under key 0");
        // SAFETY: `from_d3d` holds height rows of width * 4 bytes.
        unsafe {
            d3d.context.UpdateSubresource(
                &shared.texture,
                0,
                None,
                from_d3d.as_ptr() as *const _,
                width * 4,
                0,
            );
            d3d.context.Flush();
        }
        shared.release(1).unwrap();
        let words =
            Tensor::empty_typed(&device, &[height as usize, width as usize], DType::I32).unwrap();
        imported.read_into(&words, 1, 0).unwrap();
        assert_eq!(
            words.to_bytes().unwrap(),
            from_d3d,
            "Vulkan must read what Direct3D wrote"
        );

        // Vulkan writes, Direct3D reads
        let from_vulkan = pattern(width, height, 0xc3);
        let source = Tensor::from_bytes(
            &device,
            &from_vulkan,
            &[height as usize, width as usize],
            DType::I32,
        )
        .unwrap();
        imported.write_from(&source, 0, 1).unwrap();
        device.synchronize().unwrap();
        shared
            .acquire(1, 1000)
            .expect("Vulkan released the texture under key 1");
        let (mut readback, mut bytes) = (Readback::default(), Vec::new());
        let pitch = readback
            .read(&d3d, &shared.texture, width, height, &mut bytes)
            .unwrap();
        shared.release(0).unwrap();
        let tight: Vec<u8> = (0..height as usize)
            .flat_map(|y| bytes[y * pitch..][..width as usize * 4].to_vec())
            .collect();
        assert_eq!(tight, from_vulkan, "Direct3D must read what Vulkan wrote");

        // and the mutex really is exclusive: with Direct3D holding it, a
        // batch that needs it is refused rather than run on a busy texture
        // (not exercised here: the wait is five seconds)
        drop(imported);
    }
}
