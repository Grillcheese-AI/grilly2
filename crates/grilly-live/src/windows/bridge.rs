//! The zero-copy way across: frames that live in textures Direct3D and
//! grilly's Vulkan device both use in place.
//!
//! Every frame on its way to the screen, captured or generated, is held in
//! a [`Slot`]: a shared texture (`d3d::Shared`) and its import on the
//! Vulkan side (`grilly_core::SharedTexture`). A captured frame is copied
//! into a slot on the GPU by Direct3D; Vulkan reads it from there into a
//! tensor; each generated frame is written by Vulkan into a slot of its
//! own; the presenter copies slots into the swap chain. Nothing goes
//! through system memory.
//!
//! The slots' keyed mutexes are used as plain locks: both sides take key 0
//! and give back key 0. Order comes from the program: the worker finishes
//! one side's use of a slot before handing it to the next.
//!
//! [`Ring`] recycles slots. A slot is free when nothing but the ring holds
//! it; the presenter holds the ones it has yet to show. Slots are only ever
//! destroyed on the worker thread, which is the one that records Vulkan
//! work: a slot of an old size is kept, retired, until the presenter is
//! done with it.

use std::sync::Arc;

use ::windows::Win32::Graphics::Direct3D11::D3D11_BOX;
use grilly_core::{Device, SharedTexture};

use super::d3d::{D3d, Shared};

/// The one key both sides take and give back.
pub const KEY: u64 = 0;
/// How long a side waits for the other to give a slot back, in ms.
pub const WAIT_MS: u32 = 1000;
/// More slots than this means frames are not being shown: refuse to grow.
const MAX_SLOTS: usize = 32;

pub struct Slot {
    pub shared: Shared,
    pub imported: SharedTexture,
}

pub struct Ring {
    d3d: D3d,
    device: Device,
    size: (u32, u32),
    slots: Vec<Arc<Slot>>,
    /// Slots of an earlier size, kept until the presenter lets go of them.
    retired: Vec<Arc<Slot>>,
}

impl Ring {
    pub fn new(d3d: &D3d, device: &Device) -> Ring {
        Ring {
            d3d: d3d.clone(),
            device: device.clone(),
            size: (0, 0),
            slots: Vec::new(),
            retired: Vec::new(),
        }
    }

    /// A slot of `width` x `height` that nothing else is using.
    pub fn free(&mut self, width: u32, height: u32) -> Result<Arc<Slot>, String> {
        self.retired.retain(|slot| Arc::strong_count(slot) > 1);
        if self.size != (width, height) {
            self.retired.append(&mut self.slots);
            self.size = (width, height);
        }
        if let Some(slot) = self.slots.iter().find(|s| Arc::strong_count(s) == 1) {
            return Ok(slot.clone());
        }
        if self.slots.len() + self.retired.len() >= MAX_SLOTS {
            return Err(format!(
                "{MAX_SLOTS} shared textures in use: frames are not being shown"
            ));
        }
        let shared = Shared::new(&self.d3d, width, height)
            .map_err(|e| super::describe("shared texture", e))?;
        // SAFETY: the handle is the texture just created, of this size,
        // BGRA8, with a keyed mutex free under key 0.
        let imported = unsafe {
            self.device
                .import_d3d11_texture(shared.handle(), width, height)
        }
        .map_err(|e| format!("importing a shared texture: {e}"))?;
        let slot = Arc::new(Slot { shared, imported });
        self.slots.push(slot.clone());
        Ok(slot)
    }
}

/// Copy the top-left `width` x `height` of `source` (a captured frame,
/// BGRA8) into `slot` on the GPU, through Direct3D.
pub fn fill(
    d3d: &D3d,
    slot: &Slot,
    source: &::windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    width: u32,
    height: u32,
) -> ::windows::core::Result<()> {
    let region = D3D11_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: width,
        bottom: height,
        back: 1,
    };
    slot.shared.acquire(KEY, WAIT_MS)?;
    // SAFETY: the region lies inside both textures (the slot is exactly
    // this size; the caller clamps it to the source). Flush hands the copy
    // to the GPU before the mutex is given back, which is what orders it
    // before the other side's use.
    unsafe {
        d3d.context.CopySubresourceRegion(
            &slot.shared.texture,
            0,
            0,
            0,
            0,
            source,
            0,
            Some(&region),
        );
        d3d.context.Flush();
    }
    slot.shared.release(KEY)
}
