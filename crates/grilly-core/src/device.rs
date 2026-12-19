use std::ffi::{c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use grilly_sys as sys;

use crate::error::{Error, Result};
use crate::graph::{Command, Recorder};

// `EMBEDDED_KERNELS: &[(&str, &[u8])]`, written by build.rs. The blobs are
// in the binary, not on disk, which is what makes a built extension
// relocatable and a wheel possible at all.
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Flush the open batch after this many launches, to bound the command
/// buffer and descriptor usage of a long run with no host reads.
const MAX_LAUNCHES_PER_BATCH: u32 = 1024;

/// `GRILLY_LAUNCH_BLOCKING=1`: submit and wait after every launch, as
/// `CUDA_LAUNCH_BLOCKING=1` does for torch. For diagnosis: each submit's wait
/// is then one kernel's run time, and an error surfaces at the launch that
/// caused it.
fn launch_blocking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GRILLY_LAUNCH_BLOCKING").is_ok_and(|v| v == "1"))
}

/// Submission counters (`Device::submit_stats`), for diagnosing throughput
/// and pool growth: see docs/submission.md on the fence timeout.
pub use sys::gc_submit_stats as SubmitStats;

/// Memory class of a GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemClass {
    /// VRAM: fastest for kernels; host transfers are staged.
    Device,
    /// Host-visible, write-combined: for data the CPU writes.
    Upload,
    /// Host-visible, cached: for data the CPU reads back.
    Readback,
    /// VRAM of exactly the requested size, never pooled: returned to the
    /// driver when freed. For tensors that live as long as the program, such
    /// as weights. `Device` memory is rounded up to a power of two and kept
    /// by v1's pool after release (docs/inference.md).
    Persistent,
}

/// What the device can do.
#[derive(Debug, Clone)]
pub struct Caps {
    pub name: String,
    pub cooperative_matrix: bool,
    pub float16: bool,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_push_constants_size: u32,
    pub max_workgroup_count: [u32; 3],
}

/// Writes up to this size record a copy into the open batch instead of
/// closing it. Above it, the batch is flushed and the shim's bounded
/// staging does the upload: a weight would otherwise be held twice, and a
/// load is not in an inner loop.
const STAGED_UPLOAD_MAX: u64 = 1 << 20;

struct State {
    open: bool,
    launches: u32,
}

pub(crate) struct Inner {
    ctx: *mut sys::gc_ctx,
    state: Mutex<State>,
    /// Set while `graph::capture` runs: every command is recorded here as
    /// well as issued, so it can be replayed without Python.
    capture: Mutex<Option<Recorder>>,
    caps: Caps,
    /// Generated kernels (crate::fusion), by GLSL source: compiled once.
    generated: Mutex<std::collections::HashMap<String, &'static str>>,
}

// The shim serialises every call on its own mutex, and `state` serialises
// batch bookkeeping here; the raw context pointer is never exposed.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // Buffers hold an Arc<Inner>, so none are left by now.
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if state.open {
            unsafe { sys::gc_submit(self.ctx) };
        }
        unsafe { sys::gc_destroy(self.ctx) };
    }
}

pub(crate) fn check(rc: i32) -> Result<()> {
    if rc == sys::GC_OK {
        Ok(())
    } else {
        Err(Error::Device(sys::last_error()))
    }
}

fn cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::Invalid(format!("string contains NUL: {s:?}")))
}

/// A GPU. Cheap to clone; all clones share one Vulkan device.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

impl Device {
    /// Open the GPU and register grilly2's kernels.
    pub fn open() -> Result<Device> {
        Device::open_inner(None)
    }

    /// Open the GPU, registering `extra` after grilly2's own kernels.
    ///
    /// A later name replaces an earlier one, so this both adds kernels and
    /// overrides them — which is what `GRILLY_SHADER_DIR` is for when a
    /// kernel is being worked on without a rebuild.
    pub fn open_with(extra: impl Into<PathBuf>) -> Result<Device> {
        Device::open_inner(Some(extra.into()))
    }

    fn open_inner(extra: Option<PathBuf>) -> Result<Device> {
        let mut ctx = ptr::null_mut();
        check(unsafe { sys::gc_create(&mut ctx) })?;

        let mut raw: sys::gc_caps = unsafe { std::mem::zeroed() };
        let caps_rc = unsafe { sys::gc_caps_get(ctx, &mut raw) };
        let inner = Inner {
            ctx,
            state: Mutex::new(State {
                open: false,
                launches: 0,
            }),
            caps: Caps {
                name: unsafe { CStr::from_ptr(raw.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                cooperative_matrix: raw.has_cooperative_matrix != 0,
                float16: raw.has_float16 != 0,
                min_storage_buffer_offset_alignment: raw.min_storage_buffer_offset_alignment,
                max_push_constants_size: raw.max_push_constants_size,
                max_workgroup_count: raw.max_compute_workgroup_count,
            },
            generated: Mutex::new(std::collections::HashMap::new()),
            capture: Mutex::new(None),
        };
        let device = Device {
            inner: Arc::new(inner),
        };
        check(caps_rc)?;

        device.load_embedded_kernels()?;
        if let Some(dir) = extra {
            device.load_kernels(dir)?;
        }
        Ok(device)
    }

    /// The registered name of a generated kernel (crate::fusion): compiled
    /// with shaderc and registered in the pipeline cache on first use of
    /// `source`, then looked up by the source text. Names live for the
    /// process (a kernel is compiled once per distinct source).
    pub fn generated_kernel(&self, source: &str) -> Result<&'static str> {
        let mut generated = self
            .inner
            .generated
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(name) = generated.get(source) {
            return Ok(name);
        }
        let name: &'static str =
            Box::leak(format!("g2-fused-{}", generated.len()).into_boxed_str());
        let name_c = cstring(name)?;
        let _state = self.lock();
        check(unsafe {
            sys::gc_compile_shader(
                self.inner.ctx,
                name_c.as_ptr(),
                source.as_ptr().cast(),
                source.len() as u64,
            )
        })?;
        generated.insert(source.to_owned(), name);
        Ok(name)
    }

    /// Count of distinct generated kernels (crate::fusion) compiled so far
    /// on this device: whether a `torch.compile`d graph's *structure*, not
    /// its scalar values, changed since the last call is what this answers.
    pub fn generated_kernel_count(&self) -> usize {
        self.inner
            .generated
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Register every kernel baked into the binary by build.rs.
    ///
    /// Why baked and not read from a directory: the directory would be
    /// `OUT_DIR`, an absolute path that exists only on the machine the
    /// crate was built on. Reading it made the built extension
    /// unrelocatable — moving the repo broke it — and would have made a
    /// published wheel fail at import on every machine but the CI
    /// runner's. `include_bytes!` stores the contents, so nothing in the
    /// shipped binary refers to where it was built.
    ///
    /// Storage only: the pipeline for a kernel is still created the first
    /// time it is dispatched, so this costs one copy of 973 KB and no
    /// Vulkan work.
    pub fn load_embedded_kernels(&self) -> Result<u32> {
        let _state = self.lock();
        for (name, spv) in EMBEDDED_KERNELS {
            let name_c = cstring(name)?;
            check(unsafe {
                sys::gc_load_shader_bytes(
                    self.inner.ctx,
                    name_c.as_ptr(),
                    spv.as_ptr(),
                    spv.len() as u64,
                )
            })?;
        }
        Ok(EMBEDDED_KERNELS.len() as u32)
    }

    /// Register every `.spv` in `dir`; a later name replaces an earlier one.
    pub fn load_kernels(&self, dir: PathBuf) -> Result<u32> {
        let dir_c = cstring(dir.to_str().ok_or_else(|| {
            Error::Invalid(format!("shader directory is not UTF-8: {}", dir.display()))
        })?)?;
        let mut loaded = 0u32;
        let _state = self.lock();
        check(unsafe { sys::gc_load_shader_dir(self.inner.ctx, dir_c.as_ptr(), &mut loaded) })?;
        if loaded == 0 {
            return Err(Error::Device(format!(
                "no .spv kernels in {}",
                dir.display()
            )));
        }
        Ok(loaded)
    }

    /// The process-wide default device, opened on first use.
    ///
    /// Every kernel it needs is grilly2's own, compiled from
    /// `crates/grilly-core/shaders` at build time. `GRILLY_SHADER_DIR` adds
    /// a directory on top, which is how a kernel gets replaced without a
    /// rebuild.
    pub fn default_device() -> Result<Device> {
        static DEFAULT: OnceLock<std::result::Result<Device, Error>> = OnceLock::new();
        DEFAULT
            .get_or_init(|| match std::env::var_os("GRILLY_SHADER_DIR") {
                Some(dir) => Device::open_with(PathBuf::from(dir)),
                None => Device::open(),
            })
            .clone()
    }

    pub fn caps(&self) -> &Caps {
        &self.inner.caps
    }

    pub fn has_kernel(&self, shader: &str) -> Result<bool> {
        let name = cstring(shader)?;
        let mut out = 0u32;
        let _state = self.lock();
        check(unsafe { sys::gc_has_shader(self.inner.ctx, name.as_ptr(), &mut out) })?;
        Ok(out != 0)
    }

    /// Allocate `bytes` of GPU memory. Contents are undefined.
    pub fn alloc(&self, bytes: u64, mem: MemClass) -> Result<Buffer> {
        if bytes == 0 {
            return Err(Error::Invalid("cannot allocate a zero-byte buffer".into()));
        }
        let class = match mem {
            MemClass::Device => sys::GC_MEM_DEVICE,
            MemClass::Upload => sys::GC_MEM_UPLOAD,
            MemClass::Readback => sys::GC_MEM_READBACK,
            MemClass::Persistent => sys::GC_MEM_DEVICE_PERSISTENT,
        };
        let mut handle = 0;
        let _state = self.lock();
        check(unsafe { sys::gc_buffer_create(self.inner.ctx, bytes, class, &mut handle) })?;
        Ok(Buffer {
            device: self.clone(),
            handle,
            bytes,
            version: AtomicU64::new(0),
        })
    }

    /// Submission counters since the device opened.
    pub fn submit_stats(&self) -> Result<SubmitStats> {
        let mut out = SubmitStats::default();
        let _state = self.lock();
        check(unsafe { sys::gc_submit_stats_get(self.inner.ctx, &mut out) })?;
        Ok(out)
    }

    /// Start `persistent_peak` again from the persistent bytes alive now, so
    /// the next phase's high-water mark can be read on its own.
    pub fn reset_persistent_peak(&self) -> Result<()> {
        check(unsafe { sys::gc_persistent_peak_reset(self.inner.ctx) })
    }

    /// Run everything recorded so far and wait for it.
    pub fn synchronize(&self) -> Result<()> {
        {
            let mut state = self.lock();
            self.flush(&mut state)?;
        }
        // Everything issued has run, so an index fault recorded on the
        // device is visible now (crate::fault).
        crate::fault::take(self)
    }

    pub(crate) fn ctx(&self) -> *mut sys::gc_ctx {
        self.inner.ctx
    }

    pub(crate) fn same(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn flush(&self, state: &mut State) -> Result<()> {
        if !state.open {
            return Ok(());
        }
        state.open = false;
        state.launches = 0;
        check(unsafe { sys::gc_submit(self.inner.ctx) })
    }

    /// Record one command into the open batch, after a barrier that orders
    /// it behind everything recorded before it.
    fn record_command(&self, command: impl FnOnce(*mut sys::gc_ctx) -> i32) -> Result<()> {
        let mut state = self.lock();
        if state.open {
            check(unsafe { sys::gc_barrier(self.inner.ctx) })?;
        } else {
            check(unsafe { sys::gc_begin(self.inner.ctx) })?;
            state.open = true;
        }
        check(command(self.inner.ctx))?;
        state.launches += 1;
        if state.launches >= MAX_LAUNCHES_PER_BATCH || launch_blocking() {
            self.flush(&mut state)?;
        }
        Ok(())
    }

    pub fn begin_capture(&self) -> Result<()> {
        let mut capture = self.inner.capture.lock().unwrap_or_else(|e| e.into_inner());
        if capture.is_some() {
            return Err(Error::Invalid(
                "a capture is already running on this device".into(),
            ));
        }
        *capture = Some(Recorder::default());
        Ok(())
    }

    pub fn end_capture(&self) -> Result<Recorder> {
        let mut capture = self.inner.capture.lock().unwrap_or_else(|e| e.into_inner());
        capture
            .take()
            .ok_or_else(|| Error::Invalid("no capture is running on this device".into()))
    }

    pub fn capturing(&self) -> bool {
        self.inner
            .capture
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Add a command to the open capture, if there is one.
    fn note(&self, command: impl FnOnce() -> Command, retain: &[Arc<Buffer>]) {
        let mut capture = self.inner.capture.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(recorder) = capture.as_mut() {
            recorder.commands.push(command());
            recorder.retained.extend(retain.iter().cloned());
        }
    }

    /// Add a dispatch to the open capture.
    pub(crate) fn note_dispatch(
        &self,
        shader: &CStr,
        bindings: &[sys::gc_binding],
        groups: [u32; 3],
        push: &[u32],
        retain: &[Arc<Buffer>],
    ) {
        let command = || Command::Dispatch {
            shader: shader.to_owned(),
            bindings: bindings.to_vec(),
            groups,
            push: push.to_vec(),
        };
        self.note(command, retain);
    }

    /// Re-issue a recorded copy, by handle: the buffers are the graph's.
    pub(crate) fn record_copy_raw(
        &self,
        src: sys::gc_buf,
        src_offset: u64,
        dst: sys::gc_buf,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        self.record_command(move |ctx| unsafe {
            sys::gc_copy(ctx, src, src_offset, dst, dst_offset, bytes)
        })
    }

    pub(crate) fn record_fill_raw(
        &self,
        dst: sys::gc_buf,
        offset: u64,
        bytes: u64,
        word: u32,
    ) -> Result<()> {
        self.record_command(move |ctx| unsafe { sys::gc_fill(ctx, dst, offset, bytes, word) })
    }

    /// Record one kernel launch. The only route from Rust to a dispatch.
    pub(crate) fn record(
        &self,
        shader: &CStr,
        bindings: &[sys::gc_binding],
        groups: [u32; 3],
        push: &[u32],
    ) -> Result<()> {
        self.record_command(|ctx| unsafe {
            sys::gc_dispatch(
                ctx,
                shader.as_ptr(),
                bindings.as_ptr(),
                bindings.len() as u32,
                groups[0],
                groups[1],
                groups[2],
                push.as_ptr() as *const c_void,
                std::mem::size_of_val(push) as u32,
            )
        })
    }

    /// Record a device-side copy of `bytes` between buffers.
    pub(crate) fn record_copy(
        &self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let (s, d) = (src.handle, dst.handle);
        self.note(
            || Command::Copy {
                src: s,
                src_offset,
                dst: d,
                dst_offset,
                bytes,
            },
            &[],
        );
        self.record_command(|ctx| unsafe {
            sys::gc_copy(ctx, src.handle, src_offset, dst.handle, dst_offset, bytes)
        })
    }

    /// Record filling `bytes` at `offset` with the 32-bit pattern `word`.
    pub(crate) fn record_fill(
        &self,
        dst: &Buffer,
        offset: u64,
        bytes: u64,
        word: u32,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let d = dst.handle;
        self.note(
            || Command::Fill {
                dst: d,
                offset,
                bytes,
                word,
            },
            &[],
        );
        self.record_command(|ctx| unsafe { sys::gc_fill(ctx, dst.handle, offset, bytes, word) })
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Device({:?})", self.inner.caps.name)
    }
}

/// GPU memory, released when dropped (the only path to `gc_buffer_release`;
/// not `Clone`, so one owner per handle). Device memory dropped while a batch
/// is recording can be reused by later commands of that batch, which run
/// after it behind a barrier; it returns to the pool when the batch has run.
pub struct Buffer {
    device: Device,
    handle: sys::gc_buf,
    bytes: u64,
    /// Bumped by every in-place write through a tensor; autograd compares it
    /// against the value seen when a tensor was saved for backward.
    version: AtomicU64,
}

impl Buffer {
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn len_bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn handle(&self) -> sys::gc_buf {
        self.handle
    }

    pub(crate) fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }

    pub(crate) fn bump_version(&self) {
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    /// Copy `data` into the buffer at byte `offset`.
    ///
    /// A small write is **recorded into the open batch** as a copy from
    /// staging, in program order behind a barrier, so it costs a command
    /// rather than a submit. A large one closes the batch first and uploads
    /// through the shim's bounded staging, as before: staging a whole weight
    /// would hold it twice, and a load is not in anyone's inner loop.
    ///
    /// The distinction matters because a submit is a fence wait. A decode
    /// step that builds one small tensor per layer — a position, a counter —
    /// used to pay one of those per layer (docs/submission.md).
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.write_in(offset, data, false)
    }

    /// [`Buffer::write`] for bytes the caller guarantees are **constant for
    /// the life of a recording**, so a capture may take them.
    ///
    /// The one user is a fused kernel's metadata (`crate::fusion`): the
    /// shapes and buffer offsets a capture already fixes, plus the scalars
    /// written into the expression's source. A replay re-issues the
    /// dispatch that reads this buffer and nothing ever writes it again, so
    /// the bytes are still there.
    ///
    /// This is deliberately not the general rule. A per-step value written
    /// from the host — `torch.tensor(pos + 1)` — looks identical to the
    /// device and would replay stale, so [`Buffer::write`] keeps refusing
    /// it. Anything reaching for this has to be able to say why its bytes
    /// cannot change.
    pub(crate) fn write_constant(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.write_in(offset, data, true)
    }

    fn write_in(&self, offset: u64, data: &[u8], constant: bool) -> Result<()> {
        if self.device.capturing() && !constant {
            return Err(Error::Invalid(
                "a capture wrote host data into a tensor. A replay re-issues the recorded commands, so                  it would write those same bytes every time: put the value in a tensor and update it                  between replays instead, which is what a captured step's inputs are for."
                    .into(),
            ));
        }
        if data.len() as u64 <= STAGED_UPLOAD_MAX {
            let handle = self.handle;
            let src = data.as_ptr() as *const c_void;
            let bytes = data.len() as u64;
            return self.device.record_command(move |ctx| unsafe {
                sys::gc_upload_staged(ctx, handle, offset, src, bytes)
            });
        }
        let mut state = self.device.lock();
        self.device.flush(&mut state)?;
        check(unsafe {
            sys::gc_upload(
                self.device.inner.ctx,
                self.handle,
                offset,
                data.as_ptr() as *const c_void,
                data.len() as u64,
            )
        })
    }

    /// Copy bytes starting at `offset` into `out`. Waits for recorded work.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        if self.device.capturing() {
            return Err(Error::Invalid(
                "a capture read data back to the host. A replay re-issues commands without running the \
                 code again, so anything the host decides from a value cannot be reproduced: keep the \
                 value on the device, or leave that step out of the capture."
                    .into(),
            ));
        }
        let mut state = self.device.lock();
        self.device.flush(&mut state)?;
        check(unsafe {
            sys::gc_download(
                self.device.inner.ctx,
                self.handle,
                offset,
                out.as_mut_ptr() as *mut c_void,
                out.len() as u64,
            )
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let _state = self.device.lock();
        // Only fails on an unknown handle, which Buffer cannot hold.
        unsafe { sys::gc_buffer_release(self.device.inner.ctx, self.handle) };
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer({} bytes)", self.bytes)
    }
}

// ── shared textures ──────────────────────────────────────────────────────

/// A Direct3D 11 texture this device reads and writes in place, with no
/// copy through system memory (Windows; see [`Device::d3d11_supported`]).
///
/// Kernels work on buffers, so the texture is used through whole-image
/// copies to and from a tensor, recorded into the batch like any other
/// command: one GPU-side copy each way, and nothing on the host.
///
/// Direct3D and this device own the texture in turn through its keyed
/// mutex. Every copy names the key this side takes the mutex with and the
/// key it gives it back with. The batch that carries the copy takes the
/// mutex when it is submitted, waiting up to five seconds for the other
/// side, and gives it back when it has run; the other side then acquires
/// with that second key. A texture as created is free under key 0.
pub struct SharedTexture {
    device: Device,
    handle: sys::gc_img,
    width: u32,
    height: u32,
}

impl Device {
    /// Whether this device can import Direct3D 11 textures: a Windows
    /// driver with `VK_KHR_external_memory_win32` and
    /// `VK_KHR_win32_keyed_mutex`.
    pub fn d3d11_supported(&self) -> bool {
        let mut supported = 0u32;
        let rc = unsafe { sys::gc_d3d11_supported(self.inner.ctx, &mut supported) };
        rc == sys::GC_OK && supported != 0
    }

    /// Import a Direct3D 11 texture of `width` x `height` BGRA8 pixels.
    ///
    /// The texture must have been created with
    /// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`
    /// on the same adapter as this device, and `nt_handle` is what
    /// `IDXGIResource1::CreateSharedHandle` returned for it. The handle
    /// stays the caller's to close; the texture is kept alive by the
    /// import. Its keyed mutex must be free under key 0, as it is when
    /// created, and is left that way: the import runs one small batch on
    /// it, which may discard whatever the texture held.
    ///
    /// # Safety
    /// `nt_handle` must be a live handle to such a texture, of exactly
    /// this size and format. The driver trusts the description.
    pub unsafe fn import_d3d11_texture(
        &self,
        nt_handle: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<SharedTexture> {
        let mut handle: sys::gc_img = 0;
        check(unsafe {
            sys::gc_image_import_d3d11(self.inner.ctx, nt_handle, width, height, &mut handle)
        })?;
        let texture = SharedTexture {
            device: self.clone(),
            handle,
            width,
            height,
        };
        // its one transition out of the undefined layout, run now
        self.record_command(|ctx| unsafe { sys::gc_image_prepare(ctx, handle, 0, 0) })?;
        self.synchronize()?;
        Ok(texture)
    }
}

impl SharedTexture {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn check(&self, words: &crate::Tensor, what: &str) -> Result<()> {
        let shape = [self.height as usize, self.width as usize];
        if words.dtype() != crate::DType::I32 || words.shape() != shape {
            return Err(Error::Shape(format!(
                "{what}: a {}x{} texture needs an int32 tensor of shape {shape:?}, got {:?} {:?}",
                self.width,
                self.height,
                words.dtype(),
                words.shape()
            )));
        }
        if !words.device().same(&self.device) {
            return Err(Error::Invalid(format!(
                "{what}: the tensor lives on a different device"
            )));
        }
        if self.device.capturing() {
            return Err(Error::Invalid(format!(
                "{what}: a shared texture cannot be part of a captured graph"
            )));
        }
        Ok(())
    }

    /// Record a copy of the texture into `words`: a (height, width) int32
    /// tensor, one word per pixel with B in the lowest byte, which is what
    /// `grilly_video::bgra_to_rgb` reads.
    pub fn read_into(
        &self,
        words: &crate::Tensor,
        acquire_key: u64,
        release_key: u64,
    ) -> Result<()> {
        self.check(words, "SharedTexture::read_into")?;
        let (handle, dst, offset) = (self.handle, words.storage().handle, words.byte_offset());
        self.device.record_command(|ctx| unsafe {
            sys::gc_image_to_buffer(ctx, handle, dst, offset, acquire_key, release_key)
        })?;
        words.storage().bump_version();
        Ok(())
    }

    /// Record a copy of `words`, laid out as for [`SharedTexture::read_into`],
    /// over the whole texture.
    pub fn write_from(
        &self,
        words: &crate::Tensor,
        acquire_key: u64,
        release_key: u64,
    ) -> Result<()> {
        self.check(words, "SharedTexture::write_from")?;
        let (handle, src, offset) = (self.handle, words.storage().handle, words.byte_offset());
        self.device.record_command(|ctx| unsafe {
            sys::gc_buffer_to_image(ctx, src, offset, handle, acquire_key, release_key)
        })
    }
}

impl Drop for SharedTexture {
    fn drop(&mut self) {
        // whatever was recorded against the texture runs before it goes
        let _ = self.device.synchronize();
        unsafe {
            sys::gc_image_release(self.device.inner.ctx, self.handle);
        }
    }
}
