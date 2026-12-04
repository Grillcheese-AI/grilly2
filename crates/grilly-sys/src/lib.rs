//! Raw bindings to `shim/gc_shim.h`. See that header for the contract;
//! the safe API lives in `grilly-core`.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void, CStr};

pub const GC_OK: i32 = 0;
pub const GC_ERR: i32 = 1;

pub const GC_MEM_DEVICE: u32 = 0;
pub const GC_MEM_UPLOAD: u32 = 1;
pub const GC_MEM_READBACK: u32 = 2;
pub const GC_MEM_DEVICE_PERSISTENT: u32 = 3;

pub const GC_PROFILE_DISPATCH: u32 = 0;
pub const GC_PROFILE_COPY: u32 = 1;
pub const GC_PROFILE_FILL: u32 = 2;
pub const GC_PROFILE_SUBMIT: u32 = 3;
pub const GC_PROFILE_DOWNLOAD: u32 = 4;
pub const GC_PROFILE_UPLOAD: u32 = 5;
pub const GC_PROFILE_NO_GPU: u64 = u64::MAX;

/// `gc_profile_event` (gc_shim.h): one recorded command, submit or transfer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct gc_profile_event {
    pub kind: u32,
    pub label: u32,
    pub batch: u64,
    pub t_ns: u64,
    pub host_ns: u64,
    pub wait_ns: u64,
    pub gpu_ns: u64,
    pub bytes: u64,
    pub groups: [u32; 3],
    pub name: [c_char; 64],
}

impl Default for gc_profile_event {
    fn default() -> Self {
        Self {
            kind: 0,
            label: 0,
            batch: 0,
            t_ns: 0,
            host_ns: 0,
            wait_ns: 0,
            gpu_ns: 0,
            bytes: 0,
            groups: [0; 3],
            name: [0; 64],
        }
    }
}

#[repr(C)]
pub struct gc_ctx {
    _private: [u8; 0],
}

pub type gc_buf = u64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gc_caps {
    pub device_name: [c_char; 256],
    pub has_cooperative_matrix: u32,
    pub has_float16: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_push_constants_size: u32,
    pub max_compute_workgroup_count: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct gc_binding {
    pub buf: gc_buf,
    pub offset: u64,
    /// 0 means "to the end of the buffer".
    pub range: u64,
}

/// `gc_submit_stats` (gc_shim.h): submission counters for diagnosis.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct gc_submit_stats {
    pub submits: u64,
    pub dispatches: u64,
    pub submit_ns_total: u64,
    pub wait_ns_total: u64,
    pub wait_ns_max: u64,
    pub wait_ns_last: u64,
    pub desc_pools: u64,
    pub buffer_allocations: u64,
    pub buffers_outstanding: u64,
    pub batch_reuses: u64,
    pub persistent_buffers: u64,
    pub persistent_bytes: u64,
    pub persistent_peak: u64,
    pub staged_uploads: u64,
}

extern "C" {
    pub fn gc_last_error() -> *const c_char;

    pub fn gc_create(out: *mut *mut gc_ctx) -> i32;
    pub fn gc_destroy(ctx: *mut gc_ctx);
    pub fn gc_caps_get(ctx: *mut gc_ctx, out: *mut gc_caps) -> i32;

    pub fn gc_load_shader(ctx: *mut gc_ctx, name: *const c_char, spv_path: *const c_char) -> i32;
    pub fn gc_load_shader_bytes(
        ctx: *mut gc_ctx,
        name: *const c_char,
        spv: *const u8,
        len: u64,
    ) -> i32;
    pub fn gc_load_shader_dir(ctx: *mut gc_ctx, dir: *const c_char, loaded: *mut u32) -> i32;
    pub fn gc_submit_stats_get(ctx: *mut gc_ctx, out: *mut gc_submit_stats) -> i32;
    pub fn gc_persistent_peak_reset(ctx: *mut gc_ctx) -> i32;
    pub fn gc_compile_shader(
        ctx: *mut gc_ctx,
        name: *const c_char,
        glsl: *const c_char,
        len: u64,
    ) -> i32;
    pub fn gc_has_shader(ctx: *mut gc_ctx, name: *const c_char, out: *mut u32) -> i32;

    pub fn gc_buffer_create(ctx: *mut gc_ctx, bytes: u64, mem: u32, out: *mut gc_buf) -> i32;
    pub fn gc_buffer_release(ctx: *mut gc_ctx, buf: gc_buf) -> i32;
    pub fn gc_buffer_size(ctx: *mut gc_ctx, buf: gc_buf, out: *mut u64) -> i32;

    pub fn gc_upload_staged(
        ctx: *mut gc_ctx,
        dst: gc_buf,
        offset: u64,
        src: *const std::ffi::c_void,
        bytes: u64,
    ) -> i32;
    pub fn gc_upload(
        ctx: *mut gc_ctx,
        dst: gc_buf,
        offset: u64,
        src: *const c_void,
        bytes: u64,
    ) -> i32;
    pub fn gc_download(
        ctx: *mut gc_ctx,
        src: gc_buf,
        offset: u64,
        dst: *mut c_void,
        bytes: u64,
    ) -> i32;

    pub fn gc_begin(ctx: *mut gc_ctx) -> i32;
    pub fn gc_dispatch(
        ctx: *mut gc_ctx,
        shader: *const c_char,
        bindings: *const gc_binding,
        num_bindings: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        push: *const c_void,
        push_bytes: u32,
    ) -> i32;
    pub fn gc_barrier(ctx: *mut gc_ctx) -> i32;
    pub fn gc_copy(
        ctx: *mut gc_ctx,
        src: gc_buf,
        src_offset: u64,
        dst: gc_buf,
        dst_offset: u64,
        bytes: u64,
    ) -> i32;
    pub fn gc_fill(ctx: *mut gc_ctx, dst: gc_buf, offset: u64, bytes: u64, word: u32) -> i32;
    pub fn gc_submit(ctx: *mut gc_ctx) -> i32;
    pub fn gc_profile_start(ctx: *mut gc_ctx, per_batch: u32, gpu: *mut u32) -> i32;
    pub fn gc_profile_label(ctx: *mut gc_ctx, label: u32) -> i32;
    pub fn gc_profile_stop(ctx: *mut gc_ctx, n: *mut u64) -> i32;
    pub fn gc_profile_events(
        ctx: *mut gc_ctx,
        first: u64,
        n: u64,
        out: *mut gc_profile_event,
        untimed: *mut u64,
    ) -> i32;
}

/// The message for the most recent failing `gc_*` call on this thread.
pub fn last_error() -> String {
    unsafe { CStr::from_ptr(gc_last_error()) }
        .to_string_lossy()
        .into_owned()
}
