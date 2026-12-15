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

#[repr(C)]
pub struct gc_ctx {
    _private: [u8; 0],
}

pub type gc_buf = u64;
/// A shared texture; 0 is never valid.
#[allow(non_camel_case_types)]
pub type gc_img = u64;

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

    // Shared Direct3D 11 textures (Windows); see gc_shim.h.
    pub fn gc_d3d11_supported(ctx: *mut gc_ctx, out: *mut u32) -> i32;
    pub fn gc_image_import_d3d11(
        ctx: *mut gc_ctx,
        nt_handle: *mut c_void,
        width: u32,
        height: u32,
        out: *mut gc_img,
    ) -> i32;
    pub fn gc_image_release(ctx: *mut gc_ctx, img: gc_img) -> i32;
    pub fn gc_image_prepare(
        ctx: *mut gc_ctx,
        img: gc_img,
        acquire_key: u64,
        release_key: u64,
    ) -> i32;
    pub fn gc_image_to_buffer(
        ctx: *mut gc_ctx,
        img: gc_img,
        dst: gc_buf,
        dst_offset: u64,
        acquire_key: u64,
        release_key: u64,
    ) -> i32;
    pub fn gc_buffer_to_image(
        ctx: *mut gc_ctx,
        src: gc_buf,
        src_offset: u64,
        img: gc_img,
        acquire_key: u64,
        release_key: u64,
    ) -> i32;
}

/// H.264 decoding on the video decode queue; see gc_shim.h.
pub type gc_vdec = u64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gc_h264_lists {
    pub present: u16,
    pub use_default: u16,
    pub list4x4: [[u8; 16]; 6],
    pub list8x8: [[u8; 64]; 6],
}

pub const GC_SPS_CONSTRAINT_SHIFT: u32 = 0;
pub const GC_SPS_DIRECT_8X8: u32 = 1 << 6;
pub const GC_SPS_FRAME_MBS_ONLY: u32 = 1 << 8;
pub const GC_SPS_DELTA_POC_ZERO: u32 = 1 << 9;
pub const GC_SPS_GAPS_ALLOWED: u32 = 1 << 11;
pub const GC_SPS_TRANSFORM_BYPASS: u32 = 1 << 12;
pub const GC_SPS_CROPPING: u32 = 1 << 13;
pub const GC_SPS_SCALING: u32 = 1 << 14;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gc_h264_sps {
    pub flags: u32,
    pub id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_frame_num_minus4: u8,
    pub poc_type: u8,
    pub log2_max_poc_lsb_minus4: u8,
    pub poc_cycle_length: u8,
    pub max_num_ref_frames: u8,
    pub pad: u8,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub width_mbs_minus1: u32,
    pub height_map_units_minus1: u32,
    pub crop_left: u32,
    pub crop_right: u32,
    pub crop_top: u32,
    pub crop_bottom: u32,
    pub offset_for_ref_frame: *const i32,
    pub lists: gc_h264_lists,
}

pub const GC_PPS_TRANSFORM_8X8: u32 = 1 << 0;
pub const GC_PPS_REDUNDANT_PIC_CNT: u32 = 1 << 1;
pub const GC_PPS_CONSTRAINED_INTRA: u32 = 1 << 2;
pub const GC_PPS_DEBLOCKING_CONTROL: u32 = 1 << 3;
pub const GC_PPS_WEIGHTED_PRED: u32 = 1 << 4;
pub const GC_PPS_BOTTOM_FIELD_POC: u32 = 1 << 5;
pub const GC_PPS_CABAC: u32 = 1 << 6;
pub const GC_PPS_SCALING: u32 = 1 << 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gc_h264_pps {
    pub flags: u32,
    pub id: u8,
    pub sps_id: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub pad: [u8; 3],
    pub lists: gc_h264_lists,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct gc_h264_ref {
    pub slot: i32,
    pub frame_num: u32,
    pub poc: [i32; 2],
    pub long_term: u32,
}

pub const GC_PIC_IDR: u32 = 1 << 0;
pub const GC_PIC_REFERENCE: u32 = 1 << 1;
pub const GC_PIC_INTRA: u32 = 1 << 2;
pub const GC_PIC_LONG_TERM: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gc_h264_picture {
    pub flags: u32,
    pub sps_id: u8,
    pub pps_id: u8,
    pub idr_pic_id: u16,
    pub frame_num: u32,
    pub long_term_idx: u32,
    pub poc: [i32; 2],
    pub slot: i32,
    pub bitstream: *const u8,
    pub bitstream_bytes: u64,
    pub slice_offsets: *const u32,
    pub slice_count: u32,
    pub refs: *const gc_h264_ref,
    pub ref_count: u32,
}

extern "C" {
    pub fn gc_vdec_supported(ctx: *mut gc_ctx, out: *mut u32) -> i32;
    pub fn gc_vdec_create(
        ctx: *mut gc_ctx,
        profile_idc: u32,
        level_idc: u32,
        coded_width: u32,
        coded_height: u32,
        slots: u32,
        out: *mut gc_vdec,
    ) -> i32;
    pub fn gc_vdec_params(
        ctx: *mut gc_ctx,
        dec: gc_vdec,
        sps: *const gc_h264_sps,
        sps_count: u32,
        pps: *const gc_h264_pps,
        pps_count: u32,
    ) -> i32;
    pub fn gc_vdec_decode(
        ctx: *mut gc_ctx,
        dec: gc_vdec,
        pic: *const gc_h264_picture,
        luma: gc_buf,
        luma_offset: u64,
        chroma: gc_buf,
        chroma_offset: u64,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    ) -> i32;
    pub fn gc_vdec_release(ctx: *mut gc_ctx, dec: gc_vdec) -> i32;
}

/// The message for the most recent failing `gc_*` call on this thread.
pub fn last_error() -> String {
    unsafe { CStr::from_ptr(gc_last_error()) }
        .to_string_lossy()
        .into_owned()
}
