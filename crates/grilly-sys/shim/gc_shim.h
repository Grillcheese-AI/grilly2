/* gc_shim.h — the whole of what grilly2's core may ask of v1's Vulkan layer.
 *
 * Every function returns GC_OK or GC_ERR. On GC_ERR the message is available
 * from gc_last_error() on the same thread until the next failing call.
 * No C++ exception crosses this boundary.
 *
 * Ownership: the caller owns the context and every buffer handle it creates,
 * and must release handles before destroying the context. Descriptor sets,
 * pipelines and allocations stay on the C++ side and are never exposed.
 *
 * Batching: gc_begin opens a command batch, gc_dispatch / gc_copy / gc_fill /
 * gc_barrier record into it, gc_submit submits it and waits. Upload and download are refused while a
 * batch is open, because they run immediately and would race recorded work.
 * A buffer released while a batch is open is returned to the pool only after
 * that batch has been submitted.
 */
#ifndef GC_SHIM_H
#define GC_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gc_ctx gc_ctx;
typedef uint64_t gc_buf; /* 0 is never a valid handle */
typedef uint64_t gc_img; /* a shared texture; 0 is never a valid handle */

#define GC_OK 0
#define GC_ERR 1

/* Memory class of a buffer. */
#define GC_MEM_DEVICE 0   /* VRAM, fastest for kernels; staged transfers */
#define GC_MEM_UPLOAD 1   /* host-visible, write-combined; CPU writes */
#define GC_MEM_READBACK 2 /* host-visible, cached; CPU reads */
/* VRAM of exactly the size asked for, never pooled: destroyed when released
   (after the open batch, if one is recording). For buffers that live as long
   as the program, such as weights: the pool rounds sizes up to a power of
   two and keeps what is released (docs/inference.md). */
#define GC_MEM_DEVICE_PERSISTENT 3

typedef struct gc_caps {
    char device_name[256];
    uint32_t has_cooperative_matrix;
    uint32_t has_float16;
    uint64_t min_storage_buffer_offset_alignment;
    uint32_t max_push_constants_size;
    uint32_t max_compute_workgroup_count[3];
} gc_caps;

/* One storage-buffer binding. range == 0 means "to the end of the buffer". */
typedef struct gc_binding {
    gc_buf buf;
    uint64_t offset;
    uint64_t range;
} gc_binding;

/* Counters for diagnosing submission (docs/submission.md): how often batches
   are submitted, how long the host waits for them, and whether pools grow. */
typedef struct gc_submit_stats {
    uint64_t submits;          /* batches submitted */
    uint64_t dispatches;       /* dispatches recorded, all batches */
    uint64_t submit_ns_total;  /* host time handing batches to the queue */
    uint64_t wait_ns_total;    /* host time waiting for batches to finish */
    uint64_t wait_ns_max;
    uint64_t wait_ns_last;
    uint64_t desc_pools;       /* descriptor pools allocated (reset, never freed per batch) */
    uint64_t buffer_allocations;   /* v1 BufferPool: fresh allocations (pool misses) */
    uint64_t buffers_outstanding;  /* v1 BufferPool: acquired - released */
    uint64_t batch_reuses;         /* device buffers reused within a batch */
    uint64_t persistent_buffers;   /* GC_MEM_DEVICE_PERSISTENT buffers alive */
    uint64_t persistent_bytes;     /* and their total size */
    uint64_t persistent_peak;      /* the most persistent bytes alive at once */
    uint64_t staged_uploads;       /* uploads recorded into a batch, not flushed */
} gc_submit_stats;

const char* gc_last_error(void);

int32_t gc_create(gc_ctx** out);
void gc_destroy(gc_ctx* ctx);
int32_t gc_caps_get(gc_ctx* ctx, gc_caps* out);

int32_t gc_load_shader(gc_ctx* ctx, const char* name, const char* spv_path);
/* Register SPIR-V held in memory. This is how grilly2's own kernels are
   loaded: build.rs bakes them into the binary with include_bytes!, so a
   built extension carries no path to a build directory and works wherever
   it is installed. Storage only — the pipeline is still created on first
   use. */
int32_t gc_load_shader_bytes(gc_ctx* ctx, const char* name, const uint8_t* spv, uint64_t len);
/* Compile a GLSL compute shader with the shaderc linked into v1 (the same
   settings as the build's glslc: -O, Vulkan 1.2) and register it under
   `name` in v1's PipelineCache. For generated (fused) kernels. */
int32_t gc_compile_shader(gc_ctx* ctx, const char* name, const char* glsl, uint64_t len);
int32_t gc_load_shader_dir(gc_ctx* ctx, const char* dir, uint32_t* loaded);
int32_t gc_has_shader(gc_ctx* ctx, const char* name, uint32_t* out);

int32_t gc_buffer_create(gc_ctx* ctx, uint64_t bytes, uint32_t mem, gc_buf* out);
int32_t gc_buffer_release(gc_ctx* ctx, gc_buf buf);
int32_t gc_buffer_size(gc_ctx* ctx, gc_buf buf, uint64_t* out);

/* Device-memory uploads currently require offset == 0. */
int32_t gc_upload(gc_ctx* ctx, gc_buf dst, uint64_t offset, const void* src,
                  uint64_t bytes);
/* Upload by recording a copy into the OPEN batch, rather than closing it.
   The data is staged immediately, so `src` need not outlive the call. */
int32_t gc_upload_staged(gc_ctx* ctx, gc_buf dst, uint64_t offset, const void* src,
                         uint64_t bytes);
int32_t gc_download(gc_ctx* ctx, gc_buf src, uint64_t offset, void* dst,
                    uint64_t bytes);

int32_t gc_begin(gc_ctx* ctx);
int32_t gc_dispatch(gc_ctx* ctx, const char* shader, const gc_binding* bindings,
                    uint32_t num_bindings, uint32_t gx, uint32_t gy, uint32_t gz,
                    const void* push, uint32_t push_bytes);
/* Orders all earlier recorded work (dispatch, copy, fill) before all later work. */
int32_t gc_barrier(gc_ctx* ctx);
/* Device-side copy of `bytes` from src+src_offset to dst+dst_offset. */
int32_t gc_copy(gc_ctx* ctx, gc_buf src, uint64_t src_offset, gc_buf dst,
                uint64_t dst_offset, uint64_t bytes);
/* Fill `bytes` at `offset` with the 32-bit pattern `word`; both multiples of 4. */
int32_t gc_fill(gc_ctx* ctx, gc_buf dst, uint64_t offset, uint64_t bytes, uint32_t word);
int32_t gc_submit(gc_ctx* ctx);

/* Shared textures: a Direct3D 11 texture used from here without a copy
 * through system memory (Windows).
 *
 * The texture is BGRA8, created by the caller with
 * D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX,
 * and imported from the NT handle IDXGIResource1::CreateSharedHandle gave
 * (the handle stays the caller's to close). Kernels read buffers, not
 * images, so the only operations are whole-image copies to and from a
 * buffer, recorded into the open batch like gc_copy.
 *
 * Both sides own the texture in turn through its keyed mutex. Each copy
 * names the key this side acquires the mutex with and the key it releases
 * it with; the batch carrying the copy acquires when it is submitted
 * (waiting up to five seconds for the other side) and releases when it has
 * run. One pair of keys per image per batch. */

/* Whether this device can import Direct3D 11 textures. */
int32_t gc_d3d11_supported(gc_ctx* ctx, uint32_t* out);
int32_t gc_image_import_d3d11(gc_ctx* ctx, void* nt_handle, uint32_t width, uint32_t height,
                              gc_img* out);
/* Refused while a batch is open. */
int32_t gc_image_release(gc_ctx* ctx, gc_img img);
/* Record the image's one transition out of the undefined layout. Required
   once, before the first copy and before the texture holds anything worth
   keeping: the transition may discard its contents. */
int32_t gc_image_prepare(gc_ctx* ctx, gc_img img, uint64_t acquire_key, uint64_t release_key);
/* Record a copy of the whole image into `dst` at `dst_offset`: width * height
   * 4 bytes, rows tight, B in each pixel's lowest byte. */
int32_t gc_image_to_buffer(gc_ctx* ctx, gc_img img, gc_buf dst, uint64_t dst_offset,
                           uint64_t acquire_key, uint64_t release_key);
/* Record a copy of width * height * 4 bytes of `src` at `src_offset` over
   the whole image. */
int32_t gc_buffer_to_image(gc_ctx* ctx, gc_buf src, uint64_t src_offset, gc_img img,
                           uint64_t acquire_key, uint64_t release_key);
int32_t gc_submit_stats_get(gc_ctx* ctx, gc_submit_stats* out);

/* H.264 decoding on the device's video decode queue (Vulkan Video;
 * shim/gc_video.cpp).
 *
 * The host parses the stream (parameter sets, slice headers, picture order,
 * the decoded picture buffer); the card decodes each picture's slices into a
 * DPB slot and copies its visible part out as NV12 planes, one buffer each.
 * gc_vdec_decode waits for that copy, so the buffers can be read by the next
 * batch. Refused while a batch is recording. */
typedef uint64_t gc_vdec; /* 0 is never a valid handle */

typedef struct gc_h264_lists {
    uint16_t present;     /* bit i: list i transmitted (0-5 4x4, 6-11 8x8) */
    uint16_t use_default; /* bit i: UseDefaultScalingMatrixFlag[i] */
    uint8_t list4x4[6][16];
    uint8_t list8x8[6][64];
} gc_h264_lists;

/* gc_h264_sps.flags */
#define GC_SPS_CONSTRAINT_SHIFT 0 /* constraint_set0..5 in bits 0..5 */
#define GC_SPS_DIRECT_8X8 (1u << 6)
#define GC_SPS_FRAME_MBS_ONLY (1u << 8)
#define GC_SPS_DELTA_POC_ZERO (1u << 9)
#define GC_SPS_GAPS_ALLOWED (1u << 11)
#define GC_SPS_TRANSFORM_BYPASS (1u << 12)
#define GC_SPS_CROPPING (1u << 13)
#define GC_SPS_SCALING (1u << 14)

typedef struct gc_h264_sps {
    uint32_t flags;
    uint8_t id, profile_idc, level_idc, chroma_format_idc;
    uint8_t bit_depth_luma_minus8, bit_depth_chroma_minus8, log2_max_frame_num_minus4, poc_type;
    uint8_t log2_max_poc_lsb_minus4, poc_cycle_length, max_num_ref_frames, pad;
    int32_t offset_for_non_ref_pic, offset_for_top_to_bottom_field;
    uint32_t width_mbs_minus1, height_map_units_minus1;
    uint32_t crop_left, crop_right, crop_top, crop_bottom;
    const int32_t* offset_for_ref_frame; /* poc_cycle_length entries */
    gc_h264_lists lists;
} gc_h264_sps;

/* gc_h264_pps.flags */
#define GC_PPS_TRANSFORM_8X8 (1u << 0)
#define GC_PPS_REDUNDANT_PIC_CNT (1u << 1)
#define GC_PPS_CONSTRAINED_INTRA (1u << 2)
#define GC_PPS_DEBLOCKING_CONTROL (1u << 3)
#define GC_PPS_WEIGHTED_PRED (1u << 4)
#define GC_PPS_BOTTOM_FIELD_POC (1u << 5)
#define GC_PPS_CABAC (1u << 6)
#define GC_PPS_SCALING (1u << 7)

typedef struct gc_h264_pps {
    uint32_t flags;
    uint8_t id, sps_id, num_ref_idx_l0_default_active_minus1, num_ref_idx_l1_default_active_minus1;
    uint8_t weighted_bipred_idc;
    int8_t pic_init_qp_minus26, pic_init_qs_minus26, chroma_qp_index_offset, second_chroma_qp_index_offset;
    uint8_t pad[3];
    gc_h264_lists lists;
} gc_h264_pps;

/* A frame held for reference: its slot, FrameNum (LongTermFrameIdx when
   long-term) and top/bottom order counts. */
typedef struct gc_h264_ref {
    int32_t slot;
    uint32_t frame_num;
    int32_t poc[2];
    uint32_t long_term;
} gc_h264_ref;

/* gc_h264_picture.flags */
#define GC_PIC_IDR (1u << 0)
#define GC_PIC_REFERENCE (1u << 1)
#define GC_PIC_INTRA (1u << 2)
#define GC_PIC_LONG_TERM (1u << 3) /* marked long-term when decoded (IDR flag or MMCO 6) */

typedef struct gc_h264_picture {
    uint32_t flags;
    uint8_t sps_id, pps_id;
    uint16_t idr_pic_id;
    uint32_t frame_num;
    uint32_t long_term_idx; /* its LongTermFrameIdx, with GC_PIC_LONG_TERM */
    int32_t poc[2];
    int32_t slot; /* the DPB slot it is decoded into */
    const uint8_t* bitstream; /* its slices, each behind a 00 00 01 start code */
    uint64_t bitstream_bytes;
    const uint32_t* slice_offsets;
    uint32_t slice_count;
    const gc_h264_ref* refs;
    uint32_t ref_count;
} gc_h264_picture;

/* Whether this device decodes H.264 (a video decode queue for it). */
int32_t gc_vdec_supported(gc_ctx* ctx, uint32_t* out);
/* A decoder for one stream: `profile_idc` (66, 77 or 100), its level_idc,
   its coded size and `slots` DPB slots. Refused, with the reason, when the
   card cannot take the stream (size, level, slots, format). */
int32_t gc_vdec_create(gc_ctx* ctx, uint32_t profile_idc, uint32_t level_idc, uint32_t coded_width,
                       uint32_t coded_height, uint32_t slots, gc_vdec* out);
/* Replace the decoder's parameter sets (all of them, each time). */
int32_t gc_vdec_params(gc_ctx* ctx, gc_vdec dec, const gc_h264_sps* sps, uint32_t sps_count,
                       const gc_h264_pps* pps, uint32_t pps_count);
/* Decode one picture, then copy its visible rectangle (x, y, w, h: even)
   out as NV12: the luma plane (w * h bytes) into `luma` at `luma_offset`,
   the chroma plane (w * h / 2 bytes, U and V interleaved) into `chroma` at
   `chroma_offset`. Rows are tight. */
int32_t gc_vdec_decode(gc_ctx* ctx, gc_vdec dec, const gc_h264_picture* pic, gc_buf luma,
                       uint64_t luma_offset, gc_buf chroma, uint64_t chroma_offset, uint32_t x,
                       uint32_t y, uint32_t w, uint32_t h);
int32_t gc_vdec_release(gc_ctx* ctx, gc_vdec dec);

/* Start persistent_peak again from what is alive now, to measure one phase. */
int32_t gc_persistent_peak_reset(gc_ctx* ctx);

#ifdef __cplusplus
}
#endif

#endif /* GC_SHIM_H */
