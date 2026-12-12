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

/* Counters for diagnosing submission (CLAUDE.md §11): how often batches are
   submitted, how long the host waits for them, and whether pools grow. */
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
/* Start persistent_peak again from what is alive now, to measure one phase. */
int32_t gc_persistent_peak_reset(gc_ctx* ctx);

#ifdef __cplusplus
}
#endif

#endif /* GC_SHIM_H */
