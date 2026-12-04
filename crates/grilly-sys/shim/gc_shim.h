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
int32_t gc_submit_stats_get(gc_ctx* ctx, gc_submit_stats* out);
/* Start persistent_peak again from what is alive now, to measure one phase. */
int32_t gc_persistent_peak_reset(gc_ctx* ctx);

/* The profiler (docs/profile.md): off until gc_profile_start. One event per
   recorded command, submit, download and upload, with the host's time, the
   card's own time for a recorded command (two timestamps around it), and the
   caller's label at the time. */
#define GC_PROFILE_DISPATCH 0
#define GC_PROFILE_COPY 1
#define GC_PROFILE_FILL 2
#define GC_PROFILE_SUBMIT 3
#define GC_PROFILE_DOWNLOAD 4
#define GC_PROFILE_UPLOAD 5
#define GC_PROFILE_NO_GPU UINT64_MAX /* no timestamp: not a recorded command, or none on this queue */

typedef struct gc_profile_event {
    uint32_t kind;      /* GC_PROFILE_* */
    uint32_t label;     /* gc_profile_label's value when the event happened */
    uint64_t batch;     /* the batch it was recorded in (its submit closes it) */
    uint64_t t_ns;      /* host clock at the call, from gc_profile_start */
    uint64_t host_ns;   /* host time in the call (a submit: handing the batch to the queue) */
    uint64_t wait_ns;   /* a submit: the host's wait for the batch; else 0 */
    uint64_t gpu_ns;    /* the card's time for a recorded command, or GC_PROFILE_NO_GPU */
    uint64_t bytes;     /* a copy, fill, download or upload */
    uint32_t groups[3]; /* a dispatch's workgroups */
    char name[64];      /* a dispatch's shader */
} gc_profile_event;

/* Start (or restart, dropping the events kept so far) with timestamps for up
   to `per_batch` commands a batch. `gpu` (may be null) is set to 1 when the
   compute queue gives timestamps, 0 when it does not. */
int32_t gc_profile_start(gc_ctx* ctx, uint32_t per_batch, uint32_t* gpu);
int32_t gc_profile_label(gc_ctx* ctx, uint32_t label);
/* Stop; `n` (may be null): the events kept. They stay until the next start. */
int32_t gc_profile_stop(gc_ctx* ctx, uint64_t* n);
/* Copy events [first, first + n) out. `untimed` (may be null): commands past
   the per-batch capacity, recorded without timestamps. */
int32_t gc_profile_events(gc_ctx* ctx, uint64_t first, uint64_t n, gc_profile_event* out, uint64_t* untimed);

#ifdef __cplusplus
}
#endif

#endif /* GC_SHIM_H */
