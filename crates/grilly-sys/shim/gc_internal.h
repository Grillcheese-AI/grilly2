// gc_internal.h -- what the shim's other files (gc_video.cpp) may use of a
// gc_ctx, whose definition stays in gc_shim.cpp. C++ only; nothing here
// crosses the extern "C" boundary.
#pragma once

#include "gc_shim.h"

#include <functional>
#include <mutex>

#include <vulkan/vulkan.h>

namespace grilly {
class GrillyDevice;
}

namespace gc_internal {

grilly::GrillyDevice& device(gc_ctx* ctx);
// Guards the compute queue and the handle tables (the shim's own lock).
std::mutex& mutex(gc_ctx* ctx);
// A buffer's Vulkan handle and size; the caller holds mutex(ctx).
VkBuffer buffer(gc_ctx* ctx, gc_buf h, uint64_t* size);
// Whether a batch is recording (its commands not yet submitted).
bool recording(gc_ctx* ctx);
// Run f; an exception becomes GC_ERR with its message in gc_last_error().
int32_t guard(const std::function<void()>& f);

}  // namespace gc_internal
