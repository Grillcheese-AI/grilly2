// gc_profile.h -- the decode-step profiler's state, used by gc_shim.cpp only.
//
// Off (the default) it is a null pointer on the context and every hook is one
// branch. On, it keeps one event per shim call that matters for a step's time:
//   - a dispatch, copy or fill: the host's time in the call (recording), and
//     the card's own time for the command, from two timestamps written into
//     the batch around it (BOTTOM_OF_PIPE: the first when everything recorded
//     before it has finished, the second when it has);
//   - a submit: the host's time handing the batch to the queue, and its wait;
//   - a download or an upload: the host's time and the bytes.
// Each event carries the label the caller set last (gc_profile_label), so a
// model can be split into parts without the shim knowing what a part is.
//
// Timestamps need a compute queue whose timestampValidBits is not zero. Where
// the driver gives none, gpu_ns is GC_PROFILE_NO_GPU and the split is by the
// host's waits alone; gc_profile_start reports which.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

#include <vulkan/vulkan.h>

#include "gc_shim.h"

struct GcProfile {
    using clock = std::chrono::steady_clock;

    VkDevice dev = VK_NULL_HANDLE;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t capacity = 0;      // commands timed per batch
    uint32_t used = 0;          // queries written in the open batch (two a command)
    uint64_t validMask = 0;
    double periodNs = 0.0;
    uint32_t label = 0;
    uint64_t batch = 0;
    uint64_t untimed = 0;       // commands past the capacity in a batch
    clock::time_point t0 = clock::now();
    std::vector<gc_profile_event> events;
    std::vector<size_t> timed;  // the events of the open batch's queries, in query order

    GcProfile(VkPhysicalDevice phys, VkDevice device, uint32_t family, float period, uint32_t cap) : dev(device) {
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> fam(n);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, fam.data());
        uint32_t bits = family < n ? fam[family].timestampValidBits : 0;
        if (bits == 0 || cap == 0) return;
        validMask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
        periodNs = period;
        VkQueryPoolCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2 * cap;
        if (vkCreateQueryPool(dev, &qi, nullptr, &pool) == VK_SUCCESS) capacity = cap;
    }

    ~GcProfile() {
        if (pool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, pool, nullptr);
    }

    bool gpu() const { return pool != VK_NULL_HANDLE; }

    uint64_t since(clock::time_point t) const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t - t0).count());
    }

    gc_profile_event& add(uint32_t kind, const char* name, clock::time_point at) {
        gc_profile_event e{};
        e.kind = kind;
        e.label = label;
        e.batch = batch;
        e.t_ns = since(at);
        e.gpu_ns = GC_PROFILE_NO_GPU;
        if (name) std::strncpy(e.name, name, sizeof(e.name) - 1);
        events.push_back(e);
        return events.back();
    }

    // At gc_begin: the open batch's queries start from zero.
    void begin(VkCommandBuffer cmd) {
        used = 0;
        timed.clear();
        if (gpu()) vkCmdResetQueryPool(cmd, pool, 0, 2 * capacity);
    }

    // Around a recorded command: true when it is timed (two queries).
    bool before(VkCommandBuffer cmd) {
        if (!gpu() || used + 2 > 2 * capacity) {
            untimed += gpu() ? 1 : 0;
            return false;
        }
        // TOP_OF_PIPE: written when the queue reaches the command, which is after the full barrier grilly
        // records before it (so after everything earlier has finished). A BOTTOM_OF_PIPE write here was held
        // by the RX 6750 XT's driver until the command itself had run: 1.8 us timed for a gemv reading 8 MB.
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, used);
        return true;
    }

    void after(VkCommandBuffer cmd, size_t event) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, used + 1);
        used += 2;
        timed.push_back(event);
    }

    // After the batch's wait: the card's time for each timed command.
    void end() {
        if (gpu() && used) {
            std::vector<uint64_t> ts(used);
            if (vkGetQueryPoolResults(dev, pool, 0, used, used * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                for (size_t i = 0; i < timed.size(); ++i) {
                    uint64_t a = ts[2 * i] & validMask, b = ts[2 * i + 1] & validMask;
                    events[timed[i]].gpu_ns = static_cast<uint64_t>(((b - a) & validMask) * periodNs);
                }
            }
        }
        used = 0;
        timed.clear();
        batch += 1;
    }
};
