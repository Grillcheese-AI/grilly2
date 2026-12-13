// gc_video.cpp -- H.264 decoding on the video decode queue (Vulkan Video),
// behind the gc_vdec_* functions of gc_shim.h.
//
// One decoder holds a video session, its parameters, one image whose array
// layers are the DPB slots (plus an output image when the card keeps decode
// output apart from the DPB, as AMD's does), a host-visible bitstream buffer, a command buffer on each of the decode and
// compute queues and a timeline semaphore that orders them:
//
//   decode (decode queue)  waits for the previous copy, signals v + 1
//   copy   (compute queue) waits for that decode, copies the picture's
//                          visible planes into a grilly buffer, signals
//                          v + 2 and a fence the host waits on.
//
// The image the copy reads is shared CONCURRENT between the two families, so
// neither queue transfers ownership.

#include "gc_shim.h"
#include "gc_internal.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "grilly/vulkan/vk_device.h"

namespace {

constexpr uint64_t kWaitNs = 5ull * 1000 * 1000 * 1000;

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

void require(bool cond, const std::string& why) {
    if (!cond) throw std::runtime_error(why);
}

template <typename T>
void loadDevice(T& f, VkDevice d, const char* name) {
    f = reinterpret_cast<T>(vkGetDeviceProcAddr(d, name));
    require(f != nullptr, std::string("the driver has no ") + name);
}

template <typename T>
void loadInstance(T& f, VkInstance i, const char* name) {
    f = reinterpret_cast<T>(vkGetInstanceProcAddr(i, name));
    require(f != nullptr, std::string("the driver has no ") + name);
}

uint64_t alignUp(uint64_t v, uint64_t a) { return a ? (v + a - 1) / a * a : v; }

uint32_t memoryType(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (bits & (1u << i)) return i;
    throw std::runtime_error("no memory type for a video resource");
}

StdVideoH264LevelIdc level(uint32_t idc) {
    switch (idc) {
        case 9: case 11: return STD_VIDEO_H264_LEVEL_IDC_1_1;  // 9: level 1b
        case 10: return STD_VIDEO_H264_LEVEL_IDC_1_0;
        case 12: return STD_VIDEO_H264_LEVEL_IDC_1_2;
        case 13: return STD_VIDEO_H264_LEVEL_IDC_1_3;
        case 20: return STD_VIDEO_H264_LEVEL_IDC_2_0;
        case 21: return STD_VIDEO_H264_LEVEL_IDC_2_1;
        case 22: return STD_VIDEO_H264_LEVEL_IDC_2_2;
        case 30: return STD_VIDEO_H264_LEVEL_IDC_3_0;
        case 31: return STD_VIDEO_H264_LEVEL_IDC_3_1;
        case 32: return STD_VIDEO_H264_LEVEL_IDC_3_2;
        case 40: return STD_VIDEO_H264_LEVEL_IDC_4_0;
        case 41: return STD_VIDEO_H264_LEVEL_IDC_4_1;
        case 42: return STD_VIDEO_H264_LEVEL_IDC_4_2;
        case 50: return STD_VIDEO_H264_LEVEL_IDC_5_0;
        case 51: return STD_VIDEO_H264_LEVEL_IDC_5_1;
        case 52: return STD_VIDEO_H264_LEVEL_IDC_5_2;
        case 60: return STD_VIDEO_H264_LEVEL_IDC_6_0;
        case 61: return STD_VIDEO_H264_LEVEL_IDC_6_1;
        default: return STD_VIDEO_H264_LEVEL_IDC_6_2;
    }
}

StdVideoH264ScalingLists lists(const gc_h264_lists& l) {
    StdVideoH264ScalingLists s{};
    s.scaling_list_present_mask = l.present;
    s.use_default_scaling_matrix_mask = l.use_default;
    std::memcpy(s.ScalingList4x4, l.list4x4, sizeof(s.ScalingList4x4));
    std::memcpy(s.ScalingList8x8, l.list8x8, sizeof(s.ScalingList8x8));
    return s;
}

struct Fns {
    PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR caps = nullptr;
    PFN_vkGetPhysicalDeviceVideoFormatPropertiesKHR formats = nullptr;
    PFN_vkCreateVideoSessionKHR createSession = nullptr;
    PFN_vkDestroyVideoSessionKHR destroySession = nullptr;
    PFN_vkGetVideoSessionMemoryRequirementsKHR sessionMemory = nullptr;
    PFN_vkBindVideoSessionMemoryKHR bindSessionMemory = nullptr;
    PFN_vkCreateVideoSessionParametersKHR createParams = nullptr;
    PFN_vkDestroyVideoSessionParametersKHR destroyParams = nullptr;
    PFN_vkCmdBeginVideoCodingKHR begin = nullptr;
    PFN_vkCmdEndVideoCodingKHR end = nullptr;
    PFN_vkCmdControlVideoCodingKHR control = nullptr;
    PFN_vkCmdDecodeVideoKHR decode = nullptr;
};

struct Decoder {
    gc_ctx* ctx = nullptr;
    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    Fns fn;
    uint32_t decodeFamily = 0, computeFamily = 0;
    VkQueue decodeQueue = VK_NULL_HANDLE, computeQueue = VK_NULL_HANDLE;

    VkVideoDecodeH264ProfileInfoKHR h264{VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR};
    VkVideoProfileInfoKHR profile{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR};
    VkVideoProfileListInfoKHR profileList{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR};
    VkVideoCapabilitiesKHR caps{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR};
    VkVideoDecodeCapabilitiesKHR decodeCaps{VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR};
    VkVideoDecodeH264CapabilitiesKHR h264Caps{VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR};

    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D coded{}, image{};
    uint32_t slots = 0;

    VkVideoSessionKHR session = VK_NULL_HANDLE;
    std::vector<VkDeviceMemory> sessionMemory;
    VkVideoSessionParametersKHR params = VK_NULL_HANDLE;

    VkImage dpb = VK_NULL_HANDLE;
    VkDeviceMemory dpbMemory = VK_NULL_HANDLE;
    std::vector<VkImageView> views;
    std::vector<VkVideoPictureResourceInfoKHR> resources;
    bool coincide = true;  // the decode writes the picture into its DPB slot
    VkImage out = VK_NULL_HANDLE;  // else here (DPB_AND_OUTPUT_DISTINCT)
    VkDeviceMemory outMemory = VK_NULL_HANDLE;
    VkVideoPictureResourceInfoKHR outResource{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};

    VkBuffer bitstream = VK_NULL_HANDLE;
    VkDeviceMemory bitstreamMemory = VK_NULL_HANDLE;
    uint8_t* mapped = nullptr;
    VkDeviceSize capacity = 0;

    VkCommandPool decodePool = VK_NULL_HANDLE, copyPool = VK_NULL_HANDLE;
    VkCommandBuffer decodeCmd = VK_NULL_HANDLE, copyCmd = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t value = 0;
    VkFence fence = VK_NULL_HANDLE;
    bool reset = true;

    ~Decoder() { destroy(); }

    void idle() {
        if (timeline == VK_NULL_HANDLE || value == 0) return;
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline;
        wi.pValues = &value;
        vkWaitSemaphores(dev, &wi, kWaitNs);
    }

    void freeBitstream() {
        if (bitstream) vkDestroyBuffer(dev, bitstream, nullptr);
        if (bitstreamMemory) vkFreeMemory(dev, bitstreamMemory, nullptr);
        bitstream = VK_NULL_HANDLE;
        bitstreamMemory = VK_NULL_HANDLE;
        mapped = nullptr;
        capacity = 0;
    }

    void destroy() {
        if (dev == VK_NULL_HANDLE) return;
        idle();
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (timeline) vkDestroySemaphore(dev, timeline, nullptr);
        if (decodePool) vkDestroyCommandPool(dev, decodePool, nullptr);
        if (copyPool) vkDestroyCommandPool(dev, copyPool, nullptr);
        freeBitstream();
        for (VkImageView v : views) vkDestroyImageView(dev, v, nullptr);
        if (dpb) vkDestroyImage(dev, dpb, nullptr);
        if (dpbMemory) vkFreeMemory(dev, dpbMemory, nullptr);
        if (out) vkDestroyImage(dev, out, nullptr);
        if (outMemory) vkFreeMemory(dev, outMemory, nullptr);
        if (params) fn.destroyParams(dev, params, nullptr);
        if (session) fn.destroySession(dev, session, nullptr);
        for (VkDeviceMemory m : sessionMemory) vkFreeMemory(dev, m, nullptr);
        dev = VK_NULL_HANDLE;
    }

    void allocBitstream(VkDeviceSize need) {
        freeBitstream();
        capacity = alignUp(std::max<VkDeviceSize>(need, 4u << 20), caps.minBitstreamBufferSizeAlignment);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &profileList;
        bi.size = capacity;
        bi.usage = VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev, &bi, nullptr, &bitstream), "vkCreateBuffer (bitstream)");
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, bitstream, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memoryType(pd, mr.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkAllocateMemory(dev, &ai, nullptr, &bitstreamMemory), "vkAllocateMemory (bitstream)");
        check(vkBindBufferMemory(dev, bitstream, bitstreamMemory, 0), "vkBindBufferMemory (bitstream)");
        check(vkMapMemory(dev, bitstreamMemory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&mapped)),
              "vkMapMemory (bitstream)");
    }

    VkVideoFormatPropertiesKHR pickFormat(VkImageUsageFlags usage, bool copyOut) {
        VkPhysicalDeviceVideoFormatInfoKHR fi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR};
        fi.pNext = &profileList;
        fi.imageUsage = usage;
        uint32_t n = 0;
        check(fn.formats(pd, &fi, &n, nullptr), "vkGetPhysicalDeviceVideoFormatPropertiesKHR");
        std::vector<VkVideoFormatPropertiesKHR> fmts(n, {VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR});
        check(fn.formats(pd, &fi, &n, fmts.data()), "vkGetPhysicalDeviceVideoFormatPropertiesKHR");
        for (const auto& f : fmts) {
            if (f.format != VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) continue;
            require(!copyOut || (f.imageUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
                    "the card's decode pictures cannot be copied out (no TRANSFER_SRC)");
            return f;
        }
        throw std::runtime_error("the card offers no NV12 (G8_B8R8_2PLANE_420_UNORM) decode picture");
    }

    void create(uint32_t profileIdc, uint32_t levelIdc, uint32_t w, uint32_t h, uint32_t nslots);
    void setParams(const gc_h264_sps* sps, uint32_t nsps, const gc_h264_pps* pps, uint32_t npps);
    void decodePicture(const gc_h264_picture& pic, VkBuffer luma, uint64_t lumaOffset, VkBuffer chroma,
                       uint64_t chromaOffset, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
};

void Decoder::create(uint32_t profileIdc, uint32_t levelIdc, uint32_t w, uint32_t h, uint32_t nslots) {
    grilly::GrillyDevice& d = gc_internal::device(ctx);
    require(d.decodeQueue() != VK_NULL_HANDLE, "this device has no video decode queue for H.264");
    require(d.hasSync2(), "this device lacks synchronization2, which video decoding needs");
    dev = d.device();
    pd = d.physicalDevice();
    decodeFamily = d.decodeQueueFamily();
    computeFamily = d.computeQueueFamily();
    decodeQueue = d.decodeQueue();
    computeQueue = d.computeQueue();
    loadInstance(fn.caps, d.instance(), "vkGetPhysicalDeviceVideoCapabilitiesKHR");
    loadInstance(fn.formats, d.instance(), "vkGetPhysicalDeviceVideoFormatPropertiesKHR");
    loadDevice(fn.createSession, dev, "vkCreateVideoSessionKHR");
    loadDevice(fn.destroySession, dev, "vkDestroyVideoSessionKHR");
    loadDevice(fn.sessionMemory, dev, "vkGetVideoSessionMemoryRequirementsKHR");
    loadDevice(fn.bindSessionMemory, dev, "vkBindVideoSessionMemoryKHR");
    loadDevice(fn.createParams, dev, "vkCreateVideoSessionParametersKHR");
    loadDevice(fn.destroyParams, dev, "vkDestroyVideoSessionParametersKHR");
    loadDevice(fn.begin, dev, "vkCmdBeginVideoCodingKHR");
    loadDevice(fn.end, dev, "vkCmdEndVideoCodingKHR");
    loadDevice(fn.control, dev, "vkCmdControlVideoCodingKHR");
    loadDevice(fn.decode, dev, "vkCmdDecodeVideoKHR");

    require(profileIdc == 66 || profileIdc == 77 || profileIdc == 100,
            "H.264 profile_idc " + std::to_string(profileIdc) + " is not Baseline, Main or High");
    h264.stdProfileIdc = static_cast<StdVideoH264ProfileIdc>(profileIdc);
    h264.pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR;
    profile.pNext = &h264;
    profile.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
    profile.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR;
    profile.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
    profile.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
    profileList.profileCount = 1;
    profileList.pProfiles = &profile;

    caps.pNext = &decodeCaps;
    decodeCaps.pNext = &h264Caps;
    VkResult r = fn.caps(pd, &profile, &caps);
    require(r == VK_SUCCESS, "the card does not decode H.264 profile_idc " + std::to_string(profileIdc) +
                                 " (VkResult " + std::to_string(int(r)) + ")");
    require(w >= caps.minCodedExtent.width && h >= caps.minCodedExtent.height &&
                w <= caps.maxCodedExtent.width && h <= caps.maxCodedExtent.height,
            "a " + std::to_string(w) + "x" + std::to_string(h) + " picture is outside the card's " +
                std::to_string(caps.minCodedExtent.width) + "x" + std::to_string(caps.minCodedExtent.height) +
                " to " + std::to_string(caps.maxCodedExtent.width) + "x" +
                std::to_string(caps.maxCodedExtent.height));
    require(level(levelIdc) <= h264Caps.maxLevelIdc,
            "H.264 level_idc " + std::to_string(levelIdc) + " is above the card's");
    require(nslots <= caps.maxDpbSlots, std::to_string(nslots) + " DPB slots are more than the card's " +
                                            std::to_string(caps.maxDpbSlots));
    coincide = (decodeCaps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR) != 0;
    require(coincide || (decodeCaps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR),
            "the card reports neither coinciding nor distinct decode output");
    coded = {w, h};
    image = {uint32_t(alignUp(w, caps.pictureAccessGranularity.width)),
             uint32_t(alignUp(h, caps.pictureAccessGranularity.height))};
    slots = nslots;

    // the picture formats: NV12, the output copyable
    const VkImageUsageFlags dpbUsage =
        VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR | (coincide ? VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR : 0);
    const VkImageUsageFlags outUsage = VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR;
    VkVideoFormatPropertiesKHR dpbFormat = pickFormat(dpbUsage, coincide);
    VkVideoFormatPropertiesKHR outFormat = coincide ? dpbFormat : pickFormat(outUsage, true);
    format = dpbFormat.format;

    VkVideoSessionCreateInfoKHR si{VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR};
    si.queueFamilyIndex = decodeFamily;
    si.pVideoProfile = &profile;
    si.pictureFormat = outFormat.format;
    si.maxCodedExtent = coded;
    si.referencePictureFormat = format;
    si.maxDpbSlots = slots;
    si.maxActiveReferencePictures = std::min(slots - 1, caps.maxActiveReferencePictures);
    si.pStdHeaderVersion = &caps.stdHeaderVersion;
    check(fn.createSession(dev, &si, nullptr, &session), "vkCreateVideoSessionKHR");

    uint32_t nreq = 0;
    check(fn.sessionMemory(dev, session, &nreq, nullptr), "vkGetVideoSessionMemoryRequirementsKHR");
    std::vector<VkVideoSessionMemoryRequirementsKHR> reqs(nreq,
                                                          {VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR});
    check(fn.sessionMemory(dev, session, &nreq, reqs.data()), "vkGetVideoSessionMemoryRequirementsKHR");
    std::vector<VkBindVideoSessionMemoryInfoKHR> binds;
    for (const auto& q : reqs) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = q.memoryRequirements.size;
        ai.memoryTypeIndex = memoryType(pd, q.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory m;
        check(vkAllocateMemory(dev, &ai, nullptr, &m), "vkAllocateMemory (video session)");
        sessionMemory.push_back(m);
        VkBindVideoSessionMemoryInfoKHR b{VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR};
        b.memoryBindIndex = q.memoryBindIndex;
        b.memory = m;
        b.memorySize = q.memoryRequirements.size;
        binds.push_back(b);
    }
    if (!binds.empty())
        check(fn.bindSessionMemory(dev, session, uint32_t(binds.size()), binds.data()),
              "vkBindVideoSessionMemoryKHR");

    // the DPB: one image, a layer a slot; with distinct output, one more
    // image the decode writes the picture to and the copy reads
    uint32_t families[2] = {decodeFamily, computeFamily};
    auto makeImage = [&](const VkVideoFormatPropertiesKHR& f, VkImageUsageFlags usage, uint32_t layers,
                         bool shared, VkImage& img, VkDeviceMemory& mem, const char* what) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.pNext = &profileList;
        ii.flags = f.imageCreateFlags;
        ii.imageType = f.imageType;
        ii.format = f.format;
        ii.extent = {image.width, image.height, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = f.imageTiling;
        ii.usage = usage;
        bool concurrent = shared && decodeFamily != computeFamily;
        ii.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
        ii.queueFamilyIndexCount = concurrent ? 2 : 0;
        ii.pQueueFamilyIndices = families;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(vkCreateImage(dev, &ii, nullptr, &img), (std::string("vkCreateImage (") + what + ")").c_str());
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memoryType(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(dev, &ai, nullptr, &mem), (std::string("vkAllocateMemory (") + what + ")").c_str());
        check(vkBindImageMemory(dev, img, mem, 0), (std::string("vkBindImageMemory (") + what + ")").c_str());
    };
    auto makeView = [&](VkImage img, VkFormat f, VkImageUsageFlags usage, uint32_t layers) {
        VkImageViewUsageCreateInfo vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        vu.usage = usage;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.pNext = &vu;
        vi.image = img;
        vi.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        vi.format = f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        VkImageView v;
        check(vkCreateImageView(dev, &vi, nullptr, &v), "vkCreateImageView (decode picture)");
        views.push_back(v);
        VkVideoPictureResourceInfoKHR res{VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR};
        res.codedOffset = {0, 0};
        res.codedExtent = coded;
        res.baseArrayLayer = 0;
        res.imageViewBinding = v;
        return res;
    };
    makeImage(dpbFormat, dpbUsage | (coincide ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0), slots, coincide, dpb,
              dpbMemory, "DPB");
    // one view over every slot, the slot picked by baseArrayLayer (AMD's
    // driver decodes into layer 0 of a one-layer view, whatever its base)
    VkVideoPictureResourceInfoKHR all = makeView(dpb, format, dpbUsage, slots);
    for (uint32_t i = 0; i < slots; ++i) {
        resources.push_back(all);
        resources.back().baseArrayLayer = i;
    }
    if (!coincide) {
        makeImage(outFormat, outUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1, true, out, outMemory, "decode output");
        outResource = makeView(out, outFormat.format, outUsage, 1);
    }

    allocBitstream(4u << 20);

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = decodeFamily;
    check(vkCreateCommandPool(dev, &pi, nullptr, &decodePool), "vkCreateCommandPool (decode)");
    pi.queueFamilyIndex = computeFamily;
    check(vkCreateCommandPool(dev, &pi, nullptr, &copyPool), "vkCreateCommandPool (copy)");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    cai.commandPool = decodePool;
    check(vkAllocateCommandBuffers(dev, &cai, &decodeCmd), "vkAllocateCommandBuffers (decode)");
    cai.commandPool = copyPool;
    check(vkAllocateCommandBuffers(dev, &cai, &copyCmd), "vkAllocateCommandBuffers (copy)");

    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &st;
    check(vkCreateSemaphore(dev, &sci, nullptr, &timeline), "vkCreateSemaphore (timeline)");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(dev, &fci, nullptr, &fence), "vkCreateFence");
}

void Decoder::setParams(const gc_h264_sps* sps, uint32_t nsps, const gc_h264_pps* pps, uint32_t npps) {
    std::vector<StdVideoH264ScalingLists> spsLists(nsps), ppsLists(npps);
    std::vector<StdVideoH264SequenceParameterSet> s(nsps);
    std::vector<StdVideoH264PictureParameterSet> p(npps);
    for (uint32_t i = 0; i < nsps; ++i) {
        const gc_h264_sps& g = sps[i];
        StdVideoH264SequenceParameterSet& o = s[i];
        o = {};
        uint32_t c = g.flags >> GC_SPS_CONSTRAINT_SHIFT;
        o.flags.constraint_set0_flag = (c >> 0) & 1;
        o.flags.constraint_set1_flag = (c >> 1) & 1;
        o.flags.constraint_set2_flag = (c >> 2) & 1;
        o.flags.constraint_set3_flag = (c >> 3) & 1;
        o.flags.constraint_set4_flag = (c >> 4) & 1;
        o.flags.constraint_set5_flag = (c >> 5) & 1;
        o.flags.direct_8x8_inference_flag = (g.flags & GC_SPS_DIRECT_8X8) != 0;
        o.flags.frame_mbs_only_flag = (g.flags & GC_SPS_FRAME_MBS_ONLY) != 0;
        o.flags.delta_pic_order_always_zero_flag = (g.flags & GC_SPS_DELTA_POC_ZERO) != 0;
        o.flags.gaps_in_frame_num_value_allowed_flag = (g.flags & GC_SPS_GAPS_ALLOWED) != 0;
        o.flags.qpprime_y_zero_transform_bypass_flag = (g.flags & GC_SPS_TRANSFORM_BYPASS) != 0;
        o.flags.frame_cropping_flag = (g.flags & GC_SPS_CROPPING) != 0;
        o.flags.seq_scaling_matrix_present_flag = (g.flags & GC_SPS_SCALING) != 0;
        o.profile_idc = static_cast<StdVideoH264ProfileIdc>(g.profile_idc);
        o.level_idc = level(g.level_idc);
        o.chroma_format_idc = static_cast<StdVideoH264ChromaFormatIdc>(g.chroma_format_idc);
        o.seq_parameter_set_id = g.id;
        o.bit_depth_luma_minus8 = g.bit_depth_luma_minus8;
        o.bit_depth_chroma_minus8 = g.bit_depth_chroma_minus8;
        o.log2_max_frame_num_minus4 = g.log2_max_frame_num_minus4;
        o.pic_order_cnt_type = static_cast<StdVideoH264PocType>(g.poc_type);
        o.offset_for_non_ref_pic = g.offset_for_non_ref_pic;
        o.offset_for_top_to_bottom_field = g.offset_for_top_to_bottom_field;
        o.log2_max_pic_order_cnt_lsb_minus4 = g.log2_max_poc_lsb_minus4;
        o.num_ref_frames_in_pic_order_cnt_cycle = g.poc_cycle_length;
        o.max_num_ref_frames = g.max_num_ref_frames;
        o.pic_width_in_mbs_minus1 = g.width_mbs_minus1;
        o.pic_height_in_map_units_minus1 = g.height_map_units_minus1;
        o.frame_crop_left_offset = g.crop_left;
        o.frame_crop_right_offset = g.crop_right;
        o.frame_crop_top_offset = g.crop_top;
        o.frame_crop_bottom_offset = g.crop_bottom;
        o.pOffsetForRefFrame = g.offset_for_ref_frame;
        if (g.flags & GC_SPS_SCALING) {
            spsLists[i] = lists(g.lists);
            o.pScalingLists = &spsLists[i];
        }
    }
    for (uint32_t i = 0; i < npps; ++i) {
        const gc_h264_pps& g = pps[i];
        StdVideoH264PictureParameterSet& o = p[i];
        o = {};
        o.flags.transform_8x8_mode_flag = (g.flags & GC_PPS_TRANSFORM_8X8) != 0;
        o.flags.redundant_pic_cnt_present_flag = (g.flags & GC_PPS_REDUNDANT_PIC_CNT) != 0;
        o.flags.constrained_intra_pred_flag = (g.flags & GC_PPS_CONSTRAINED_INTRA) != 0;
        o.flags.deblocking_filter_control_present_flag = (g.flags & GC_PPS_DEBLOCKING_CONTROL) != 0;
        o.flags.weighted_pred_flag = (g.flags & GC_PPS_WEIGHTED_PRED) != 0;
        o.flags.bottom_field_pic_order_in_frame_present_flag = (g.flags & GC_PPS_BOTTOM_FIELD_POC) != 0;
        o.flags.entropy_coding_mode_flag = (g.flags & GC_PPS_CABAC) != 0;
        o.flags.pic_scaling_matrix_present_flag = (g.flags & GC_PPS_SCALING) != 0;
        o.seq_parameter_set_id = g.sps_id;
        o.pic_parameter_set_id = g.id;
        o.num_ref_idx_l0_default_active_minus1 = g.num_ref_idx_l0_default_active_minus1;
        o.num_ref_idx_l1_default_active_minus1 = g.num_ref_idx_l1_default_active_minus1;
        o.weighted_bipred_idc = static_cast<StdVideoH264WeightedBipredIdc>(g.weighted_bipred_idc);
        o.pic_init_qp_minus26 = g.pic_init_qp_minus26;
        o.pic_init_qs_minus26 = g.pic_init_qs_minus26;
        o.chroma_qp_index_offset = g.chroma_qp_index_offset;
        o.second_chroma_qp_index_offset = g.second_chroma_qp_index_offset;
        if (g.flags & GC_PPS_SCALING) {
            ppsLists[i] = lists(g.lists);
            o.pScalingLists = &ppsLists[i];
        }
    }
    VkVideoDecodeH264SessionParametersAddInfoKHR add{VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR};
    add.stdSPSCount = nsps;
    add.pStdSPSs = s.data();
    add.stdPPSCount = npps;
    add.pStdPPSs = p.data();
    VkVideoDecodeH264SessionParametersCreateInfoKHR hci{
        VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR};
    hci.maxStdSPSCount = nsps;
    hci.maxStdPPSCount = npps;
    hci.pParametersAddInfo = &add;
    VkVideoSessionParametersCreateInfoKHR ci{VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR};
    ci.pNext = &hci;
    ci.videoSession = session;
    VkVideoSessionParametersKHR fresh;
    check(fn.createParams(dev, &ci, nullptr, &fresh), "vkCreateVideoSessionParametersKHR");
    idle();
    if (params) fn.destroyParams(dev, params, nullptr);
    params = fresh;
}

void Decoder::decodePicture(const gc_h264_picture& pic, VkBuffer luma, uint64_t lumaOffset, VkBuffer chroma,
                            uint64_t chromaOffset, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    require(params != VK_NULL_HANDLE, "gc_vdec_decode before gc_vdec_params");
    require(pic.slot >= 0 && uint32_t(pic.slot) < slots, "a picture's DPB slot is out of range");
    require(pic.slice_count > 0, "a picture without slices");
    require(x % 2 == 0 && y % 2 == 0 && w % 2 == 0 && h % 2 == 0 && x + w <= coded.width &&
                y + h <= coded.height,
            "the visible rectangle must be even and inside the coded picture");
    for (uint32_t i = 0; i < pic.ref_count; ++i)
        require(pic.refs[i].slot >= 0 && uint32_t(pic.refs[i].slot) < slots && pic.refs[i].slot != pic.slot,
                "a reference's DPB slot is out of range or the picture's own");

    // the slices, padded to the buffer's size alignment
    VkDeviceSize range = alignUp(pic.bitstream_bytes, caps.minBitstreamBufferSizeAlignment);
    if (range > capacity) {
        idle();
        allocBitstream(range);
    }
    std::memcpy(mapped, pic.bitstream, pic.bitstream_bytes);
    std::memset(mapped + pic.bitstream_bytes, 0, range - pic.bitstream_bytes);

    // ── decode ──
    check(vkResetCommandBuffer(decodeCmd, 0), "vkResetCommandBuffer (decode)");
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(decodeCmd, &cbi), "vkBeginCommandBuffer (decode)");

    // the target slot's old picture is discarded; earlier decodes' writes are
    // made visible to this one's reads of the references
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR;
    mb.srcAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR;
    mb.dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR;
    VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    ib.srcStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR;
    ib.srcAccessMask = VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR;
    ib.dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR;
    ib.dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = dpb;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, uint32_t(pic.slot), 1};
    // with distinct output, the output image's last picture is discarded too
    // (the previous copy finished: this submit waits on its signal)
    VkImageMemoryBarrier2 decodeBarriers[2] = {ib, ib};
    decodeBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    decodeBarriers[1].srcAccessMask = 0;
    decodeBarriers[1].newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR;
    decodeBarriers[1].image = out;
    decodeBarriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    dep.imageMemoryBarrierCount = coincide ? 1 : 2;
    dep.pImageMemoryBarriers = decodeBarriers;
    vkCmdPipelineBarrier2(decodeCmd, &dep);

    std::vector<StdVideoDecodeH264ReferenceInfo> refStd(pic.ref_count);
    std::vector<VkVideoDecodeH264DpbSlotInfoKHR> refH264(pic.ref_count);
    std::vector<VkVideoReferenceSlotInfoKHR> refSlots(pic.ref_count);
    for (uint32_t i = 0; i < pic.ref_count; ++i) {
        const gc_h264_ref& r = pic.refs[i];
        refStd[i] = {};
        refStd[i].flags.used_for_long_term_reference = r.long_term ? 1 : 0;
        refStd[i].FrameNum = uint16_t(r.frame_num);
        refStd[i].PicOrderCnt[0] = r.poc[0];
        refStd[i].PicOrderCnt[1] = r.poc[1];
        refH264[i] = {VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR};
        refH264[i].pStdReferenceInfo = &refStd[i];
        refSlots[i] = {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR};
        refSlots[i].pNext = &refH264[i];
        refSlots[i].slotIndex = r.slot;
        refSlots[i].pPictureResource = &resources[r.slot];
    }
    // bound for the coding scope: the references, and the target inactive
    std::vector<VkVideoReferenceSlotInfoKHR> bound(refSlots);
    VkVideoReferenceSlotInfoKHR target{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR};
    target.slotIndex = -1;
    target.pPictureResource = &resources[pic.slot];
    bound.push_back(target);

    VkVideoBeginCodingInfoKHR bi{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR};
    bi.videoSession = session;
    bi.videoSessionParameters = params;
    bi.referenceSlotCount = uint32_t(bound.size());
    bi.pReferenceSlots = bound.data();
    fn.begin(decodeCmd, &bi);
    if (reset) {
        VkVideoCodingControlInfoKHR cc{VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR};
        cc.flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR;
        fn.control(decodeCmd, &cc);
    }

    StdVideoDecodeH264PictureInfo std{};
    std.flags.IdrPicFlag = (pic.flags & GC_PIC_IDR) != 0;
    std.flags.is_intra = (pic.flags & GC_PIC_INTRA) != 0;
    std.flags.is_reference = (pic.flags & GC_PIC_REFERENCE) != 0;
    std.seq_parameter_set_id = pic.sps_id;
    std.pic_parameter_set_id = pic.pps_id;
    std.frame_num = uint16_t(pic.frame_num);
    std.idr_pic_id = pic.idr_pic_id;
    std.PicOrderCnt[0] = pic.poc[0];
    std.PicOrderCnt[1] = pic.poc[1];
    VkVideoDecodeH264PictureInfoKHR h264Pic{VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR};
    h264Pic.pStdPictureInfo = &std;
    h264Pic.sliceCount = pic.slice_count;
    h264Pic.pSliceOffsets = pic.slice_offsets;

    StdVideoDecodeH264ReferenceInfo setupStd{};
    bool longTerm = (pic.flags & GC_PIC_LONG_TERM) != 0;
    setupStd.flags.used_for_long_term_reference = longTerm ? 1 : 0;
    setupStd.FrameNum = uint16_t(longTerm ? pic.long_term_idx : pic.frame_num);
    setupStd.PicOrderCnt[0] = pic.poc[0];
    setupStd.PicOrderCnt[1] = pic.poc[1];
    VkVideoDecodeH264DpbSlotInfoKHR setupH264{VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR};
    setupH264.pStdReferenceInfo = &setupStd;
    VkVideoReferenceSlotInfoKHR setup{VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR};
    setup.pNext = &setupH264;
    setup.slotIndex = pic.slot;
    setup.pPictureResource = &resources[pic.slot];

    VkVideoDecodeInfoKHR di{VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR};
    di.pNext = &h264Pic;
    di.srcBuffer = bitstream;
    di.srcBufferOffset = 0;
    di.srcBufferRange = range;
    di.dstPictureResource = coincide ? resources[pic.slot] : outResource;
    di.pSetupReferenceSlot = &setup;
    di.referenceSlotCount = pic.ref_count;
    di.pReferenceSlots = refSlots.data();
    fn.decode(decodeCmd, &di);
    VkVideoEndCodingInfoKHR ei{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR};
    fn.end(decodeCmd, &ei);
    check(vkEndCommandBuffer(decodeCmd), "vkEndCommandBuffer (decode)");

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = timeline;
    wait.value = value;
    wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = timeline;
    signal.value = value + 1;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = decodeCmd;
    VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sub.waitSemaphoreInfoCount = value > 0 ? 1 : 0;
    sub.pWaitSemaphoreInfos = &wait;
    sub.commandBufferInfoCount = 1;
    sub.pCommandBufferInfos = &cmdInfo;
    sub.signalSemaphoreInfoCount = 1;
    sub.pSignalSemaphoreInfos = &signal;
    check(vkQueueSubmit2(decodeQueue, 1, &sub, VK_NULL_HANDLE), "vkQueueSubmit2 (decode)");
    value += 1;
    reset = false;

    // ── copy the visible planes out ──
    check(vkResetCommandBuffer(copyCmd, 0), "vkResetCommandBuffer (copy)");
    check(vkBeginCommandBuffer(copyCmd, &cbi), "vkBeginCommandBuffer (copy)");
    VkImageMemoryBarrier2 toCopy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toCopy.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    toCopy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    toCopy.oldLayout = coincide ? VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR : VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR;
    toCopy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toCopy.image = coincide ? dpb : out;
    toCopy.subresourceRange = coincide ? ib.subresourceRange : decodeBarriers[1].subresourceRange;
    const uint32_t layer = coincide ? uint32_t(pic.slot) : 0;
    dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &toCopy;
    vkCmdPipelineBarrier2(copyCmd, &dep);

    VkBufferImageCopy regions[2]{};
    regions[0].bufferOffset = lumaOffset;
    regions[0].bufferRowLength = w;
    regions[0].bufferImageHeight = h;
    regions[0].imageSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, layer, 1};
    regions[0].imageOffset = {int32_t(x), int32_t(y), 0};
    regions[0].imageExtent = {w, h, 1};
    regions[1].bufferOffset = chromaOffset;
    regions[1].bufferRowLength = w / 2;
    regions[1].bufferImageHeight = h / 2;
    regions[1].imageSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, layer, 1};
    regions[1].imageOffset = {int32_t(x / 2), int32_t(y / 2), 0};
    regions[1].imageExtent = {w / 2, h / 2, 1};
    vkCmdCopyImageToBuffer(copyCmd, toCopy.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, luma, 1, &regions[0]);
    vkCmdCopyImageToBuffer(copyCmd, toCopy.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, chroma, 1, &regions[1]);

    VkImageMemoryBarrier2 back = toCopy;
    back.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    back.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    back.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    back.dstAccessMask = 0;
    back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    back.newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR;
    // the copied words visible to whatever later work on this queue reads them
    VkMemoryBarrier2 out{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    out.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    out.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    out.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    out.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &out;
    dep.imageMemoryBarrierCount = coincide ? 1 : 0;  // the output image is discarded next time
    dep.pImageMemoryBarriers = &back;
    vkCmdPipelineBarrier2(copyCmd, &dep);
    check(vkEndCommandBuffer(copyCmd), "vkEndCommandBuffer (copy)");

    wait.value = value;
    signal.value = value + 1;
    cmdInfo.commandBuffer = copyCmd;
    sub.waitSemaphoreInfoCount = 1;
    {
        std::lock_guard<std::mutex> lock(gc_internal::mutex(ctx));
        check(vkQueueSubmit2(computeQueue, 1, &sub, fence), "vkQueueSubmit2 (copy)");
    }
    value += 1;
    VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, kWaitNs);
    check(vkResetFences(dev, 1, &fence), "vkResetFences");
    check(r, "waiting for a decoded picture");
}

std::mutex g_mutex;
std::unordered_map<gc_vdec, std::unique_ptr<Decoder>> g_decoders;
gc_vdec g_next = 1;

Decoder& lookup(gc_ctx* ctx, gc_vdec h) {
    auto it = g_decoders.find(h);
    require(it != g_decoders.end() && it->second->ctx == ctx, "invalid decoder handle " + std::to_string(h));
    return *it->second;
}

}  // namespace

extern "C" {

int32_t gc_vdec_supported(gc_ctx* ctx, uint32_t* out) {
    return gc_internal::guard([&] {
        require(out != nullptr, "null out");
        grilly::GrillyDevice& d = gc_internal::device(ctx);
        *out = d.decodeQueue() != VK_NULL_HANDLE && d.hasSync2() ? 1 : 0;
    });
}

int32_t gc_vdec_create(gc_ctx* ctx, uint32_t profile_idc, uint32_t level_idc, uint32_t coded_width,
                       uint32_t coded_height, uint32_t slots, gc_vdec* out) {
    return gc_internal::guard([&] {
        require(out != nullptr, "null out");
        require(slots >= 1 && slots <= 32, "slots must be 1 to 32");
        auto dec = std::make_unique<Decoder>();
        dec->ctx = ctx;
        dec->create(profile_idc, level_idc, coded_width, coded_height, slots);
        std::lock_guard<std::mutex> lock(g_mutex);
        *out = g_next++;
        g_decoders.emplace(*out, std::move(dec));
    });
}

int32_t gc_vdec_params(gc_ctx* ctx, gc_vdec dec, const gc_h264_sps* sps, uint32_t sps_count,
                       const gc_h264_pps* pps, uint32_t pps_count) {
    return gc_internal::guard([&] {
        std::lock_guard<std::mutex> lock(g_mutex);
        require(sps_count > 0 && pps_count > 0, "a decoder needs at least one SPS and one PPS");
        lookup(ctx, dec).setParams(sps, sps_count, pps, pps_count);
    });
}

int32_t gc_vdec_decode(gc_ctx* ctx, gc_vdec dec, const gc_h264_picture* pic, gc_buf luma,
                       uint64_t luma_offset, gc_buf chroma, uint64_t chroma_offset, uint32_t x,
                       uint32_t y, uint32_t w, uint32_t h) {
    return gc_internal::guard([&] {
        require(pic != nullptr, "null picture");
        std::lock_guard<std::mutex> lock(g_mutex);
        Decoder& d = lookup(ctx, dec);
        VkBuffer y_buf, uv_buf;
        {
            std::lock_guard<std::mutex> tables(gc_internal::mutex(ctx));
            require(!gc_internal::recording(ctx), "gc_vdec_decode while a batch is recording");
            uint64_t ysize = 0, uvsize = 0;
            y_buf = gc_internal::buffer(ctx, luma, &ysize);
            uv_buf = gc_internal::buffer(ctx, chroma, &uvsize);
            require(luma_offset + uint64_t(w) * h <= ysize, "the luma plane does not fit its buffer");
            require(chroma_offset + uint64_t(w) * h / 2 <= uvsize, "the chroma plane does not fit its buffer");
        }
        d.decodePicture(*pic, y_buf, luma_offset, uv_buf, chroma_offset, x, y, w, h);
    });
}

int32_t gc_vdec_release(gc_ctx* ctx, gc_vdec dec) {
    return gc_internal::guard([&] {
        std::unique_ptr<Decoder> gone;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            lookup(ctx, dec);
            gone = std::move(g_decoders[dec]);
            g_decoders.erase(dec);
        }
        gone.reset();
    });
}

}  // extern "C"
