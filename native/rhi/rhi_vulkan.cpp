// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Vulkan 1.1 Compute RHI
//
// Zero-SDK-Dependency dynamic loader reusing native/rhi/vulkan_driver.h (VulkanApiTable):
//   - macOS: discovers sibling addon/gpu_xpbd_world/bin/libMoltenVK.dylib automatically
//   - Windows/Linux: discovers system vulkan-1.dll / libvulkan.so.1
//   - Strictly Vulkan 1.1 Core (SPIR-V 1.3 + Subgroup ops, ZERO float32 atomic extensions)

#include "rhi.h"

#include "../generated/world_shaders_spirv.h"
#include "vulkan_driver.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xpbd::rhi {
namespace {

namespace fs = std::filesystem;

std::string environment_value(const char* name) {
#if defined(_WIN32)
    char* value = nullptr;
    size_t value_length = 0;
    if (_dupenv_s(&value, &value_length, name) != 0 || !value) return {};
    std::string result(value);
    std::free(value);
    return result;
#else
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
#endif
}

std::string hex_u32(uint32_t value) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result(8, '0');
    for (size_t i = 0; i < result.size(); ++i) {
        result[result.size() - 1u - i] = digits[value & 0x0fu];
        value >>= 4u;
    }
    return result;
}

std::string hex_bytes(const uint8_t* bytes, size_t count) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result(count * 2u, '0');
    for (size_t i = 0; i < count; ++i) {
        result[i * 2u] = digits[(bytes[i] >> 4u) & 0x0fu];
        result[i * 2u + 1u] = digits[bytes[i] & 0x0fu];
    }
    return result;
}

fs::path vulkan_pipeline_cache_dir() {
    const std::string custom = environment_value("XPBD_WORLD_ARCHIVE_DIR");
    if (!custom.empty()) {
        return fs::path(custom);
    }
#if defined(_WIN32)
    const std::string local_app_data = environment_value("LOCALAPPDATA");
    if (!local_app_data.empty()) {
        return fs::path(local_app_data) / "gpu_xpbd_world" / "vk_cache";
    }
#elif defined(__APPLE__)
    const std::string home = environment_value("HOME");
    if (!home.empty()) {
        return fs::path(home) / "Library" / "Caches" / "gpu_xpbd_world" / "vk_cache";
    }
#else
    const std::string xdg_cache = environment_value("XDG_CACHE_HOME");
    if (!xdg_cache.empty()) {
        return fs::path(xdg_cache) / "gpu_xpbd_world" / "vk_cache";
    }
    const std::string home = environment_value("HOME");
    if (!home.empty()) {
        return fs::path(home) / ".cache" / "gpu_xpbd_world" / "vk_cache";
    }
#endif
    return {};
}

fs::path vulkan_pipeline_cache_path(const VkPhysicalDeviceProperties& props) {
    const fs::path dir = vulkan_pipeline_cache_dir();
    if (dir.empty()) return {};
    const std::string filename =
        std::string("world_pso_") + XPBD_WORLD_SPIRV_CONTENT_HASH_STR +
        "_v" + hex_u32(props.vendorID) +
        "_d" + hex_u32(props.deviceID) +
        "_u" + hex_bytes(props.pipelineCacheUUID, VK_UUID_SIZE_V) + ".vkcache";
    return dir / filename;
}

bool read_binary_file(const fs::path& path, std::vector<uint8_t>& bytes) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) return false;
    const uintmax_t file_size = fs::file_size(path, ec);
    if (ec || file_size == 0 || file_size > std::numeric_limits<size_t>::max()) return false;
    std::ifstream input(path, std::ios::binary);
    if (!input) return false;
    bytes.resize(static_cast<size_t>(file_size));
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        bytes.clear();
        return false;
    }
    return true;
}

bool atomic_replace_file(const fs::path& temporary, const fs::path& destination) {
#if defined(_WIN32)
    return MoveFileExW(
        temporary.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
    ) != 0;
#else
    std::error_code ec;
    fs::rename(temporary, destination, ec);
    return !ec;
#endif
}

bool write_binary_file_atomic(const fs::path& destination, const std::vector<uint8_t>& bytes) {
    if (destination.empty() || bytes.empty()) return false;
    std::error_code ec;
    fs::create_directories(destination.parent_path(), ec);
    if (ec) return false;

    const uint64_t nonce = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()
    ) ^ static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    fs::path temporary = destination;
    temporary += ".tmp." + hex_u32(static_cast<uint32_t>(nonce >> 32u)) + hex_u32(static_cast<uint32_t>(nonce));

    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) return false;
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        output.flush();
        if (!output) {
            output.close();
            fs::remove(temporary, ec);
            return false;
        }
    }
    if (!atomic_replace_file(temporary, destination)) {
        fs::remove(temporary, ec);
        return false;
    }
    return true;
}

bool query_pipeline_cache_data(
    const VulkanApiTable& api,
    VkDevice device,
    VkPipelineCache cache,
    std::vector<uint8_t>& bytes
) {
    if (!api.vkGetPipelineCacheData || !cache) return false;
    size_t byte_count = 0;
    if (api.vkGetPipelineCacheData(device, cache, &byte_count, nullptr) != VK_SUCCESS_V || byte_count == 0) {
        return false;
    }
    bytes.resize(byte_count);
    const int32_t rc = api.vkGetPipelineCacheData(device, cache, &byte_count, bytes.data());
    if (rc != VK_SUCCESS_V && rc != VK_INCOMPLETE_V) {
        bytes.clear();
        return false;
    }
    bytes.resize(byte_count);
    return true;
}

size_t map_staging_capacity(size_t bytes) {
    constexpr size_t kMinimum = 64u * 1024u;
    constexpr size_t kAlignment = 4096u;
    size_t capacity = kMinimum;
    while (capacity < bytes && capacity <= std::numeric_limits<size_t>::max() / 2u) {
        capacity *= 2u;
    }
    if (capacity < bytes) capacity = bytes;
    return align_up_size(std::max<size_t>(16u, capacity), kAlignment);
}

struct DescriptorKey {
    uint32_t kernel_id = 0;
    std::array<uint64_t, RHI_MAX_BUFFER_SLOTS> buffer_ids{};

    bool operator==(const DescriptorKey& other) const {
        return kernel_id == other.kernel_id && buffer_ids == other.buffer_ids;
    }
};

struct DescriptorKeyHash {
    size_t operator()(const DescriptorKey& key) const noexcept {
        uint64_t hash = 1469598103934665603ULL;
        auto add = [&hash](uint64_t value) {
            for (unsigned i = 0; i < sizeof(value); ++i) {
                hash ^= static_cast<uint8_t>(value >> (i * 8u));
                hash *= 1099511628211ULL;
            }
        };
        add(key.kernel_id);
        for (uint64_t id : key.buffer_ids) add(id);
        return static_cast<size_t>(hash);
    }
};

struct VkWorldBufferRecord {
    VkBuffer buffer = VK_NULL_H;
    VkDeviceMemory memory = VK_NULL_H;
    size_t logical_bytes = 0;
    size_t alloc_bytes = 0;
    uint32_t usage = 0;
    uint32_t active_maps = 0;
};

struct VkWorldPipelineRecord {
    VkDescriptorSetLayout ds_layout = VK_NULL_H;
    VkPipelineLayout pipe_layout = VK_NULL_H;
    VkPipeline pipeline = VK_NULL_H;
    RhiPipeline meta{};
};

struct VkPooledStagingBuffer {
    VkBuffer buffer = VK_NULL_H;
    VkDeviceMemory memory = VK_NULL_H;
    void* mapped = nullptr;
    size_t capacity = 0;
    bool in_use = false;
};

struct VkStagingMapRecord {
    uint64_t buffer_id = 0;
    VkBuffer staging_buf = VK_NULL_H;
    VkDeviceMemory staging_mem = VK_NULL_H;
    void* mapped_ptr = nullptr;
    size_t byte_offset = 0;
    size_t byte_size = 0;
    size_t pool_index = std::numeric_limits<size_t>::max();
    bool pooled = false;
};

class RhiVulkanDevice;

class RhiVulkanCommandBatch final : public RhiCommandBatch {
    RhiVulkanDevice* dev_ = nullptr;
    VkCommandPool cmd_pool_ = VK_NULL_H;
    VkCommandBuffer cmd_buf_ = nullptr;
    std::vector<VkDescriptorPool> desc_pools_;
    std::unordered_map<DescriptorKey, VkDescriptorSet, DescriptorKeyHash> descriptor_cache_;
    size_t active_pool_idx_ = 0;
    VkFence fence_ = VK_NULL_H;
    bool recording_ = false;

    bool create_descriptor_pool(uint32_t max_sets, uint32_t max_descriptors, VkDescriptorPool& out_pool, std::string& err);

public:
    explicit RhiVulkanCommandBatch(RhiVulkanDevice* dev) : dev_(dev) {}
    ~RhiVulkanCommandBatch() override;

    bool init(std::string& err);
    bool begin(std::string& err) override;
    bool fill_zero(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) override;
    bool copy_buffer(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) override;
    void barrier() override;
    bool dispatch(
        const RhiPipeline& pipeline,
        uint32_t thread_count,
        const RhiBuffer* buffers,
        uint32_t buffer_count,
        const void* push_data,
        uint32_t push_bytes,
        std::string& err
    ) override;
    bool submit_and_wait(std::string& err) override;
};

class RhiVulkanDevice final : public RhiDevice {
public:
    VulkanApiTable api_{};
    int32_t (VKAPI_PTR* vkResetDescriptorPool_)(VkDevice, VkDescriptorPool, VkFlags) = nullptr;

    VkInstance instance_ = nullptr;
    VkPhysicalDevice phys_dev_ = nullptr;
    VkDevice device_ = nullptr;
    VkQueue compute_queue_ = nullptr;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkPipelineCache pipeline_cache_ = VK_NULL_H;

    // Persistent transfer/utility command resources & reusable staging buffer
    VkCommandPool util_cmd_pool_ = VK_NULL_H;
    VkCommandBuffer util_cmd_buf_ = nullptr;
    VkFence util_fence_ = VK_NULL_H;

    VkBuffer io_stage_buf_ = VK_NULL_H;
    VkDeviceMemory io_stage_mem_ = VK_NULL_H;
    void* io_stage_mapped_ = nullptr;
    size_t io_stage_capacity_ = 0;

    // Dummy 64B buffer for unused storage slots
    VkBuffer dummy_buf_ = VK_NULL_H;
    VkDeviceMemory dummy_mem_ = VK_NULL_H;

    std::array<VkWorldPipelineRecord, XPBD_WORLD_KERNEL_COUNT> pipes_{};
    RhiDeviceInfo info_{};

    mutable std::mutex mtx_;
    std::mutex io_mtx_;
    std::mutex queue_mtx_;
    uint64_t next_buffer_id_ = 1;
    uint32_t next_mapping_token_ = 1;
    std::unordered_map<uint64_t, VkWorldBufferRecord> buffers_;
    std::unordered_map<uint32_t, VkStagingMapRecord> mappings_;
    std::vector<VkPooledStagingBuffer> map_stage_pool_;
    static constexpr size_t kMapStagePoolLimit = 8u;

    ~RhiVulkanDevice() override { shutdown(); }

    void shutdown() {
        if (device_) {
            if (api_.vkDeviceWaitIdle) api_.vkDeviceWaitIdle(device_);
            for (auto& kv : mappings_) {
                if (!kv.second.pooled && kv.second.mapped_ptr && api_.vkUnmapMemory) {
                    api_.vkUnmapMemory(device_, kv.second.staging_mem);
                }
                if (!kv.second.pooled) {
                    if (kv.second.staging_buf) api_.vkDestroyBuffer(device_, kv.second.staging_buf, nullptr);
                    if (kv.second.staging_mem) api_.vkFreeMemory(device_, kv.second.staging_mem, nullptr);
                }
            }
            mappings_.clear();

            for (auto& stage : map_stage_pool_) {
                if (stage.mapped && api_.vkUnmapMemory) api_.vkUnmapMemory(device_, stage.memory);
                if (stage.buffer) api_.vkDestroyBuffer(device_, stage.buffer, nullptr);
                if (stage.memory) api_.vkFreeMemory(device_, stage.memory, nullptr);
                stage = {};
            }
            map_stage_pool_.clear();

            for (auto& kv : buffers_) {
                if (kv.second.buffer) api_.vkDestroyBuffer(device_, kv.second.buffer, nullptr);
                if (kv.second.memory) api_.vkFreeMemory(device_, kv.second.memory, nullptr);
            }
            buffers_.clear();

            if (io_stage_mapped_ && api_.vkUnmapMemory) api_.vkUnmapMemory(device_, io_stage_mem_);
            io_stage_mapped_ = nullptr;
            if (io_stage_buf_) api_.vkDestroyBuffer(device_, io_stage_buf_, nullptr);
            if (io_stage_mem_) api_.vkFreeMemory(device_, io_stage_mem_, nullptr);
            io_stage_buf_ = VK_NULL_H;
            io_stage_mem_ = VK_NULL_H;
            io_stage_capacity_ = 0;

            if (dummy_buf_) api_.vkDestroyBuffer(device_, dummy_buf_, nullptr);
            if (dummy_mem_) api_.vkFreeMemory(device_, dummy_mem_, nullptr);
            dummy_buf_ = VK_NULL_H;
            dummy_mem_ = VK_NULL_H;

            for (auto& p : pipes_) {
                if (p.pipeline) api_.vkDestroyPipeline(device_, p.pipeline, nullptr);
                if (p.pipe_layout) api_.vkDestroyPipelineLayout(device_, p.pipe_layout, nullptr);
                if (p.ds_layout) api_.vkDestroyDescriptorSetLayout(device_, p.ds_layout, nullptr);
                p = {};
            }
            if (util_fence_) api_.vkDestroyFence(device_, util_fence_, nullptr);
            if (util_cmd_pool_) api_.vkDestroyCommandPool(device_, util_cmd_pool_, nullptr);
            util_fence_ = VK_NULL_H;
            util_cmd_pool_ = VK_NULL_H;
            util_cmd_buf_ = nullptr;

            if (pipeline_cache_) api_.vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            pipeline_cache_ = VK_NULL_H;

            api_.vkDestroyDevice(device_, nullptr);
            device_ = nullptr;
            compute_queue_ = nullptr;
        }
        if (instance_) {
            if (api_.vkDestroyInstance) api_.vkDestroyInstance(instance_, nullptr);
            instance_ = nullptr;
        }
        phys_dev_ = nullptr;
    }

    int find_memory_type(uint32_t type_bits, VkFlags required_props, VkFlags preferred_props = 0) const {
        if (preferred_props != 0) {
            const VkFlags want = required_props | preferred_props;
            for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
                if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & want) == want)) {
                    return static_cast<int>(i);
                }
            }
        }
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & required_props) == required_props)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool alloc_vk_buffer(
        size_t alloc_bytes,
        VkFlags usage,
        VkFlags req_mem,
        VkFlags pref_mem,
        VkBuffer& out_buf,
        VkDeviceMemory& out_mem,
        std::string& err
    ) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(alloc_bytes);
        bci.usage = usage;
        bci.sharingMode = 0; // VK_SHARING_MODE_EXCLUSIVE
        if (api_.vkCreateBuffer(device_, &bci, nullptr, &out_buf) != VK_SUCCESS_V) {
            err = "vkCreateBuffer failed";
            return false;
        }
        VkMemoryRequirements mreq{};
        api_.vkGetBufferMemoryRequirements(device_, out_buf, &mreq);
        int mtype = find_memory_type(mreq.memoryTypeBits, req_mem, pref_mem);
        if (mtype < 0 && req_mem == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT_V) {
            mtype = find_memory_type(mreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V);
        }
        if (mtype < 0) {
            api_.vkDestroyBuffer(device_, out_buf, nullptr);
            out_buf = VK_NULL_H;
            err = "No compatible Vulkan memory type found";
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mreq.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mtype);
        if (api_.vkAllocateMemory(device_, &mai, nullptr, &out_mem) != VK_SUCCESS_V) {
            api_.vkDestroyBuffer(device_, out_buf, nullptr);
            out_buf = VK_NULL_H;
            err = "vkAllocateMemory failed";
            return false;
        }
        if (api_.vkBindBufferMemory(device_, out_buf, out_mem, 0) != VK_SUCCESS_V) {
            api_.vkDestroyBuffer(device_, out_buf, nullptr);
            api_.vkFreeMemory(device_, out_mem, nullptr);
            out_buf = VK_NULL_H;
            out_mem = VK_NULL_H;
            err = "vkBindBufferMemory failed";
            return false;
        }
        return true;
    }

    bool ensure_io_stage(size_t bytes, std::string& err) {
        if (io_stage_capacity_ >= bytes && io_stage_buf_ != VK_NULL_H) return true;
        if (io_stage_mapped_) {
            api_.vkUnmapMemory(device_, io_stage_mem_);
            io_stage_mapped_ = nullptr;
        }
        if (io_stage_buf_) api_.vkDestroyBuffer(device_, io_stage_buf_, nullptr);
        if (io_stage_mem_) api_.vkFreeMemory(device_, io_stage_mem_, nullptr);
        io_stage_buf_ = VK_NULL_H;
        io_stage_mem_ = VK_NULL_H;
        io_stage_capacity_ = 0;

        const size_t new_cap = align_up_size(std::max<size_t>(65536u, bytes), 4096u);
        if (!alloc_vk_buffer(
                new_cap,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V | VK_BUFFER_USAGE_TRANSFER_DST_BIT_V,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT_V,
                io_stage_buf_,
                io_stage_mem_,
                err)) {
            return false;
        }
        if (api_.vkMapMemory(device_, io_stage_mem_, 0, new_cap, 0, &io_stage_mapped_) != VK_SUCCESS_V) {
            api_.vkDestroyBuffer(device_, io_stage_buf_, nullptr);
            api_.vkFreeMemory(device_, io_stage_mem_, nullptr);
            io_stage_buf_ = VK_NULL_H;
            io_stage_mem_ = VK_NULL_H;
            err = "vkMapMemory failed on staging buffer";
            return false;
        }
        io_stage_capacity_ = new_cap;
        return true;
    }

    bool acquire_map_stage(size_t bytes, VkStagingMapRecord& out, std::string& err) {
        const size_t capacity = map_staging_capacity(bytes);
        std::lock_guard<std::mutex> lock(mtx_);

        for (size_t i = 0; i < map_stage_pool_.size(); ++i) {
            auto& stage = map_stage_pool_[i];
            if (!stage.in_use && stage.capacity >= capacity) {
                stage.in_use = true;
                out.staging_buf = stage.buffer;
                out.staging_mem = stage.memory;
                out.mapped_ptr = stage.mapped;
                out.pool_index = i;
                out.pooled = true;
                return true;
            }
        }

        const bool keep_pooled = map_stage_pool_.size() < kMapStagePoolLimit;
        VkBuffer stage_buf = VK_NULL_H;
        VkDeviceMemory stage_mem = VK_NULL_H;
        if (!alloc_vk_buffer(
                capacity,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT_V,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT_V,
                stage_buf,
                stage_mem,
                err)) {
            return false;
        }
        void* mapped = nullptr;
        if (api_.vkMapMemory(device_, stage_mem, 0, capacity, 0, &mapped) != VK_SUCCESS_V) {
            api_.vkDestroyBuffer(device_, stage_buf, nullptr);
            api_.vkFreeMemory(device_, stage_mem, nullptr);
            err = "Vulkan map_buffer: vkMapMemory failed";
            return false;
        }

        if (keep_pooled) {
            map_stage_pool_.push_back(VkPooledStagingBuffer{stage_buf, stage_mem, mapped, capacity, true});
            out.staging_buf = stage_buf;
            out.staging_mem = stage_mem;
            out.mapped_ptr = mapped;
            out.pool_index = map_stage_pool_.size() - 1u;
            out.pooled = true;
        } else {
            out.staging_buf = stage_buf;
            out.staging_mem = stage_mem;
            out.mapped_ptr = mapped;
            out.pool_index = std::numeric_limits<size_t>::max();
            out.pooled = false;
        }
        return true;
    }

    void release_map_stage(const VkStagingMapRecord& stage) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (stage.pooled) {
            map_stage_pool_[stage.pool_index].in_use = false;
            return;
        }
        if (stage.mapped_ptr) api_.vkUnmapMemory(device_, stage.staging_mem);
        if (stage.staging_buf) api_.vkDestroyBuffer(device_, stage.staging_buf, nullptr);
        if (stage.staging_mem) api_.vkFreeMemory(device_, stage.staging_mem, nullptr);
    }

    bool submit_cmd_sync(VkCommandBuffer cmd, VkFence fence, std::string& err) {
        std::lock_guard<std::mutex> qlock(queue_mtx_);
        api_.vkResetFences(device_, 1, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (api_.vkQueueSubmit(compute_queue_, 1, &si, fence) != VK_SUCCESS_V) {
            err = "vkQueueSubmit failed";
            return false;
        }
        if (api_.vkWaitForFences(device_, 1, &fence, VK_TRUE_V, ~0ULL) != VK_SUCCESS_V) {
            err = "vkWaitForFences failed";
            return false;
        }
        return true;
    }

    bool lookup_vk_buffer(uint64_t id, VkBuffer& out_buf, size_t& out_alloc, size_t* out_logical = nullptr) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(id);
        if (it == buffers_.end() || !it->second.buffer) return false;
        out_buf = it->second.buffer;
        out_alloc = it->second.alloc_bytes;
        if (out_logical) *out_logical = it->second.logical_bytes;
        return true;
    }

    bool init(std::string& err) {
        if (!api_.load_library(err)) return false;

        bool has_portability_enum = false;
        if (api_.vkEnumerateInstanceExtensionProperties) {
            uint32_t ext_cnt = 0;
            if (api_.vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, nullptr) == VK_SUCCESS_V && ext_cnt > 0) {
                std::vector<VkExtensionProperties> exts(ext_cnt);
                api_.vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, exts.data());
                for (const auto& e : exts) {
                    if (std::strcmp(e.extensionName, "VK_KHR_portability_enumeration") == 0) {
                        has_portability_enum = true;
                        break;
                    }
                }
            }
        }

        VkApplicationInfo app{};
        app.sType = VK_STYPE_APPLICATION_INFO;
        app.pApplicationName = "XPBD_World";
        app.applicationVersion = VK_MAKE_API_VER(0, 1, 0, 0);
        app.pEngineName = "UnifiedXpbdRhi";
        app.engineVersion = VK_MAKE_API_VER(0, 1, 0, 0);
        app.apiVersion = VK_MAKE_API_VER(0, 1, 1, 0);

        std::vector<const char*> inst_exts;
        VkFlags inst_flags = 0;
        if (has_portability_enum) {
            inst_exts.push_back("VK_KHR_portability_enumeration");
            inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR_V;
        }

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STYPE_INSTANCE_CREATE_INFO;
        ici.flags = inst_flags;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();

        int32_t rc = api_.vkCreateInstance(&ici, nullptr, &instance_);
        if (rc != VK_SUCCESS_V || !instance_) {
            err = "vkCreateInstance (Vulkan 1.1) failed with code " + std::to_string(rc);
            return false;
        }
        if (!api_.load_instance_procs(instance_, err)) {
            shutdown();
            return false;
        }

        uint32_t pdev_cnt = 0;
        if (api_.vkEnumeratePhysicalDevices(instance_, &pdev_cnt, nullptr) != VK_SUCCESS_V || pdev_cnt == 0) {
            err = "No Vulkan physical devices enumerated";
            shutdown();
            return false;
        }
        std::vector<VkPhysicalDevice> pdevs(pdev_cnt);
        api_.vkEnumeratePhysicalDevices(instance_, &pdev_cnt, pdevs.data());

        long long best_score = -1;
        for (VkPhysicalDevice pd : pdevs) {
            VkPhysicalDeviceProperties p{};
            VkPhysicalDeviceMemoryProperties mp{};
            api_.vkGetPhysicalDeviceProperties(pd, &p);
            api_.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
            if (p.limits.maxPerStageDescriptorStorageBuffers < RHI_MAX_BUFFER_SLOTS) continue;

            uint32_t qf_cnt = 0;
            api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
            if (qf_cnt == 0) continue;
            std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
            api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());

            int chosen_qf = -1;
            for (uint32_t q = 0; q < qf_cnt; ++q) {
                if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT_V) && qfs[q].queueCount > 0) {
                    chosen_qf = static_cast<int>(q);
                    if (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT_V) break;
                }
            }
            if (chosen_qf < 0) continue;

            uint64_t vram = 0;
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT_V) {
                    vram = std::max<uint64_t>(vram, mp.memoryHeaps[h].size);
                }
            }
            long long bonus = 0;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU_V) bonus = 1000000LL;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU_V) bonus = 100000LL;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU_V) bonus = 50000LL;
            long long score = bonus + static_cast<long long>(vram / (1024ULL * 1024ULL));
            if (score > best_score) {
                best_score = score;
                phys_dev_ = pd;
                queue_family_ = static_cast<uint32_t>(chosen_qf);
                props_ = p;
                mem_props_ = mp;
            }
        }
        if (!phys_dev_) {
            err = "No suitable Vulkan 1.1 compute GPU found (requires >= 20 storage buffers per stage)";
            shutdown();
            return false;
        }

        std::vector<const char*> dev_exts;
        uint32_t dext_cnt = 0;
        if (api_.vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &dext_cnt, nullptr) == VK_SUCCESS_V && dext_cnt > 0) {
            std::vector<VkExtensionProperties> dexts(dext_cnt);
            api_.vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &dext_cnt, dexts.data());
            for (const auto& de : dexts) {
                if (std::strcmp(de.extensionName, "VK_KHR_portability_subset") == 0) {
                    dev_exts.push_back("VK_KHR_portability_subset");
                    break;
                }
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

        rc = api_.vkCreateDevice(phys_dev_, &dci, nullptr, &device_);
        if (rc != VK_SUCCESS_V || !device_) {
            err = "vkCreateDevice failed with code " + std::to_string(rc);
            shutdown();
            return false;
        }
        if (!api_.load_device_procs(device_, err)) {
            shutdown();
            return false;
        }
        vkResetDescriptorPool_ = reinterpret_cast<decltype(vkResetDescriptorPool_)>(
            api_.vkGetDeviceProcAddr(device_, "vkResetDescriptorPool")
        );
        if (!vkResetDescriptorPool_) {
            err = "Missing Vulkan device symbol: vkResetDescriptorPool";
            shutdown();
            return false;
        }
        api_.vkGetDeviceQueue(device_, queue_family_, 0, &compute_queue_);

        const fs::path pipeline_cache_path = vulkan_pipeline_cache_path(props_);
        std::vector<uint8_t> pipeline_cache_initial_data;
        bool pipeline_cache_loaded = false;
        bool pipeline_cache_bypassed = false;
        if (!pipeline_cache_path.empty()) {
            std::error_code cache_dir_ec;
            fs::create_directories(pipeline_cache_path.parent_path(), cache_dir_ec);
            if (!cache_dir_ec) {
                pipeline_cache_loaded = read_binary_file(pipeline_cache_path, pipeline_cache_initial_data);
            }
        }

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STYPE_PIPELINE_CACHE_CREATE_INFO;
        if (pipeline_cache_loaded) {
            pcci.initialDataSize = pipeline_cache_initial_data.size();
            pcci.pInitialData = pipeline_cache_initial_data.data();
        }
        rc = api_.vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_);
        if (rc != VK_SUCCESS_V && pipeline_cache_loaded) {
            std::error_code remove_ec;
            fs::remove(pipeline_cache_path, remove_ec);
            pipeline_cache_initial_data.clear();
            pipeline_cache_loaded = false;
            pipeline_cache_bypassed = true;
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            rc = api_.vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_);
        }
        if (rc != VK_SUCCESS_V || !pipeline_cache_) {
            err = "vkCreatePipelineCache failed with code " + std::to_string(rc);
            shutdown();
            return false;
        }

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT_V;
        cpci.queueFamilyIndex = queue_family_;
        if (api_.vkCreateCommandPool(device_, &cpci, nullptr, &util_cmd_pool_) != VK_SUCCESS_V) {
            err = "vkCreateCommandPool failed";
            shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = util_cmd_pool_;
        cbai.level = 0;
        cbai.commandBufferCount = 1;
        if (api_.vkAllocateCommandBuffers(device_, &cbai, &util_cmd_buf_) != VK_SUCCESS_V) {
            err = "vkAllocateCommandBuffers failed";
            shutdown();
            return false;
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STYPE_FENCE_CREATE_INFO;
        if (api_.vkCreateFence(device_, &fci, nullptr, &util_fence_) != VK_SUCCESS_V) {
            err = "vkCreateFence failed";
            shutdown();
            return false;
        }

        if (!alloc_vk_buffer(
                64u,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT_V | VK_BUFFER_USAGE_TRANSFER_DST_BIT_V,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT_V,
                0,
                dummy_buf_,
                dummy_mem_,
                err)) {
            shutdown();
            return false;
        }

        // Compile SPIR-V compute pipelines from Slang-generated embedded arrays.
        std::array<VkShaderModule, XPBD_WORLD_KERNEL_COUNT> modules{};
        std::array<VkComputePipelineCreateInfo, XPBD_WORLD_KERNEL_COUNT> cpcis{};
        auto cleanup_modules = [&]() {
            for (auto& m : modules) {
                if (m) {
                    api_.vkDestroyShaderModule(device_, m, nullptr);
                    m = VK_NULL_H;
                }
            }
        };

        for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
            const auto& meta = g_world_spirv_kernels[k];
            std::vector<VkDescriptorSetLayoutBinding> bindings(meta.num_storage_buffers);
            for (uint32_t b = 0; b < meta.num_storage_buffers; ++b) {
                bindings[b].binding = b;
                bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V;
                bindings[b].descriptorCount = 1;
                bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT_V;
                bindings[b].pImmutableSamplers = nullptr;
            }
            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.bindingCount = meta.num_storage_buffers;
            dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
            if (api_.vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &pipes_[k].ds_layout) != VK_SUCCESS_V) {
                err = std::string("vkCreateDescriptorSetLayout failed for ") + meta.logical_name;
                cleanup_modules();
                shutdown();
                return false;
            }

            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT_V;
            pcr.offset = 0;
            pcr.size = meta.push_constant_bytes;

            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &pipes_[k].ds_layout;
            plci.pushConstantRangeCount = meta.push_constant_bytes > 0 ? 1u : 0u;
            plci.pPushConstantRanges = meta.push_constant_bytes > 0 ? &pcr : nullptr;
            if (api_.vkCreatePipelineLayout(device_, &plci, nullptr, &pipes_[k].pipe_layout) != VK_SUCCESS_V) {
                err = std::string("vkCreatePipelineLayout failed for ") + meta.logical_name;
                cleanup_modules();
                shutdown();
                return false;
            }

            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = meta.spv_byte_size;
            smci.pCode = meta.spv_words;
            if (api_.vkCreateShaderModule(device_, &smci, nullptr, &modules[k]) != VK_SUCCESS_V) {
                err = std::string("vkCreateShaderModule failed for ") + meta.logical_name;
                cleanup_modules();
                shutdown();
                return false;
            }

            cpcis[k].sType = VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpcis[k].stage.sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpcis[k].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT_V;
            cpcis[k].stage.module = modules[k];
            cpcis[k].stage.pName = meta.entry_name;
            cpcis[k].layout = pipes_[k].pipe_layout;
            cpcis[k].basePipelineIndex = -1;

            pipes_[k].meta = RhiPipeline{
                static_cast<uint32_t>(meta.id),
                meta.threadgroup_size,
                meta.num_storage_buffers,
                meta.push_constant_bytes,
                false,
                meta.logical_name,
                meta.entry_name,
            };
        }

        std::array<VkPipeline, XPBD_WORLD_KERNEL_COUNT> out_pipes{};
        rc = api_.vkCreateComputePipelines(device_, pipeline_cache_, XPBD_WORLD_KERNEL_COUNT, cpcis.data(), nullptr, out_pipes.data());
        cleanup_modules();
        if (rc != VK_SUCCESS_V) {
            err = "vkCreateComputePipelines failed with code " + std::to_string(rc);
            shutdown();
            return false;
        }
        for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
            pipes_[k].pipeline = out_pipes[k];
        }

        std::vector<uint8_t> pipeline_cache_data;
        const bool cache_data_available = query_pipeline_cache_data(
            api_, device_, pipeline_cache_, pipeline_cache_data
        );
        const bool cache_grew =
            cache_data_available && (!pipeline_cache_loaded || pipeline_cache_data.size() > pipeline_cache_initial_data.size());
        const bool cache_written =
            cache_grew && write_binary_file_atomic(pipeline_cache_path, pipeline_cache_data);

        info_.backend = XPBD_BACKEND_VULKAN;
        info_.device_name = props_.deviceName[0] ? std::string(props_.deviceName) : "Vulkan Compute GPU";
        info_.shader_content_hash = XPBD_WORLD_SPIRV_CONTENT_HASH;
        info_.uma_zero_copy = false;
        info_.fixed_point_atomics = true;
        info_.hot_kernel_override_active = false;
        info_.binary_archive_hit = pipeline_cache_loaded;
        info_.binary_archive_bypassed = pipeline_cache_bypassed;
        if (pipeline_cache_loaded || cache_written) {
            info_.archive_path = pipeline_cache_path.string();
        }
        return true;
    }

    XpbdBackendKind backend_kind() const override { return XPBD_BACKEND_VULKAN; }
    RhiDeviceInfo info() const override { return info_; }
    bool is_uma_zero_copy() const override { return false; }
    bool uses_fixed_point_atomics() const override { return true; }

    RhiBuffer create_buffer(size_t byte_size, uint32_t usage, const char* /*debug_name*/, std::string& err) override {
        const size_t alloc_bytes = align_up_size(std::max<size_t>(16u, byte_size), 16u);
        VkFlags vk_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT_V |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT_V;
        VkBuffer vk_buf = VK_NULL_H;
        VkDeviceMemory vk_mem = VK_NULL_H;
        if (!alloc_vk_buffer(alloc_bytes, vk_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT_V, 0, vk_buf, vk_mem, err)) {
            return {};
        }

        RhiBuffer res{};
        {
            std::lock_guard<std::mutex> lock(mtx_);
            const uint64_t id = next_buffer_id_++;
            buffers_.emplace(id, VkWorldBufferRecord{vk_buf, vk_mem, byte_size, alloc_bytes, usage, 0});
            res = RhiBuffer{id, byte_size, usage};
        }
        if (!zero_buffer(res, 0, alloc_bytes, err)) {
            destroy_buffer(res);
            return {};
        }
        return res;
    }

    void destroy_buffer(RhiBuffer& buf) override {
        if (!buf.valid()) return;
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(buf.id);
        if (it != buffers_.end()) {
            if (it->second.buffer) api_.vkDestroyBuffer(device_, it->second.buffer, nullptr);
            if (it->second.memory) api_.vkFreeMemory(device_, it->second.memory, nullptr);
            buffers_.erase(it);
        }
        buf = {};
    }

    bool upload_buffer(RhiBuffer buf, size_t dst_offset, const void* src, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        if (!src) {
            err = "Vulkan upload_buffer: null src";
            return false;
        }
        VkBuffer dst_buf = VK_NULL_H;
        size_t alloc_bytes = 0;
        if (!lookup_vk_buffer(buf.id, dst_buf, alloc_bytes) ||
            dst_offset > alloc_bytes || bytes > alloc_bytes - dst_offset) {
            err = "Vulkan upload_buffer: invalid buffer or out-of-range";
            return false;
        }
        std::lock_guard<std::mutex> io_lock(io_mtx_);
        if (!ensure_io_stage(bytes, err)) return false;
        std::memcpy(io_stage_mapped_, src, bytes);

        api_.vkResetCommandBuffer(util_cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        api_.vkBeginCommandBuffer(util_cmd_buf_, &bi);

        VkBufferCopy region{0, static_cast<VkDeviceSize>(dst_offset), static_cast<VkDeviceSize>(bytes)};
        api_.vkCmdCopyBuffer(util_cmd_buf_, io_stage_buf_, dst_buf, 1, &region);

        VkMemoryBarrier mb{};
        mb.sType = VK_STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT_V;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V | VK_ACCESS_TRANSFER_READ_BIT_V;
        api_.vkCmdPipelineBarrier(
            util_cmd_buf_,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        api_.vkEndCommandBuffer(util_cmd_buf_);
        return submit_cmd_sync(util_cmd_buf_, util_fence_, err);
    }

    bool download_buffer(RhiBuffer buf, size_t src_offset, void* dst, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        if (!dst) {
            err = "Vulkan download_buffer: null dst";
            return false;
        }
        VkBuffer src_buf = VK_NULL_H;
        size_t alloc_bytes = 0;
        if (!lookup_vk_buffer(buf.id, src_buf, alloc_bytes) ||
            src_offset > alloc_bytes || bytes > alloc_bytes - src_offset) {
            err = "Vulkan download_buffer: invalid buffer or out-of-range";
            return false;
        }
        std::lock_guard<std::mutex> io_lock(io_mtx_);
        if (!ensure_io_stage(bytes, err)) return false;

        api_.vkResetCommandBuffer(util_cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        api_.vkBeginCommandBuffer(util_cmd_buf_, &bi);

        VkBufferCopy region{static_cast<VkDeviceSize>(src_offset), 0, static_cast<VkDeviceSize>(bytes)};
        api_.vkCmdCopyBuffer(util_cmd_buf_, src_buf, io_stage_buf_, 1, &region);

        VkMemoryBarrier mb{};
        mb.sType = VK_STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT_V;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT_V;
        api_.vkCmdPipelineBarrier(
            util_cmd_buf_,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_HOST_BIT_V,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        api_.vkEndCommandBuffer(util_cmd_buf_);
        if (!submit_cmd_sync(util_cmd_buf_, util_fence_, err)) return false;
        std::memcpy(dst, io_stage_mapped_, bytes);
        return true;
    }

    bool zero_buffer(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) override {
        VkBuffer dst_buf = VK_NULL_H;
        size_t alloc_bytes = 0;
        if (!lookup_vk_buffer(buf.id, dst_buf, alloc_bytes)) {
            err = "Vulkan zero_buffer: invalid buffer";
            return false;
        }
        if (offset > alloc_bytes) {
            err = "Vulkan zero_buffer: invalid range or 4-byte alignment";
            return false;
        }
        const size_t len = (bytes == 0) ? (alloc_bytes - offset) : bytes;
        if (len > alloc_bytes - offset || (offset & 3u) != 0 || (len & 3u) != 0) {
            err = "Vulkan zero_buffer: invalid range or 4-byte alignment";
            return false;
        }
        if (len == 0) return true;
        std::lock_guard<std::mutex> io_lock(io_mtx_);
        api_.vkResetCommandBuffer(util_cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        api_.vkBeginCommandBuffer(util_cmd_buf_, &bi);
        api_.vkCmdFillBuffer(util_cmd_buf_, dst_buf, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(len), 0u);
        VkMemoryBarrier mb{};
        mb.sType = VK_STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT_V;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V | VK_ACCESS_TRANSFER_READ_BIT_V;
        api_.vkCmdPipelineBarrier(
            util_cmd_buf_,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        api_.vkEndCommandBuffer(util_cmd_buf_);
        return submit_cmd_sync(util_cmd_buf_, util_fence_, err);
    }

    bool copy_buffer_sync(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        VkBuffer s = VK_NULL_H, d = VK_NULL_H;
        size_t s_alloc = 0, d_alloc = 0;
        if (!lookup_vk_buffer(src.id, s, s_alloc) || !lookup_vk_buffer(dst.id, d, d_alloc) ||
            src_off > s_alloc || dst_off > d_alloc ||
            bytes > s_alloc - src_off || bytes > d_alloc - dst_off) {
            err = "Vulkan copy_buffer_sync: invalid buffer or out-of-range";
            return false;
        }
        std::lock_guard<std::mutex> io_lock(io_mtx_);
        api_.vkResetCommandBuffer(util_cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
        api_.vkBeginCommandBuffer(util_cmd_buf_, &bi);
        VkBufferCopy region{static_cast<VkDeviceSize>(src_off), static_cast<VkDeviceSize>(dst_off), static_cast<VkDeviceSize>(bytes)};
        api_.vkCmdCopyBuffer(util_cmd_buf_, s, d, 1, &region);
        VkMemoryBarrier mb{};
        mb.sType = VK_STYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT_V;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V | VK_ACCESS_TRANSFER_READ_BIT_V;
        api_.vkCmdPipelineBarrier(
            util_cmd_buf_,
            VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
        api_.vkEndCommandBuffer(util_cmd_buf_);
        return submit_cmd_sync(util_cmd_buf_, util_fence_, err);
    }

    bool map_buffer(RhiBuffer buf, size_t offset, size_t bytes, RhiMappedView& out_view, std::string& err) override {
        VkBuffer src_buf = VK_NULL_H;
        size_t alloc_bytes = 0;
        size_t logical_bytes = 0;
        if (!lookup_vk_buffer(buf.id, src_buf, alloc_bytes, &logical_bytes)) {
            err = "Vulkan map_buffer: invalid buffer handle";
            return false;
        }
        if (offset > logical_bytes) {
            err = "Vulkan map_buffer: out-of-range";
            return false;
        }
        const size_t len = (bytes == 0) ? (logical_bytes - offset) : bytes;
        if (offset > alloc_bytes || len > alloc_bytes - offset) {
            err = "Vulkan map_buffer: out-of-range";
            return false;
        }
        std::lock_guard<std::mutex> io_lock(io_mtx_);

        VkStagingMapRecord stage{};
        if (!acquire_map_stage(len, stage, err)) return false;

        if (len > 0) {
            api_.vkResetCommandBuffer(util_cmd_buf_, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
            api_.vkBeginCommandBuffer(util_cmd_buf_, &bi);
            VkBufferCopy region{static_cast<VkDeviceSize>(offset), 0, static_cast<VkDeviceSize>(len)};
            api_.vkCmdCopyBuffer(util_cmd_buf_, src_buf, stage.staging_buf, 1, &region);
            VkMemoryBarrier mb{};
            mb.sType = VK_STYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT_V;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT_V;
            api_.vkCmdPipelineBarrier(
                util_cmd_buf_,
                VK_PIPELINE_STAGE_TRANSFER_BIT_V,
                VK_PIPELINE_STAGE_HOST_BIT_V,
                0, 1, &mb, 0, nullptr, 0, nullptr
            );
            api_.vkEndCommandBuffer(util_cmd_buf_);
            if (!submit_cmd_sync(util_cmd_buf_, util_fence_, err)) {
                release_map_stage(stage);
                return false;
            }
        }

        std::lock_guard<std::mutex> lock(mtx_);
        auto bit = buffers_.find(buf.id);
        if (bit != buffers_.end()) bit->second.active_maps++;
        const uint32_t token = next_mapping_token_++;
        stage.buffer_id = buf.id;
        stage.byte_offset = offset;
        stage.byte_size = len;
        mappings_.emplace(token, stage);

        out_view.data = stage.mapped_ptr;
        out_view.byte_size = len;
        out_view.byte_offset = offset;
        out_view.buffer = buf;
        out_view.token = token;
        out_view.is_zero_copy = false;
        return true;
    }

    void unmap_buffer(RhiMappedView& view) override {
        if (view.token == 0) return;
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = mappings_.find(view.token);
        if (it != mappings_.end()) {
            auto bit = buffers_.find(it->second.buffer_id);
            if (bit != buffers_.end() && bit->second.active_maps > 0) {
                bit->second.active_maps--;
            }
            if (it->second.pooled) {
                map_stage_pool_[it->second.pool_index].in_use = false;
            } else {
                if (it->second.mapped_ptr) api_.vkUnmapMemory(device_, it->second.staging_mem);
                if (it->second.staging_buf) api_.vkDestroyBuffer(device_, it->second.staging_buf, nullptr);
                if (it->second.staging_mem) api_.vkFreeMemory(device_, it->second.staging_mem, nullptr);
            }
            mappings_.erase(it);
        }
        view = {};
    }

    uint32_t active_mapping_count() const override {
        std::lock_guard<std::mutex> lock(mtx_);
        return static_cast<uint32_t>(mappings_.size());
    }

    const RhiPipeline* get_pipeline(uint32_t kernel_id) const override {
        if (kernel_id >= XPBD_WORLD_KERNEL_COUNT) return nullptr;
        return &pipes_[kernel_id].meta;
    }

    std::unique_ptr<RhiCommandBatch> create_command_batch(std::string& err) override {
        auto batch = std::make_unique<RhiVulkanCommandBatch>(this);
        if (!batch->init(err)) return nullptr;
        return batch;
    }
};

RhiVulkanCommandBatch::~RhiVulkanCommandBatch() {
    if (!dev_ || !dev_->device_) return;
    if (fence_) dev_->api_.vkDestroyFence(dev_->device_, fence_, nullptr);
    for (VkDescriptorPool pool : desc_pools_) {
        if (pool) dev_->api_.vkDestroyDescriptorPool(dev_->device_, pool, nullptr);
    }
    desc_pools_.clear();
    if (cmd_pool_) dev_->api_.vkDestroyCommandPool(dev_->device_, cmd_pool_, nullptr);
}

bool RhiVulkanCommandBatch::create_descriptor_pool(
    uint32_t max_sets,
    uint32_t max_descriptors,
    VkDescriptorPool& out_pool,
    std::string& err
) {
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V;
    pool_size.descriptorCount = max_descriptors;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (dev_->api_.vkCreateDescriptorPool(dev_->device_, &dpci, nullptr, &out_pool) != VK_SUCCESS_V) {
        err = "Vulkan batch vkCreateDescriptorPool failed";
        return false;
    }
    return true;
}

bool RhiVulkanCommandBatch::init(std::string& err) {
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT_V;
    cpci.queueFamilyIndex = dev_->queue_family_;
    if (dev_->api_.vkCreateCommandPool(dev_->device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS_V) {
        err = "Vulkan batch vkCreateCommandPool failed";
        return false;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = 0;
    cbai.commandBufferCount = 1;
    if (dev_->api_.vkAllocateCommandBuffers(dev_->device_, &cbai, &cmd_buf_) != VK_SUCCESS_V) {
        err = "Vulkan batch vkAllocateCommandBuffers failed";
        return false;
    }

    VkDescriptorPool first_pool = VK_NULL_H;
    if (!create_descriptor_pool(8192u, 131072u, first_pool, err)) {
        return false;
    }
    desc_pools_.push_back(first_pool);
    active_pool_idx_ = 0;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STYPE_FENCE_CREATE_INFO;
    if (dev_->api_.vkCreateFence(dev_->device_, &fci, nullptr, &fence_) != VK_SUCCESS_V) {
        err = "Vulkan batch vkCreateFence failed";
        return false;
    }
    return true;
}

bool RhiVulkanCommandBatch::begin(std::string& err) {
    for (VkDescriptorPool pool : desc_pools_) {
        if (dev_->vkResetDescriptorPool_(dev_->device_, pool, 0) != VK_SUCCESS_V) {
            err = "vkResetDescriptorPool failed";
            return false;
        }
    }
    active_pool_idx_ = 0;
    descriptor_cache_.clear();
    descriptor_cache_.reserve(1024u);
    if (dev_->api_.vkResetCommandBuffer(cmd_buf_, 0) != VK_SUCCESS_V) {
        err = "vkResetCommandBuffer failed";
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V;
    if (dev_->api_.vkBeginCommandBuffer(cmd_buf_, &bi) != VK_SUCCESS_V) {
        err = "vkBeginCommandBuffer failed";
        return false;
    }
    recording_ = true;
    return true;
}

bool RhiVulkanCommandBatch::fill_zero(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) {
    VkBuffer vk_buf = VK_NULL_H;
    size_t alloc_bytes = 0;
    if (!dev_->lookup_vk_buffer(buf.id, vk_buf, alloc_bytes)) {
        err = "Vulkan batch fill_zero: invalid buffer";
        return false;
    }
    if (offset > alloc_bytes) {
        err = "Vulkan batch fill_zero: invalid range or alignment";
        return false;
    }
    const size_t len = (bytes == 0) ? (alloc_bytes - offset) : bytes;
    if (len > alloc_bytes - offset || (offset & 3u) != 0 || (len & 3u) != 0) {
        err = "Vulkan batch fill_zero: invalid range or alignment";
        return false;
    }
    if (len == 0) return true;
    dev_->api_.vkCmdFillBuffer(cmd_buf_, vk_buf, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(len), 0u);
    return true;
}

bool RhiVulkanCommandBatch::copy_buffer(
    RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err
) {
    if (bytes == 0) return true;
    VkBuffer s = VK_NULL_H, d = VK_NULL_H;
    size_t s_alloc = 0, d_alloc = 0;
    if (!dev_->lookup_vk_buffer(src.id, s, s_alloc) || !dev_->lookup_vk_buffer(dst.id, d, d_alloc) ||
        src_off > s_alloc || dst_off > d_alloc ||
        bytes > s_alloc - src_off || bytes > d_alloc - dst_off) {
        err = "Vulkan batch copy_buffer: invalid buffer or out-of-range";
        return false;
    }
    VkBufferCopy region{static_cast<VkDeviceSize>(src_off), static_cast<VkDeviceSize>(dst_off), static_cast<VkDeviceSize>(bytes)};
    dev_->api_.vkCmdCopyBuffer(cmd_buf_, s, d, 1, &region);
    return true;
}

void RhiVulkanCommandBatch::barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT_V | VK_ACCESS_TRANSFER_WRITE_BIT_V;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT_V | VK_ACCESS_SHADER_WRITE_BIT_V |
                       VK_ACCESS_TRANSFER_READ_BIT_V | VK_ACCESS_TRANSFER_WRITE_BIT_V;
    dev_->api_.vkCmdPipelineBarrier(
        cmd_buf_,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V | VK_PIPELINE_STAGE_TRANSFER_BIT_V,
        0, 1, &mb, 0, nullptr, 0, nullptr
    );
}

bool RhiVulkanCommandBatch::dispatch(
    const RhiPipeline& pipeline,
    uint32_t thread_count,
    const RhiBuffer* buffers,
    uint32_t buffer_count,
    const void* push_data,
    uint32_t push_bytes,
    std::string& err
) {
    if (thread_count == 0) return true;
    if (pipeline.kernel_id >= XPBD_WORLD_KERNEL_COUNT) {
        err = "Vulkan dispatch: invalid kernel id";
        return false;
    }
    const auto& p = dev_->pipes_[pipeline.kernel_id];

    DescriptorKey key{};
    key.kernel_id = pipeline.kernel_id;
    std::array<VkDescriptorBufferInfo, RHI_MAX_BUFFER_SLOTS> buf_infos{};
    std::array<VkWriteDescriptorSet, RHI_MAX_BUFFER_SLOTS> writes{};
    std::array<VkBuffer, RHI_MAX_BUFFER_SLOTS> vk_buffers{};
    for (uint32_t i = 0; i < p.meta.num_storage_buffers; ++i) {
        if (i < buffer_count && buffers && buffers[i].valid()) {
            size_t alloc_bytes = 0;
            if (!dev_->lookup_vk_buffer(buffers[i].id, vk_buffers[i], alloc_bytes)) {
                err = "Vulkan dispatch: invalid buffer at slot " + std::to_string(i);
                return false;
            }
            key.buffer_ids[i] = buffers[i].id;
        } else {
            vk_buffers[i] = dev_->dummy_buf_;
        }
    }

    VkDescriptorSet ds = VK_NULL_H;
    auto cache_it = descriptor_cache_.find(key);
    if (cache_it != descriptor_cache_.end()) {
        ds = cache_it->second;
    } else {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &p.ds_layout;
        bool allocated = false;
        while (active_pool_idx_ < desc_pools_.size()) {
            dsai.descriptorPool = desc_pools_[active_pool_idx_];
            if (dev_->api_.vkAllocateDescriptorSets(dev_->device_, &dsai, &ds) == VK_SUCCESS_V) {
                allocated = true;
                break;
            }
            ++active_pool_idx_;
        }
        if (!allocated) {
            const uint32_t scale = static_cast<uint32_t>(std::min<size_t>(16u, size_t(1u) << std::min<size_t>(desc_pools_.size(), 4u)));
            VkDescriptorPool extra_pool = VK_NULL_H;
            if (!create_descriptor_pool(8192u * scale, 131072u * scale, extra_pool, err)) {
                return false;
            }
            desc_pools_.push_back(extra_pool);
            active_pool_idx_ = desc_pools_.size() - 1u;
            dsai.descriptorPool = extra_pool;
            if (dev_->api_.vkAllocateDescriptorSets(dev_->device_, &dsai, &ds) != VK_SUCCESS_V) {
                err = "vkAllocateDescriptorSets failed";
                return false;
            }
        }

        for (uint32_t i = 0; i < p.meta.num_storage_buffers; ++i) {
            buf_infos[i] = VkDescriptorBufferInfo{vk_buffers[i], 0, VK_WHOLE_SIZE_V};
            writes[i].sType = VK_STYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V;
            writes[i].pBufferInfo = &buf_infos[i];
        }
        if (p.meta.num_storage_buffers > 0) {
            dev_->api_.vkUpdateDescriptorSets(dev_->device_, p.meta.num_storage_buffers, writes.data(), 0, nullptr);
        }
        descriptor_cache_.emplace(key, ds);
    }

    dev_->api_.vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE_V, p.pipeline);
    dev_->api_.vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE_V, p.pipe_layout, 0, 1, &ds, 0, nullptr);
    if (push_data && push_bytes > 0 && p.meta.push_constant_bytes > 0) {
        const uint32_t send_bytes = std::min(push_bytes, p.meta.push_constant_bytes);
        dev_->api_.vkCmdPushConstants(cmd_buf_, p.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT_V, 0, send_bytes, push_data);
    }
    const uint32_t groups = (thread_count + p.meta.threadgroup_size - 1u) / p.meta.threadgroup_size;
    dev_->api_.vkCmdDispatch(cmd_buf_, groups, 1, 1);
    return true;
}

bool RhiVulkanCommandBatch::submit_and_wait(std::string& err) {
    if (!recording_) {
        err = "Vulkan batch submit_and_wait called before begin()";
        return false;
    }
    if (dev_->api_.vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS_V) {
        err = "vkEndCommandBuffer failed";
        return false;
    }
    recording_ = false;
    return dev_->submit_cmd_sync(cmd_buf_, fence_, err);
}

} // namespace

std::unique_ptr<RhiDevice> create_rhi_vulkan_device(std::string& err) {
    auto dev = std::make_unique<RhiVulkanDevice>();
    if (!dev->init(err)) {
        return nullptr;
    }
    return dev;
}

} // namespace xpbd::rhi
