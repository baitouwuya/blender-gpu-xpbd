// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Thin Zero-Overhead Compute RHI
//
// Exposes exactly the 5 primitives needed by the physics orchestrator:
//   1. RhiDevice
//   2. RhiBuffer
//   3. RhiPipeline
//   4. RhiCommandBatch
//   5. RhiMappedView
#pragma once

#include "../include/xpbd_world_capi.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace xpbd::rhi {

static constexpr uint32_t RHI_MAX_BUFFER_SLOTS = 20u;
static constexpr uint32_t RHI_MAX_PUSH_BYTES = 128u;
static constexpr uint32_t RHI_DEFAULT_THREADGROUP_SIZE = 256u;

enum RhiBufferUsage : uint32_t {
    RHI_BUFFER_STORAGE = 1u << 0,
    RHI_BUFFER_TRANSFER_SRC = 1u << 1,
    RHI_BUFFER_TRANSFER_DST = 1u << 2,
    RHI_BUFFER_HOST_VISIBLE = 1u << 3,
    RHI_BUFFER_DEFAULT = RHI_BUFFER_STORAGE | RHI_BUFFER_TRANSFER_SRC | RHI_BUFFER_TRANSFER_DST,
};

struct RhiBuffer {
    uint64_t id = 0;
    size_t byte_size = 0;
    uint32_t usage = 0;

    bool valid() const { return id != 0; }
};

struct RhiPipeline {
    uint32_t kernel_id = 0;
    uint32_t threadgroup_size = RHI_DEFAULT_THREADGROUP_SIZE;
    uint32_t num_storage_buffers = 0;
    uint32_t push_constant_bytes = 0;
    bool is_override = false;
    const char* logical_name = "";
    const char* backend_entry_name = "";
};

struct RhiMappedView {
    void* data = nullptr;
    size_t byte_size = 0;
    size_t byte_offset = 0;
    RhiBuffer buffer{};
    uint32_t token = 0;
    bool is_zero_copy = false;
};

struct RhiDeviceInfo {
    XpbdBackendKind backend = XPBD_BACKEND_AUTO;
    std::string device_name;
    std::string archive_path;
    uint64_t shader_content_hash = 0;
    bool uma_zero_copy = false;
    bool fixed_point_atomics = false;
    bool hot_kernel_override_active = false;
    bool binary_archive_hit = false;
    bool binary_archive_bypassed = false;
};

class RhiCommandBatch {
public:
    virtual ~RhiCommandBatch() = default;

    virtual bool begin(std::string& err) = 0;
    virtual bool fill_zero(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) = 0;
    virtual bool copy_buffer(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) = 0;
    virtual void barrier() = 0;
    virtual bool dispatch(
        const RhiPipeline& pipeline,
        uint32_t thread_count,
        const RhiBuffer* buffers,
        uint32_t buffer_count,
        const void* push_data,
        uint32_t push_bytes,
        std::string& err
    ) = 0;
    virtual bool submit_and_wait(std::string& err) = 0;
};

class RhiDevice {
public:
    virtual ~RhiDevice() = default;

    virtual XpbdBackendKind backend_kind() const = 0;
    virtual RhiDeviceInfo info() const = 0;
    virtual bool is_uma_zero_copy() const = 0;
    virtual bool uses_fixed_point_atomics() const = 0;

    virtual RhiBuffer create_buffer(size_t byte_size, uint32_t usage, const char* debug_name, std::string& err) = 0;
    virtual void destroy_buffer(RhiBuffer& buf) = 0;

    virtual bool upload_buffer(RhiBuffer buf, size_t dst_offset, const void* src, size_t bytes, std::string& err) = 0;
    virtual bool download_buffer(RhiBuffer buf, size_t src_offset, void* dst, size_t bytes, std::string& err) = 0;
    virtual bool zero_buffer(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) = 0;
    virtual bool copy_buffer_sync(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) = 0;

    virtual bool map_buffer(RhiBuffer buf, size_t offset, size_t bytes, RhiMappedView& out_view, std::string& err) = 0;
    virtual void unmap_buffer(RhiMappedView& view) = 0;
    virtual uint32_t active_mapping_count() const = 0;

    virtual const RhiPipeline* get_pipeline(uint32_t kernel_id) const = 0;
    virtual std::unique_ptr<RhiCommandBatch> create_command_batch(std::string& err) = 0;
};

// Backend device factories
std::unique_ptr<RhiDevice> create_rhi_metal_device(std::string& err);
std::unique_ptr<RhiDevice> create_rhi_vulkan_device(std::string& err);
std::unique_ptr<RhiDevice> create_rhi_cuda_device(std::string& err);

inline size_t align_up_size(size_t value, size_t alignment) {
    if (alignment <= 1) return value;
    return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace xpbd::rhi
