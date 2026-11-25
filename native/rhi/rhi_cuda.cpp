// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — NVIDIA CUDA Driver API Compute RHI
//
// Zero CUDA Toolkit runtime dependency:
//   - Dynamically loads nvcuda.dll / libcuda.so.1 via native/rhi/cuda_driver.h
//   - Loads embedded PTX/CUBIN modules via cuModuleLoadData (with reflected SLANG_globalParams
//     constant-memory binding from native/generated/world_shaders_cuda.h)
//   - Uses Pinned Host DMA (cuMemAllocHost_v2) for mapped staging views

#include "rhi.h"

#include "cuda_driver.h"
#include "../generated/world_shaders_cuda.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace xpbd::rhi {
namespace {

struct CudaBufferRecord {
    CUdeviceptr ptr = 0;
    size_t logical_bytes = 0;
    size_t alloc_bytes = 0;
    uint32_t usage = 0;
    uint32_t active_maps = 0;
};

struct CudaMappingRecord {
    uint64_t buffer_id = 0;
    void* host_ptr = nullptr;
    size_t host_block_index = std::numeric_limits<size_t>::max();
    size_t byte_offset = 0;
    size_t byte_size = 0;
};

struct CudaHostBlock {
    void* ptr = nullptr;
    size_t capacity = 0;
    bool pinned = false;
    bool in_use = false;
};

struct SlangCudaStructuredBuffer {
    CUdeviceptr data = 0;
    uint64_t count = 0;
};

class RhiCudaDevice;

class RhiCudaCommandBatch final : public RhiCommandBatch {
    RhiCudaDevice* dev_ = nullptr;
    bool recording_ = false;
    bool context_active_ = false;
    std::vector<size_t> parameter_leases_;

public:
    explicit RhiCudaCommandBatch(RhiCudaDevice* dev) : dev_(dev) {}
    ~RhiCudaCommandBatch() override;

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

class RhiCudaDevice final : public RhiDevice {
public:
    CudaDriverApi api_{};
    CUresult (*cuModuleGetGlobal_v2_)(CUdeviceptr*, size_t*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2_)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;

    CUdevice device_ = 0;
    CUcontext ctx_ = nullptr;
    CUstream stream_ = nullptr;
    CUmodule module_ = nullptr;
    CUdeviceptr push_const_dev_ = 0;

    std::array<CUfunction, XPBD_WORLD_KERNEL_COUNT> funcs_{};
    std::array<CUdeviceptr, XPBD_WORLD_KERNEL_COUNT> global_params_dev_{};
    std::array<size_t, XPBD_WORLD_KERNEL_COUNT> global_params_bytes_{};
    std::array<RhiPipeline, XPBD_WORLD_KERNEL_COUNT> pipelines_{};
    RhiDeviceInfo info_{};
    CUdeviceptr dummy_buffer_dev_ = 0;

    mutable std::mutex mtx_;
    uint64_t next_buffer_id_ = 1;
    uint32_t next_mapping_token_ = 1;
    std::unordered_map<uint64_t, CudaBufferRecord> buffers_;
    std::unordered_map<uint32_t, CudaMappingRecord> mappings_;
    std::vector<CudaHostBlock> parameter_staging_;
    std::vector<CudaHostBlock> map_staging_;

    ~RhiCudaDevice() override { shutdown(); }

    bool acquire_host_block(
        std::vector<CudaHostBlock>& pool,
        size_t bytes,
        size_t& out_index,
        void*& out_ptr,
        std::string& err
    ) {
        const size_t required = std::max<size_t>(16u, bytes);
        std::lock_guard<std::mutex> lock(mtx_);
        for (size_t i = 0; i < pool.size(); ++i) {
            CudaHostBlock& block = pool[i];
            if (!block.in_use && block.capacity >= required) {
                block.in_use = true;
                out_index = i;
                out_ptr = block.ptr;
                return true;
            }
        }

        CudaHostBlock block{};
        block.capacity = required;
        if (api_.cuMemAllocHost_v2 && api_.cuMemAllocHost_v2(&block.ptr, required) == CUDA_SUCCESS && block.ptr) {
            block.pinned = true;
        } else {
            block.ptr = std::malloc(required);
        }
        if (!block.ptr) {
            err = "CUDA host staging allocation failed";
            return false;
        }
        block.in_use = true;
        pool.push_back(block);
        out_index = pool.size() - 1u;
        out_ptr = block.ptr;
        return true;
    }

    void release_host_block(std::vector<CudaHostBlock>& pool, size_t index) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (index < pool.size()) pool[index].in_use = false;
    }

    void release_parameter_leases(const std::vector<size_t>& leases) {
        std::lock_guard<std::mutex> lock(mtx_);
        for (size_t index : leases) {
            if (index < parameter_staging_.size()) parameter_staging_[index].in_use = false;
        }
    }

    void free_host_pool(std::vector<CudaHostBlock>& pool) {
        for (CudaHostBlock& block : pool) {
            if (!block.ptr) continue;
            if (block.pinned && api_.cuMemFreeHost) api_.cuMemFreeHost(block.ptr);
            else std::free(block.ptr);
            block = {};
        }
        pool.clear();
    }

    void shutdown() {
        if (!ctx_) {
            free_host_pool(parameter_staging_);
            free_host_pool(map_staging_);
            return;
        }
        CUcontext popped = nullptr;
        const bool pushed = (api_.cuCtxPushCurrent_v2(ctx_) == CUDA_SUCCESS);
        if (pushed && stream_) api_.cuStreamSynchronize(stream_);
        mappings_.clear();
        free_host_pool(parameter_staging_);
        free_host_pool(map_staging_);
        for (auto& kv : buffers_) {
            if (kv.second.ptr) api_.cuMemFree_v2(kv.second.ptr);
        }
        buffers_.clear();
        if (dummy_buffer_dev_) {
            api_.cuMemFree_v2(dummy_buffer_dev_);
            dummy_buffer_dev_ = 0;
        }
        if (push_const_dev_) {
            api_.cuMemFree_v2(push_const_dev_);
            push_const_dev_ = 0;
        }
        if (module_) {
            api_.cuModuleUnload(module_);
            module_ = nullptr;
        }
        if (stream_) {
            api_.cuStreamDestroy_v2(stream_);
            stream_ = nullptr;
        }
        if (pushed) {
            api_.cuCtxPopCurrent_v2(&popped);
        }
        api_.cuDevicePrimaryCtxRelease_v2(device_);
        ctx_ = nullptr;
    }

    struct ScopedCtx {
        const CudaDriverApi& api;
        bool active = false;
        ScopedCtx(const CudaDriverApi& a, CUcontext c) : api(a) {
            if (c && api.cuCtxPushCurrent_v2(c) == CUDA_SUCCESS) active = true;
        }
        ~ScopedCtx() {
            if (active) {
                CUcontext popped = nullptr;
                api.cuCtxPopCurrent_v2(&popped);
            }
        }
    };

    bool init(std::string& err) {
        if (!api_.load(err)) return false;
        if (!api_.select_best_device(device_, err)) return false;

        cuModuleGetGlobal_v2_ = reinterpret_cast<decltype(cuModuleGetGlobal_v2_)>(
            api_.dll.sym("cuModuleGetGlobal_v2")
        );
        if (!cuModuleGetGlobal_v2_) {
            cuModuleGetGlobal_v2_ = reinterpret_cast<decltype(cuModuleGetGlobal_v2_)>(
                api_.dll.sym("cuModuleGetGlobal")
            );
        }
        cuMemcpyDtoDAsync_v2_ = reinterpret_cast<decltype(cuMemcpyDtoDAsync_v2_)>(
            api_.dll.sym("cuMemcpyDtoDAsync_v2")
        );
        if (!cuMemcpyDtoDAsync_v2_) {
            cuMemcpyDtoDAsync_v2_ = reinterpret_cast<decltype(cuMemcpyDtoDAsync_v2_)>(
                api_.dll.sym("cuMemcpyDtoDAsync")
            );
        }

        if (api_.cuDevicePrimaryCtxRetain(&ctx_, device_) != CUDA_SUCCESS || !ctx_) {
            err = "cuDevicePrimaryCtxRetain failed";
            return false;
        }

        ScopedCtx guard(api_, ctx_);
        if (!guard.active) {
            err = "cuCtxPushCurrent_v2 failed";
            shutdown();
            return false;
        }
        if (api_.cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            err = "cuStreamCreate failed";
            shutdown();
            return false;
        }

        int compute_major = 0;
        int compute_minor = 0;
        const bool have_compute_capability =
            api_.cuDeviceGetAttribute(&compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_) == CUDA_SUCCESS &&
            api_.cuDeviceGetAttribute(&compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_) == CUDA_SUCCESS;

#if defined(XPBD_WORLD_CUDA_HAS_CUBIN)
        const unsigned char* native_cubin = g_world_cuda_cubin_sm89;
        const size_t native_cubin_size = g_world_cuda_cubin_sm89_size;
#else
        const unsigned char* native_cubin = nullptr;
        const size_t native_cubin_size = 0u;
#endif
        bool loaded_native_cubin = false;
        if (have_compute_capability && compute_major == 8 && compute_minor == 9 && native_cubin && native_cubin_size > 0u) {
            CUmodule candidate = nullptr;
            loaded_native_cubin = api_.cuModuleLoadData(&candidate, native_cubin) == CUDA_SUCCESS && candidate;
            if (loaded_native_cubin) module_ = candidate;
            else if (candidate) api_.cuModuleUnload(candidate);
        }
        if (!loaded_native_cubin) {
            if (g_world_cuda_ptx_size == 0) {
                err = "CUDA PTX/CUBIN binary was not embedded on this build host (build on CUDA host with NVRTC)";
                shutdown();
                return false;
            }
            module_ = nullptr;
            if (api_.cuModuleLoadData(&module_, g_world_cuda_ptx) != CUDA_SUCCESS || !module_) {
                err = "cuModuleLoadData failed for embedded world PTX";
                shutdown();
                return false;
            }
        }

        if (api_.cuMemAlloc_v2(&dummy_buffer_dev_, 16u) != CUDA_SUCCESS || !dummy_buffer_dev_) {
            err = "cuMemAlloc_v2 failed for CUDA dummy buffer";
            shutdown();
            return false;
        }
        if (api_.cuMemsetD32Async(dummy_buffer_dev_, 0u, 4u, stream_) != CUDA_SUCCESS) {
            err = "cuMemsetD32Async failed for CUDA dummy buffer";
            shutdown();
            return false;
        }

        if (api_.cuMemAlloc_v2(&push_const_dev_, RHI_MAX_PUSH_BYTES) != CUDA_SUCCESS) {
            err = "cuMemAlloc_v2 failed for CUDA push constant buffer";
            shutdown();
            return false;
        }

        char name_buf[128] = {};
        api_.cuDeviceGetName(name_buf, static_cast<int>(sizeof(name_buf)), device_);

        info_.backend = XPBD_BACKEND_CUDA;
        info_.device_name = name_buf[0] ? std::string(name_buf) : "NVIDIA CUDA GPU";
        info_.shader_content_hash = XPBD_WORLD_CUDA_CONTENT_HASH;
        info_.uma_zero_copy = false;
        info_.fixed_point_atomics = false;

        for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
            const auto& meta = g_world_cuda_kernels[k];
            if (api_.cuModuleGetFunction(&funcs_[k], module_, meta.entry_name) != CUDA_SUCCESS) {
                err = std::string("cuModuleGetFunction failed for ") + meta.entry_name;
                shutdown();
                return false;
            }
            if (meta.global_params_size > 0 && meta.global_params_name && meta.global_params_name[0]) {
                if (!cuModuleGetGlobal_v2_ ||
                    cuModuleGetGlobal_v2_(&global_params_dev_[k], &global_params_bytes_[k], module_, meta.global_params_name) != CUDA_SUCCESS ||
                    global_params_dev_[k] == 0) {
                    err = std::string("cuModuleGetGlobal_v2 failed for ") + meta.global_params_name;
                    shutdown();
                    return false;
                }
            }
            pipelines_[k] = RhiPipeline{
                static_cast<uint32_t>(meta.id),
                meta.threadgroup_size,
                meta.num_storage_buffers,
                meta.push_constant_bytes,
                meta.is_override,
                meta.logical_name,
                meta.entry_name,
            };
            if (meta.is_override) info_.hot_kernel_override_active = true;
        }
        return true;
    }

    bool lookup_cuda_buf(uint64_t id, CudaBufferRecord& out) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(id);
        if (it == buffers_.end() || !it->second.ptr) return false;
        out = it->second;
        return true;
    }

    XpbdBackendKind backend_kind() const override { return XPBD_BACKEND_CUDA; }
    RhiDeviceInfo info() const override { return info_; }
    bool is_uma_zero_copy() const override { return false; }
    bool uses_fixed_point_atomics() const override { return false; }

    RhiBuffer create_buffer(size_t byte_size, uint32_t usage, const char* /*debug_name*/, std::string& err) override {
        ScopedCtx guard(api_, ctx_);
        const size_t alloc_bytes = align_up_size(std::max<size_t>(16u, byte_size), 16u);
        CUdeviceptr ptr = 0;
        if (api_.cuMemAlloc_v2(&ptr, alloc_bytes) != CUDA_SUCCESS) {
            err = "CUDA cuMemAlloc_v2 failed";
            return {};
        }
        api_.cuMemsetD32Async(ptr, 0u, alloc_bytes / 4u, stream_);
        api_.cuStreamSynchronize(stream_);

        std::lock_guard<std::mutex> lock(mtx_);
        const uint64_t id = next_buffer_id_++;
        buffers_.emplace(id, CudaBufferRecord{ptr, byte_size, alloc_bytes, usage, 0});
        return RhiBuffer{id, byte_size, usage};
    }

    void destroy_buffer(RhiBuffer& buf) override {
        if (!buf.valid()) return;
        ScopedCtx guard(api_, ctx_);
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(buf.id);
        if (it != buffers_.end()) {
            if (it->second.ptr) api_.cuMemFree_v2(it->second.ptr);
            buffers_.erase(it);
        }
        buf = {};
    }

    bool upload_buffer(RhiBuffer buf, size_t dst_offset, const void* src, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        CudaBufferRecord rec{};
        if (!src || !lookup_cuda_buf(buf.id, rec) || dst_offset + bytes > rec.alloc_bytes) {
            err = "CUDA upload_buffer: invalid buffer or range";
            return false;
        }
        ScopedCtx guard(api_, ctx_);
        if (api_.cuMemcpyHtoDAsync_v2(rec.ptr + dst_offset, src, bytes, stream_) != CUDA_SUCCESS ||
            api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
            err = "CUDA cuMemcpyHtoDAsync_v2 failed";
            return false;
        }
        return true;
    }

    bool download_buffer(RhiBuffer buf, size_t src_offset, void* dst, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        CudaBufferRecord rec{};
        if (!dst || !lookup_cuda_buf(buf.id, rec) || src_offset + bytes > rec.alloc_bytes) {
            err = "CUDA download_buffer: invalid buffer or range";
            return false;
        }
        ScopedCtx guard(api_, ctx_);
        if (api_.cuMemcpyDtoHAsync_v2(dst, rec.ptr + src_offset, bytes, stream_) != CUDA_SUCCESS ||
            api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
            err = "CUDA cuMemcpyDtoHAsync_v2 failed";
            return false;
        }
        return true;
    }

    bool zero_buffer(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) override {
        CudaBufferRecord rec{};
        if (!lookup_cuda_buf(buf.id, rec)) {
            err = "CUDA zero_buffer: invalid buffer";
            return false;
        }
        const size_t len = (bytes == 0) ? (rec.alloc_bytes - offset) : bytes;
        if (offset + len > rec.alloc_bytes || (offset & 3u) != 0 || (len & 3u) != 0) {
            err = "CUDA zero_buffer: invalid range or alignment";
            return false;
        }
        ScopedCtx guard(api_, ctx_);
        if (api_.cuMemsetD32Async(rec.ptr + offset, 0u, len / 4u, stream_) != CUDA_SUCCESS ||
            api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
            err = "CUDA cuMemsetD32Async failed";
            return false;
        }
        return true;
    }

    bool copy_buffer_sync(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        CudaBufferRecord s{}, d{};
        if (!lookup_cuda_buf(src.id, s) || !lookup_cuda_buf(dst.id, d) ||
            src_off + bytes > s.alloc_bytes || dst_off + bytes > d.alloc_bytes) {
            err = "CUDA copy_buffer_sync: invalid buffer or range";
            return false;
        }
        ScopedCtx guard(api_, ctx_);
        if (cuMemcpyDtoDAsync_v2_) {
            if (cuMemcpyDtoDAsync_v2_(d.ptr + dst_off, s.ptr + src_off, bytes, stream_) != CUDA_SUCCESS ||
                api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
                err = "CUDA cuMemcpyDtoDAsync_v2 failed";
                return false;
            }
            return true;
        }
        std::vector<uint8_t> tmp(bytes);
        return download_buffer(src, src_off, tmp.data(), bytes, err) &&
               upload_buffer(dst, dst_off, tmp.data(), bytes, err);
    }

    bool map_buffer(RhiBuffer buf, size_t offset, size_t bytes, RhiMappedView& out_view, std::string& err) override {
        CudaBufferRecord rec{};
        if (!lookup_cuda_buf(buf.id, rec)) {
            err = "CUDA map_buffer: invalid buffer";
            return false;
        }
        const size_t len = (bytes == 0) ? (rec.logical_bytes - offset) : bytes;
        if (offset + len > rec.alloc_bytes) {
            err = "CUDA map_buffer: out-of-range";
            return false;
        }
        ScopedCtx guard(api_, ctx_);
        size_t host_block_index = std::numeric_limits<size_t>::max();
        void* host_ptr = nullptr;
        if (!acquire_host_block(map_staging_, len, host_block_index, host_ptr, err)) {
            return false;
        }
        if (len > 0) {
            if (api_.cuMemcpyDtoHAsync_v2(host_ptr, rec.ptr + offset, len, stream_) != CUDA_SUCCESS ||
                api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
                release_host_block(map_staging_, host_block_index);
                err = "CUDA map_buffer: pinned DMA download failed";
                return false;
            }
        }
        std::lock_guard<std::mutex> lock(mtx_);
        auto bit = buffers_.find(buf.id);
        if (bit != buffers_.end()) bit->second.active_maps++;
        const uint32_t token = next_mapping_token_++;
        mappings_.emplace(token, CudaMappingRecord{buf.id, host_ptr, host_block_index, offset, len});

        out_view.data = host_ptr;
        out_view.byte_size = len;
        out_view.byte_offset = offset;
        out_view.buffer = buf;
        out_view.token = token;
        out_view.is_zero_copy = false;
        return true;
    }

    void unmap_buffer(RhiMappedView& view) override {
        if (view.token == 0) return;
        ScopedCtx guard(api_, ctx_);
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = mappings_.find(view.token);
        if (it != mappings_.end()) {
            auto bit = buffers_.find(it->second.buffer_id);
            if (bit != buffers_.end() && bit->second.active_maps > 0) bit->second.active_maps--;
            if (it->second.host_block_index < map_staging_.size()) {
                map_staging_[it->second.host_block_index].in_use = false;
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
        return &pipelines_[kernel_id];
    }

    std::unique_ptr<RhiCommandBatch> create_command_batch(std::string& /*err*/) override {
        return std::make_unique<RhiCudaCommandBatch>(this);
    }
};

RhiCudaCommandBatch::~RhiCudaCommandBatch() {
    if (!dev_ || !context_active_) return;
    if (recording_ || !parameter_leases_.empty()) {
        const bool synchronized = dev_->api_.cuStreamSynchronize(dev_->stream_) == CUDA_SUCCESS;
        if (synchronized) {
            dev_->release_parameter_leases(parameter_leases_);
            parameter_leases_.clear();
        }
    }
    CUcontext popped = nullptr;
    dev_->api_.cuCtxPopCurrent_v2(&popped);
    context_active_ = false;
}

bool RhiCudaCommandBatch::begin(std::string& err) {
    if (recording_ || context_active_) {
        err = "CUDA command batch is already recording";
        return false;
    }
    if (dev_->api_.cuCtxPushCurrent_v2(dev_->ctx_) != CUDA_SUCCESS) {
        err = "cuCtxPushCurrent_v2 failed for CUDA command batch";
        return false;
    }
    context_active_ = true;
    recording_ = true;
    return true;
}

bool RhiCudaCommandBatch::fill_zero(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) {
    CudaBufferRecord rec{};
    if (!dev_->lookup_cuda_buf(buf.id, rec)) {
        err = "CUDA batch fill_zero: invalid buffer";
        return false;
    }
    const size_t len = (bytes == 0) ? (rec.alloc_bytes - offset) : bytes;
    if (offset + len > rec.alloc_bytes || (offset & 3u) != 0 || (len & 3u) != 0) {
        err = "CUDA batch fill_zero: invalid range or alignment";
        return false;
    }
    if (dev_->api_.cuMemsetD32Async(rec.ptr + offset, 0u, len / 4u, dev_->stream_) != CUDA_SUCCESS) {
        err = "CUDA batch cuMemsetD32Async failed";
        return false;
    }
    return true;
}

bool RhiCudaCommandBatch::copy_buffer(
    RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err
) {
    if (bytes == 0) return true;
    CudaBufferRecord s{}, d{};
    if (!dev_->lookup_cuda_buf(src.id, s) || !dev_->lookup_cuda_buf(dst.id, d) ||
        src_off + bytes > s.alloc_bytes || dst_off + bytes > d.alloc_bytes) {
        err = "CUDA batch copy_buffer: invalid range";
        return false;
    }
    if (!dev_->cuMemcpyDtoDAsync_v2_) {
        err = "CUDA driver missing cuMemcpyDtoDAsync_v2";
        return false;
    }
    if (dev_->cuMemcpyDtoDAsync_v2_(d.ptr + dst_off, s.ptr + src_off, bytes, dev_->stream_) != CUDA_SUCCESS) {
        err = "CUDA batch cuMemcpyDtoDAsync_v2 failed";
        return false;
    }
    return true;
}

void RhiCudaCommandBatch::barrier() {
    // Operations on a single CUDA stream execute strictly in FIFO order.
}

bool RhiCudaCommandBatch::dispatch(
    const RhiPipeline& pipeline,
    uint32_t thread_count,
    const RhiBuffer* buffers,
    uint32_t buffer_count,
    const void* push_data,
    uint32_t push_bytes,
    std::string& err
) {
    if (thread_count == 0) return true;
    if (!context_active_ || !recording_) {
        err = "CUDA dispatch requires an active command batch";
        return false;
    }
    if (pipeline.kernel_id >= XPBD_WORLD_KERNEL_COUNT) {
        err = "CUDA dispatch: invalid kernel id";
        return false;
    }
    const auto& meta = g_world_cuda_kernels[pipeline.kernel_id];
    if (meta.threadgroup_size == 0u || meta.num_storage_buffers > RHI_MAX_BUFFER_SLOTS ||
        buffer_count > RHI_MAX_BUFFER_SLOTS || buffer_count > meta.num_storage_buffers) {
        err = "CUDA dispatch: invalid reflected buffer contract";
        return false;
    }
    if (buffer_count > 0u && !buffers) {
        err = "CUDA dispatch: missing buffer array";
        return false;
    }
    if (push_bytes != meta.push_constant_bytes || (push_bytes > 0u && !push_data)) {
        err = "CUDA dispatch: push-constant payload does not match reflected contract";
        return false;
    }

    if (meta.is_override) {
        std::array<uint8_t, RHI_MAX_PUSH_BYTES> push_buf{};
        if (push_bytes > 0u) std::memcpy(push_buf.data(), push_data, push_bytes);
        std::array<CUdeviceptr, RHI_MAX_BUFFER_SLOTS> device_args{};
        std::array<void*, 1u + RHI_MAX_BUFFER_SLOTS> args{};
        args[0] = push_buf.data();
        for (uint32_t i = 0; i < meta.num_storage_buffers; ++i) {
            device_args[i] = dev_->dummy_buffer_dev_;
            if (i < buffer_count && buffers[i].valid()) {
                CudaBufferRecord rec{};
                if (!dev_->lookup_cuda_buf(buffers[i].id, rec)) {
                    err = "CUDA override dispatch: invalid buffer at slot " + std::to_string(i);
                    return false;
                }
                device_args[i] = rec.ptr;
            }
            args[i + 1u] = &device_args[i];
        }

        const uint32_t tg = meta.threadgroup_size;
        const uint32_t groups = (thread_count + tg - 1u) / tg;
        if (dev_->api_.cuLaunchKernel(
                dev_->funcs_[pipeline.kernel_id],
                groups, 1u, 1u,
                tg, 1u, 1u,
                0u, dev_->stream_, args.data(), nullptr) != CUDA_SUCCESS) {
            err = std::string("cuLaunchKernel failed for CUDA override ") + meta.entry_name;
            return false;
        }
        return true;
    }

    const CUdeviceptr gp_dev = dev_->global_params_dev_[pipeline.kernel_id];
    const size_t gp_bytes = dev_->global_params_bytes_[pipeline.kernel_id];
    if (meta.global_params_size == 0u || gp_dev == 0u || meta.global_params_size > gp_bytes) {
        err = "CUDA dispatch: missing reflected SLANG_globalParams storage";
        return false;
    }

    size_t push_lease = std::numeric_limits<size_t>::max();
    void* push_staging = nullptr;
    if (!dev_->acquire_host_block(dev_->parameter_staging_, push_bytes, push_lease, push_staging, err)) return false;
    parameter_leases_.push_back(push_lease);
    if (push_bytes > 0u) std::memcpy(push_staging, push_data, push_bytes);
    if (dev_->api_.cuMemcpyHtoDAsync_v2(dev_->push_const_dev_, push_staging, push_bytes, dev_->stream_) != CUDA_SUCCESS) {
        err = "CUDA push constant upload failed";
        return false;
    }

    size_t global_lease = std::numeric_limits<size_t>::max();
    void* global_staging = nullptr;
    if (!dev_->acquire_host_block(dev_->parameter_staging_, meta.global_params_size, global_lease, global_staging, err)) return false;
    parameter_leases_.push_back(global_lease);
    auto* staging = static_cast<uint8_t*>(global_staging);
    std::memset(staging, 0, meta.global_params_size);
    if (meta.params_offset + sizeof(CUdeviceptr) <= meta.global_params_size) {
        std::memcpy(staging + meta.params_offset, &dev_->push_const_dev_, sizeof(CUdeviceptr));
    }
    for (uint32_t i = 0; i < buffer_count; ++i) {
        const uint32_t off = meta.slot_offsets[i];
        if (off == 0xFFFFFFFFu || off + sizeof(SlangCudaStructuredBuffer) > meta.global_params_size) continue;
        SlangCudaStructuredBuffer desc{};
        if (buffers[i].valid()) {
            CudaBufferRecord rec{};
            if (!dev_->lookup_cuda_buf(buffers[i].id, rec)) {
                err = "CUDA dispatch: invalid buffer at slot " + std::to_string(i);
                return false;
            }
            desc.data = rec.ptr;
            desc.count = rec.logical_bytes / 4u;
        }
        std::memcpy(staging + off, &desc, sizeof(desc));
    }
    if (dev_->api_.cuMemcpyHtoDAsync_v2(gp_dev, staging, meta.global_params_size, dev_->stream_) != CUDA_SUCCESS) {
        err = "CUDA SLANG_globalParams update failed";
        return false;
    }

    const uint32_t tg = pipeline.threadgroup_size;
    const uint32_t groups = (thread_count + tg - 1u) / tg;
    if (dev_->api_.cuLaunchKernel(
            dev_->funcs_[pipeline.kernel_id],
            groups, 1u, 1u,
            tg, 1u, 1u,
            0u, dev_->stream_, nullptr, nullptr) != CUDA_SUCCESS) {
        err = std::string("cuLaunchKernel failed for ") + meta.entry_name;
        return false;
    }
    return true;
}

bool RhiCudaCommandBatch::submit_and_wait(std::string& err) {
    if (!context_active_ || !recording_) {
        err = "CUDA command batch is not recording";
        return false;
    }
    recording_ = false;
    const bool synchronized = dev_->api_.cuStreamSynchronize(dev_->stream_) == CUDA_SUCCESS;
    if (synchronized) {
        dev_->release_parameter_leases(parameter_leases_);
        parameter_leases_.clear();
    }
    CUcontext popped = nullptr;
    const bool popped_ok = dev_->api_.cuCtxPopCurrent_v2(&popped) == CUDA_SUCCESS;
    if (!synchronized) {
        err = "cuStreamSynchronize failed";
    } else if (!popped_ok) {
        err = "cuCtxPopCurrent_v2 failed for CUDA command batch";
    }
    if (popped_ok) context_active_ = false;
    return synchronized && popped_ok;
}

} // namespace

std::unique_ptr<RhiDevice> create_rhi_cuda_device(std::string& err) {
    auto dev = std::make_unique<RhiCudaDevice>();
    if (!dev->init(err)) {
        return nullptr;
    }
    return dev;
}

} // namespace xpbd::rhi
