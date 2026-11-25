// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — NVIDIA CUDA Driver API Compute RHI
//
// Zero CUDA Toolkit runtime dependency:
//   - Dynamically loads nvcuda.dll / libcuda.so.1 via native/rhi/cuda_driver.h
//   - Loads embedded PTX/CUBIN modules via cuModuleLoadData (with reflected SLANG_globalParams
//     constant-memory binding from native/generated/world_shaders_cuda.h)
//   - Uses Pinned Host DMA (cuMemAllocHost_v2) for mapped staging views
//   - Supports CUgraphExec stream capture for zero-overhead repeated topology steps

#include "rhi.h"

#include "cuda_driver.h"
#include "../generated/world_shaders_cuda.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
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
    bool pinned = false;
    size_t byte_offset = 0;
    size_t byte_size = 0;
};

struct SlangCudaStructuredBuffer {
    CUdeviceptr data = 0;
    uint64_t count = 0;
};

class RhiCudaDevice;

class RhiCudaCommandBatch final : public RhiCommandBatch {
    RhiCudaDevice* dev_ = nullptr;
    CUgraph captured_graph_ = nullptr;
    CUgraphExec graph_exec_ = nullptr;
    bool capturing_ = false;
    bool recording_ = false;

public:
    explicit RhiCudaCommandBatch(RhiCudaDevice* dev) : dev_(dev) {}
    ~RhiCudaCommandBatch() override;

    bool begin(std::string& err) override;
    bool begin_graph_capture(std::string& err);
    bool end_graph_capture(std::string& err);
    bool launch_captured_graph(std::string& err);
    void destroy_captured_graph();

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
    CUdeviceptr global_params_dev_ = 0;
    size_t global_params_bytes_ = 0;
    CUdeviceptr push_const_dev_ = 0;

    std::array<CUfunction, XPBD_WORLD_KERNEL_COUNT> funcs_{};
    std::array<RhiPipeline, XPBD_WORLD_KERNEL_COUNT> pipelines_{};
    RhiDeviceInfo info_{};

    mutable std::mutex mtx_;
    uint64_t next_buffer_id_ = 1;
    uint32_t next_mapping_token_ = 1;
    std::unordered_map<uint64_t, CudaBufferRecord> buffers_;
    std::unordered_map<uint32_t, CudaMappingRecord> mappings_;

    ~RhiCudaDevice() override { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        CUcontext popped = nullptr;
        const bool pushed = (api_.cuCtxPushCurrent_v2(ctx_) == CUDA_SUCCESS);
        for (auto& kv : mappings_) {
            if (kv.second.host_ptr) {
                if (kv.second.pinned && api_.cuMemFreeHost) {
                    api_.cuMemFreeHost(kv.second.host_ptr);
                } else {
                    std::free(kv.second.host_ptr);
                }
            }
        }
        mappings_.clear();
        for (auto& kv : buffers_) {
            if (kv.second.ptr) api_.cuMemFree_v2(kv.second.ptr);
        }
        buffers_.clear();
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

        if (!g_world_cuda_ptx || g_world_cuda_ptx_size == 0) {
            err = "CUDA PTX binary was not embedded on this build host (build on CUDA host with NVRTC)";
            shutdown();
            return false;
        }

        if (api_.cuModuleLoadData(&module_, g_world_cuda_ptx) != CUDA_SUCCESS || !module_) {
            err = "cuModuleLoadData failed for embedded world PTX";
            shutdown();
            return false;
        }

        if (cuModuleGetGlobal_v2_) {
            cuModuleGetGlobal_v2_(&global_params_dev_, &global_params_bytes_, module_, "SLANG_globalParams");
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
        void* host_ptr = nullptr;
        bool pinned = false;
        const size_t alloc_len = std::max<size_t>(16u, len);
        if (api_.cuMemAllocHost_v2 && api_.cuMemAllocHost_v2(&host_ptr, alloc_len) == CUDA_SUCCESS && host_ptr) {
            pinned = true;
        } else {
            host_ptr = std::malloc(alloc_len);
        }
        if (!host_ptr) {
            err = "CUDA map_buffer: host allocation failed";
            return false;
        }
        if (len > 0) {
            if (api_.cuMemcpyDtoHAsync_v2(host_ptr, rec.ptr + offset, len, stream_) != CUDA_SUCCESS ||
                api_.cuStreamSynchronize(stream_) != CUDA_SUCCESS) {
                if (pinned && api_.cuMemFreeHost) api_.cuMemFreeHost(host_ptr);
                else std::free(host_ptr);
                err = "CUDA map_buffer: pinned DMA download failed";
                return false;
            }
        }
        std::lock_guard<std::mutex> lock(mtx_);
        auto bit = buffers_.find(buf.id);
        if (bit != buffers_.end()) bit->second.active_maps++;
        const uint32_t token = next_mapping_token_++;
        mappings_.emplace(token, CudaMappingRecord{buf.id, host_ptr, pinned, offset, len});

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
            if (it->second.host_ptr) {
                if (it->second.pinned && api_.cuMemFreeHost) api_.cuMemFreeHost(it->second.host_ptr);
                else std::free(it->second.host_ptr);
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
    destroy_captured_graph();
}

void RhiCudaCommandBatch::destroy_captured_graph() {
    if (!dev_ || !dev_->ctx_) return;
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
    if (graph_exec_ && dev_->api_.cuGraphExecDestroy) {
        dev_->api_.cuGraphExecDestroy(graph_exec_);
        graph_exec_ = nullptr;
    }
    if (captured_graph_ && dev_->api_.cuGraphDestroy) {
        dev_->api_.cuGraphDestroy(captured_graph_);
        captured_graph_ = nullptr;
    }
    capturing_ = false;
}

bool RhiCudaCommandBatch::begin(std::string& /*err*/) {
    recording_ = true;
    return true;
}

bool RhiCudaCommandBatch::begin_graph_capture(std::string& err) {
    if (!dev_->api_.cuStreamBeginCapture_v2 || !dev_->api_.cuStreamEndCapture ||
        !dev_->api_.cuGraphInstantiateWithFlags || !dev_->api_.cuGraphLaunch) {
        err = "CUDA Graph API not available in driver";
        return false;
    }
    destroy_captured_graph();
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
    if (dev_->api_.cuStreamBeginCapture_v2(dev_->stream_, CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
        err = "cuStreamBeginCapture_v2 failed";
        return false;
    }
    capturing_ = true;
    recording_ = true;
    return true;
}

bool RhiCudaCommandBatch::end_graph_capture(std::string& err) {
    if (!capturing_) return false;
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
    capturing_ = false;
    recording_ = false;
    if (dev_->api_.cuStreamEndCapture(dev_->stream_, &captured_graph_) != CUDA_SUCCESS || !captured_graph_) {
        err = "cuStreamEndCapture failed";
        return false;
    }
    if (dev_->api_.cuGraphInstantiateWithFlags(&graph_exec_, captured_graph_, 0ULL) != CUDA_SUCCESS || !graph_exec_) {
        err = "cuGraphInstantiateWithFlags failed";
        destroy_captured_graph();
        return false;
    }
    return true;
}

bool RhiCudaCommandBatch::launch_captured_graph(std::string& err) {
    if (!graph_exec_) {
        err = "No captured CUDA graph available";
        return false;
    }
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
    if (dev_->api_.cuGraphLaunch(graph_exec_, dev_->stream_) != CUDA_SUCCESS ||
        dev_->api_.cuStreamSynchronize(dev_->stream_) != CUDA_SUCCESS) {
        err = "cuGraphLaunch failed";
        return false;
    }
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
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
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
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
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
    if (pipeline.kernel_id >= XPBD_WORLD_KERNEL_COUNT) {
        err = "CUDA dispatch: invalid kernel id";
        return false;
    }
    const auto& meta = g_world_cuda_kernels[pipeline.kernel_id];
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);

    if (push_data && push_bytes > 0) {
        const size_t send_bytes = std::min<size_t>(push_bytes, RHI_MAX_PUSH_BYTES);
        if (dev_->api_.cuMemcpyHtoDAsync_v2(dev_->push_const_dev_, push_data, send_bytes, dev_->stream_) != CUDA_SUCCESS) {
            err = "CUDA push constant upload failed";
            return false;
        }
    }

    if (dev_->global_params_dev_ != 0 && meta.global_params_size > 0 && meta.global_params_size <= dev_->global_params_bytes_) {
        std::vector<uint8_t> staging(meta.global_params_size, 0);
        if (meta.params_offset + sizeof(CUdeviceptr) <= staging.size()) {
            std::memcpy(staging.data() + meta.params_offset, &dev_->push_const_dev_, sizeof(CUdeviceptr));
        }
        for (uint32_t i = 0; i < buffer_count && i < RHI_MAX_BUFFER_SLOTS; ++i) {
            const uint32_t off = meta.slot_offsets[i];
            if (off == 0xFFFFFFFFu || off + sizeof(SlangCudaStructuredBuffer) > staging.size()) continue;
            SlangCudaStructuredBuffer desc{};
            if (buffers && buffers[i].valid()) {
                CudaBufferRecord rec{};
                if (!dev_->lookup_cuda_buf(buffers[i].id, rec)) {
                    err = "CUDA dispatch: invalid buffer at slot " + std::to_string(i);
                    return false;
                }
                desc.data = rec.ptr;
                desc.count = rec.logical_bytes / 4u;
            }
            std::memcpy(staging.data() + off, &desc, sizeof(desc));
        }
        if (dev_->api_.cuMemcpyHtoDAsync_v2(dev_->global_params_dev_, staging.data(), staging.size(), dev_->stream_) != CUDA_SUCCESS) {
            err = "CUDA SLANG_globalParams update failed";
            return false;
        }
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
    RhiCudaDevice::ScopedCtx guard(dev_->api_, dev_->ctx_);
    recording_ = false;
    if (dev_->api_.cuStreamSynchronize(dev_->stream_) != CUDA_SUCCESS) {
        err = "cuStreamSynchronize failed";
        return false;
    }
    return true;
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
