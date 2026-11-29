// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Apple Silicon Metal Compute RHI
//
// Enforced Apple Silicon (M5) Hardware Invariants:
//   1. Default threadgroup size = 256 (matching Slang [numthreads(256,1,1)]).
//   2. Tracked + Serial MTLComputeCommandEncoder (MTLResourceHazardTrackingModeTracked +
//      MTLDispatchTypeSerial — NEVER Untracked or Concurrent).
//   3. Strict safe/precise math (MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise —
//      NEVER blanket FastMath).
//   4. Single unified MTLLibrary compiled at runtime via newLibraryWithSource (zero offline
//      xcrun metal dependency).
//   5. Strict-keyed atomic MTLBinaryArchive cache with xattr checksum verification,
//      AUTOMATICALLY BYPASSED when MTL_DEBUG_LAYER or MTL_SHADER_VALIDATION is set.
//   6. MTLResourceStorageModeShared UMA zero-copy map()/unmap() with lifetime guard tokens.

#include "rhi.h"

#if defined(__APPLE__) && defined(__OBJC__)

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <sys/sysctl.h>
#include <sys/xattr.h>
#include <unistd.h>

#include "../generated/world_shaders_msl.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xpbd::rhi {
namespace {

std::string ns_error_string(const char* op, NSError* error) {
    if (error && error.localizedDescription) {
        return std::string(op) + ": " + error.localizedDescription.UTF8String;
    }
    return std::string(op) + " failed";
}

uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool env_flag_active(const char* value) {
    return value && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

bool metal_validation_env_active() {
    if (env_flag_active(std::getenv("MTL_DEBUG_LAYER")) ||
        env_flag_active(std::getenv("MTL_SHADER_VALIDATION")) ||
        env_flag_active(std::getenv("METAL_DEVICE_WRAPPER_TYPE"))) {
        return true;
    }
    NSDictionary<NSString*, NSString*>* env = NSProcessInfo.processInfo.environment;
    for (NSString* key in env) {
        if ([key hasPrefix:@"MTL_DEBUG_LAYER"] ||
            [key hasPrefix:@"MTL_SHADER_VALIDATION"] ||
            [key hasPrefix:@"METAL_DEVICE_WRAPPER"]) {
            NSString* val = env[key];
            if (val.length > 0 && ![val isEqualToString:@"0"]) {
                return true;
            }
        }
    }
    return false;
}

bool archive_checksum(NSURL* url, bool publish) {
    constexpr char attr[] = "com.blender.gpu_xpbd_world.checksum";
    uint64_t stored = 0;
    const char* path = url.fileSystemRepresentation;
    if (!publish && getxattr(path, attr, &stored, sizeof(stored), 0, 0) != static_cast<ssize_t>(sizeof(stored))) {
        return false;
    }
    NSData* data = [NSData dataWithContentsOfURL:url];
    if (!data || data.length == 0) {
        return false;
    }
    uint64_t hash = fnv1a_update(14695981039346656037ULL, data.bytes, data.length);
    return publish ? (setxattr(path, attr, &hash, sizeof(hash), 0, 0) == 0) : (hash == stored);
}

struct MetalBufferRecord {
    id<MTLBuffer> handle = nil;
    size_t logical_bytes = 0;
    size_t alloc_bytes = 0;
    uint32_t usage = 0;
    uint32_t active_maps = 0;
};

struct MetalMappingRecord {
    uint64_t buffer_id = 0;
    size_t byte_offset = 0;
    size_t byte_size = 0;
};

class RhiMetalDevice;

class RhiMetalCommandBatch final : public RhiCommandBatch {
    RhiMetalDevice* dev_ = nullptr;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> compute_enc_ = nil;
    id<MTLBlitCommandEncoder> blit_enc_ = nil;
    id<MTLComputePipelineState> current_pso_ = nil;
    static_assert(RHI_MAX_BUFFER_SLOTS <= 32u);
    std::array<uint64_t, RHI_MAX_BUFFER_SLOTS> bound_buffer_ids_{};
    uint32_t bound_storage_mask_ = 0;

    void end_compute() {
        if (compute_enc_) {
            [compute_enc_ endEncoding];
            compute_enc_ = nil;
            current_pso_ = nil;
            bound_storage_mask_ = 0;
        }
    }

    void end_blit() {
        if (blit_enc_) {
            [blit_enc_ endEncoding];
            blit_enc_ = nil;
        }
    }

    bool ensure_compute_encoder(std::string& err) {
        if (compute_enc_) return true;
        end_blit();
        // Hard invariant: ALWAYS Tracked + Serial MTLComputeCommandEncoder.
        compute_enc_ = [cb_ computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (!compute_enc_) {
            err = "Failed to create Serial MTLComputeCommandEncoder";
            return false;
        }
        return true;
    }

    bool ensure_blit_encoder(std::string& err) {
        if (blit_enc_) return true;
        end_compute();
        blit_enc_ = [cb_ blitCommandEncoder];
        if (!blit_enc_) {
            err = "Failed to create MTLBlitCommandEncoder";
            return false;
        }
        return true;
    }

public:
    explicit RhiMetalCommandBatch(RhiMetalDevice* dev) : dev_(dev) {}

    ~RhiMetalCommandBatch() override {
        @autoreleasepool {
            end_compute();
            end_blit();
            cb_ = nil;
        }
    }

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

class RhiMetalDevice final : public RhiDevice {
public:
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLBuffer> dummy_buffer_ = nil;
    std::array<id<MTLComputePipelineState>, XPBD_WORLD_KERNEL_COUNT> pso_{};
    std::array<RhiPipeline, XPBD_WORLD_KERNEL_COUNT> pipelines_{};
    RhiDeviceInfo info_{};

    mutable std::mutex mtx_;
    uint64_t next_buffer_id_ = 1;
    uint32_t next_mapping_token_ = 1;
    std::unordered_map<uint64_t, MetalBufferRecord> buffers_;
    std::unordered_map<uint32_t, MetalMappingRecord> mappings_;

    ~RhiMetalDevice() override {
        @autoreleasepool {
            std::lock_guard<std::mutex> lock(mtx_);
            mappings_.clear();
            buffers_.clear();
            for (auto& p : pso_) p = nil;
            dummy_buffer_ = nil;
            library_ = nil;
            queue_ = nil;
            device_ = nil;
        }
    }

    id<MTLBuffer> lookup_buffer(uint64_t id, size_t* out_alloc_bytes = nullptr) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(id);
        if (it == buffers_.end()) return nil;
        if (out_alloc_bytes) *out_alloc_bytes = it->second.alloc_bytes;
        return it->second.handle;
    }

    bool init(std::string& err) {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                err = "MTLCreateSystemDefaultDevice returned nil";
                return false;
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                err = "Failed to create MTLCommandQueue";
                return false;
            }

            // Shared tracked dummy buffer so unused shader slots remain valid under Shader Validation.
            constexpr MTLResourceOptions kTrackedShared =
                MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
            dummy_buffer_ = [device_ newBufferWithLength:64 options:kTrackedShared];
            if (!dummy_buffer_) {
                err = "Failed to allocate Metal dummy binding buffer";
                return false;
            }
            std::memset([dummy_buffer_ contents], 0, 64);

            info_.backend = XPBD_BACKEND_METAL;
            info_.device_name = (device_.name && device_.name.UTF8String) ? device_.name.UTF8String : "Apple Metal GPU";
            info_.shader_content_hash = XPBD_WORLD_SHADER_CONTENT_HASH;
            info_.uma_zero_copy = (device_.hasUnifiedMemory == YES);
            info_.fixed_point_atomics = false;

            // Compile single unified MTLLibrary at runtime with strict Safe/Precise math.
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_0;
            // The key contains the source and every code-generation choice made below.
            // Fresh descriptors use the system defaults for properties we do not configure.
            std::string archive_key;
            const auto key_text = [&](std::string_view value) {
                archive_key.append(value);
                archive_key.push_back('\0');
            };
            const auto key_number = [&](uint64_t value) { key_text(std::to_string(value)); };
            char os_build[256];
            size_t os_build_size = sizeof(os_build);
            if (sysctlbyname("kern.osversion", os_build, &os_build_size, nullptr, 0) != 0) {
                err = "Failed to query the macOS build for the Metal archive key";
                return false;
            }
            key_text(XPBD_WORLD_SHADER_CONTENT_HASH_STR);
            key_text(os_build);
            key_number(device_.registryID);
            key_text(info_.device_name);
            key_number(TARGET_CPU_ARM64);
            key_number(opts.languageVersion);
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                key_text("math-mode");
                key_number(opts.mathMode);
                key_number(opts.mathFloatingPointFunctions);
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
                key_text("fast-math");
                key_number(opts.fastMathEnabled);
#pragma clang diagnostic pop
            }

            NSError* compile_err = nil;
            NSString* src = [NSString stringWithUTF8String:g_world_msl_source];
            library_ = [device_ newLibraryWithSource:src options:opts error:&compile_err];
            if (!library_) {
                err = ns_error_string("Metal unified MTLLibrary compilation", compile_err);
                return false;
            }

            std::array<MTLComputePipelineDescriptor*, XPBD_WORLD_KERNEL_COUNT> pso_descs{};
            for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
                const auto& meta = g_world_msl_kernels[k];
                id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:meta.entry_name]];
                if (!fn) {
                    err = std::string("Missing Metal entry point '") + meta.entry_name +
                          "' for logical kernel '" + meta.logical_name + "'";
                    return false;
                }
                MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = (meta.threadgroup_size % 32u == 0u);
                if (meta.threadgroup_size >= 32u) {
                    desc.maxTotalThreadsPerThreadgroup = meta.threadgroup_size;
                }
                pso_descs[k] = desc;
                key_text(meta.entry_name);
                key_number(meta.threadgroup_size);
                key_number(desc.threadGroupSizeIsMultipleOfThreadExecutionWidth);
                key_number(desc.maxTotalThreadsPerThreadgroup);
            }

            // Bypass MTLBinaryArchive automatically when Metal Debug Layer or Shader Validation is active.
            const bool validation_active = metal_validation_env_active();
            info_.binary_archive_bypassed = validation_active;

            NSURL* archive_url = nil;
            id<MTLBinaryArchive> bin_archive = nil;
            bool archive_loaded_from_disk = false;

            if (!validation_active) {
                NSString* dir_path = nil;
                if (const char* custom_dir = std::getenv("XPBD_WORLD_ARCHIVE_DIR"); custom_dir && custom_dir[0]) {
                    dir_path = [NSString stringWithUTF8String:custom_dir];
                } else {
                    NSArray<NSString*>* cache_dirs =
                        NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
                    if (cache_dirs.count > 0) {
                        dir_path = [cache_dirs.firstObject stringByAppendingPathComponent:@"com.blender.gpu_xpbd_world"];
                    }
                }
                if (dir_path) {
                    [[NSFileManager defaultManager] createDirectoryAtPath:dir_path
                                              withIntermediateDirectories:YES
                                                               attributes:nil
                                                                    error:nil];
                    // binaryArchives selects where to look up this key and does not affect code generation.
                    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
                    CC_SHA256(archive_key.data(), static_cast<CC_LONG>(archive_key.size()), digest);
                    static constexpr char hex[] = "0123456789abcdef";
                    std::string filename = "world_pso_";
                    for (unsigned char byte : digest) {
                        filename.push_back(hex[byte >> 4]);
                        filename.push_back(hex[byte & 0xf]);
                    }
                    filename += ".binarchive";
                    NSString* fname = [NSString stringWithUTF8String:filename.c_str()];
                    archive_url = [NSURL fileURLWithPath:[dir_path stringByAppendingPathComponent:fname]];
                    info_.archive_path = archive_url.fileSystemRepresentation;
                    if (archive_checksum(archive_url, false)) {
                        MTLBinaryArchiveDescriptor* arch_desc = [[MTLBinaryArchiveDescriptor alloc] init];
                        arch_desc.url = archive_url;
                        NSError* arch_err = nil;
                        bin_archive = [device_ newBinaryArchiveWithDescriptor:arch_desc error:&arch_err];
                        if (bin_archive) {
                            archive_loaded_from_disk = true;
                        }
                    }
                }
            }

            bool any_miss = false;
            const NSUInteger device_width = device_.maxThreadsPerThreadgroup.width;
            for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
                const auto& meta = g_world_msl_kernels[k];
                MTLComputePipelineDescriptor* desc = pso_descs[k];
                if (bin_archive && archive_loaded_from_disk) {
                    desc.binaryArchives = @[bin_archive];
                }

                NSError* pso_err = nil;
                id<MTLComputePipelineState> pso = [device_
                    newComputePipelineStateWithDescriptor:desc
                                                  options:(archive_loaded_from_disk ? MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                                    : MTLPipelineOptionNone)
                                               reflection:nil
                                                    error:&pso_err];
                if (!pso && archive_loaded_from_disk) {
                    any_miss = true;
                    desc.binaryArchives = nil;
                    pso_err = nil;
                    pso = [device_ newComputePipelineStateWithDescriptor:desc
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&pso_err];
                }
                if (!pso) {
                    err = ns_error_string(meta.entry_name, pso_err);
                    return false;
                }
                const NSUInteger group = meta.threadgroup_size;
                const NSUInteger simd_width = pso.threadExecutionWidth;
                const NSUInteger pso_max = pso.maxTotalThreadsPerThreadgroup;
                if (group == 0 || group > std::min(device_width, pso_max) || simd_width == 0 ||
                    (desc.threadGroupSizeIsMultipleOfThreadExecutionWidth && group % simd_width != 0)) {
                    err = std::string("Metal pipeline '") + meta.entry_name +
                          "' incompatible threadgroup size " + std::to_string(group) +
                          " (SIMD width " + std::to_string(simd_width) +
                          ", PSO maximum " + std::to_string(pso_max) +
                          ", device X maximum " + std::to_string(device_width) + ")";
                    return false;
                }

                pso_[k] = pso;
                pipelines_[k] = RhiPipeline{
                    static_cast<uint32_t>(meta.id),
                    meta.threadgroup_size,
                    meta.num_storage_buffers,
                    meta.push_constant_bytes,
                    meta.is_override,
                    meta.logical_name,
                    meta.entry_name,
                };
                if (meta.is_override) {
                    info_.hot_kernel_override_active = true;
                }
            }

            info_.binary_archive_hit = (archive_loaded_from_disk && !any_miss);

            if (archive_url && (!archive_loaded_from_disk || any_miss)) {
                MTLBinaryArchiveDescriptor* empty_desc = [[MTLBinaryArchiveDescriptor alloc] init];
                id<MTLBinaryArchive> out_archive = [device_ newBinaryArchiveWithDescriptor:empty_desc error:nil];
                if (out_archive) {
                    bool all_added = true;
                    for (uint32_t k = 0; k < XPBD_WORLD_KERNEL_COUNT; ++k) {
                        pso_descs[k].binaryArchives = nil;
                        if (![out_archive addComputePipelineFunctionsWithDescriptor:pso_descs[k] error:nil]) {
                            all_added = false;
                            break;
                        }
                    }
                    if (all_added) {
                        NSURL* tmp_url = [archive_url.URLByDeletingLastPathComponent
                            URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
                        if ([out_archive serializeToURL:tmp_url error:nil] && archive_checksum(tmp_url, true)) {
                            std::rename(tmp_url.fileSystemRepresentation, archive_url.fileSystemRepresentation);
                        }
                        unlink(tmp_url.fileSystemRepresentation);
                    }
                }
            }

            return true;
        }
    }

    XpbdBackendKind backend_kind() const override { return XPBD_BACKEND_METAL; }
    RhiDeviceInfo info() const override { return info_; }
    bool is_uma_zero_copy() const override { return info_.uma_zero_copy; }
    bool uses_fixed_point_atomics() const override { return false; }

    RhiBuffer create_buffer(size_t byte_size, uint32_t usage, const char* debug_name, std::string& err) override {
        @autoreleasepool {
            const size_t alloc_bytes = align_up_size(std::max<size_t>(16u, byte_size), 16u);
            constexpr MTLResourceOptions kOptions =
                MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
            id<MTLBuffer> buf = [device_ newBufferWithLength:alloc_bytes options:kOptions];
            if (!buf) {
                err = "Metal newBufferWithLength failed for " + std::to_string(alloc_bytes) + " bytes";
                return {};
            }
            if (debug_name && debug_name[0]) {
                buf.label = [NSString stringWithUTF8String:debug_name];
            }
            std::memset([buf contents], 0, alloc_bytes);

            std::lock_guard<std::mutex> lock(mtx_);
            const uint64_t id = next_buffer_id_++;
            buffers_.emplace(id, MetalBufferRecord{buf, byte_size, alloc_bytes, usage, 0});
            return RhiBuffer{id, byte_size, usage};
        }
    }

    void destroy_buffer(RhiBuffer& buf) override {
        if (!buf.valid()) return;
        @autoreleasepool {
            std::lock_guard<std::mutex> lock(mtx_);
            auto it = buffers_.find(buf.id);
            if (it != buffers_.end()) {
                it->second.handle = nil;
                buffers_.erase(it);
            }
        }
        buf = {};
    }

    bool upload_buffer(RhiBuffer buf, size_t dst_offset, const void* src, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        if (!src) {
            err = "upload_buffer: null src";
            return false;
        }
        size_t alloc_bytes = 0;
        id<MTLBuffer> handle = lookup_buffer(buf.id, &alloc_bytes);
        if (!handle || dst_offset + bytes > alloc_bytes) {
            err = "upload_buffer: invalid buffer or out-of-range write";
            return false;
        }
        std::memcpy(static_cast<uint8_t*>([handle contents]) + dst_offset, src, bytes);
        return true;
    }

    bool download_buffer(RhiBuffer buf, size_t src_offset, void* dst, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        if (!dst) {
            err = "download_buffer: null dst";
            return false;
        }
        size_t alloc_bytes = 0;
        id<MTLBuffer> handle = lookup_buffer(buf.id, &alloc_bytes);
        if (!handle || src_offset + bytes > alloc_bytes) {
            err = "download_buffer: invalid buffer or out-of-range read";
            return false;
        }
        std::memcpy(dst, static_cast<const uint8_t*>([handle contents]) + src_offset, bytes);
        return true;
    }

    bool zero_buffer(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) override {
        size_t alloc_bytes = 0;
        id<MTLBuffer> handle = lookup_buffer(buf.id, &alloc_bytes);
        if (!handle) {
            err = "zero_buffer: invalid buffer";
            return false;
        }
        const size_t len = (bytes == 0) ? (alloc_bytes - offset) : bytes;
        if (offset + len > alloc_bytes) {
            err = "zero_buffer: out-of-range";
            return false;
        }
        std::memset(static_cast<uint8_t*>([handle contents]) + offset, 0, len);
        return true;
    }

    bool copy_buffer_sync(RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err) override {
        if (bytes == 0) return true;
        size_t src_alloc = 0, dst_alloc = 0;
        id<MTLBuffer> s = lookup_buffer(src.id, &src_alloc);
        id<MTLBuffer> d = lookup_buffer(dst.id, &dst_alloc);
        if (!s || !d || src_off + bytes > src_alloc || dst_off + bytes > dst_alloc) {
            err = "copy_buffer_sync: invalid buffer or out-of-range";
            return false;
        }
        std::memcpy(
            static_cast<uint8_t*>([d contents]) + dst_off,
            static_cast<const uint8_t*>([s contents]) + src_off,
            bytes
        );
        return true;
    }

    bool map_buffer(RhiBuffer buf, size_t offset, size_t bytes, RhiMappedView& out_view, std::string& err) override {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = buffers_.find(buf.id);
        if (it == buffers_.end() || !it->second.handle) {
            err = "map_buffer: invalid buffer handle";
            return false;
        }
        const size_t len = (bytes == 0) ? (it->second.logical_bytes - offset) : bytes;
        if (offset + len > it->second.alloc_bytes) {
            err = "map_buffer: range exceeds allocation";
            return false;
        }
        const uint32_t token = next_mapping_token_++;
        it->second.active_maps++;
        mappings_.emplace(token, MetalMappingRecord{buf.id, offset, len});

        out_view.data = static_cast<uint8_t*>([it->second.handle contents]) + offset;
        out_view.byte_size = len;
        out_view.byte_offset = offset;
        out_view.buffer = buf;
        out_view.token = token;
        out_view.is_zero_copy = true;
        return true;
    }

    void unmap_buffer(RhiMappedView& view) override {
        if (view.token == 0) return;
        std::lock_guard<std::mutex> lock(mtx_);
        auto mit = mappings_.find(view.token);
        if (mit != mappings_.end()) {
            auto bit = buffers_.find(mit->second.buffer_id);
            if (bit != buffers_.end() && bit->second.active_maps > 0) {
                bit->second.active_maps--;
            }
            mappings_.erase(mit);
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
        return std::make_unique<RhiMetalCommandBatch>(this);
    }
};

bool RhiMetalCommandBatch::begin(std::string& err) {
    @autoreleasepool {
        end_compute();
        end_blit();
        cb_ = [dev_->queue_ commandBuffer];
        if (!cb_) {
            err = "Failed to create MTLCommandBuffer";
            return false;
        }
        cb_.label = @"XPBD World Compute Batch";
        return true;
    }
}

bool RhiMetalCommandBatch::fill_zero(RhiBuffer buf, size_t offset, size_t bytes, std::string& err) {
    @autoreleasepool {
        size_t alloc_bytes = 0;
        id<MTLBuffer> handle = dev_->lookup_buffer(buf.id, &alloc_bytes);
        if (!handle) {
            err = "Metal fill_zero: invalid buffer";
            return false;
        }
        const size_t len = (bytes == 0) ? (alloc_bytes - offset) : bytes;
        if (offset + len > alloc_bytes) {
            err = "Metal fill_zero: range exceeds allocation";
            return false;
        }
        if (len == 0) return true;
        if (!ensure_blit_encoder(err)) return false;
        [blit_enc_ fillBuffer:handle range:NSMakeRange(offset, len) value:0];
        return true;
    }
}

bool RhiMetalCommandBatch::copy_buffer(
    RhiBuffer src, size_t src_off, RhiBuffer dst, size_t dst_off, size_t bytes, std::string& err
) {
    @autoreleasepool {
        if (bytes == 0) return true;
        size_t src_alloc = 0, dst_alloc = 0;
        id<MTLBuffer> s = dev_->lookup_buffer(src.id, &src_alloc);
        id<MTLBuffer> d = dev_->lookup_buffer(dst.id, &dst_alloc);
        if (!s || !d || src_off + bytes > src_alloc || dst_off + bytes > dst_alloc) {
            err = "Metal copy_buffer: invalid buffer or out-of-range";
            return false;
        }
        if (!ensure_blit_encoder(err)) return false;
        [blit_enc_ copyFromBuffer:s sourceOffset:src_off toBuffer:d destinationOffset:dst_off size:bytes];
        return true;
    }
}

void RhiMetalCommandBatch::barrier() {
    // Hard invariant: Tracked buffers + Serial MTLComputeCommandEncoder already enforce
    // strict hazard ordering between dependent dispatches with zero manual fence overhead.
}

bool RhiMetalCommandBatch::dispatch(
    const RhiPipeline& pipeline,
    uint32_t thread_count,
    const RhiBuffer* buffers,
    uint32_t buffer_count,
    const void* push_data,
    uint32_t push_bytes,
    std::string& err
) {
    @autoreleasepool {
        if (thread_count == 0) return true;
        if (pipeline.kernel_id >= XPBD_WORLD_KERNEL_COUNT) {
            err = "Metal dispatch: invalid kernel id";
            return false;
        }
        if (buffer_count > RHI_MAX_BUFFER_SLOTS || push_bytes > RHI_MAX_PUSH_BYTES) {
            err = "Metal dispatch: exceeds max buffer slots or push constant bytes";
            return false;
        }
        if (!ensure_compute_encoder(err)) return false;

        id<MTLComputePipelineState> pso = dev_->pso_[pipeline.kernel_id];
        if (current_pso_ != pso) {
            [compute_enc_ setComputePipelineState:pso];
            current_pso_ = pso;
        }

        // Slang Metal binding contract: push constants at buffer(0), storage buffer i at buffer(i + 1).
        if (push_data && push_bytes > 0) {
            [compute_enc_ setBytes:push_data length:push_bytes atIndex:0];
        }

        const uint32_t slots_to_bind = std::max(buffer_count, pipeline.num_storage_buffers);
        for (uint32_t i = 0; i < slots_to_bind; ++i) {
            // RhiBuffer IDs are device-local and monotonic. Every storage binding has byte offset zero.
            const uint64_t buffer_id = i < buffer_count && buffers ? buffers[i].id : 0;
            const uint32_t slot_bit = 1u << i;
            if ((bound_storage_mask_ & slot_bit) && bound_buffer_ids_[i] == buffer_id) continue;
            id<MTLBuffer> mtl_buf = buffer_id ? dev_->lookup_buffer(buffer_id) : dev_->dummy_buffer_;
            if (!mtl_buf) {
                err = "Metal dispatch: invalid buffer at slot " + std::to_string(i);
                return false;
            }
            [compute_enc_ setBuffer:mtl_buf offset:0 atIndex:i + 1u];
            bound_buffer_ids_[i] = buffer_id;
            bound_storage_mask_ |= slot_bit;
        }

        const NSUInteger tg = pipeline.threadgroup_size;
        const NSUInteger groups = (static_cast<NSUInteger>(thread_count) + tg - 1u) / tg;
        [compute_enc_ dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return true;
    }
}

bool RhiMetalCommandBatch::submit_and_wait(std::string& err) {
    @autoreleasepool {
        end_compute();
        end_blit();
        if (!cb_) {
            err = "Metal submit_and_wait called without active command buffer";
            return false;
        }
        [cb_ commit];
        [cb_ waitUntilCompleted];
        const bool ok = (cb_.status == MTLCommandBufferStatusCompleted);
        if (!ok) {
            err = ns_error_string("Metal command buffer execution", cb_.error);
        }
        cb_ = nil;
        return ok;
    }
}

} // namespace

std::unique_ptr<RhiDevice> create_rhi_metal_device(std::string& err) {
    auto dev = std::make_unique<RhiMetalDevice>();
    if (!dev->init(err)) {
        return nullptr;
    }
    return dev;
}

} // namespace xpbd::rhi

#else

namespace xpbd::rhi {
std::unique_ptr<RhiDevice> create_rhi_metal_device(std::string& err) {
    err = "Metal backend is only available on Apple platforms";
    return nullptr;
}
} // namespace xpbd::rhi

#endif
