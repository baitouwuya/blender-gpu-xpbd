// SPDX-License-Identifier: GPL-2.0-or-later
// High-Performance Native Apple Silicon Metal Compute Backend (GPUXPBD_BACKEND_METAL)
//
// Zero-MoltenVK-Dependency macOS Fast Path:
//   - Compiles embedded native Metal Shading Language kernels directly via Metal.framework
//   - Sub-allocates all solver buffers in a single Unified Memory (MTLResourceStorageModeShared) arena
//   - Zero staging copies (direct UMA CPU <-> GPU shared pages)
//   - Encodes every frame (all substeps, clears, scans, GS colors, BVH refit) into a SINGLE
//     MTLComputeCommandEncoder with redundant-binding elimination & buffer-scope barriers.

#pragma once

#include "solver_interface.h"

#if defined(__APPLE__) && defined(__OBJC__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <sys/xattr.h>
#include "metal_apple_dynamics_msl.h"
#include "metal_apple_volume_msl.h"
#include "metal_apple_constraints_msl.h"
#include "metal_apple_kernels.h"
#include "metal_apple_contact_msl.h"
#include "metal_apple_hash_msl.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

enum MtlKernelId : int {
    MTLK_GATHER_PINS = 0,
    MTLK_INTERP_COLLIDER,
    MTLK_BUILD_COLL_LEAVES,
    MTLK_NORM_COLL,
    MTLK_REFIT_BVH_LEVEL,
    MTLK_INIT_CLOTH_SIDE,
    MTLK_DETECT_CONTACTS,
    MTLK_AERODYNAMICS,
    MTLK_PREDICT,
    MTLK_SOLVE_DIST_GS,
    MTLK_SOLVE_DIST_JACOBI,
    MTLK_APPLY_JACOBI,
    MTLK_SOLVE_BEND_GS,
    MTLK_SOLVE_BEND_JACOBI,
    MTLK_PINS_TETHERS,
    MTLK_SH_COUNT,
    MTLK_SH_SCAN_BLOCKS,
    MTLK_SH_SCAN_TOP,
    MTLK_SH_SCAN_ADD,
    MTLK_SH_SCATTER,
    MTLK_SH_SOLVE_SC,
    MTLK_SH_SOLVE_EE,
    MTLK_SH_APPLY_SC,
    MTLK_SOLVE_CONTACTS,
    MTLK_VOL_ACCUM,
    MTLK_VOL_DENOM,
    MTLK_VOL_APPLY,
    MTLK_UPDATE_VEL,
    MTLK_REDUCE_STRETCH,
    MTLK_SCATTER_RENDER,
    MTLK_CLEAR_U32,
    MTLK_COPY_U32,
    MTLK_COUNT
};

struct MtlKernelSpec {
    const char* entry_point;
    uint32_t num_ssbos;
    uint32_t push_bytes;
    uint32_t pref_tg_size;
    uint32_t required_simd_width = 0;
};

static std::string cloth_msl_source() {
    // Pins already supplies the common garment ABI and strand predicate.
    std::string src(g_apple_msl_pins_tethers.data());
    for (const char* part : {apple_msl_collider_common, apple_msl_interp_collider,
             apple_msl_build_coll_leaves, apple_msl_norm_coll, apple_msl_refit_bvh_level,
             apple_msl_contact_garments, apple_msl_contact_query, apple_msl_init_cloth_side,
             apple_msl_detect_contacts, apple_msl_solve_contacts, apple_msl_sc_grid,
             apple_msl_sh_hash_push, apple_msl_sh_count, apple_msl_sh_scatter,
             apple_msl_sh_solve_helpers, apple_msl_sh_point_entry, apple_msl_sh_solve,
             apple_msl_sh_edge_entry, apple_msl_sh_solve, apple_msl_sh_apply_sc,
             apple_msl_constraint_dist, apple_msl_constraint_bend,
             "\n#define DistPC JacobiDistPC\n#define BendPC JacobiBendPC\n",
             apple_msl_jacobi_mode, apple_msl_constraint_dist, apple_msl_constraint_bend,
             "\n#undef DistPC\n#undef BendPC\n#undef XPBD_CONSTRAINT_JACOBI\n",
             g_apple_msl_apply_jacobi.data(), apple_msl_dynamics, apple_msl_volume}) src += part;
    // The eight original standalone sources call their entry main0.
#define XPBD_APPEND_KERNEL(name) src += "\n#define main0 xpbd_" #name "\n"; \
    src += g_apple_msl_##name; src += "\n#undef main0\n"
    XPBD_APPEND_KERNEL(gather_pins);
    XPBD_APPEND_KERNEL(sh_scan_blocks);
    XPBD_APPEND_KERNEL(sh_scan_top);
    XPBD_APPEND_KERNEL(sh_scan_add);
    XPBD_APPEND_KERNEL(reduce_stretch);
    XPBD_APPEND_KERNEL(scatter_render);
    XPBD_APPEND_KERNEL(clear_u32);
    XPBD_APPEND_KERNEL(copy_u32);
#undef XPBD_APPEND_KERNEL
    return src;
}

struct MetalSharedRuntime {
    std::mutex mtx;
    bool ready = false;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipelines[MTLK_COUNT] = {};
    uint32_t push_bytes[MTLK_COUNT] = {};
    uint32_t tg_sizes[MTLK_COUNT] = {};

    std::string device_name;
    int metal_major = 3;
    int metal_minor = 0;
    uint64_t total_vram_bytes = 0;

    void shutdown_locked() {
        for (int k = 0; k < MTLK_COUNT; ++k) {
            pipelines[k] = nil;
            push_bytes[k] = 0;
            tg_sizes[k] = 256;
        }
        queue = nil;
        device = nil;
        ready = false;
    }

    void shutdown() {
        @autoreleasepool {
            std::lock_guard<std::mutex> lock(mtx);
            shutdown_locked();
        }
    }

    bool ensure_ready(std::string& err) {
        @autoreleasepool {
            std::lock_guard<std::mutex> lock(mtx);
            if (ready) return true;
            shutdown_locked();

            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                err = "MTLCreateSystemDefaultDevice returned nil (no Metal GPU available)";
                return false;
            }

            queue = [device newCommandQueue];
            if (!queue) {
                err = "Failed to create MTLCommandQueue on Metal device";
                shutdown_locked();
                return false;
            }

            const char* raw_name = device.name ? device.name.UTF8String : "Apple Metal GPU";
            device_name = raw_name ? raw_name : "Apple Metal GPU";

            metal_major = 2;
            metal_minor = 3;
            if (@available(macOS 13.0, *)) {
                if ([device supportsFamily:MTLGPUFamilyMetal3]) {
                    metal_major = 3;
                    metal_minor = 0;
                }
            }
            // MTLGPUFamilyMetal4 = 5002 on macOS 26+ (Apple M3/M4/M5)
            if ([device supportsFamily:static_cast<MTLGPUFamily>(5002)]) {
                metal_major = 4;
                metal_minor = 0;
            }

            uint64_t rec_ws = static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
            uint64_t phys_mem = device.hasUnifiedMemory
                ? static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory)
                : 0ULL;
            total_vram_bytes = std::max<uint64_t>(rec_ws, phys_mem);

            if (!compile_all_pipelines(err)) {
                shutdown_locked();
                return false;
            }

            ready = true;
            return true;
        }
    }

    static uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Metal can inspect an archive before it reports an NSError. Verify the bytes
    // before handing it a URL; the checksum travels with the inode on rename.
    static bool archive_checksum(NSURL* url, bool publish) {
        constexpr char attr[] = "com.blender.gpu_xpbd_cloth.checksum";
        uint64_t stored;
        const char* path = url.fileSystemRepresentation;
        if (!publish && getxattr(path, attr, &stored, sizeof stored, 0, 0) != sizeof stored) return false;
        NSData* data = [NSData dataWithContentsOfURL:url];
        if (!data.length) return false;
        uint64_t hash = fnv1a_update(14695981039346656037ULL, data.bytes, data.length);
        return publish ? setxattr(path, attr, &hash, sizeof hash, 0, 0) == 0 : hash == stored;
    }

    bool compile_all_pipelines(std::string& err) {
        // Only the native scans and stretch reduction require an exact launch shape.
        const MtlKernelSpec specs[MTLK_COUNT] = {
            {"xpbd_gather_pins",      3,  4, 256},
            {"xpbd_interp_collider",  6, 20, 256},
            {"xpbd_build_coll_leaves", 8, 8, 256},
            {"xpbd_norm_coll",        2,  4, 256},
            {"xpbd_refit_bvh_level",   5,  8, 256},
            {"xpbd_init_cloth_side", 19, sizeof(ClothSidePush), 256},
            {"xpbd_detect_contacts", 28, sizeof(DetectContactsPush), 256},
            {"xpbd_aerodynamics",           6,  4, 256},
            {"xpbd_predict",               15, 16, 256},
            {"xpbd_solve_dist_gs",      9, 24, 256},
            {"xpbd_solve_dist_jacobi", 11, 24, 256},
            {"xpbd_apply_jacobi",       3,  8, 256},
            {"xpbd_solve_bend_gs",      9, 16, 256},
            {"xpbd_solve_bend_jacobi", 11, 16, 256},
            {"xpbd_pins_tethers",      12, 16, 256},
            {"xpbd_sh_count",  5, sizeof(SelfCollisionHashPush), 256},
            {"xpbd_sh_scan_blocks",   3,  0, apple_msl_fixed_threads, apple_msl_simd_width},
            {"xpbd_sh_scan_top",      1,  4, apple_msl_fixed_threads, apple_msl_simd_width},
            {"xpbd_sh_scan_add",      3,  0, apple_msl_fixed_threads, apple_msl_simd_width},
            {"xpbd_sh_scatter", 4, sizeof(SelfCollisionHashPush), 256},
            {"xpbd_sh_solve_sc", 18, sizeof(SelfCollisionSolvePush), 256},
            {"xpbd_sh_solve_ee", 18, sizeof(SelfCollisionSolvePush), 256},
            {"xpbd_sh_apply_sc",        5, 8, 256},
            {"xpbd_solve_contacts", 12, 12, 256},
            {"xpbd_vol_accum",              7,  4, 256},
            {"xpbd_vol_denom",              6,  4, 256},
            {"xpbd_vol_apply",              7,  8, 256},
            {"xpbd_update_vel",            15, 16, 256},
            {"xpbd_reduce_stretch",   6,  8, apple_msl_fixed_threads, apple_msl_simd_width},
            {"xpbd_scatter_render",   5,  8, 256},
            {"xpbd_clear_u32",        1,  8, 256},
            {"xpbd_copy_u32",         2,  4, 256},
        };

        std::string source = cloth_msl_source();
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        if (@available(macOS 13.0, *)) opts.languageVersion = MTLLanguageVersion2_4;
        NSError* lib_error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                   options:opts error:&lib_error];
        if (!lib) {
            err = std::string("Metal shader compilation failed: ") + lib_error.localizedDescription.UTF8String;
            return false;
        }
        uint64_t pso_hash = fnv1a_update(14695981039346656037ULL, source.data(), source.size());
        const uint64_t options[] = {opts.languageVersion, MTLMathModeFast, YES /* multiple of SIMD width */,
                                    device.registryID, TARGET_CPU_ARM64};
        pso_hash = fnv1a_update(pso_hash, options, sizeof options);
        pso_hash = fnv1a_update(pso_hash, device_name.data(), device_name.size());
        NSOperatingSystemVersion osv = [NSProcessInfo processInfo].operatingSystemVersion;
        pso_hash = fnv1a_update(pso_hash, &osv, sizeof(osv));
        for (int k = 0; k < MTLK_COUNT; ++k) {
            push_bytes[k] = specs[k].push_bytes;
            tg_sizes[k] = specs[k].pref_tg_size;
            pso_hash = fnv1a_update(pso_hash, specs[k].entry_point, std::strlen(specs[k].entry_point) + 1);
            pso_hash = fnv1a_update(pso_hash, &specs[k].pref_tg_size, sizeof(uint32_t));
        }

        // Persistent macOS MTLBinaryArchive cache in ~/Library/Caches/com.blender.gpu_xpbd_cloth
        NSURL* archive_url = nil;
        id<MTLBinaryArchive> bin_archive = nil;
        bool archive_loaded_from_disk = false;
        bool validated = false;
        NSDictionary* env = NSProcessInfo.processInfo.environment;
        for (NSString* key in env) {
            if ([key hasPrefix:@"MTL_DEBUG_LAYER"] || [key hasPrefix:@"MTL_SHADER_VALIDATION"] ||
                [key hasPrefix:@"METAL_DEVICE_WRAPPER"]) validated = true;
        }
        if (!validated) {
            NSArray<NSString*>* cache_dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
            if (cache_dirs.count > 0) {
                NSString* dir_path = [cache_dirs.firstObject stringByAppendingPathComponent:@"com.blender.gpu_xpbd_cloth"];
                [[NSFileManager defaultManager] createDirectoryAtPath:dir_path
                                          withIntermediateDirectories:YES
                                                           attributes:nil
                                                                error:nil];
                NSString* fname = [NSString stringWithFormat:@"pso_%016llx.binarchive", static_cast<unsigned long long>(pso_hash)];
                archive_url = [NSURL fileURLWithPath:[dir_path stringByAppendingPathComponent:fname]];
                MTLBinaryArchiveDescriptor* arch_desc = [[MTLBinaryArchiveDescriptor alloc] init];
                if (archive_checksum(archive_url, false)) {
                    arch_desc.url = archive_url;
                    bin_archive = [device newBinaryArchiveWithDescriptor:arch_desc error:nil];
                    if (bin_archive) {
                        archive_loaded_from_disk = true;
                    }
                }
            }
        }

        id<MTLDevice> dev = device;
        id<MTLBinaryArchive> arch_ref = bin_archive;
        const bool arch_from_disk = archive_loaded_from_disk;
        const MtlKernelSpec* specs_ptr = specs;
        id<MTLComputePipelineState> __strong* pipes_ptr = pipelines;
        uint32_t* tg_ptr = tg_sizes;
        MTLComputePipelineDescriptor* __strong pso_descs[MTLK_COUNT] = {};
        MTLComputePipelineDescriptor* __strong* descs_ptr = pso_descs;

        std::string worker_errors[MTLK_COUNT];
        std::string* errors = worker_errors;
        bool missed[MTLK_COUNT] = {};
        bool* misses = missed;

        dispatch_apply(
            static_cast<size_t>(MTLK_COUNT),
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t k) {
                @autoreleasepool {
                    NSError* ns_err = nil;

                    const char* entry_point = specs_ptr[k].entry_point;
                    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:entry_point]];
                    if (!fn) {
                        errors[k] = std::string("Missing '") + entry_point + "' entry point";
                        return;
                    }

                    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                    desc.computeFunction = fn;
                    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    desc.maxTotalThreadsPerThreadgroup = specs_ptr[k].pref_tg_size;
                    if (arch_ref && arch_from_disk) {
                        desc.binaryArchives = @[arch_ref];
                    }

                    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                                         options:arch_from_disk ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone
                                                                                      reflection:nil
                                                                                           error:&ns_err];
                    if (!pso && arch_from_disk) {
                        misses[k] = true;
                        desc.binaryArchives = nil;
                        pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&ns_err];
                    }
                    if (!pso) {
                        const char* msg = (ns_err && ns_err.localizedDescription)
                            ? ns_err.localizedDescription.UTF8String : "unknown PSO error";
                        errors[k] = std::string("Metal compute pipeline creation failed: ") + msg;
                        return;
                    }
                    uint32_t max_tg = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
                    uint32_t exec_w = static_cast<uint32_t>(pso.threadExecutionWidth);
                    const auto& spec = specs_ptr[k];
                    if (spec.required_simd_width != 0) {
                        if (exec_w != spec.required_simd_width || max_tg < spec.pref_tg_size) {
                            errors[k] = "Requires " + std::to_string(spec.pref_tg_size) + " threads of SIMD width " +
                                std::to_string(spec.required_simd_width) + "; pipeline reports max " +
                                std::to_string(max_tg) + " threads, SIMD width " + std::to_string(exec_w);
                            return;
                        }
                        tg_ptr[k] = spec.pref_tg_size;
                    } else {
                        uint32_t chosen_tg = std::min(spec.pref_tg_size, max_tg);
                        tg_ptr[k] = std::max(exec_w, (chosen_tg / exec_w) * exec_w);
                    }
                    pipes_ptr[k] = pso;
                    descs_ptr[k] = desc;
                }
            }
        );

        for (int k = 0; k < MTLK_COUNT; ++k) {
            if (!worker_errors[k].empty()) {
                err = "Metal kernel " + std::to_string(k) + ": " + worker_errors[k];
                return false;
            }
        }

        if (archive_url && (!arch_from_disk || std::any_of(missed, missed + MTLK_COUNT, [](bool v){ return v; }))) {
            bin_archive = [device newBinaryArchiveWithDescriptor:[[MTLBinaryArchiveDescriptor alloc] init] error:nil];
            for (int k = 0; k < MTLK_COUNT; ++k) {
                pso_descs[k].binaryArchives = nil;
                if (![bin_archive addComputePipelineFunctionsWithDescriptor:pso_descs[k] error:nil]) return true;
            }
            NSURL* tmp = [archive_url.URLByDeletingLastPathComponent URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
            if ([bin_archive serializeToURL:tmp error:nil] && archive_checksum(tmp, true))
                rename(tmp.fileSystemRepresentation, archive_url.fileSystemRepresentation);
            unlink(tmp.fileSystemRepresentation);
        }
        return true;
    }
};

inline MetalSharedRuntime g_mtl;

struct MtlManagedBuffer {
    size_t logical_bytes = 0;
    size_t alloc_bytes = 0;
    size_t arena_offset = 0;
};

struct MtlBindingSet {
    MtlKernelId kid = MTLK_GATHER_PINS;
    uint32_t count = 0;
    size_t offsets[28] = {};
};

struct MtlEncoderTracker {
    __unsafe_unretained id<MTLComputeCommandEncoder> enc = nil;
    __unsafe_unretained id<MTLBuffer> arena = nil;
    int cur_pipe = -1;
    uint32_t bound_mask = 0;
    size_t bound_offsets[28] = {};
};

class MetalSolverBackend final : public IGpuSolverBackend {
public:
    id<MTLBuffer> arena_buf = nil;
    uint8_t* arena_cpu = nullptr;
    size_t device_arena_size = 0;
    std::vector<MtlManagedBuffer*> all_device_bufs;

    // Cloth State Buffers
    MtlManagedBuffer render_to_sim, sim_to_render_rep, garment_id, garment_configs;
    MtlManagedBuffer render_pin_in, render_pos_out, render_stretch_out;
    MtlManagedBuffer pos, prev_pos, rest_pos, vel, vel_pred, ext_force_fp;
    MtlManagedBuffer inv_mass, inv_mass_eff, pin_weight, pin_prev, pin_curr, pin_lambdas;
    MtlManagedBuffer sim_tris, tether_anchor, tether_dist;
    MtlManagedBuffer stretch_vert_mult, thick_mult, fric_mult, garment_max_stretch_bits, sim_vert_stretch_bits;
    MtlManagedBuffer force_effectors, garment_eff_mask, garment_ref_vert, garment_denom_ref, vol_accum_fp;

    // Constraint Buffers
    MtlManagedBuffer stretch_pairs, stretch_lengths, stretch_comp_mult, stretch_lambdas;
    MtlManagedBuffer bend_quads, bend_rest_info, bend_comp_mult, bend_lambdas;
    MtlManagedBuffer sew_pairs, sew_lengths, sew_comp_mult, sew_lambdas;
    MtlManagedBuffer jacobi_delta_fp, jacobi_counts;
    MtlManagedBuffer bend_accum_xyz, bend_accum_cnt;

    // Self-Collision Buffers
    MtlManagedBuffer sh_counts, sh_starts, sh_write_heads, sh_garment_padding, sh_block_sums, sh_sorted_refs;
    MtlManagedBuffer comp_id, sc_edge_pairs, sc_nbr_offsets, sc_nbr_ids;
    MtlManagedBuffer sc_accum_xyz, sc_accum_cnt, sc_normal, sc_pushed;
    int sh_table_size = GPUXPBD_SH_TABLE_SIZE;
    int num_sc_edges = 0;

    // Collider & BVH Buffers
    MtlManagedBuffer coll_prev, coll_curr, coll_pos_prev_sub, coll_pos, coll_vel;
    MtlManagedBuffer coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask, coll_tri_normals;
    MtlManagedBuffer coll_weld_norm_accum, coll_weld_normals, coll_tris;
    MtlManagedBuffer bvh_left, bvh_right, bvh_tri, tri_to_leaf, bvh_internal_nodes, bvh_min, bvh_max;
    MtlManagedBuffer rest_clearance, contact_active, contact_point, contact_normal, contact_vel, contact_pushed;
    MtlManagedBuffer coll_tri_mat;

    // Pre-computed flat offset tables (zero heap allocations in step_frame)
    MtlBindingSet bs_gather_pins, bs_gather_reset;
    MtlBindingSet bs_interp_coll, bs_build_leaves, bs_norm_coll, bs_refit_bvh;
    MtlBindingSet bs_init_side, bs_detect_contacts, bs_aerodynamics, bs_predict;
    MtlBindingSet bs_stretch_gs, bs_sew_gs, bs_stretch_jacobi, bs_sew_jacobi;
    MtlBindingSet bs_apply_dist_jacobi, bs_apply_bend_jacobi, bs_bend_gs, bs_bend_jacobi;
    MtlBindingSet bs_pins_tethers;
    MtlBindingSet bs_sh_count, bs_sh_scan_blocks, bs_sh_scan_top, bs_sh_scan_add, bs_sh_scatter;
    MtlBindingSet bs_sh_solve_sc, bs_sh_solve_ee, bs_sh_apply_sc;
    MtlBindingSet bs_solve_contacts, bs_vol_accum, bs_vol_denom, bs_vol_apply, bs_update_vel, bs_reduce_stretch, bs_scatter_render;
    bool want_vert_stretch = false;
    bool vert_stretch_dirty = false;
    bool cloth_side_dirty = false;
    bool has_stepped = false;

    ~MetalSolverBackend() override {
        @autoreleasepool {
            arena_cpu = nullptr;
            arena_buf = nil;
            all_device_bufs.clear();
        }
    }

    int backend_kind() const override { return GPUXPBD_BACKEND_METAL; }
    int shader_code_tag() const override { return 3; } // Native Metal MSL

    void invalidate_schedule() override {}

    static size_t align_up(size_t val, size_t alignment) {
        return (val + alignment - 1) & ~(alignment - 1);
    }

    void reg_buf(MtlManagedBuffer& b, size_t bytes) {
        b.logical_bytes = bytes;
        b.alloc_bytes = align_up(std::max<size_t>(16, bytes), 16);
        all_device_bufs.push_back(&b);
    }

    static MtlBindingSet make_bs(MtlKernelId kid, std::initializer_list<const MtlManagedBuffer*> bufs) {
        MtlBindingSet bs{};
        bs.kid = kid;
        bs.count = static_cast<uint32_t>(bufs.size());
        uint32_t idx = 0;
        for (const MtlManagedBuffer* b : bufs) {
            bs.offsets[idx++] = b->arena_offset;
        }
        return bs;
    }

    static void enc_barrier(MtlEncoderTracker& trk) {
        // MTLDispatchTypeSerial automatically guarantees buffer write->read coherency
        // between consecutive compute dispatches on Apple Silicon without explicit barrier stalls.
        (void)trk;
    }

    static void enc_bind_and_dispatch(
        MtlEncoderTracker& trk,
        const MtlBindingSet& bs,
        uint32_t num_groups,
        const void* pc_data
    ) {
        if (num_groups == 0) return;
        int kid = static_cast<int>(bs.kid);
        if (trk.cur_pipe != kid) {
            [trk.enc setComputePipelineState:g_mtl.pipelines[kid]];
            trk.cur_pipe = kid;
        }
        for (uint32_t b = 0; b < bs.count; ++b) {
            uint32_t bit = 1U << b;
            size_t off = bs.offsets[b];
            if ((trk.bound_mask & bit) == 0) {
                [trk.enc setBuffer:trk.arena offset:off atIndex:b];
                trk.bound_mask |= bit;
                trk.bound_offsets[b] = off;
            } else if (trk.bound_offsets[b] != off) {
                [trk.enc setBufferOffset:off atIndex:b];
                trk.bound_offsets[b] = off;
            }
        }
        uint32_t pb = g_mtl.push_bytes[kid];
        if (pc_data && pb > 0) {
            [trk.enc setBytes:pc_data length:pb atIndex:30];
        }
        uint32_t tg = g_mtl.tg_sizes[kid];
        [trk.enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    static void enc_dispatch_1d(
        MtlEncoderTracker& trk,
        const MtlBindingSet& bs,
        int total_threads,
        const void* pc_data = nullptr
    ) {
        if (total_threads <= 0) return;
        uint32_t tg = g_mtl.tg_sizes[static_cast<int>(bs.kid)];
        uint32_t groups = (static_cast<uint32_t>(total_threads) + tg - 1U) / tg;
        enc_bind_and_dispatch(trk, bs, groups, pc_data);
    }

    static void enc_clear_u32(MtlEncoderTracker& trk, const MtlManagedBuffer& b, uint32_t val = 0U, uint32_t words = 0U) {
        uint32_t count = words != 0U ? words : static_cast<uint32_t>(b.alloc_bytes / sizeof(uint32_t));
        if (count == 0) return;
        MtlBindingSet bs{};
        bs.kid = MTLK_CLEAR_U32;
        bs.count = 1;
        bs.offsets[0] = b.arena_offset;
        struct { uint32_t count; uint32_t val; } pc{count, val};
        uint32_t vec4_threads = (count + 3U) >> 2;
        enc_dispatch_1d(trk, bs, static_cast<int>(vec4_threads), &pc);
    }

    static void enc_copy_u32(MtlEncoderTracker& trk, const MtlManagedBuffer& src, const MtlManagedBuffer& dst, size_t bytes) {
        uint32_t count = static_cast<uint32_t>(bytes / sizeof(uint32_t));
        if (count == 0) return;
        MtlBindingSet bs{};
        bs.kid = MTLK_COPY_U32;
        bs.count = 2;
        bs.offsets[0] = src.arena_offset;
        bs.offsets[1] = dst.arena_offset;
        uint32_t vec4_threads = (count + 3U) >> 2;
        enc_dispatch_1d(trk, bs, static_cast<int>(vec4_threads), &count);
    }

    static id<MTLComputeCommandEncoder> make_concurrent_encoder(id<MTLCommandBuffer> cmd) {
        return [cmd computeCommandEncoder];
    }

    static bool commit_and_wait(id<MTLCommandBuffer> cmd) {
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            const char* msg = (cmd.error && cmd.error.localizedDescription)
                ? cmd.error.localizedDescription.UTF8String
                : "MTLCommandBuffer execution error";
            g_last_error = std::string("Metal command buffer failed: ") + msg;
            return false;
        }
        return true;
    }

    void encode_collider_refit(MtlEncoderTracker& trk, const SolverCommon& c, float alpha_prev, float alpha, float inv_frame_dt) {
        int n_interp = std::max(c.num_coll_verts, c.num_weld_coll_verts);
        struct {
            int ncv, nwv;
            float ap, a, ifdt;
        } pc_ic{c.num_coll_verts, c.num_weld_coll_verts, alpha_prev, alpha, inv_frame_dt};
        enc_dispatch_1d(trk, bs_interp_coll, n_interp, &pc_ic);
        enc_barrier(trk);

        struct {
            int nct;
            float pad;
        } pc_bl{c.num_coll_tris, std::max(1e-6f, c.collider_avg_edge * 0.04f)};
        enc_dispatch_1d(trk, bs_build_leaves, c.num_coll_tris, &pc_bl);
        enc_barrier(trk);

        int nwv = c.num_weld_coll_verts;
        enc_dispatch_1d(trk, bs_norm_coll, nwv, &nwv);

        int num_levels = static_cast<int>(c.bvh_level_offsets.size()) - 1;
        for (int lvl = 0; lvl < num_levels; ++lvl) {
            int off = c.bvh_level_offsets[lvl];
            int cnt = c.bvh_level_offsets[lvl + 1] - off;
            if (cnt <= 0) continue;
            if (lvl > 0) enc_barrier(trk);
            struct { int offset, count; } pc_rf{off, cnt};
            enc_dispatch_1d(trk, bs_refit_bvh, cnt, &pc_rf);
        }
        enc_barrier(trk);
    }

    void encode_cloth_side(MtlEncoderTracker& trk, const SolverCommon& c) {
        ClothSidePush pc{c.num_sim_verts, c.num_cloth_components, pack_cloth_side_pass(c.num_solid_comps, 0),
                         c.max_coll_tri_margin, c.num_coll_comps};
        if (c.num_solid_comps != 0) {
            enc_dispatch_1d(trk, bs_init_side, c.num_cloth_components, &pc);
            enc_barrier(trk);
        }
        pc.rc_slots = c.collider_rc_slots();
        for (int pass_op = 1; pass_op <= 2; ++pass_op) {
            pc.pass = pack_cloth_side_pass(c.num_solid_comps, pass_op);
            enc_dispatch_1d(trk, bs_init_side, c.num_sim_verts, &pc);
            enc_barrier(trk);
        }
    }

    bool reset_cloth_side(const SolverCommon& c, bool gather_positions = false) {
        cloth_side_dirty = true;
        std::memset(arena_cpu + contact_active.arena_offset, 0, contact_active.alloc_bytes);
        std::memset(arena_cpu + contact_pushed.arena_offset, 0, contact_pushed.alloc_bytes);
        std::memset(arena_cpu + sc_pushed.arena_offset, 0, sc_pushed.alloc_bytes);

        const int nv = c.num_sim_verts;
        const bool has_coll = c.num_coll_verts > 0 && c.num_coll_tris > 0 && c.num_weld_coll_verts > 0;
        if (!has_coll && nv > 0) {
            int* side_ptr = reinterpret_cast<int*>(arena_cpu + comp_id.arena_offset) + nv;
            float* rc_ptr = reinterpret_cast<float*>(arena_cpu + rest_clearance.arena_offset);
            std::fill(side_ptr, side_ptr + nv, 1);
            std::fill(side_ptr + nv, side_ptr + 2 * nv, 0);
            std::fill(rc_ptr, rc_ptr + static_cast<size_t>(nv) * c.collider_rc_slots(), 1e6f);
        }
        if (gather_positions || has_coll) {
            id<MTLCommandBuffer> cmd = [g_mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = make_concurrent_encoder(cmd);
            MtlEncoderTracker trk{enc, arena_buf};
            if (gather_positions) {
                enc_dispatch_1d(trk, bs_gather_reset, nv, &nv);
                const size_t sv3 = static_cast<size_t>(nv) * 3 * sizeof(float);
                enc_copy_u32(trk, pos, prev_pos, sv3);
                enc_copy_u32(trk, pos, pin_prev, sv3);
                enc_copy_u32(trk, pos, pin_curr, sv3);
            }
            if (has_coll) {
                encode_collider_refit(trk, c, 0.0f, 1.0f, 0.0f);
                encode_cloth_side(trk, c);
            }
            [enc endEncoding];
            if (!commit_and_wait(cmd)) return false;
        }
        cloth_side_dirty = false;
        return true;
    }

    void build_binding_tables() {
        bs_gather_pins = make_bs(MTLK_GATHER_PINS, {&sim_to_render_rep, &render_pin_in, &pin_curr});
        bs_gather_reset = make_bs(MTLK_GATHER_PINS, {&sim_to_render_rep, &render_pin_in, &pos});
        bs_interp_coll = make_bs(MTLK_INTERP_COLLIDER, {&coll_prev, &coll_curr, &coll_pos_prev_sub, &coll_pos, &coll_vel, &coll_weld_norm_accum});
        bs_build_leaves = make_bs(MTLK_BUILD_COLL_LEAVES, {&coll_tris, &coll_raw_to_weld, &coll_pos, &tri_to_leaf, &coll_tri_normals, &coll_weld_norm_accum, &bvh_min, &bvh_max});
        bs_norm_coll = make_bs(MTLK_NORM_COLL, {&coll_weld_norm_accum, &coll_weld_normals});
        bs_refit_bvh = make_bs(MTLK_REFIT_BVH_LEVEL, {&bvh_internal_nodes, &bvh_left, &bvh_right, &bvh_min, &bvh_max});
        bs_init_side = make_bs(MTLK_INIT_CLOTH_SIDE, {
            &pos, &coll_tris, &coll_raw_to_weld, &coll_tri_adj, &coll_tri_open_mask,
            &coll_pos, &coll_tri_normals, &coll_weld_normals, &bvh_min, &bvh_max,
            &bvh_left, &bvh_right, &bvh_tri, &comp_id, &rest_clearance,
            &garment_id, &garment_configs, &thick_mult, &coll_tri_mat
        });
        bs_detect_contacts = make_bs(MTLK_DETECT_CONTACTS, {
            &garment_id, &garment_configs, &inv_mass_eff, &thick_mult, &pos, &prev_pos,
            &comp_id, &rest_clearance, &coll_tris, &coll_raw_to_weld, &coll_tri_adj,
            &coll_tri_open_mask, &coll_pos_prev_sub, &coll_pos, &coll_vel, &coll_tri_normals,
            &coll_weld_normals, &bvh_min, &bvh_max, &bvh_left, &bvh_right, &bvh_tri,
            &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed, &coll_tri_mat
        });
        bs_aerodynamics = make_bs(MTLK_AERODYNAMICS, {&sim_tris, &garment_id, &garment_configs, &pos, &vel, &ext_force_fp});
        bs_predict = make_bs(MTLK_PREDICT, {
            &garment_id, &garment_configs, &inv_mass, &pin_weight, &pin_prev, &pin_curr,
            &ext_force_fp, &pos, &prev_pos, &vel, &vel_pred, &inv_mass_eff, &sc_pushed, &force_effectors,
            &garment_eff_mask
        });
        bs_stretch_gs = make_bs(MTLK_SOLVE_DIST_GS, {&stretch_pairs, &stretch_lengths, &stretch_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &stretch_lambdas, &pos, &prev_pos});
        bs_sew_gs = make_bs(MTLK_SOLVE_DIST_GS, {&sew_pairs, &sew_lengths, &sew_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &sew_lambdas, &pos, &prev_pos});
        bs_stretch_jacobi = make_bs(MTLK_SOLVE_DIST_JACOBI, {&stretch_pairs, &stretch_lengths, &stretch_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &stretch_lambdas, &pos, &jacobi_delta_fp, &jacobi_counts, &prev_pos});
        bs_sew_jacobi = make_bs(MTLK_SOLVE_DIST_JACOBI, {&sew_pairs, &sew_lengths, &sew_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &sew_lambdas, &pos, &jacobi_delta_fp, &jacobi_counts, &prev_pos});
        bs_apply_dist_jacobi = make_bs(MTLK_APPLY_JACOBI, {&jacobi_delta_fp, &jacobi_counts, &pos});
        bs_apply_bend_jacobi = make_bs(MTLK_APPLY_JACOBI, {&bend_accum_xyz, &bend_accum_cnt, &pos});
        bs_bend_gs = make_bs(MTLK_SOLVE_BEND_GS, {&bend_quads, &bend_rest_info, &bend_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &pos, &bend_lambdas, &prev_pos});
        bs_bend_jacobi = make_bs(MTLK_SOLVE_BEND_JACOBI, {&bend_quads, &bend_rest_info, &bend_comp_mult, &garment_id, &garment_configs, &inv_mass_eff, &pos, &bend_lambdas, &bend_accum_xyz, &bend_accum_cnt, &prev_pos});
        bs_pins_tethers = make_bs(MTLK_PINS_TETHERS, {
            &garment_id, &garment_configs, &inv_mass, &inv_mass_eff, &stretch_vert_mult,
            &pin_weight, &pin_prev, &pin_curr, &tether_anchor, &tether_dist, &pin_lambdas, &pos
        });
        bs_sh_count = make_bs(MTLK_SH_COUNT, {&sim_tris, &garment_id, &pos, &sh_counts, &sh_garment_padding});
        bs_sh_scan_blocks = make_bs(MTLK_SH_SCAN_BLOCKS, {&sh_counts, &sh_starts, &sh_block_sums});
        bs_sh_scan_top = make_bs(MTLK_SH_SCAN_TOP, {&sh_block_sums});
        bs_sh_scan_add = make_bs(MTLK_SH_SCAN_ADD, {&sh_block_sums, &sh_starts, &sh_write_heads});
        bs_sh_scatter = make_bs(MTLK_SH_SCATTER, {&sim_tris, &sh_counts, &sh_write_heads, &sh_sorted_refs});
        bs_sh_solve_sc = make_bs(MTLK_SH_SOLVE_SC, {
            &garment_id, &comp_id, &garment_configs, &sc_edge_pairs, &sim_tris, &pos, &prev_pos,
            &sc_nbr_offsets, &sc_nbr_ids, &inv_mass_eff, &thick_mult, &fric_mult,
            &sh_starts, &sh_counts, &sh_counts, &sh_sorted_refs, &sc_accum_xyz, &sc_accum_cnt
        });
        bs_sh_solve_ee = make_bs(MTLK_SH_SOLVE_EE, {
            &garment_id, &comp_id, &garment_configs, &sc_edge_pairs, &sim_tris, &pos, &prev_pos,
            &sc_nbr_offsets, &sc_nbr_ids, &inv_mass_eff, &thick_mult, &fric_mult,
            &sh_starts, &sh_counts, &sh_counts, &sh_sorted_refs, &sc_accum_xyz, &sc_accum_cnt
        });
        bs_sh_apply_sc = make_bs(MTLK_SH_APPLY_SC, {&sc_accum_xyz, &sc_accum_cnt, &pos, &sc_normal, &sc_pushed});
        bs_solve_contacts = make_bs(MTLK_SOLVE_CONTACTS, {
            &garment_id, &garment_configs, &inv_mass_eff, &thick_mult, &fric_mult, &prev_pos,
            &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed, &pos
        });
        bs_vol_accum = make_bs(MTLK_VOL_ACCUM, {
            &sim_tris, &garment_id, &garment_configs, &garment_ref_vert, &pos, &bend_accum_xyz, &vol_accum_fp
        });
        bs_vol_denom = make_bs(MTLK_VOL_DENOM, {
            &garment_id, &garment_configs, &inv_mass_eff, &garment_denom_ref, &bend_accum_xyz, &vol_accum_fp
        });
        bs_vol_apply = make_bs(MTLK_VOL_APPLY, {
            &garment_id, &garment_configs, &inv_mass_eff, &garment_denom_ref, &vol_accum_fp, &bend_accum_xyz, &pos
        });
        bs_update_vel = make_bs(MTLK_UPDATE_VEL, {
            &garment_id, &garment_configs, &thick_mult, &fric_mult, &pos, &prev_pos, &vel_pred,
            &contact_active, &contact_point, &contact_normal, &contact_vel, &contact_pushed,
            &sc_normal, &sc_pushed, &vel
        });
        bs_reduce_stretch = make_bs(MTLK_REDUCE_STRETCH, {&stretch_pairs, &stretch_lengths, &garment_id, &pos, &garment_max_stretch_bits, &sim_vert_stretch_bits});
        bs_scatter_render = make_bs(MTLK_SCATTER_RENDER, {&render_to_sim, &pos, &render_pos_out, &sim_vert_stretch_bits, &render_stretch_out});
    }

    bool init(
        const SolverCommon& c,
        const PreparedClothTopology& topo,
        const PreparedColliderTopology* coll_prep,
        const float* coll_verts_init,
        const int* coll_tris_init
    ) override {
        @autoreleasepool {
            if (c.num_sim_tris > self_collision_max_tris) {
                g_last_error = "Cloth triangle count exceeds the self-collision scan index capacity";
                return false;
            }
            if (!g_mtl.ensure_ready(g_last_error)) return false;

            int V = c.num_sim_verts;
            size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
            size_t rf1 = static_cast<size_t>(c.num_render_verts) * sizeof(float);
            size_t sv3 = static_cast<size_t>(V) * 3 * sizeof(float);
            size_t sf1 = static_cast<size_t>(V) * sizeof(float);
            size_t si1 = static_cast<size_t>(V) * sizeof(int);
            size_t gi_bytes = static_cast<size_t>(c.num_garments) * sizeof(int);

            all_device_bufs.clear();
            reg_buf(render_to_sim, static_cast<size_t>(c.num_render_verts) * sizeof(int));
            reg_buf(sim_to_render_rep, si1);
            reg_buf(garment_id, si1);
            reg_buf(garment_configs, c.host_garments.size() * sizeof(GpuXpbdGarmentConfig));
            reg_buf(render_pin_in, rv3);
            reg_buf(render_pos_out, rv3);
            reg_buf(render_stretch_out, rf1);

            reg_buf(pos, sv3);
            reg_buf(prev_pos, sv3);
            reg_buf(rest_pos, sv3);
            reg_buf(vel, sv3);
            reg_buf(vel_pred, sv3);
            reg_buf(ext_force_fp, static_cast<size_t>(V) * 3 * sizeof(int));
            reg_buf(inv_mass, sf1);
            reg_buf(inv_mass_eff, sf1);
            reg_buf(pin_weight, sf1);
            reg_buf(pin_prev, sv3);
            reg_buf(pin_curr, sv3);
            reg_buf(pin_lambdas, sf1);
            reg_buf(sim_tris, topo.sim_tris.size() * sizeof(int));
            reg_buf(tether_anchor, si1);
            reg_buf(tether_dist, sf1);
            reg_buf(stretch_vert_mult, sf1);
            reg_buf(thick_mult, sf1);
            reg_buf(fric_mult, sf1);
            reg_buf(garment_max_stretch_bits, gi_bytes);
            reg_buf(sim_vert_stretch_bits, si1);
            reg_buf(force_effectors, static_cast<size_t>(GPUXPBD_MAX_EFFECTORS) * sizeof(GpuXpbdForceEffector));
            reg_buf(garment_eff_mask, static_cast<size_t>(std::max(1, c.num_garments)) * sizeof(uint32_t));
            reg_buf(garment_ref_vert, gi_bytes);
            reg_buf(garment_denom_ref, static_cast<size_t>(c.num_garments) * sizeof(float));
            reg_buf(vol_accum_fp, static_cast<size_t>(c.num_garments) * 2 * sizeof(int));

            size_t ne = static_cast<size_t>(c.stretch_set.total_count());
            reg_buf(stretch_pairs, ne * 2 * sizeof(int));
            reg_buf(stretch_lengths, ne * sizeof(float));
            reg_buf(stretch_comp_mult, ne * sizeof(float));
            reg_buf(stretch_lambdas, ne * sizeof(float));

            size_t ns = static_cast<size_t>(c.sew_set.total_count());
            reg_buf(sew_pairs, ns * 2 * sizeof(int));
            reg_buf(sew_lengths, ns * sizeof(float));
            reg_buf(sew_comp_mult, ns * sizeof(float));
            reg_buf(sew_lambdas, ns * sizeof(float));

            size_t nb = static_cast<size_t>(c.bend_set.total_count());
            reg_buf(bend_quads, nb * 4 * sizeof(int));
            reg_buf(bend_rest_info, nb * 2 * sizeof(float));
            reg_buf(bend_comp_mult, nb * sizeof(float));
            reg_buf(bend_lambdas, nb * sizeof(float));

            reg_buf(jacobi_delta_fp, static_cast<size_t>(V) * 3 * sizeof(int));
            reg_buf(jacobi_counts, si1);
            reg_buf(bend_accum_xyz, static_cast<size_t>(V) * 3 * sizeof(int));
            reg_buf(bend_accum_cnt, si1);

            sh_table_size = self_collision_table_size(c.num_sim_tris);
            size_t sh_tbl_bytes = static_cast<size_t>(sh_table_size) * sizeof(int);
            reg_buf(sh_counts, self_collision_hash_bytes(sh_table_size, c.num_sim_tris));
            reg_buf(sh_starts, sh_tbl_bytes);
            reg_buf(sh_write_heads, sh_tbl_bytes);
            reg_buf(sh_garment_padding, 2 * static_cast<size_t>(c.num_garments) * sizeof(float));
            reg_buf(sh_block_sums, 2048 * sizeof(int));
            reg_buf(sh_sorted_refs, self_collision_reference_bytes(c.num_sim_tris));
            const auto components = c.make_cloth_components(topo, coll_prep);
            reg_buf(comp_id, components.size() * sizeof(int));
            num_sc_edges = static_cast<int>(topo.sc_edge_pairs.size() / 2);
            reg_buf(sc_edge_pairs, topo.sc_edge_pairs.size() * sizeof(int));
            reg_buf(sc_nbr_offsets, static_cast<size_t>(V + 1) * sizeof(int));
            reg_buf(sc_nbr_ids, topo.sc_nbr_ids.size() * sizeof(int));
            reg_buf(sc_accum_xyz, static_cast<size_t>(V) * 3 * sizeof(int));
            reg_buf(sc_accum_cnt, si1);
            reg_buf(sc_normal, sv3);
            reg_buf(sc_pushed, sf1);

            bool has_coll_init = (coll_prep && c.num_coll_verts > 0 && c.num_coll_tris > 0 && coll_verts_init && coll_tris_init);
            size_t cv_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float) : 0;
            size_t wv_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_weld_verts) * 3 * sizeof(float) : 0;
            size_t wi_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_weld_verts) * 3 * sizeof(int) : 0;
            size_t ct_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(int) : 0;
            size_t tf_bytes = has_coll_init ? static_cast<size_t>(c.num_coll_tris) * 3 * sizeof(float) : 0;
            size_t n_int_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_bvh_nodes) * sizeof(int) : 0;
            size_t n_v3_bytes = has_coll_init ? static_cast<size_t>(coll_prep->num_bvh_nodes) * 3 * sizeof(float) : 0;
            size_t int_nodes_bytes = has_coll_init ? coll_prep->bvh.internal_nodes_by_depth.size() * sizeof(int) : 0;

            reg_buf(coll_prev, cv_bytes);
            reg_buf(coll_curr, cv_bytes);
            reg_buf(coll_pos_prev_sub, cv_bytes);
            reg_buf(coll_pos, cv_bytes);
            reg_buf(coll_vel, cv_bytes);
            reg_buf(coll_raw_to_weld, has_coll_init ? static_cast<size_t>(c.num_coll_verts) * sizeof(int) : 0);
            reg_buf(coll_tri_adj, ct_bytes);
            reg_buf(coll_tri_open_mask, has_coll_init ? static_cast<size_t>(c.num_coll_tris) * sizeof(int) : 0);
            reg_buf(coll_tri_normals, tf_bytes);
            reg_buf(coll_weld_norm_accum, wi_bytes);
            reg_buf(coll_weld_normals, wv_bytes);
            reg_buf(coll_tris, ct_bytes);
            reg_buf(bvh_left, n_int_bytes);
            reg_buf(bvh_right, n_int_bytes);
            reg_buf(bvh_tri, n_int_bytes);
            reg_buf(tri_to_leaf, has_coll_init ? static_cast<size_t>(c.num_coll_tris) * sizeof(int) : 0);
            reg_buf(bvh_internal_nodes, int_nodes_bytes);
            reg_buf(bvh_min, n_v3_bytes);
            reg_buf(bvh_max, n_v3_bytes);

            reg_buf(rest_clearance, sf1 * static_cast<size_t>(c.collider_rc_slots()));
            reg_buf(contact_active, si1 * 2);
            reg_buf(contact_point, sv3 * 2);
            reg_buf(contact_normal, sv3 * 2);
            reg_buf(contact_vel, sv3 * 2);
            reg_buf(contact_pushed, sf1);
            reg_buf(coll_tri_mat, static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2 * sizeof(float));

            // Sub-allocate all buffers with 256-byte alignment in a single Unified Memory MTLBuffer
            size_t cursor = 0;
            for (MtlManagedBuffer* mb : all_device_bufs) {
                cursor = align_up(cursor, 256);
                mb->arena_offset = cursor;
                cursor += mb->alloc_bytes;
            }
            device_arena_size = align_up(std::max<size_t>(256, cursor), 256);

            if (device_arena_size > static_cast<size_t>(g_mtl.device.maxBufferLength)) {
                g_last_error = "Requested Metal solver arena exceeds MTLDevice.maxBufferLength";
                return false;
            }

            arena_buf = [g_mtl.device newBufferWithLength:device_arena_size
                                                  options:MTLResourceStorageModeShared];
            if (!arena_buf || !arena_buf.contents) {
                g_last_error = "Failed to allocate MTLResourceStorageModeShared solver arena";
                return false;
            }
            arena_cpu = static_cast<uint8_t*>(arena_buf.contents);
            std::memset(arena_cpu, 0, device_arena_size);

            build_binding_tables();

            auto copy_to = [&](const MtlManagedBuffer& dst, const void* src, size_t bytes) {
                if (src && bytes > 0) {
                    std::memcpy(arena_cpu + dst.arena_offset, src, bytes);
                }
            };
            auto fill_f32 = [&](const MtlManagedBuffer& dst, size_t count, float val) {
                if (count > 0) {
                    float* p = reinterpret_cast<float*>(arena_cpu + dst.arena_offset);
                    std::fill(p, p + count, val);
                }
            };

            copy_to(render_to_sim, c.host_render_to_sim.data(), static_cast<size_t>(c.num_render_verts) * sizeof(int));
            copy_to(sim_to_render_rep, topo.sim_to_render_rep.data(), si1);
            copy_to(garment_id, topo.sim_garment_id.data(), si1);
            copy_to(garment_configs, c.host_garments.data(), c.host_garments.size() * sizeof(GpuXpbdGarmentConfig));
            const auto sh_padding = c.self_collision_padding(true);
            copy_to(sh_garment_padding, sh_padding.data(), sh_padding.size() * sizeof(float));
            copy_to(garment_ref_vert, c.garment_ref_vert.data(), gi_bytes);
            copy_to(garment_denom_ref, c.garment_vol_denom_ref.data(), static_cast<size_t>(c.num_garments) * sizeof(float));
            copy_to(pos, topo.sim_pos.data(), sv3);
            copy_to(prev_pos, topo.sim_pos.data(), sv3);
            copy_to(rest_pos, topo.sim_pos.data(), sv3);
            copy_to(inv_mass, topo.inv_mass.data(), sf1);
            copy_to(inv_mass_eff, topo.inv_mass.data(), sf1);
            copy_to(pin_weight, topo.sim_pin.data(), sf1);
            copy_to(pin_prev, topo.sim_pos.data(), sv3);
            copy_to(pin_curr, topo.sim_pos.data(), sv3);
            copy_to(sim_tris, topo.sim_tris.data(), topo.sim_tris.size() * sizeof(int));
            copy_to(tether_anchor, topo.tether_anchor.data(), si1);
            copy_to(tether_dist, topo.tether_dist.data(), sf1);
            fill_f32(stretch_vert_mult, static_cast<size_t>(V), 1.0f);
            fill_f32(thick_mult, static_cast<size_t>(V), 1.0f);
            fill_f32(fric_mult, static_cast<size_t>(V), 1.0f);
            fill_f32(render_stretch_out, static_cast<size_t>(c.num_render_verts), 1.0f);
            fill_f32(coll_tri_mat, static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2, -1.0f);
            want_vert_stretch = false;
            vert_stretch_dirty = false;

            copy_to(stretch_pairs, c.stretch_set.pairs.data(), ne * 2 * sizeof(int));
            copy_to(stretch_lengths, c.stretch_set.rest_lengths.data(), ne * sizeof(float));
            fill_f32(stretch_comp_mult, ne, 1.0f);

            copy_to(sew_pairs, c.sew_set.pairs.data(), ns * 2 * sizeof(int));
            copy_to(sew_lengths, c.sew_set.rest_lengths.data(), ns * sizeof(float));
            fill_f32(sew_comp_mult, ns, 1.0f);

            copy_to(bend_quads, c.bend_set.quads.data(), nb * 4 * sizeof(int));
            copy_to(bend_rest_info, c.bend_set.rest_info.data(), nb * 2 * sizeof(float));
            copy_to(bend_comp_mult, c.bend_set.base_comp_mult.data(), nb * sizeof(float));

            copy_to(comp_id, components.data(), components.size() * sizeof(int));
            copy_to(sc_edge_pairs, topo.sc_edge_pairs.data(), topo.sc_edge_pairs.size() * sizeof(int));
            copy_to(sc_nbr_offsets, topo.sc_nbr_offsets.data(), static_cast<size_t>(V + 1) * sizeof(int));
            copy_to(sc_nbr_ids, topo.sc_nbr_ids.data(), topo.sc_nbr_ids.size() * sizeof(int));

            if (has_coll_init) {
                copy_to(coll_prev, coll_verts_init, cv_bytes);
                copy_to(coll_curr, coll_verts_init, cv_bytes);
                copy_to(coll_pos_prev_sub, coll_verts_init, cv_bytes);
                copy_to(coll_raw_to_weld, coll_prep->raw_to_weld.data(), static_cast<size_t>(c.num_coll_verts) * sizeof(int));
                copy_to(coll_tri_adj, coll_prep->tri_adj.data(), ct_bytes);
                copy_to(coll_tri_open_mask, coll_prep->tri_open_mask.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int));
                copy_to(coll_tris, coll_tris_init, ct_bytes);
                copy_to(bvh_left, coll_prep->bvh.left.data(), n_int_bytes);
                copy_to(bvh_right, coll_prep->bvh.right.data(), n_int_bytes);
                copy_to(bvh_tri, coll_prep->bvh.tri_idx.data(), n_int_bytes);
                copy_to(tri_to_leaf, coll_prep->bvh.tri_to_leaf.data(), static_cast<size_t>(c.num_coll_tris) * sizeof(int));
                copy_to(bvh_internal_nodes, coll_prep->bvh.internal_nodes_by_depth.data(), int_nodes_bytes);
            }

            return reset_cloth_side(c);
        }
    }

    bool upload_garment_configs(const SolverCommon& c, bool clear_contacts) override {
        if (!arena_cpu) return false;
        size_t cfg_bytes = c.host_garments.size() * sizeof(GpuXpbdGarmentConfig);
        if (cfg_bytes > 0) {
            std::memcpy(arena_cpu + garment_configs.arena_offset, c.host_garments.data(), cfg_bytes);
        }
        const auto sh_padding = c.self_collision_padding();
        std::memcpy(arena_cpu + sh_garment_padding.arena_offset, sh_padding.data(), sh_padding.size() * sizeof(float));
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        if (clear_contacts) {
            std::memset(arena_cpu + contact_active.arena_offset, 0, contact_active.alloc_bytes);
            std::memset(arena_cpu + contact_pushed.arena_offset, 0, contact_pushed.alloc_bytes);
            std::memset(arena_cpu + sc_pushed.arena_offset, 0, sc_pushed.alloc_bytes);
        }
        return true;
    }

    bool upload_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_edge_mult,
        const std::vector<float>& bend_hinge_mult,
        const std::vector<float>& sim_stretch,
        const std::vector<float>& sim_thick,
        const std::vector<float>& sim_fric
    ) override {
        if (!arena_cpu) return false;
        size_t vf = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
        if (vf > 0) {
            std::memcpy(arena_cpu + stretch_vert_mult.arena_offset, sim_stretch.data(), vf);
            std::memcpy(arena_cpu + thick_mult.arena_offset, sim_thick.data(), vf);
            std::memcpy(arena_cpu + fric_mult.arena_offset, sim_fric.data(), vf);
        }
        const auto sh_padding = c.self_collision_padding();
        std::memcpy(arena_cpu + sh_garment_padding.arena_offset, sh_padding.data(), sh_padding.size() * sizeof(float));
        if (!stretch_edge_mult.empty()) {
            std::memcpy(arena_cpu + stretch_comp_mult.arena_offset, stretch_edge_mult.data(), stretch_edge_mult.size() * sizeof(float));
        }
        if (!bend_hinge_mult.empty()) {
            std::memcpy(arena_cpu + bend_comp_mult.arena_offset, bend_hinge_mult.data(), bend_hinge_mult.size() * sizeof(float));
        }
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        return true;
    }

    bool upload_extra_vertex_maps(
        const SolverCommon& c,
        const std::vector<float>& stretch_rest_lens,
        const std::vector<float>& tether_dists,
        const std::vector<float>& sim_inv_mass
    ) override {
        if (!arena_cpu) return false;
        if (!stretch_rest_lens.empty()) {
            std::memcpy(arena_cpu + stretch_lengths.arena_offset, stretch_rest_lens.data(), stretch_rest_lens.size() * sizeof(float));
        }
        if (!tether_dists.empty()) {
            std::memcpy(arena_cpu + tether_dist.arena_offset, tether_dists.data(), tether_dists.size() * sizeof(float));
        }
        if (!sim_inv_mass.empty()) {
            size_t vf = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
            std::memcpy(arena_cpu + inv_mass.arena_offset, sim_inv_mass.data(), vf);
            std::memcpy(arena_cpu + inv_mass_eff.arena_offset, sim_inv_mass.data(), vf);
        }
        return true;
    }

    bool upload_collider_tri_props(
        const SolverCommon& c,
        const std::vector<float>& tri_margin_fric
    ) override {
        if (!arena_cpu) return false;
        size_t ctm_count = static_cast<size_t>(std::max(1, c.num_coll_tris)) * 2;
        if (tri_margin_fric.size() >= ctm_count) {
            std::memcpy(arena_cpu + coll_tri_mat.arena_offset, tri_margin_fric.data(), ctm_count * sizeof(float));
        } else {
            float* p = reinterpret_cast<float*>(arena_cpu + coll_tri_mat.arena_offset);
            std::fill(p, p + ctm_count, -1.0f);
        }
        if (!has_stepped) {
            cloth_side_dirty = true;
        }
        return true;
    }

    bool upload_force_effectors(const SolverCommon& c) override {
        if (!arena_cpu) return false;
        int n_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));
        if (n_eff > 0) {
            std::memcpy(
                arena_cpu + force_effectors.arena_offset,
                c.host_effectors.data(),
                static_cast<size_t>(n_eff) * sizeof(GpuXpbdForceEffector)
            );
        }
        return true;
    }

    bool upload_garment_effector_masks(const SolverCommon& c) override {
        if (!arena_cpu) return false;
        std::memset(arena_cpu + garment_eff_mask.arena_offset, 0, garment_eff_mask.alloc_bytes);
        if (!c.host_garment_eff_masks.empty()) {
            std::memcpy(
                arena_cpu + garment_eff_mask.arena_offset,
                c.host_garment_eff_masks.data(),
                c.host_garment_eff_masks.size() * sizeof(uint32_t)
            );
        }
        return true;
    }

    bool upload_pin_weights(const SolverCommon& c, const std::vector<float>& sim_pin) override {
        if (!arena_cpu) return false;
        size_t sf1 = static_cast<size_t>(c.num_sim_verts) * sizeof(float);
        size_t sv3 = static_cast<size_t>(c.num_sim_verts) * 3 * sizeof(float);
        if (sf1 > 0) {
            std::memcpy(arena_cpu + pin_weight.arena_offset, sim_pin.data(), sf1);
            std::memset(arena_cpu + pin_lambdas.arena_offset, 0, pin_lambdas.alloc_bytes);
            std::memcpy(arena_cpu + pin_prev.arena_offset, arena_cpu + pos.arena_offset, sv3);
            std::memcpy(arena_cpu + pin_curr.arena_offset, arena_cpu + pos.arena_offset, sv3);
        }
        return true;
    }

    bool read_vertex_stretch_ratios(const SolverCommon& c, float* out_render_ratios) override {
        @autoreleasepool {
            if (!arena_cpu || !out_render_ratios || c.num_render_verts <= 0) return false;
            want_vert_stretch = true;
            if (vert_stretch_dirty) {
                id<MTLCommandBuffer> cmd = [g_mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = make_concurrent_encoder(cmd);
                MtlEncoderTracker trk{enc, arena_buf};

                enc_clear_u32(trk, sim_vert_stretch_bits, 0U);
                enc_barrier(trk);

                int num_stretch_edges = c.stretch_set.total_count();
                if (num_stretch_edges > 0) {
                    struct { int num_edges, write_vert; } pc_rs{num_stretch_edges, 2};
                    enc_dispatch_1d(trk, bs_reduce_stretch, num_stretch_edges, &pc_rs);
                    enc_barrier(trk);
                }

                struct { int nrv, mode; } pc_sc{c.num_render_verts, 2};
                enc_dispatch_1d(trk, bs_scatter_render, c.num_render_verts, &pc_sc);

                [enc endEncoding];
                if (!commit_and_wait(cmd)) return false;
                vert_stretch_dirty = false;
            }
            std::memcpy(out_render_ratios, arena_cpu + render_stretch_out.arena_offset, static_cast<size_t>(c.num_render_verts) * sizeof(float));
            return true;
        }
    }

    bool reset_state(
        const SolverCommon& c,
        const float* initial_render_positions,
        const float* initial_collider_positions
    ) override {
        @autoreleasepool {
            if (!arena_cpu) return false;

            size_t rv3 = static_cast<size_t>(c.num_render_verts) * 3 * sizeof(float);
            size_t cv3 = static_cast<size_t>(c.num_coll_verts) * 3 * sizeof(float);
            size_t sv3 = static_cast<size_t>(c.num_sim_verts) * 3 * sizeof(float);
            bool has_rpos = (initial_render_positions != nullptr && rv3 > 0);
            bool has_cpos = (initial_collider_positions != nullptr && c.num_coll_verts > 0 && cv3 > 0);

            std::memset(arena_cpu + vel.arena_offset, 0, vel.alloc_bytes);
            std::memset(arena_cpu + vel_pred.arena_offset, 0, vel_pred.alloc_bytes);
            std::memset(arena_cpu + ext_force_fp.arena_offset, 0, ext_force_fp.alloc_bytes);

            if (has_cpos) {
                std::memcpy(arena_cpu + coll_prev.arena_offset, initial_collider_positions, cv3);
                std::memcpy(arena_cpu + coll_curr.arena_offset, initial_collider_positions, cv3);
                std::memcpy(arena_cpu + coll_pos_prev_sub.arena_offset, initial_collider_positions, cv3);
            }

            int nv = c.num_sim_verts;

            if (has_rpos) {
                vert_stretch_dirty = true;
                std::memcpy(arena_cpu + render_pin_in.arena_offset, initial_render_positions, rv3);
            } else {
                if (nv > 0) {
                    std::memcpy(arena_cpu + pos.arena_offset, arena_cpu + rest_pos.arena_offset, sv3);
                    std::memcpy(arena_cpu + prev_pos.arena_offset, arena_cpu + rest_pos.arena_offset, sv3);
                    std::memcpy(arena_cpu + pin_prev.arena_offset, arena_cpu + rest_pos.arena_offset, sv3);
                    std::memcpy(arena_cpu + pin_curr.arena_offset, arena_cpu + rest_pos.arena_offset, sv3);
                }
                if (c.num_render_verts > 0) {
                    float* rs_ptr = reinterpret_cast<float*>(arena_cpu + render_stretch_out.arena_offset);
                    std::fill(rs_ptr, rs_ptr + c.num_render_verts, 1.0f);
                }
                vert_stretch_dirty = false;
            }
            return reset_cloth_side(c, has_rpos);
        }
    }

    void encode_distance_group(
        MtlEncoderTracker& trk,
        const SolverCommon& c,
        const ColoredEdgeSet& cset,
        const MtlBindingSet& bs_gs,
        const MtlBindingSet& bs_jac,
        int is_first_iter,
        int constraint_kind,
        float inv_dt2
    ) {
        if (cset.total_count() == 0) return;

        struct {
            int offset, count, is_first, kind;
            float inv_dt2, sew_override;
        } pc_d{0, 0, is_first_iter, constraint_kind, inv_dt2, -1.0f};

        int num_colors = cset.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int off = cset.color_offsets[col];
            int cnt = cset.color_offsets[col + 1] - off;
            if (cnt <= 0) continue;
            pc_d.offset = off;
            pc_d.count = cnt;
            enc_dispatch_1d(trk, bs_gs, cnt, &pc_d);
            enc_barrier(trk);
        }

        if (cset.overflow_count > 0) {
            pc_d.offset = cset.overflow_offset;
            pc_d.count = cset.overflow_count;
            enc_dispatch_1d(trk, bs_jac, cset.overflow_count, &pc_d);
            enc_barrier(trk);

            struct { int nv; float omega; } pc_aj{c.num_sim_verts, 1.0f};
            enc_dispatch_1d(trk, bs_apply_dist_jacobi, c.num_sim_verts, &pc_aj);
            enc_barrier(trk);
        }
    }

    void encode_bend_group(MtlEncoderTracker& trk, const SolverCommon& c, int is_first_iter, float inv_dt2) {
        if (c.bend_set.total_count() == 0) return;

        struct {
            int offset, count, is_first;
            float inv_dt2;
        } pc_b{0, 0, is_first_iter, inv_dt2};

        int num_colors = c.bend_set.num_gs_colors();
        for (int col = 0; col < num_colors; ++col) {
            int off = c.bend_set.color_offsets[col];
            int cnt = c.bend_set.color_offsets[col + 1] - off;
            if (cnt <= 0) continue;
            pc_b.offset = off;
            pc_b.count = cnt;
            enc_dispatch_1d(trk, bs_bend_gs, cnt, &pc_b);
            enc_barrier(trk);
        }

        if (c.bend_set.overflow_count > 0) {
            pc_b.offset = c.bend_set.overflow_offset;
            pc_b.count = c.bend_set.overflow_count;
            enc_dispatch_1d(trk, bs_bend_jacobi, c.bend_set.overflow_count, &pc_b);
            enc_barrier(trk);

            struct { int nv; float omega; } pc_aj{c.num_sim_verts, 1.0f};
            enc_dispatch_1d(trk, bs_apply_bend_jacobi, c.num_sim_verts, &pc_aj);
            enc_barrier(trk);
        }
    }

    float* mapped_render_output_ptr() const override {
        if (!arena_cpu || render_pos_out.logical_bytes == 0) return nullptr;
        return reinterpret_cast<float*>(arena_cpu + render_pos_out.arena_offset);
    }

    bool step_frame(
        SolverCommon& c,
        const float* render_pin_target_curr,
        const float* collider_verts_curr,
        float* out_render_positions
    ) override {
        @autoreleasepool {
            if (!arena_cpu) return false;
            auto t_start = std::chrono::high_resolution_clock::now();

            int nv = c.num_sim_verts;
            int nt = c.num_sim_tris;
            int nrv = c.num_render_verts;
            int ncv = c.num_coll_verts;
            int nct = c.num_coll_tris;
            int nwv = c.num_weld_coll_verts;
            size_t rv3 = static_cast<size_t>(nrv) * 3 * sizeof(float);

            bool any_body = false;
            for (const auto& gc : c.host_garments) {
                if (gc.enable_body_collision) { any_body = true; break; }
            }

            bool has_pin_in = c.check_and_update_pins_moved(render_pin_target_curr);
            if (has_pin_in && rv3 > 0) {
                std::memcpy(arena_cpu + render_pin_in.arena_offset, render_pin_target_curr, rv3);
            }

            bool has_coll_in = c.check_and_update_coll_moved(any_body, collider_verts_curr);
            if (has_coll_in) {
                size_t cv3 = static_cast<size_t>(ncv) * 3 * sizeof(float);
                std::memcpy(arena_cpu + coll_curr.arena_offset, collider_verts_curr, cv3);
            } else if (!c.coll_stationary_ready && ncv > 0) {
                size_t cv3 = static_cast<size_t>(ncv) * 3 * sizeof(float);
                std::memcpy(arena_cpu + coll_pos_prev_sub.arena_offset, arena_cpu + coll_curr.arena_offset, cv3);
                std::memset(arena_cpu + coll_vel.arena_offset, 0, coll_vel.alloc_bytes);
                c.coll_stationary_ready = true;
            }

            id<MTLCommandBuffer> cmd = [g_mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = make_concurrent_encoder(cmd);
            MtlEncoderTracker trk{enc, arena_buf};
            if (cloth_side_dirty && nv > 0 && ncv > 0 && nct > 0 && nwv > 0) {
                encode_cloth_side(trk, c);
            }

            const GpuXpbdParams& p = c.params;
            int substeps = std::max(1, p.substeps);
            int iters = std::max(1, p.constraint_iters);
            float frame_dt = std::max(1e-5f, p.frame_dt);
            float sub_dt = frame_dt / static_cast<float>(substeps);
            float inv_sub_dt = 1.0f / sub_dt;
            float inv_dt2 = 1.0f / (sub_dt * sub_dt + 1e-16f);
            float inv_frame_dt = 1.0f / frame_dt;

            bool any_aero = false, any_vol_constraint = false, any_body_cfg = false, any_ground = false;
            float max_margin_ref = 1e-4f;

            for (const auto& gc : c.host_garments) {
                if (gc.enable_wind || (gc.enable_pressure && std::abs(gc.pressure) > 1e-6f)) any_aero = true;
                if (gc.enable_pressure && std::abs(gc.rest_volume) > 1e-7f && gc.volume_compliance >= 0.0f) any_vol_constraint = true;
                if (gc.enable_body_collision) any_body_cfg = true;
                if (gc.enable_ground) any_ground = true;
                float mref = std::max(std::max(0.0f, gc.collision_margin), c.max_coll_tri_margin) +
                             std::max(0.0f, gc.cloth_thickness) * std::max(1.0f, c.max_thick_mult);
                max_margin_ref = std::max(max_margin_ref, mref);
            }
            int num_eff = std::min<int>(GPUXPBD_MAX_EFFECTORS, static_cast<int>(c.host_effectors.size()));

            const SelfCollisionBounds bounds = c.self_collision_bounds();
            bool has_coll = (any_body_cfg && ncv > 0 && nct > 0 && nwv > 0);
            int hc = has_coll ? (c.has_varied_coll_tri_margin ? 3 : (c.num_coll_comps > 1 ? 2 : 1)) : 0;

            float avg_e = std::max(1e-5f, c.cloth_avg_edge);
            float max_push_iter = std::min(avg_e * 0.95f, std::max(avg_e * 0.26f, std::max(avg_e * 0.60f, max_margin_ref * 0.80f)));

            int sc_interval = std::max(1, p.self_collision_interval);
            int sh_table_mask = sh_table_size - 1;
            int sh_num_blocks = sh_table_size / 512;
            int num_stretch_edges = c.stretch_set.total_count();

            auto encode_sc_pass = [&](int inter_only, bool include_ee) {
                {
                    // Concurrent 4-way 128-bit burst clear across Apple GPU cores
                    enc_clear_u32(trk, sh_counts, 0U, static_cast<uint32_t>(self_collision_hash_clear_words(sh_table_size, bounds.any_inter)));
                    enc_clear_u32(trk, sc_accum_xyz, 0U);
                    enc_clear_u32(trk, sc_accum_cnt, 0U);
                    enc_barrier(trk);

                    SelfCollisionHashPush pc_sh = self_collision_hash_push(nt, sh_table_size, bounds, inter_only != 0);
                    enc_dispatch_1d(trk, bs_sh_count, nt, &pc_sh);
                    enc_barrier(trk);

                    enc_bind_and_dispatch(trk, bs_sh_scan_blocks, static_cast<uint32_t>(sh_num_blocks), nullptr);
                    enc_barrier(trk);

                    enc_bind_and_dispatch(trk, bs_sh_scan_top, 1, &sh_num_blocks);
                    enc_barrier(trk);

                    enc_bind_and_dispatch(trk, bs_sh_scan_add, static_cast<uint32_t>(sh_num_blocks), nullptr);
                    enc_barrier(trk);

                    enc_dispatch_1d(trk, bs_sh_scatter, nt, &pc_sh);
                    enc_barrier(trk);
                }

                SelfCollisionSolvePush pc_sc{nv, inter_only, sh_table_mask, SelfCollisionBounds::intra_floor,
                    bounds.max_diameter, SelfCollisionBounds::inter_floor, SelfCollisionBounds::intra_cap};
                const bool point_pass = c.self_collision_needs_point_pass(inter_only != 0, bounds.any_inter);
                if (point_pass) enc_dispatch_1d(trk, bs_sh_solve_sc, nv, &pc_sc);
                if (include_ee && (inter_only ? bounds.any_inter : bounds.any_intra || bounds.any_inter) && num_sc_edges > 0) {
                    if (point_pass) enc_barrier(trk);
                    pc_sc.num_items = num_sc_edges;
                    enc_dispatch_1d(trk, bs_sh_solve_ee, num_sc_edges, &pc_sc);
                }
                enc_barrier(trk);

                struct { int nv, pad; } pc_app{nv, 0};
                enc_dispatch_1d(trk, bs_sh_apply_sc, nv, &pc_app);
                enc_barrier(trk);
            };

            const int n_interp = std::max(ncv, nwv);
            const float coll_pad = std::max(1e-6f, c.collider_avg_edge * 0.04f);
            const int num_bvh_levels = static_cast<int>(c.bvh_level_offsets.size()) - 1;

            for (int step = 0; step < substeps; ++step) {
                float alpha_prev = static_cast<float>(step) / static_cast<float>(substeps);
                float alpha = static_cast<float>(step + 1) / static_cast<float>(substeps);

                // Concurrent Wave 1: Pin gather (step 0) + Collider interpolation + Wind aerodynamics
                bool wave1_any = false;
                if (step == 0 && has_pin_in) {
                    enc_dispatch_1d(trk, bs_gather_pins, nv, &nv);
                    wave1_any = true;
                }
                if (has_coll && has_coll_in) {
                    struct { int ncv, nwv; float ap, a, ifdt; } pc_ic{ncv, nwv, alpha_prev, alpha, inv_frame_dt};
                    enc_dispatch_1d(trk, bs_interp_coll, n_interp, &pc_ic);
                    wave1_any = true;
                }
                if (any_aero && nt > 0) {
                    enc_dispatch_1d(trk, bs_aerodynamics, nt, &nt);
                    wave1_any = true;
                }
                if (wave1_any) {
                    enc_barrier(trk);
                }

                // Concurrent Wave 2: Collider BVH leaf build + Cloth symplectic prediction
                if (has_coll && has_coll_in) {
                    struct { int nct; float pad; } pc_bl{nct, coll_pad};
                    enc_dispatch_1d(trk, bs_build_leaves, nct, &pc_bl);
                }
                {
                    struct { int nv; float dt, alpha; int neff; } pc_pr{nv, sub_dt, alpha, num_eff};
                    enc_dispatch_1d(trk, bs_predict, nv, &pc_pr);
                }
                enc_barrier(trk);

                // Concurrent Wave 3: Collider pseudonormal normalization overlapped with BVH internal refit
                if (has_coll && has_coll_in) {
                    enc_dispatch_1d(trk, bs_norm_coll, nwv, &nwv);
                    for (int lvl = 0; lvl < num_bvh_levels; ++lvl) {
                        int off = c.bvh_level_offsets[lvl];
                        int cnt = c.bvh_level_offsets[lvl + 1] - off;
                        if (cnt <= 0) continue;
                        if (lvl > 0) enc_barrier(trk);
                        struct { int offset, count; } pc_rf{off, cnt};
                        enc_dispatch_1d(trk, bs_refit_bvh, cnt, &pc_rf);
                    }
                    enc_barrier(trk);
                }

                if (has_coll || any_ground) {
                    DetectContactsPush pc_det{
                        nv, hc, c.collider_rc_slots(), sub_dt, avg_e, c.max_coll_tri_margin, c.num_coll_comps, c.num_solid_comps
                    };
                    enc_dispatch_1d(trk, bs_detect_contacts, nv, &pc_det);
                    enc_barrier(trk);
                }

                bool do_sc = ((bounds.any_intra || bounds.any_inter) && nt > 0 && (step % sc_interval == 0));
                if (do_sc) {
                    encode_sc_pass(0, bounds.any_intra);
                }

                struct { int nv; float dt, mpi; } pc_cp{nv, sub_dt, max_push_iter};
                struct { int nv, first; float alpha, idt2; } pc_pt{nv, 0, alpha, inv_dt2};

                for (int it = 0; it < iters; ++it) {
                    int is_first = (it == 0) ? 1 : 0;
                    encode_distance_group(trk, c, c.stretch_set, bs_stretch_gs, bs_stretch_jacobi, is_first, 0, inv_dt2);
                    encode_distance_group(trk, c, c.stretch_set, bs_stretch_gs, bs_stretch_jacobi, 0, 0, inv_dt2);
                    encode_bend_group(trk, c, is_first, inv_dt2);
                    if (c.sew_set.total_count() > 0) {
                        encode_distance_group(trk, c, c.sew_set, bs_sew_gs, bs_sew_jacobi, is_first, 1, inv_dt2);
                    }

                    if (c.has_any_pins) {
                        pc_pt.first = is_first;
                        enc_dispatch_1d(trk, bs_pins_tethers, nv, &pc_pt);
                        enc_barrier(trk);
                    }

                    if (has_coll || any_ground) {
                        enc_dispatch_1d(trk, bs_solve_contacts, nv, &pc_cp);
                        enc_barrier(trk);
                    }
                }

                if (do_sc && bounds.any_inter) {
                    encode_sc_pass(1, true);
                    encode_distance_group(trk, c, c.stretch_set, bs_stretch_gs, bs_stretch_jacobi, 0, 2, inv_dt2);
                    encode_sc_pass(1, true);
                    if (has_coll || any_ground) {
                        enc_dispatch_1d(trk, bs_solve_contacts, nv, &pc_cp);
                        enc_barrier(trk);
                    }
                }

                if (any_vol_constraint && nt > 0 && nv > 0) {
                    enc_clear_u32(trk, vol_accum_fp, 0U);
                    enc_barrier(trk);

                    enc_dispatch_1d(trk, bs_vol_accum, nt, &nt);
                    enc_barrier(trk);

                    enc_dispatch_1d(trk, bs_vol_denom, nv, &nv);
                    enc_barrier(trk);

                    struct { int nv; float idt2; } pc_va{nv, inv_dt2};
                    enc_dispatch_1d(trk, bs_vol_apply, nv, &pc_va);
                    enc_barrier(trk);

                    if (has_coll || any_ground) {
                        enc_dispatch_1d(trk, bs_solve_contacts, nv, &pc_cp);
                        enc_barrier(trk);
                    }
                }

                {
                    struct { int nv; float dt, idt, cae; } pc_uv{nv, sub_dt, inv_sub_dt, avg_e};
                    enc_dispatch_1d(trk, bs_update_vel, nv, &pc_uv);
                    enc_barrier(trk);
                }
            }

            // Concurrent Frame Tail: kinematic buffer advance + on-demand stretch reduce & render scatter
            if (has_pin_in && nv > 0) {
                enc_copy_u32(trk, pin_curr, pin_prev, static_cast<size_t>(nv) * 3 * sizeof(float));
            }
            if (has_coll && has_coll_in) {
                enc_copy_u32(trk, coll_curr, coll_prev, static_cast<size_t>(ncv) * 3 * sizeof(float));
            }
            enc_clear_u32(trk, garment_max_stretch_bits, 0U);
            if (want_vert_stretch) {
                enc_clear_u32(trk, sim_vert_stretch_bits, 0U);
                enc_barrier(trk);
                if (num_stretch_edges > 0) {
                    struct { int num_edges, write_vert; } pc_rs{num_stretch_edges, 1};
                    enc_dispatch_1d(trk, bs_reduce_stretch, num_stretch_edges, &pc_rs);
                    enc_barrier(trk);
                }
                struct { int nrv, mode; } pc_sc{nrv, 1};
                enc_dispatch_1d(trk, bs_scatter_render, nrv, &pc_sc);
            } else {
                struct { int nrv, mode; } pc_sc{nrv, 0};
                enc_dispatch_1d(trk, bs_scatter_render, nrv, &pc_sc);
                enc_barrier(trk);
                if (num_stretch_edges > 0) {
                    struct { int num_edges, write_vert; } pc_rs{num_stretch_edges, 0};
                    enc_dispatch_1d(trk, bs_reduce_stretch, num_stretch_edges, &pc_rs);
                }
            }

            [enc endEncoding];
            if (!commit_and_wait(cmd)) return false;
            cloth_side_dirty = false;
            has_stepped = true;
            vert_stretch_dirty = !want_vert_stretch;

            const float* uma_out = reinterpret_cast<const float*>(arena_cpu + render_pos_out.arena_offset);
            if (rv3 > 0 && out_render_positions != uma_out) {
                std::memcpy(out_render_positions, uma_out, rv3);
            }
            const int* stretch_bits = reinterpret_cast<const int*>(arena_cpu + garment_max_stretch_bits.arena_offset);
            for (int g = 0; g < c.num_garments; ++g) {
                float val = std::bit_cast<float>(static_cast<unsigned int>(stretch_bits[g]));
                c.host_last_max_stretch[g] = (val > 0.0f && std::isfinite(val)) ? val : 1.0f;
            }

            auto t_end = std::chrono::high_resolution_clock::now();
            c.last_step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
            return true;
        }
    }
};

inline bool query_metal_device(
    char* out_name,
    int name_cap,
    int* out_major,
    int* out_minor,
    int* out_cores,
    unsigned long long* out_vram_bytes,
    int* out_driver_version
) {
    if (!g_mtl.ensure_ready(g_last_error)) return false;
    if (out_name && name_cap > 0) {
        std::strncpy(out_name, g_mtl.device_name.c_str(), static_cast<size_t>(name_cap - 1));
        out_name[name_cap - 1] = '\0';
    }
    if (out_major) *out_major = g_mtl.metal_major;
    if (out_minor) *out_minor = g_mtl.metal_minor;
    if (out_cores) *out_cores = 0;
    if (out_vram_bytes) *out_vram_bytes = static_cast<unsigned long long>(g_mtl.total_vram_bytes);
    if (out_driver_version) *out_driver_version = g_mtl.metal_major * 1000 + g_mtl.metal_minor * 10;
    return true;
}

inline IGpuSolverBackend* create_metal_backend() {
    return new MetalSolverBackend();
}

inline void shutdown_metal_runtime() {
    g_mtl.shutdown();
}

#else // Non-Apple or pure C++ translation unit (Windows MSVC / Linux GCC)

inline bool query_metal_device(
    char* out_name,
    int name_cap,
    int* out_major,
    int* out_minor,
    int* out_cores,
    unsigned long long* out_vram_bytes,
    int* out_driver_version
) {
    (void)out_name; (void)name_cap; (void)out_major; (void)out_minor;
    (void)out_cores; (void)out_vram_bytes; (void)out_driver_version;
    g_last_error = "Metal backend is only supported on macOS (Apple Silicon / Metal 2.3+).";
    return false;
}

inline IGpuSolverBackend* create_metal_backend() {
    g_last_error = "Metal backend is only available on macOS.";
    return nullptr;
}

inline void shutdown_metal_runtime() {}

#endif
