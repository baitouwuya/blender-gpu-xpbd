// SPDX-License-Identifier: GPL-2.0-or-later
// Multi-Backend C++20 Host Router for XPBD Cloth & Garment Solver (v1.7)
// Routes seamlessly across:
//   - CUDA Driver API Fast Path (NVIDIA SASS CUBIN / PTX + CUgraphExec + Pinned DMA)
//   - Universal Vulkan 1.1+ Compute Path (AMD / Intel / NVIDIA / macOS MoltenVK SPIR-V + VkCommandBuffer)
//   - Reserved macOS Apple Silicon Native Metal Slot (metal_backend_stub.h)

#include "cuda_backend.h"
#include "metal_backend.h"
#include "solver_interface.h"
#include "vulkan_backend.h"

#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <new>

static std::atomic<int> g_live_sessions{0};

struct GpuXpbdSolverSession {
    SolverCommon common;
    std::unique_ptr<IGpuSolverBackend> backend;

    GpuXpbdSolverSession() noexcept {
        g_live_sessions.fetch_add(1, std::memory_order_relaxed);
    }
    ~GpuXpbdSolverSession() {
        backend.reset();
        g_live_sessions.fetch_sub(1, std::memory_order_relaxed);
    }
    GpuXpbdSolverSession(const GpuXpbdSolverSession&) = delete;
    GpuXpbdSolverSession& operator=(const GpuXpbdSolverSession&) = delete;
};

#define GPUXPBD_GUARD_BEGIN try {
#define GPUXPBD_GUARD_END_RET(fail_val)                                          \
    } catch (const std::bad_alloc&) {                                           \
        g_last_error = "Out of host memory (std::bad_alloc)";                   \
        return (fail_val);                                                      \
    } catch (const std::exception& e) {                                         \
        g_last_error = std::string("Unhandled C++ exception: ") + e.what();     \
        return (fail_val);                                                      \
    } catch (...) {                                                             \
        g_last_error = "Unknown C++ exception across C ABI";                    \
        return (fail_val);                                                      \
    }
#define GPUXPBD_GUARD_END_VOID                                                   \
    } catch (const std::exception& e) {                                         \
        g_last_error = std::string("Unhandled C++ exception: ") + e.what();     \
    } catch (...) {                                                             \
        g_last_error = "Unknown C++ exception across C ABI";                    \
    }

static bool query_cuda_info(
    char* out_name, int name_cap,
    int* out_major, int* out_minor, int* out_units,
    unsigned long long* out_vram_bytes, int* out_driver_version
) {
    if (!g_cuda.load(g_last_error)) return false;
    CUdevice dev = 0;
    if (!g_cuda.select_best_device(dev, g_last_error)) return false;

    if (out_name && name_cap > 0) {
        out_name[0] = '\0';
        g_cuda.cuDeviceGetName(out_name, name_cap, dev);
    }
    int maj = 0, min = 0, sms = 0, drv = 0;
    size_t mem = 0;
    g_cuda.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    g_cuda.cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    g_cuda.cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    g_cuda.cuDeviceTotalMem_v2(&mem, dev);
    g_cuda.cuDriverGetVersion(&drv);

    if (out_major) *out_major = maj;
    if (out_minor) *out_minor = min;
    if (out_units) *out_units = sms;
    if (out_vram_bytes) *out_vram_bytes = static_cast<unsigned long long>(mem);
    if (out_driver_version) *out_driver_version = drv;
    return true;
}

static bool query_vulkan_info(
    char* out_name, int name_cap,
    int* out_major, int* out_minor, int* out_units,
    unsigned long long* out_vram_bytes, int* out_driver_version
) {
    if (!g_vk.ensure_ready(g_last_error)) return false;
    if (out_name && name_cap > 0) {
        std::strncpy(out_name, g_vk.props.deviceName, static_cast<size_t>(name_cap - 1));
        out_name[name_cap - 1] = '\0';
    }
    int maj = static_cast<int>(VK_VER_MAJOR(g_vk.props.apiVersion));
    int min = static_cast<int>(VK_VER_MINOR(g_vk.props.apiVersion));
    if (out_major) *out_major = maj;
    if (out_minor) *out_minor = min;
    if (out_units) *out_units = 0; // Standard Vulkan 1.1 does not expose shader core count without vendor exts
    if (out_vram_bytes) *out_vram_bytes = static_cast<unsigned long long>(g_vk.total_vram_bytes);
    if (out_driver_version) {
        // Encode Vulkan API version (e.g. 1030 for Vulkan 1.3) in consistent decimal format
        *out_driver_version = maj * 1000 + min * 10;
    }
    return true;
}

static void* create_solver_with_backend(
    int num_render_verts,
    const float* rest_positions,
    int num_tris,
    const int* tri_indices,
    int num_sew_edges,
    const int* sew_edge_indices,
    const float* pin_weights,
    int num_garments,
    const int* render_garment_ids,
    const float* garment_densities,
    const float* garment_weld_tols,
    int num_coll_verts,
    const float* coll_verts_init,
    int num_coll_tris,
    const int* coll_tri_indices,
    int backend_pref
) {
    if (num_render_verts <= 0 || !rest_positions || num_tris <= 0 || !tri_indices) {
        g_last_error = "Invalid garment mesh topology (verts or triangles empty)";
        return nullptr;
    }

    auto sess = std::make_unique<GpuXpbdSolverSession>();
    SolverCommon& c = sess->common;

    PreparedClothTopology topo;
    if (!prepare_cloth_topology(
            num_render_verts, rest_positions,
            num_tris, tri_indices,
            num_sew_edges, sew_edge_indices,
            pin_weights,
            num_garments, render_garment_ids, garment_densities, garment_weld_tols,
            topo, g_last_error
        )) {
        return nullptr;
    }

    c.num_render_verts = num_render_verts;
    c.num_sim_verts = topo.num_sim_verts;
    c.num_sim_tris = topo.num_sim_tris;
    c.num_garments = topo.num_garments;
    c.num_cloth_components = topo.num_components;
    c.cloth_avg_edge = topo.cloth_avg_edge;
    c.cloth_max_tri_radius = topo.cloth_max_tri_radius;
    c.garment_avg_edge = topo.garment_avg_edge;
    c.host_last_max_stretch.assign(topo.num_garments, 1.0f);
    c.host_render_to_sim = std::move(topo.render_to_sim);
    c.stretch_set = std::move(topo.stretch_set);
    c.bend_set = std::move(topo.bend_set);
    c.sew_set = std::move(topo.sew_set);

    c.init_default_params();
    c.host_garments.resize(topo.num_garments);
    for (int g = 0; g < topo.num_garments; ++g) {
        c.host_garments[g] = params_to_garment_config(c.params, c.garment_avg_edge[g]);
    }

    PreparedColliderTopology coll_prep;
    bool has_coll = (num_coll_verts > 0 && num_coll_tris > 0 && coll_verts_init && coll_tri_indices);
    if (has_coll) {
        if (!prepare_collider_topology(num_coll_verts, coll_verts_init, num_coll_tris, coll_tri_indices, coll_prep, g_last_error)) {
            return nullptr;
        }
        c.num_coll_verts = num_coll_verts;
        c.num_coll_tris = num_coll_tris;
        c.num_weld_coll_verts = coll_prep.num_weld_verts;
        c.num_bvh_nodes = coll_prep.num_bvh_nodes;
        c.collider_open_edges = coll_prep.open_edges;
        c.collider_nonmanifold_edges = coll_prep.nonmanifold_edges;
        c.collider_max_edge = coll_prep.max_edge;
        c.collider_avg_edge = coll_prep.avg_edge;
        c.bvh_level_offsets = coll_prep.bvh.level_offsets;
    }

    const PreparedColliderTopology* coll_ptr = has_coll ? &coll_prep : nullptr;
    c.init_motion_tracking(topo, rest_positions, has_coll ? coll_verts_init : nullptr);

    auto try_init_backend = [&](std::unique_ptr<IGpuSolverBackend> cand) -> bool {
        if (!cand) return false;
        if (!cand->init(c, topo, coll_ptr, coll_verts_init, coll_tri_indices)) {
            return false;
        }
        sess->backend = std::move(cand);
        return true;
    };

    if (backend_pref == GPUXPBD_BACKEND_CUDA) {
        if (!try_init_backend(std::make_unique<CudaSolverBackend>())) return nullptr;
    } else if (backend_pref == GPUXPBD_BACKEND_VULKAN) {
        if (!try_init_backend(std::make_unique<VulkanSolverBackend>())) return nullptr;
    } else if (backend_pref == GPUXPBD_BACKEND_METAL) {
        if (!try_init_backend(std::unique_ptr<IGpuSolverBackend>(create_metal_backend()))) return nullptr;
    } else {
#if defined(__APPLE__)
        // macOS AUTO: 1. Native Apple Silicon Metal Fast Path -> 2. Vulkan Compute (MoltenVK)
        std::string mtl_err;
        if (!try_init_backend(std::unique_ptr<IGpuSolverBackend>(create_metal_backend()))) {
            mtl_err = g_last_error;
            if (!try_init_backend(std::make_unique<VulkanSolverBackend>())) {
                std::string vk_err = g_last_error;
                g_last_error = "AUTO backend init failed | Metal: " + mtl_err + " | Vulkan: " + vk_err;
                return nullptr;
            }
        }
#else
        // Windows / Linux AUTO: 1. CUDA Fast Path -> 2. Universal Vulkan Compute
        std::string cuda_err;
        if (!try_init_backend(std::make_unique<CudaSolverBackend>())) {
            cuda_err = g_last_error;
            if (!try_init_backend(std::make_unique<VulkanSolverBackend>())) {
                std::string vk_err = g_last_error;
                g_last_error = "AUTO backend init failed | CUDA: " + cuda_err + " | Vulkan: " + vk_err;
                return nullptr;
            }
        }
#endif
    }

    c.release_uploaded_rest_data();
    return sess.release();
}

// ---------------------------------------------------------------------------
// Exported C ABI (100% backward-compatible with v1.1-v1.7 + v1.7.1 hardening)
// ---------------------------------------------------------------------------

GPUXPBD_API int gpuxpbd_abi_version() {
    return GPUXPBD_ABI_VERSION;
}

GPUXPBD_API int gpuxpbd_sizeof_params() {
    return static_cast<int>(sizeof(GpuXpbdParams));
}

GPUXPBD_API int gpuxpbd_sizeof_stats() {
    return static_cast<int>(sizeof(GpuXpbdStats));
}

GPUXPBD_API int gpuxpbd_sizeof_garment_config() {
    return static_cast<int>(sizeof(GpuXpbdGarmentConfig));
}

GPUXPBD_API const char* gpuxpbd_get_last_error() {
    return g_last_error.c_str();
}

GPUXPBD_API int gpuxpbd_shutdown() {
    GPUXPBD_GUARD_BEGIN
    if (g_live_sessions.load(std::memory_order_acquire) > 0) {
        g_last_error = "Cannot shutdown native runtime while solver sessions are still active";
        return 0;
    }
    g_vk.shutdown();
    shutdown_metal_runtime();
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_query_backend_device(
    int backend_pref,
    int* out_resolved_backend,
    char* out_name,
    int name_cap,
    int* out_major,
    int* out_minor,
    int* out_sm_count,
    unsigned long long* out_vram_bytes,
    int* out_driver_version
) {
    GPUXPBD_GUARD_BEGIN
    if (backend_pref == GPUXPBD_BACKEND_CUDA) {
        if (!query_cuda_info(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) return 0;
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_CUDA;
        return 1;
    }
    if (backend_pref == GPUXPBD_BACKEND_VULKAN) {
        if (!query_vulkan_info(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) return 0;
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_VULKAN;
        return 1;
    }
    if (backend_pref == GPUXPBD_BACKEND_METAL) {
        if (!query_metal_device(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) return 0;
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_METAL;
        return 1;
    }

    // AUTO
#if defined(__APPLE__)
    if (query_metal_device(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) {
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_METAL;
        return 1;
    }
#else
    if (query_cuda_info(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) {
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_CUDA;
        return 1;
    }
#endif
    if (query_vulkan_info(out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version)) {
        if (out_resolved_backend) *out_resolved_backend = GPUXPBD_BACKEND_VULKAN;
        return 1;
    }
    return 0;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_query_device(
    char* out_name,
    int name_cap,
    int* out_major,
    int* out_minor,
    int* out_sm_count,
    unsigned long long* out_vram_bytes,
    int* out_driver_version
) {
    return gpuxpbd_query_backend_device(
        GPUXPBD_BACKEND_AUTO, nullptr,
        out_name, name_cap, out_major, out_minor, out_sm_count, out_vram_bytes, out_driver_version
    );
}

GPUXPBD_API void* gpuxpbd_create(
    int num_render_verts,
    const float* rest_positions,
    int num_tris,
    const int* tri_indices,
    int num_sew_edges,
    const int* sew_edge_indices,
    const float* pin_weights,
    float fabric_density_kg_m2,
    float weld_tolerance,
    int num_coll_verts,
    const float* coll_verts_init,
    int num_coll_tris,
    const int* coll_tri_indices
) {
    GPUXPBD_GUARD_BEGIN
    float densities[1] = { fabric_density_kg_m2 };
    float weld_tols[1] = { weld_tolerance };
    return create_solver_with_backend(
        num_render_verts, rest_positions,
        num_tris, tri_indices,
        num_sew_edges, sew_edge_indices,
        pin_weights,
        1, nullptr, densities, weld_tols,
        num_coll_verts, coll_verts_init,
        num_coll_tris, coll_tri_indices,
        GPUXPBD_BACKEND_AUTO
    );
    GPUXPBD_GUARD_END_RET(nullptr)
}

GPUXPBD_API void* gpuxpbd_create_multi(
    int num_render_verts,
    const float* rest_positions,
    int num_tris,
    const int* tri_indices,
    int num_sew_edges,
    const int* sew_edge_indices,
    const float* pin_weights,
    int num_garments,
    const int* render_garment_ids,
    const float* garment_densities,
    const float* garment_weld_tols,
    int num_coll_verts,
    const float* coll_verts_init,
    int num_coll_tris,
    const int* coll_tri_indices
) {
    GPUXPBD_GUARD_BEGIN
    return create_solver_with_backend(
        num_render_verts, rest_positions,
        num_tris, tri_indices,
        num_sew_edges, sew_edge_indices,
        pin_weights,
        num_garments, render_garment_ids, garment_densities, garment_weld_tols,
        num_coll_verts, coll_verts_init,
        num_coll_tris, coll_tri_indices,
        GPUXPBD_BACKEND_AUTO
    );
    GPUXPBD_GUARD_END_RET(nullptr)
}

GPUXPBD_API void* gpuxpbd_create_multi_ex(
    int num_render_verts,
    const float* rest_positions,
    int num_tris,
    const int* tri_indices,
    int num_sew_edges,
    const int* sew_edge_indices,
    const float* pin_weights,
    int num_garments,
    const int* render_garment_ids,
    const float* garment_densities,
    const float* garment_weld_tols,
    int num_coll_verts,
    const float* coll_verts_init,
    int num_coll_tris,
    const int* coll_tri_indices,
    int backend_pref
) {
    GPUXPBD_GUARD_BEGIN
    return create_solver_with_backend(
        num_render_verts, rest_positions,
        num_tris, tri_indices,
        num_sew_edges, sew_edge_indices,
        pin_weights,
        num_garments, render_garment_ids, garment_densities, garment_weld_tols,
        num_coll_verts, coll_verts_init,
        num_coll_tris, coll_tri_indices,
        backend_pref
    );
    GPUXPBD_GUARD_END_RET(nullptr)
}

GPUXPBD_API int gpuxpbd_get_solver_backend(void* handle) {
    if (!handle) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    return s->backend ? s->backend->backend_kind() : 0;
}

GPUXPBD_API void gpuxpbd_destroy(void* handle) {
    GPUXPBD_GUARD_BEGIN
    if (!handle) return;
    delete static_cast<GpuXpbdSolverSession*>(handle);
    GPUXPBD_GUARD_END_VOID
}

GPUXPBD_API int gpuxpbd_set_vertex_maps(
    void* handle,
    const float* stretch_comp_mult,
    const float* bend_comp_mult,
    const float* thickness_mult,
    const float* friction_mult
) {
    GPUXPBD_GUARD_BEGIN
    if (!handle) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend || s->common.num_render_verts <= 0 || s->common.num_sim_verts <= 0) return 0;

    std::vector<float> edge_stretch, hinge_bend, sim_stretch, sim_thick, sim_fric;
    s->common.reduce_vertex_maps(
        stretch_comp_mult, bend_comp_mult, thickness_mult, friction_mult,
        edge_stretch, hinge_bend, sim_stretch, sim_thick, sim_fric
    );
    return s->backend->upload_vertex_maps(s->common, edge_stretch, hinge_bend, sim_stretch, sim_thick, sim_fric) ? 1 : 0;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_set_params(void* handle, const GpuXpbdParams* params) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !params) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend) return 0;

    bool changed = (std::memcmp(&s->common.params, params, sizeof(GpuXpbdParams)) != 0);
    if (changed) {
        s->common.params = *params;
        s->backend->invalidate_schedule();
    }
    if (!s->common.using_explicit_garments && changed) {
        for (int g = 0; g < s->common.num_garments; ++g) {
            s->common.host_garments[g] = params_to_garment_config(*params, s->common.garment_avg_edge[g]);
        }
        if (!s->backend->upload_garment_configs(s->common, true)) return 0;
    }
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_set_garment_configs(
    void* handle,
    int num_garments,
    const GpuXpbdGarmentConfig* configs
) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !configs || num_garments <= 0) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend) return 0;
    if (num_garments != s->common.num_garments) {
        g_last_error = "num_garments mismatch in gpuxpbd_set_garment_configs";
        return 0;
    }

    std::vector<GpuXpbdGarmentConfig> next(num_garments);
    for (int g = 0; g < num_garments; ++g) {
        next[g] = configs[g];
        next[g].avg_edge_length = s->common.garment_avg_edge[g];
    }

    bool changed = (!s->common.using_explicit_garments) ||
                   (std::memcmp(s->common.host_garments.data(), next.data(), next.size() * sizeof(GpuXpbdGarmentConfig)) != 0);
    s->common.using_explicit_garments = true;
    if (changed) {
        s->common.host_garments = std::move(next);
        if (!s->backend->upload_garment_configs(s->common, true)) return 0;
    }
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_get_stats(void* handle, GpuXpbdStats* out_stats) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !out_stats) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    const SolverCommon& c = s->common;
    out_stats->num_render_verts = c.num_render_verts;
    out_stats->num_sim_verts = c.num_sim_verts;
    out_stats->num_sim_tris = c.num_sim_tris;
    out_stats->num_stretch_constraints = c.stretch_set.total_count();
    out_stats->num_bend_constraints = c.bend_set.total_count();
    out_stats->num_sew_constraints = c.sew_set.total_count();
    out_stats->num_stretch_colors = c.stretch_set.num_gs_colors();
    out_stats->num_bend_colors = c.bend_set.num_gs_colors();
    out_stats->num_collider_verts = c.num_coll_verts;
    out_stats->num_collider_tris = c.num_coll_tris;
    out_stats->using_native_cubin = s->backend ? s->backend->shader_code_tag() : 0;
    out_stats->last_step_ms = c.last_step_ms;
    out_stats->collider_welded_verts = c.num_weld_coll_verts;
    out_stats->collider_open_edges = c.collider_open_edges;
    out_stats->collider_nonmanifold_edges = c.collider_nonmanifold_edges;
    out_stats->collider_max_edge = c.collider_max_edge;
    out_stats->cloth_avg_edge = c.cloth_avg_edge;
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_get_garment_max_stretch(void* handle, int num_garments, float* out_ratios) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !out_ratios || num_garments <= 0) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    int n = std::min(num_garments, s->common.num_garments);
    for (int g = 0; g < n; ++g) {
        out_ratios[g] = s->common.host_last_max_stretch[g];
    }
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_set_pin_weights(void* handle, const float* render_pin_weights) {
    GPUXPBD_GUARD_BEGIN
    if (!handle) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend || s->common.num_render_verts <= 0 || s->common.num_sim_verts <= 0) return 0;

    std::vector<float> sim_pin;
    s->common.reduce_pin_weights(render_pin_weights, sim_pin);
    s->common.rebuild_pin_tracking(sim_pin, nullptr);
    return s->backend->upload_pin_weights(s->common, sim_pin) ? 1 : 0;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_get_vertex_stretch_ratios(void* handle, int num_render_verts, float* out_ratios) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !out_ratios || num_render_verts <= 0) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend || num_render_verts < s->common.num_render_verts) {
        g_last_error = "Invalid buffer size in gpuxpbd_get_vertex_stretch_ratios";
        return 0;
    }
    return s->backend->read_vertex_stretch_ratios(s->common, out_ratios) ? 1 : 0;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_reset_state(
    void* handle,
    const float* initial_render_positions,
    const float* initial_collider_positions
) {
    GPUXPBD_GUARD_BEGIN
    if (!handle) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    if (!s->backend) return 0;
    if (!s->backend->reset_state(s->common, initial_render_positions, initial_collider_positions)) return 0;
    s->common.reset_motion_tracking(initial_render_positions, initial_collider_positions);
    return 1;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API int gpuxpbd_step_frame(
    void* handle,
    const float* render_pin_target_curr,
    const float* collider_verts_curr,
    float* out_render_positions
) {
    GPUXPBD_GUARD_BEGIN
    if (!handle || !out_render_positions) return 0;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    return (s->backend && s->backend->step_frame(s->common, render_pin_target_curr, collider_verts_curr, out_render_positions)) ? 1 : 0;
    GPUXPBD_GUARD_END_RET(0)
}

GPUXPBD_API float* gpuxpbd_get_mapped_output_ptr(void* handle) {
    GPUXPBD_GUARD_BEGIN
    if (!handle) return nullptr;
    auto* s = static_cast<GpuXpbdSolverSession*>(handle);
    return s->backend ? s->backend->mapped_render_output_ptr() : nullptr;
    GPUXPBD_GUARD_END_RET(nullptr)
}
