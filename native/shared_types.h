// SPDX-License-Identifier: GPL-2.0-or-later
// Shared ABI, Per-Garment Material & Type-Safe Kernel Argument Definitions
// Included by both C++20 Host (solver_host.cpp) and NVRTC Device (kernels.cu).

#pragma once

constexpr int GPUXPBD_ABI_VERSION = 102;
constexpr int GPUXPBD_MAX_EFFECTORS = 16;
constexpr int GPUXPBD_SH_TABLE_SIZE = 262144;
constexpr int GPUXPBD_SH_TABLE_MASK = 262143;
constexpr int GPUXPBD_SH_MAX_TABLE_SIZE = 1048576;
constexpr int GPUXPBD_SH_MAX_CELL_TRIS = 256;
constexpr float GPUXPBD_FP_SCALE = 1048576.0f;
constexpr float GPUXPBD_INV_FP_SCALE = 1.0f / 1048576.0f;

#ifndef __CUDACC_RTC__
constexpr int choose_sh_table_size(int num_sim_tris) {
    if (num_sim_tris > 786432) return 1048576; // 2^20 buckets for >786k tris (500k..1M+ verts)
    if (num_sim_tris > 262144) return 524288;  // 2^19 buckets for >262k tris (130k..400k verts)
    return 262144;                             // 2^18 buckets default
}
#endif

// Multi-backend selector (kept plain int in C ABI for ctypes / FFI portability)
enum GpuXpbdBackendKind : int {
    GPUXPBD_BACKEND_AUTO = 0,   // Prefer CUDA -> Vulkan -> Metal (macOS)
    GPUXPBD_BACKEND_CUDA = 1,   // NVIDIA CUDA Driver API (SASS CUBIN / PTX + CUgraphExec)
    GPUXPBD_BACKEND_VULKAN = 2, // Universal Vulkan 1.1+ Compute (SPIR-V + VkCommandBuffer, MoltenVK-ready)
    GPUXPBD_BACKEND_METAL = 3,  // macOS Apple Silicon Native Metal slot (reserved)
};

#ifdef __CUDACC_RTC__
#define GPUXPBD_PTR(T) T*
#define GPUXPBD_CPTR(T) const T* __restrict__
#else
#define GPUXPBD_PTR(T) unsigned long long
#define GPUXPBD_CPTR(T) unsigned long long
#endif

extern "C" {

// Preserves 100% binary C ABI compatibility with v1.1.0 - v1.5.0 callers
struct GpuXpbdParams {
    int substeps;
    int constraint_iters;
    float frame_dt;

    // Fabric physical compliance (m/N) & garment shaping
    float stretch_compliance;
    float bend_compliance;
    float sew_compliance;
    float pin_compliance;
    float shrink_factor;
    float sew_rest_scale;
    float sor_omega;
    int hard_pin_mode;

    // Long-Range Attachment (LRA) anti-super-stretching
    int enable_tether;
    float tether_max_scale;
    float tether_stiffness;

    // Dynamics & Aerodynamics
    float gravity[3];
    float damping;
    float max_speed;
    float sleep_threshold;
    int enable_wind;
    float wind_vel[3];
    float air_drag;
    float air_lift;

    // Self-Collision (Spatial Hash)
    int enable_self_collision;
    int self_collision_interval;
    float cloth_thickness;
    float self_friction;

    // Body & Ground Collision (BVH)
    int enable_body_collision;
    float collision_margin;
    float body_friction;
    int enable_ground;
    float ground_z;
    float ground_friction;

    // XPBD Constraint-Space Rayleigh Damping & Pressure / Volume Preservation (v0.2.3)
    float constraint_damping;
    int enable_pressure;
    float pressure;
    float volume_scale;
    float volume_compliance;
    int pad_params0;
};

// Preserves 100% binary C ABI compatibility with v1.1.0 - v1.5.0 callers
struct GpuXpbdStats {
    int num_render_verts;
    int num_sim_verts;
    int num_sim_tris;
    int num_stretch_constraints;
    int num_bend_constraints;
    int num_sew_constraints;
    int num_stretch_colors;
    int num_bend_colors;
    int num_collider_verts;
    int num_collider_tris;
    int using_native_cubin;
    float last_step_ms;
    int collider_welded_verts;
    int collider_open_edges;
    int collider_nonmanifold_edges;
    float collider_max_edge;
    float cloth_avg_edge;
};

// First-class per-garment physical material & collision profile for order-independent co-simulation
struct GpuXpbdGarmentConfig {
    float stretch_compliance;
    float bend_compliance;
    float sew_compliance;
    float pin_compliance;
    float shrink_factor;
    float sew_rest_scale;
    float sor_omega;
    int hard_pin_mode;

    int enable_tether;
    float tether_max_scale;
    float tether_stiffness;
    float avg_edge_length;

    float gravity[3];
    float damping;
    float max_speed;
    float sleep_threshold;
    int enable_wind;
    float wind_vel[3];
    float air_drag;
    float air_lift;

    int enable_self_collision;
    int collide_other_garments;
    float cloth_thickness;
    float self_friction;

    int enable_body_collision;
    float collision_margin;
    float body_friction;
    int enable_ground;
    float ground_z;
    float ground_friction;

    float constraint_damping;
    int enable_pressure;
    float pressure;
    float volume_scale;
    float volume_compliance;
    float rest_volume;
};

enum GpuXpbdEffectorKind : int {
    GPUXPBD_EFF_NONE       = 0,
    GPUXPBD_EFF_WIND       = 1,
    GPUXPBD_EFF_FORCE      = 2,
    GPUXPBD_EFF_VORTEX     = 3,
    GPUXPBD_EFF_TURBULENCE = 4,
    GPUXPBD_EFF_HARMONIC   = 5,
};

// 16 scalar 4-byte fields (64 bytes, 16-byte aligned) for GPU spatial force fields
struct GpuXpbdForceEffector {
    int kind;
    unsigned int garment_mask;
    float strength;
    float flow;

    float pos[3];
    float size;

    float dir[3];
    float noise;

    float min_dist;
    float max_dist;
    float falloff_exp;
    float phase;
};

} // extern "C"

// ---------------------------------------------------------------------------
// Type-Safe Host <-> Device Kernel Launch Parameter Structs
// (8-byte pointers grouped first so layout is identical on MSVC & NVRTC)
// ---------------------------------------------------------------------------

struct AeroKernelArgs {
    GPUXPBD_CPTR(int) sim_tris;
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) pos;
    GPUXPBD_CPTR(float) vel;
    GPUXPBD_PTR(float) ext_force;
    int num_tris;
    int pad0;
};

struct PredictKernelArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass;
    GPUXPBD_CPTR(float) pin_weight;
    GPUXPBD_CPTR(float) pin_prev;
    GPUXPBD_CPTR(float) pin_curr;
    GPUXPBD_CPTR(GpuXpbdForceEffector) effectors;
    GPUXPBD_CPTR(unsigned int) garment_eff_mask;
    GPUXPBD_PTR(float) ext_force;
    GPUXPBD_PTR(float) pos;
    GPUXPBD_PTR(float) prev_pos;
    GPUXPBD_PTR(float) vel;
    GPUXPBD_PTR(float) vel_pred;
    GPUXPBD_PTR(float) inv_mass_eff;
    GPUXPBD_PTR(float) sc_pushed;
    int num_verts;
    float dt;
    float alpha;
    int num_effectors;
};

// constraint_kind: 0 = stretch, 1 = sewing, 2 = post-SC tensile-only
struct DistanceSolveArgs {
    GPUXPBD_CPTR(int) pairs;
    GPUXPBD_CPTR(float) rest_lengths;
    GPUXPBD_CPTR(float) comp_mult;
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_PTR(float) lambdas;
    GPUXPBD_PTR(float) pos;
    GPUXPBD_PTR(float) jacobi_delta;
    GPUXPBD_PTR(int) jacobi_counts;
    int offset;
    int count;
    int is_first_iter;
    int constraint_kind;
    float inv_dt2;
    float sew_scale_override; // >= 0 overrides sew_rest_scale during pre-roll
};

struct DihedralBendArgs {
    GPUXPBD_CPTR(int) quads;       // 4 * C: (i0, i1, i2, i3)
    GPUXPBD_CPTR(float) rest_info; // 2 * C: (theta0, h_hinge)
    GPUXPBD_CPTR(float) comp_mult; // C
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_PTR(float) pos;
    GPUXPBD_PTR(float) lambdas;
    GPUXPBD_PTR(int) bend_accum_xyz;
    GPUXPBD_PTR(int) bend_accum_cnt;
    int offset;
    int count;
    int is_first_iter;
    float inv_dt2;
};

struct PinTetherArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) stretch_vert_mult;
    GPUXPBD_CPTR(float) pin_weight;
    GPUXPBD_CPTR(float) pin_prev;
    GPUXPBD_CPTR(float) pin_curr;
    GPUXPBD_CPTR(int) tether_anchor;
    GPUXPBD_CPTR(float) tether_dist;
    GPUXPBD_PTR(float) pin_lambdas;
    GPUXPBD_PTR(float) pos;
    int num_verts;
    int is_first_iter;
    float alpha;
    float inv_dt2;
};

struct SelfCollisionArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(int) comp_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(int) edge_pairs;
    GPUXPBD_CPTR(int) sim_tris;
    GPUXPBD_CPTR(float) pos;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_CPTR(int) sc_nbr_offsets;
    GPUXPBD_CPTR(int) sc_nbr_ids;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) thick_mult;
    GPUXPBD_CPTR(float) fric_mult;
    GPUXPBD_CPTR(int) cell_starts;
    GPUXPBD_CPTR(int) cell_counts;
    GPUXPBD_CPTR(unsigned int) cell_garment_mask;
    GPUXPBD_CPTR(int) sorted_tri_ids;
    GPUXPBD_PTR(int) sc_accum_xyz;
    GPUXPBD_PTR(int) sc_accum_cnt;
    int num_items;
    int inter_only;
    int sh_table_mask;
    float inter_min_diameter;
    float max_eff_diam;
    float inv_cell_size;
    float query_reach;
    int pad0;
};

struct BodyDetectArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) thick_mult;
    GPUXPBD_CPTR(float) pos;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_CPTR(int) component_id;
    GPUXPBD_CPTR(int) cloth_side;
    GPUXPBD_CPTR(int) component_votes;
    GPUXPBD_CPTR(float) rest_clearance;
    GPUXPBD_CPTR(int) coll_tris;
    GPUXPBD_CPTR(int) coll_raw_to_weld;
    GPUXPBD_CPTR(int) coll_tri_adj;
    GPUXPBD_CPTR(int) coll_tri_open_mask;
    GPUXPBD_CPTR(float) coll_pos_prev_sub;
    GPUXPBD_CPTR(float) coll_pos;
    GPUXPBD_CPTR(float) coll_vel;
    GPUXPBD_CPTR(float) coll_tri_normals;
    GPUXPBD_CPTR(float) coll_weld_normals;
    GPUXPBD_CPTR(float) bvh_min;
    GPUXPBD_CPTR(float) bvh_max;
    GPUXPBD_CPTR(int) bvh_left;
    GPUXPBD_CPTR(int) bvh_right;
    GPUXPBD_CPTR(int) bvh_tri;
    GPUXPBD_CPTR(float) coll_tri_mat;
    GPUXPBD_PTR(int) contact_active;
    GPUXPBD_PTR(float) contact_point;
    GPUXPBD_PTR(float) contact_normal;
    GPUXPBD_PTR(float) contact_vel;
    GPUXPBD_PTR(float) contact_pushed;
    int num_verts;
    int has_collider_bvh;
    int rc_slots;
    float dt;
    float cloth_avg_edge;
    float max_coll_margin;
    int num_coll_comps;
    int num_solid_comps;
};

struct VolAccumArgs {
    GPUXPBD_CPTR(int) sim_tris;
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(int) garment_ref_vert;
    GPUXPBD_CPTR(float) pos;
    GPUXPBD_PTR(int) vol_grad_fp;
    GPUXPBD_PTR(int) vol_accum_fp;
    int num_tris;
    int pad_va0;
};

struct VolDenomArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) garment_denom_ref;
    GPUXPBD_CPTR(int) vol_grad_fp;
    GPUXPBD_PTR(int) vol_accum_fp;
    int num_verts;
    int pad_vd0;
};

struct VolApplyArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) garment_denom_ref;
    GPUXPBD_CPTR(int) vol_accum_fp;
    GPUXPBD_PTR(int) vol_grad_fp;
    GPUXPBD_PTR(float) pos;
    int num_verts;
    float inv_dt2;
};

struct BodySolveArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) inv_mass_eff;
    GPUXPBD_CPTR(float) thick_mult;
    GPUXPBD_CPTR(float) fric_mult;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_CPTR(int) contact_active;
    GPUXPBD_CPTR(float) contact_point;
    GPUXPBD_CPTR(float) contact_normal;
    GPUXPBD_CPTR(float) contact_vel;
    GPUXPBD_PTR(float) contact_pushed;
    GPUXPBD_PTR(float) pos;
    int num_verts;
    float dt;
    float max_push_iter;
    int pad0;
};

struct VelocityUpdateArgs {
    GPUXPBD_CPTR(int) garment_id;
    GPUXPBD_CPTR(GpuXpbdGarmentConfig) garments;
    GPUXPBD_CPTR(float) thick_mult;
    GPUXPBD_CPTR(float) fric_mult;
    GPUXPBD_CPTR(float) pos;
    GPUXPBD_CPTR(float) prev_pos;
    GPUXPBD_CPTR(float) vel_pred;
    GPUXPBD_CPTR(int) contact_active;
    GPUXPBD_CPTR(float) contact_point;
    GPUXPBD_CPTR(float) contact_normal;
    GPUXPBD_CPTR(float) contact_vel;
    GPUXPBD_CPTR(float) contact_pushed;
    GPUXPBD_CPTR(float) sc_normal;
    GPUXPBD_CPTR(float) sc_pushed;
    GPUXPBD_PTR(float) vel;
    int num_verts;
    float dt;
    float inv_dt;
    float cloth_avg_edge;
};

static_assert(sizeof(unsigned long long) == 8, "64-bit target required");
