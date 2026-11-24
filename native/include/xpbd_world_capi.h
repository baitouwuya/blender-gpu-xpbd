// SPDX-License-Identifier: GPL-2.0-or-later
// Unified XPBD Multi-Physics Engine (v1.0) — Public C ABI Header
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifndef XPBD_WORLD_API
#if defined(_WIN32)
#if defined(XPBD_WORLD_BUILD_DLL)
#define XPBD_WORLD_API __declspec(dllexport)
#else
#define XPBD_WORLD_API __declspec(dllimport)
#endif
#else
#define XPBD_WORLD_API __attribute__((visibility("default")))
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define XPBD_WORLD_ABI_VERSION 10000u

typedef uint64_t XpbdWorldHandle;
typedef uint32_t XpbdEntityId;
typedef uint32_t XpbdMappingToken;

typedef enum XpbdStatus {
    XPBD_STATUS_OK = 0,
    XPBD_STATUS_INVALID_ARGUMENT = -1,
    XPBD_STATUS_INVALID_HANDLE = -2,
    XPBD_STATUS_UNSUPPORTED_BACKEND = -3,
    XPBD_STATUS_BACKEND_FAILURE = -4,
    XPBD_STATUS_CAPACITY_FAILURE = -5,
    XPBD_STATUS_BUFFER_MAPPED = -6,
} XpbdStatus;

typedef enum XpbdBackendKind {
    XPBD_BACKEND_AUTO = 0,
    XPBD_BACKEND_METAL = 1,
    XPBD_BACKEND_CUDA = 2,
    XPBD_BACKEND_VULKAN = 3,
} XpbdBackendKind;

typedef enum XpbdEntityKind {
    XPBD_ENTITY_CLOTH = 1,
    XPBD_ENTITY_HAIR = 2,
    XPBD_ENTITY_FLUID_DOMAIN = 3,
    XPBD_ENTITY_RIGID_BODY = 4,
    XPBD_ENTITY_COLLIDER = 5,
    // Reserved Phase 3+ entity kinds (zero-ABI-break expansion slots)
    XPBD_ENTITY_SOFT_BODY = 100,
    XPBD_ENTITY_RIGID_JOINT = 101,
    XPBD_ENTITY_GRANULAR = 102,
} XpbdEntityKind;

typedef enum XpbdBufferSemantic {
    XPBD_BUFFER_POS = 1,
    XPBD_BUFFER_PREV_POS = 2,
    XPBD_BUFFER_PRED_POS = 3,
    XPBD_BUFFER_VEL = 4,
    XPBD_BUFFER_EXT_FORCE = 5,
    XPBD_BUFFER_META = 6,
    XPBD_BUFFER_LAMBDA_DENSITY = 7,
    XPBD_BUFFER_PIN_TARGET = 8,
    XPBD_BUFFER_RIGID_STATE = 9,
} XpbdBufferSemantic;

typedef enum XpbdForceFieldType {
    XPBD_FORCE_GRAVITY = 1,
    XPBD_FORCE_DIRECTIONAL = 2,
    XPBD_FORCE_POINT = 3,
    XPBD_FORCE_VORTEX = 4,
    XPBD_FORCE_HARMONIC = 5,
    XPBD_FORCE_TURBULENCE = 6,
} XpbdForceFieldType;

typedef enum XpbdColliderType {
    XPBD_COLLIDER_MESH = 1,
    XPBD_COLLIDER_SPHERE = 2,
    XPBD_COLLIDER_BOX = 3,
    XPBD_COLLIDER_CAPSULE = 4,
} XpbdColliderType;

// Phase / particle flags (stored in ParticlePool.meta.z / meta.w)
enum {
    XPBD_PHASE_CLOTH = 1u << 0,
    XPBD_PHASE_HAIR = 1u << 1,
    XPBD_PHASE_FLUID = 1u << 2,
    XPBD_PHASE_SOFT_BODY = 1u << 3,
    XPBD_PHASE_GRANULAR = 1u << 4,
    XPBD_PARTICLE_ACTIVE = 1u << 8,
    XPBD_PARTICLE_PINNED = 1u << 9,
};

// Rigid body flags
enum {
    XPBD_RIGID_FLAG_DYNAMIC = 0u,
    XPBD_RIGID_FLAG_KINEMATIC = 1u << 0,
};

// Step flags
enum {
    XPBD_STEP_FLAG_NONE = 0u,
    XPBD_STEP_FLAG_PROBE_OVERRIDE = 1u << 0,
};

typedef struct XpbdWorldDesc {
    uint32_t abi_version;
    uint32_t struct_size;
    XpbdBackendKind backend;
    uint32_t flags;
    uint32_t initial_particle_capacity;
    uint32_t initial_rigid_capacity;
    uint32_t initial_constraint_capacity;
    uint32_t reserved0;
    float gravity[3];
    float fixed_dt;
} XpbdWorldDesc;

typedef struct XpbdClothDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t vertex_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    const float* inverse_masses;
} XpbdClothDesc;

typedef struct XpbdHairDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t point_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    const float* inverse_masses;
} XpbdHairDesc;

typedef struct XpbdFluidDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t particle_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    float particle_radius;
    float rest_density;
} XpbdFluidDesc;

typedef struct XpbdRigidBodyDesc {
    uint32_t struct_size;
    uint32_t flags;
    float position[3];
    float orientation_xyzw[4];
    float linear_velocity[3];
    float angular_velocity[3];
    float inverse_mass;
    float inverse_inertia_body[9];
} XpbdRigidBodyDesc;

typedef struct XpbdColliderDesc {
    uint32_t struct_size;
    XpbdColliderType type;
    uint32_t flags;
    uint32_t vertex_count;
    const float* vertices_xyz;
    float position[3];
    float radius;
} XpbdColliderDesc;

typedef struct XpbdForceField {
    uint32_t struct_size;
    XpbdForceFieldType type;
    uint32_t flags;
    float position[3];
    float direction[3];
    float strength;
    float radius;
    float frequency;
    float phase;
} XpbdForceField;

typedef struct XpbdCouplingConfig {
    uint32_t struct_size;
    uint32_t flags;
    float compliance;
    float damping;
    float max_position_correction;
    float wetness_mass_gain;
} XpbdCouplingConfig;

typedef struct XpbdStepParams {
    uint32_t struct_size;
    uint32_t flags;
    float dt;
    uint32_t substeps;
    uint32_t solver_iterations;
} XpbdStepParams;

typedef struct XpbdStepStats {
    uint32_t struct_size;
    XpbdBackendKind backend;
    uint32_t frame_index;
    uint32_t substeps;
    uint32_t particle_count;
    uint32_t rigid_body_count;
    uint32_t hot_kernel_override_active;
    float max_position_delta;
    float rigid_accumulator[6];
} XpbdStepStats;

typedef struct XpbdMappedView {
    void* data;
    size_t byte_size;
    uint32_t stride;
    XpbdEntityId entity_id;
    XpbdBufferSemantic semantic;
    XpbdMappingToken token;
} XpbdMappedView;

typedef struct XpbdWorldInfo {
    uint32_t struct_size;
    XpbdBackendKind backend;
    uint32_t particle_count;
    uint32_t particle_capacity;
    uint32_t rigid_body_count;
    uint32_t rigid_body_capacity;
    uint32_t constraint_capacity;
    uint32_t active_mappings;
    uint32_t hot_kernel_override_active;
    uint32_t binary_archive_hit;
    uint32_t binary_archive_bypassed;
    uint32_t uma_zero_copy;
    uint64_t shader_content_hash;
    char device_name[128];
    char archive_path[256];
} XpbdWorldInfo;

// 1. World lifecycle & diagnostics
XPBD_WORLD_API XpbdWorldHandle xpbd_world_create(const XpbdWorldDesc* desc);
XPBD_WORLD_API void            xpbd_world_destroy(XpbdWorldHandle world);
XPBD_WORLD_API uint32_t        xpbd_world_abi_version(void);
XPBD_WORLD_API const char*     xpbd_world_last_error(void);
XPBD_WORLD_API XpbdStatus      xpbd_world_get_info(XpbdWorldHandle world, XpbdWorldInfo* out_info);

// 2. Entity registration (stable uint32 handles, dynamic growth)
XPBD_WORLD_API XpbdEntityId xpbd_add_cloth(XpbdWorldHandle world, const XpbdClothDesc* desc);
XPBD_WORLD_API XpbdEntityId xpbd_add_hair(XpbdWorldHandle world, const XpbdHairDesc* desc);
XPBD_WORLD_API XpbdEntityId xpbd_add_fluid_domain(XpbdWorldHandle world, const XpbdFluidDesc* desc);
XPBD_WORLD_API XpbdEntityId xpbd_add_rigid_body(XpbdWorldHandle world, const XpbdRigidBodyDesc* desc);
XPBD_WORLD_API XpbdEntityId xpbd_add_collider(XpbdWorldHandle world, const XpbdColliderDesc* desc);
XPBD_WORLD_API XpbdStatus   xpbd_remove_entity(XpbdWorldHandle world, XpbdEntityId id);

// 3. Per-frame updates & unified substep execution
XPBD_WORLD_API XpbdStatus xpbd_update_collider_mesh(XpbdWorldHandle world, XpbdEntityId id, const float* verts, uint32_t count);
XPBD_WORLD_API XpbdStatus xpbd_update_pins(XpbdWorldHandle world, XpbdEntityId id, const float* targets, uint32_t count);
XPBD_WORLD_API XpbdStatus xpbd_set_force_fields(XpbdWorldHandle world, const XpbdForceField* fields, uint32_t count);
XPBD_WORLD_API XpbdStatus xpbd_set_coupling_matrix(XpbdWorldHandle world, const XpbdCouplingConfig* cfg);
XPBD_WORLD_API XpbdStatus xpbd_world_step(XpbdWorldHandle world, const XpbdStepParams* step, XpbdStepStats* out_stats);

// 4. Zero-copy / staging mapped views (with lifetime guard)
XPBD_WORLD_API XpbdStatus xpbd_map_entity_buffer(XpbdWorldHandle world, XpbdEntityId id, XpbdBufferSemantic semantic, XpbdMappedView* out_view);
XPBD_WORLD_API void       xpbd_unmap_entity_buffer(XpbdWorldHandle world, XpbdMappedView* view);

#ifdef __cplusplus
}

#include <cstddef>
#include <type_traits>

static_assert(sizeof(XpbdWorldHandle) == 8);
static_assert(sizeof(XpbdEntityId) == 4);
static_assert(sizeof(XpbdMappingToken) == 4);
static_assert(sizeof(void*) == 8);

static_assert(std::is_standard_layout_v<XpbdWorldDesc>);
static_assert(std::is_standard_layout_v<XpbdClothDesc>);
static_assert(std::is_standard_layout_v<XpbdHairDesc>);
static_assert(std::is_standard_layout_v<XpbdFluidDesc>);
static_assert(std::is_standard_layout_v<XpbdRigidBodyDesc>);
static_assert(std::is_standard_layout_v<XpbdColliderDesc>);
static_assert(std::is_standard_layout_v<XpbdForceField>);
static_assert(std::is_standard_layout_v<XpbdCouplingConfig>);
static_assert(std::is_standard_layout_v<XpbdStepParams>);
static_assert(std::is_standard_layout_v<XpbdStepStats>);
static_assert(std::is_standard_layout_v<XpbdMappedView>);
static_assert(std::is_standard_layout_v<XpbdWorldInfo>);

static_assert(sizeof(XpbdWorldDesc) == 48);
static_assert(sizeof(XpbdClothDesc) == 40);
static_assert(sizeof(XpbdHairDesc) == 40);
static_assert(sizeof(XpbdFluidDesc) == 40);
static_assert(sizeof(XpbdRigidBodyDesc) == 100);
static_assert(sizeof(XpbdColliderDesc) == 40);
static_assert(sizeof(XpbdForceField) == 52);
static_assert(sizeof(XpbdCouplingConfig) == 24);
static_assert(sizeof(XpbdStepParams) == 20);
static_assert(sizeof(XpbdStepStats) == 56);
static_assert(sizeof(XpbdMappedView) == 32);
static_assert(sizeof(XpbdWorldInfo) == 440);
#endif
