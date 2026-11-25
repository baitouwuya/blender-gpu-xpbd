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
    XPBD_BUFFER_RENDER_POS = 10,
    XPBD_BUFFER_RESIDUAL_ERROR = 11,
    XPBD_BUFFER_ACTIVE = 12,
    XPBD_BUFFER_WETNESS = 13,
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

typedef enum XpbdRigidShapeType {
    XPBD_RIGID_SHAPE_SPHERE = 0,
    XPBD_RIGID_SHAPE_MESH = 1,
} XpbdRigidShapeType;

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

// Force-field flags carry the entity phase mask without changing the v1.0
// descriptor size. Zero means all particle phases.
enum {
    XPBD_FORCE_MASK_CLOTH = XPBD_PHASE_CLOTH,
    XPBD_FORCE_MASK_HAIR = XPBD_PHASE_HAIR,
    XPBD_FORCE_MASK_FLUID = XPBD_PHASE_FLUID,
    XPBD_FORCE_MASK_RIGID = 1u << 5,
    XPBD_FORCE_MASK_ALL = 0xFFFFFFFFu,
};

enum {
    XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION = 1u << 0,
    XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION = 1u << 1,
    XPBD_CLOTH_FLAG_ENABLE_GROUND = 1u << 2,
    XPBD_CLOTH_FLAG_ENABLE_PRESSURE = 1u << 3,
    XPBD_CLOTH_FLAG_ENABLE_TETHER = 1u << 4,
    XPBD_CLOTH_FLAG_HARD_PINS = 1u << 5,
};

enum {
    XPBD_HAIR_FLAG_ENABLE_SELF_COLLISION = 1u << 0,
    XPBD_HAIR_FLAG_ENABLE_BODY_COLLISION = 1u << 1,
    XPBD_HAIR_FLAG_ENABLE_GROUND = 1u << 2,
    XPBD_HAIR_FLAG_ENABLE_TETHER = 1u << 3,
};

enum {
    XPBD_COLLIDER_FLAG_STATIC = 1u << 0,
    XPBD_COLLIDER_FLAG_RIGID = 1u << 1,
    XPBD_COLLIDER_FLAG_THIN_SHELL = 1u << 2,
};

// Rigid body flags
enum {
    XPBD_RIGID_FLAG_DYNAMIC = 0u,
    XPBD_RIGID_FLAG_KINEMATIC = 1u << 0,
};

// Phase 2A coupling pair switches. A zero flags value keeps coupling disabled.
enum {
    XPBD_COUPLING_ENABLE_FLUID_CLOTH = 1u << 0,
    XPBD_COUPLING_ENABLE_FLUID_HAIR = 1u << 1,
    XPBD_COUPLING_ENABLE_CLOTH_RIGID = 1u << 2,
    XPBD_COUPLING_ENABLE_HAIR_RIGID = 1u << 3,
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

    // Optional Phase 1A extension. The first 40 bytes remain the Phase 0
    // descriptor; callers may pass the legacy struct_size and omit everything
    // below. positions_xyz is the render/rest vertex stream when topology is
    // supplied, and the topology preprocessor creates the welded sim stream.
    uint32_t render_vertex_count;
    uint32_t triangle_count;
    const uint32_t* triangle_indices;
    uint32_t sewing_edge_count;
    const uint32_t* sewing_edge_indices;
    const float* pin_weights;
    const float* stretch_weights;
    const float* bend_weights;
    const float* friction_weights;
    const float* thickness_weights;
    const float* mass_weights;
    const float* shrink_weights;
    float weld_tolerance;
    float stretch_compliance;
    float bend_compliance;
    float sew_compliance;
    float pin_compliance;
    float constraint_damping;
    float thickness;
    float friction;
    float tether_max_scale;
    float tether_stiffness;
    float volume_compliance;
    float volume_scale;
    float pressure;
    float air_drag;
    float air_lift;
} XpbdClothDesc;

typedef struct XpbdHairDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t point_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    const float* inverse_masses;

    // Optional Phase 1A extension. Hair segments are encoded as (i0, i1, i1)
    // records for the shared topology preparer; if omitted, points are joined
    // sequentially in one strand.
    uint32_t strand_count;
    const uint32_t* strand_offsets;
    uint32_t segment_count;
    const uint32_t* segment_indices;
    const float* radii;
    const float* pin_weights;
    float root_stiffness;
    float shape_retention;
    float tip_taper;
    float self_collision_radius;
    float friction;
    float thickness;
    float constraint_damping;
    float tether_max_scale;
    float tether_stiffness;
    float air_drag;
    float air_lift;
} XpbdHairDesc;

typedef struct XpbdFluidEmitterSample {
    float position[3];
    float velocity[3];
    int32_t frame_start;
    int32_t frame_end;
} XpbdFluidEmitterSample;

typedef struct XpbdFluidOutflow {
    float center[3];
    float inverse_basis[9];
    int32_t frame_start;
    int32_t frame_end;
} XpbdFluidOutflow;

typedef struct XpbdFluidDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t particle_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    float particle_radius;
    float rest_density;
    // Optional Phase 1B extension. The 40-byte base remains valid.
    float compliance;
    float viscosity;
    float vorticity;
    float pair_separation;
    float xsph_blend;
    float surface_tension;
    float obstacle_margin;
    float obstacle_friction;
    float domain_lower[3];
    float domain_upper[3];
    float initial_velocity[3];
    uint32_t emitter_count;
    const XpbdFluidEmitterSample* emitters;
    uint32_t outflow_count;
    const XpbdFluidOutflow* outflows;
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
    // Optional Phase 1B extension. The 100-byte base remains valid.
    XpbdRigidShapeType shape_type;
    uint32_t vertex_count;
    const float* vertices_xyz;
    uint32_t triangle_count;
    const uint32_t* triangle_indices;
    float radius;
    float density;
    float friction;
} XpbdRigidBodyDesc;

typedef struct XpbdColliderDesc {
    uint32_t struct_size;
    XpbdColliderType type;
    uint32_t flags;
    uint32_t vertex_count;
    const float* vertices_xyz;
    float position[3];
    float radius;

    // Optional Phase 1A extension. Legacy mesh descriptors use a triangle-list
    // vertex stream when triangle_indices is omitted.
    uint32_t triangle_count;
    const uint32_t* triangle_indices;
    float margin;
    float friction;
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

    // Optional Phase 2A tail. The original 24-byte prefix remains valid.
    float fluid_cloth_compliance;
    float fluid_cloth_drag;
    float fluid_buoyancy;
    float wetness_accumulation_rate;
    float wetness_mass_multiplier;
    float max_effective_mass_ratio;
    float cloth_rigid_compliance;
    float cloth_rigid_friction;
    float max_rigid_mass_ratio;
} XpbdCouplingConfig;

typedef struct XpbdStepParams {
    uint32_t struct_size;
    uint32_t flags;
    float dt;
    uint32_t substeps;
    uint32_t solver_iterations;
    // Optional Phase 1A extension. Values below the base size use interval 1.
    uint32_t self_collision_interval;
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
XPBD_WORLD_API XpbdStatus xpbd_attach_particles_to_rigid(
    XpbdWorldHandle world,
    XpbdEntityId cloth_or_hair_entity,
    XpbdEntityId rigid_entity,
    const uint32_t* particle_indices,
    const float* local_offsets_xyz,
    uint32_t count,
    float compliance
);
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

static_assert(offsetof(XpbdClothDesc, positions_xyz) == 16);
static_assert(offsetof(XpbdHairDesc, positions_xyz) == 16);
static_assert(offsetof(XpbdColliderDesc, vertices_xyz) == 16);
static_assert(sizeof(XpbdClothDesc) % 8 == 0);
static_assert(sizeof(XpbdHairDesc) % 8 == 0);
static_assert(sizeof(XpbdColliderDesc) % 8 == 0);

static_assert(sizeof(XpbdWorldDesc) == 48);
static_assert(sizeof(XpbdClothDesc) >= 40);
static_assert(sizeof(XpbdHairDesc) >= 40);
static_assert(sizeof(XpbdFluidEmitterSample) == 32);
static_assert(sizeof(XpbdFluidOutflow) == 56);
static_assert(sizeof(XpbdFluidDesc) >= 40);
static_assert(sizeof(XpbdRigidBodyDesc) >= 100);
static_assert(sizeof(XpbdColliderDesc) >= 40);
static_assert(sizeof(XpbdForceField) == 52);
static_assert(sizeof(XpbdCouplingConfig) == 60);
static_assert(sizeof(XpbdStepParams) == 24);
static_assert(sizeof(XpbdStepStats) == 56);
static_assert(sizeof(XpbdMappedView) == 32);
static_assert(sizeof(XpbdWorldInfo) == 440);
#endif
