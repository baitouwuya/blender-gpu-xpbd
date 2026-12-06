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

// Phase 3 is an additive capability surface.  The v1.0 ABI remains 10000 and
// all Phase 3 descriptors use new entry points with their own struct_size.
enum {
    XPBD_CAP_SOFT_BODY = 1u << 0,
    XPBD_CAP_RIGID_JOINTS = 1u << 1,
    XPBD_CAP_CLOTH_PLASTICITY = 1u << 2,
    XPBD_CAP_CLOTH_TEARING = 1u << 3,
    XPBD_CAP_COSSERAT_HAIR = 1u << 4,
    XPBD_CAP_HAIR_COHESION = 1u << 5,
    XPBD_CAP_HAIR_REST_CHORDS = 1u << 6,
    XPBD_CAP_HAIR_WIND = 1u << 7,
};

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
    XPBD_BUFFER_BROKEN_CONSTRAINTS = 14,
    XPBD_BUFFER_RENDER_TRIANGLES = 15,
    XPBD_BUFFER_RENDER_TO_SIM = 16,
    XPBD_BUFFER_ROD_ORIENTATIONS = 17,
    XPBD_BUFFER_TOPOLOGY_EVENTS = 18,
    XPBD_BUFFER_JOINT_STATE = 19,
} XpbdBufferSemantic;

typedef enum XpbdForceFieldType {
    XPBD_FORCE_GRAVITY = 1,
    XPBD_FORCE_DIRECTIONAL = 2,
    XPBD_FORCE_POINT = 3,
    XPBD_FORCE_VORTEX = 4,
    XPBD_FORCE_HARMONIC = 5,
    XPBD_FORCE_TURBULENCE = 6,
    // Hair-only airflow. direction is air velocity (m/s) and strength is a
    // non-negative quadratic drag coefficient per unit mass (1/m).
    XPBD_FORCE_HAIR_WIND = 7,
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
    XPBD_HAIR_FLAG_COMPLIANT_PINS = 1u << 4,
    // Use gravity support and a strain-dependent spring for a sculpted groom.
    XPBD_HAIR_FLAG_AUTHORED_REST = 1u << 6,
    // Preserve intrinsic curvature with two- and three-edge rest chords.
    // Requires ordered strand_offsets and uses no pin targets.
    XPBD_HAIR_FLAG_REST_CHORDS = 1u << 7,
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
    XPBD_COUPLING_ENABLE_FLUID_SOFT_BODY = 1u << 4,
    XPBD_COUPLING_ENABLE_SOFT_BODY_RIGID = 1u << 5,
};

enum {
    XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION = 1u << 0,
    XPBD_SOFT_BODY_FLAG_ENABLE_GROUND = 1u << 1,
    XPBD_SOFT_BODY_FLAG_ENABLE_PINS = 1u << 2,
    XPBD_SOFT_BODY_FLAG_ENABLE_FLUID_COUPLING = 1u << 3,
    XPBD_SOFT_BODY_FLAG_ENABLE_RIGID_COUPLING = 1u << 4,
    XPBD_SOFT_BODY_FLAG_USE_LAME = 1u << 5,
};

enum {
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_PLASTICITY = 1u << 0,
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING = 1u << 1,
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_TOPOLOGY_SPLIT = 1u << 2,
};

enum {
    XPBD_HAIR_COSSERAT_FLAG_ENABLE = 1u << 0,
    XPBD_HAIR_COSSERAT_FLAG_USE_INITIAL_ORIENTATIONS = 1u << 1,
    XPBD_HAIR_COSSERAT_FLAG_USE_REST_DARBOUX = 1u << 2,
};

// Step flags
enum {
    XPBD_STEP_FLAG_NONE = 0u,
    XPBD_STEP_FLAG_PROBE_OVERRIDE = 1u << 0,
    XPBD_STEP_FLAG_RHI_DIAGNOSTIC = 1u << 1,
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

/* An isotropic, tension-only link between particles on distinct strands.
 * Its limit is the distance at registration plus slack in world units. */
typedef struct XpbdHairCohesion {
    uint32_t first;
    uint32_t second;
    float compliance;
    float slack;
} XpbdHairCohesion;

typedef struct XpbdHairDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t point_count;
    uint32_t material_id;
    const float* positions_xyz;
    const float* velocities_xyz;
    const float* inverse_masses;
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
    uint32_t reserved0; // Former tail padding. Zero for the extended descriptor.
    float linear_damping; // Velocity decay rate (1/s). Legacy 136-byte descriptors use constraint_damping.
    uint32_t reserved1; // Former tail padding of the 144-byte descriptor.
    uint32_t cohesion_count;
    uint32_t reserved2;
    const XpbdHairCohesion* cohesion; // cohesion_count rows, copied by xpbd_add_hair.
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

typedef enum XpbdRigidJointType {
    XPBD_RIGID_JOINT_FIXED = 0,
    XPBD_RIGID_JOINT_BALL = 1,
    XPBD_RIGID_JOINT_HINGE = 2,
    XPBD_RIGID_JOINT_SLIDER = 3,
    XPBD_RIGID_JOINT_DISTANCE = 4,
    XPBD_RIGID_JOINT_GENERIC_6DOF = 5,
} XpbdRigidJointType;

typedef enum XpbdRigidJointLimitMode {
    XPBD_JOINT_LIMIT_FREE = 0,
    XPBD_JOINT_LIMIT_LIMITED = 1,
    XPBD_JOINT_LIMIT_LOCKED = 2,
} XpbdRigidJointLimitMode;

enum {
    XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR = 1u << 0,
    XPBD_RIGID_JOINT_FLAG_BREAKABLE = 1u << 1,
};

typedef struct XpbdSoftBodyDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t vertex_count;
    uint32_t tet_count;
    const float* positions_xyz;
    const float* velocities_xyz;
    const float* inverse_masses;
    const uint32_t* tet_indices;
    uint32_t surface_triangle_count;
    const uint32_t* surface_triangles;
    const float* pin_weights;
    uint32_t material_id;
    uint32_t reserved0;
    float young_modulus;
    float poisson_ratio;
    float lame_lambda;
    float lame_mu;
    float hydrostatic_compliance;
    float deviatoric_compliance;
    float volume_scale;
    float damping;
    float friction;
    float thickness;
    uint32_t reserved1[2];
} XpbdSoftBodyDesc;

typedef struct XpbdRigidJointDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t type; // XpbdRigidJointType wire value
    uint32_t reserved0;
    XpbdEntityId body_a;
    XpbdEntityId body_b;
    float local_anchor_a[3];
    float local_anchor_b[3];
    float local_frame_a_xyzw[4];
    float local_frame_b_xyzw[4];
    uint32_t linear_limit_mode[3];
    uint32_t angular_limit_mode[3];
    float linear_lower[3];
    float linear_upper[3];
    float angular_lower[3];
    float angular_upper[3];
    float compliance[6];
    float damping[6];
    float drive_target[6];
    float drive_velocity[6];
    float drive_stiffness[6];
    float break_force;
    float break_torque;
    uint32_t reserved1[2];
} XpbdRigidJointDesc;

typedef struct XpbdRigidJointState {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t type; // XpbdRigidJointType wire value
    uint32_t broken;
    XpbdEntityId body_a;
    XpbdEntityId body_b;
    uint32_t reserved0[2];
    float applied_impulse[6];
    float stretch[6];
    float linear_error[3];
    float angular_error[3];
    float reserved1[2];
} XpbdRigidJointState;

typedef struct XpbdClothPhase3Config {
    uint32_t struct_size;
    uint32_t flags;
    float stretch_yield_strain;
    float stretch_plastic_rate;
    float stretch_plastic_max;
    float bend_yield_angle;
    float bend_plastic_rate;
    float bend_plastic_max;
    float tear_stretch_threshold;
    float tear_bend_threshold;
    uint32_t max_tears_per_frame;
    uint32_t enable_topology_split;
    uint32_t reserved[2];
} XpbdClothPhase3Config;

typedef struct XpbdHairCosseratConfig {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t segment_count;
    uint32_t reserved0;
    float stretch_shear_compliance;
    float bend_compliance;
    float twist_compliance;
    float angular_damping;
    float frame_inertia_scale;
    float rest_twist_rate;
    const float* initial_orientations_xyzw;
    const float* rest_darboux_xyz;
    uint32_t reserved1[2];
} XpbdHairCosseratConfig;

typedef enum XpbdTopologyEventType {
    XPBD_TOPOLOGY_EVENT_NONE = 0,
    XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN = 1,
    XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT = 2,
} XpbdTopologyEventType;

typedef struct XpbdTopologyEvent {
    uint32_t struct_size;
    uint32_t type; // XpbdTopologyEventType wire value
    XpbdEntityId entity_id;
    uint32_t constraint_index;
    uint64_t topology_epoch;
    uint32_t flags;
    uint32_t vertex_a;
    uint32_t vertex_b;
    uint32_t reserved[2];
} XpbdTopologyEvent;

typedef struct XpbdTopologyInfo {
    uint32_t struct_size;
    uint32_t flags;
    XpbdEntityId entity_id;
    uint32_t reserved_epoch; // explicit pad before the 64-bit epoch
    uint64_t topology_epoch;
    uint32_t pending_event_count;
    uint32_t broken_constraint_count;
    uint32_t render_vertex_count;
    uint32_t triangle_count;
    uint32_t split_vertex_count;
    uint32_t reserved[3];
} XpbdTopologyInfo;

// 1. World lifecycle & diagnostics
XPBD_WORLD_API XpbdWorldHandle xpbd_world_create(const XpbdWorldDesc* desc);
XPBD_WORLD_API void            xpbd_world_destroy(XpbdWorldHandle world);
XPBD_WORLD_API uint32_t        xpbd_world_abi_version(void);
XPBD_WORLD_API uint32_t        xpbd_world_phase3_capabilities(void);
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

// 5. Additive Phase 3 descriptors and topology inspection.
XPBD_WORLD_API XpbdEntityId xpbd_add_soft_body(XpbdWorldHandle world, const XpbdSoftBodyDesc* desc);
XPBD_WORLD_API XpbdEntityId xpbd_add_rigid_joint(XpbdWorldHandle world, const XpbdRigidJointDesc* desc);
XPBD_WORLD_API XpbdStatus xpbd_update_rigid_joint(XpbdWorldHandle world, XpbdEntityId joint_id, const XpbdRigidJointDesc* desc);
XPBD_WORLD_API XpbdStatus xpbd_get_rigid_joint_state(XpbdWorldHandle world, XpbdEntityId joint_id, XpbdRigidJointState* out_state);
XPBD_WORLD_API XpbdStatus xpbd_configure_cloth_phase3(XpbdWorldHandle world, XpbdEntityId entity_id, const XpbdClothPhase3Config* cfg);
XPBD_WORLD_API XpbdStatus xpbd_configure_hair_cosserat(XpbdWorldHandle world, XpbdEntityId entity_id, const XpbdHairCosseratConfig* cfg);
XPBD_WORLD_API XpbdStatus xpbd_get_entity_topology_info(XpbdWorldHandle world, XpbdEntityId entity_id, XpbdTopologyInfo* out_info);
XPBD_WORLD_API XpbdStatus xpbd_copy_entity_topology(
    XpbdWorldHandle world,
    XpbdEntityId entity_id,
    uint32_t* out_triangles,
    uint32_t max_triangles,
    uint32_t* out_render_to_sim_map,
    uint32_t max_render_verts
);
XPBD_WORLD_API XpbdStatus xpbd_copy_entity_topology_events(
    XpbdWorldHandle world,
    XpbdEntityId entity_id,
    XpbdTopologyEvent* out_events,
    uint32_t max_events,
    uint32_t* out_event_count
);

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
static_assert(std::is_standard_layout_v<XpbdSoftBodyDesc>);
static_assert(std::is_standard_layout_v<XpbdRigidJointDesc>);
static_assert(std::is_standard_layout_v<XpbdRigidJointState>);
static_assert(std::is_standard_layout_v<XpbdClothPhase3Config>);
static_assert(std::is_standard_layout_v<XpbdHairCosseratConfig>);
static_assert(std::is_standard_layout_v<XpbdTopologyEvent>);
static_assert(std::is_standard_layout_v<XpbdTopologyInfo>);
static_assert(sizeof(XpbdRigidJointType) == 4);
static_assert(sizeof(XpbdRigidJointLimitMode) == 4);
static_assert(sizeof(XpbdTopologyEventType) == 4);

static_assert(offsetof(XpbdClothDesc, positions_xyz) == 16);
static_assert(offsetof(XpbdHairDesc, positions_xyz) == 16);
static_assert(offsetof(XpbdColliderDesc, vertices_xyz) == 16);
static_assert(sizeof(XpbdClothDesc) % 8 == 0);
static_assert(sizeof(XpbdHairDesc) % 8 == 0);
static_assert(sizeof(XpbdColliderDesc) % 8 == 0);

static_assert(sizeof(XpbdWorldDesc) == 48);
static_assert(sizeof(XpbdClothDesc) == 192);
static_assert(offsetof(XpbdHairDesc, reserved0) == 132);
static_assert(offsetof(XpbdHairDesc, linear_damping) == 136);
static_assert(sizeof(XpbdHairCohesion) == 16);
static_assert(offsetof(XpbdHairCohesion, compliance) == 8);
static_assert(offsetof(XpbdHairCohesion, slack) == 12);
static_assert(offsetof(XpbdHairDesc, cohesion_count) == 144);
static_assert(offsetof(XpbdHairDesc, cohesion) == 152);
static_assert(sizeof(XpbdHairDesc) == 160);
static_assert(sizeof(XpbdFluidEmitterSample) == 32);
static_assert(sizeof(XpbdFluidOutflow) == 56);
static_assert(sizeof(XpbdFluidDesc) == 136);
static_assert(sizeof(XpbdRigidBodyDesc) == 152);
static_assert(sizeof(XpbdColliderDesc) == 64);
static_assert(sizeof(XpbdForceField) == 52);
static_assert(offsetof(XpbdForceField, direction) == 24);
static_assert(offsetof(XpbdForceField, strength) == 36);
static_assert(sizeof(XpbdCouplingConfig) == 60);
static_assert(sizeof(XpbdStepParams) == 24);
static_assert(sizeof(XpbdStepStats) == 56);
static_assert(sizeof(XpbdMappedView) == 32);
static_assert(sizeof(XpbdWorldInfo) == 440);
static_assert(offsetof(XpbdSoftBodyDesc, positions_xyz) == 16);
static_assert(offsetof(XpbdSoftBodyDesc, tet_indices) == 40);
static_assert(offsetof(XpbdSoftBodyDesc, surface_triangles) == 56);
static_assert(sizeof(XpbdSoftBodyDesc) == 128);
static_assert(offsetof(XpbdRigidJointDesc, type) == 8);
static_assert(offsetof(XpbdRigidJointDesc, body_a) == 16);
static_assert(offsetof(XpbdRigidJointDesc, local_anchor_a) == 24);
static_assert(offsetof(XpbdRigidJointDesc, local_frame_a_xyzw) == 48);
static_assert(offsetof(XpbdRigidJointDesc, linear_limit_mode) == 80);
static_assert(offsetof(XpbdRigidJointDesc, compliance) == 152);
static_assert(offsetof(XpbdRigidJointDesc, break_force) == 272);
static_assert(sizeof(XpbdRigidJointDesc) == 288);
static_assert(offsetof(XpbdRigidJointState, type) == 8);
static_assert(offsetof(XpbdRigidJointState, applied_impulse) == 32);
static_assert(offsetof(XpbdRigidJointState, stretch) == 56);
static_assert(sizeof(XpbdRigidJointState) == 112);
static_assert(offsetof(XpbdClothPhase3Config, stretch_yield_strain) == 8);
static_assert(sizeof(XpbdClothPhase3Config) == 56);
static_assert(offsetof(XpbdHairCosseratConfig, initial_orientations_xyzw) == 40);
static_assert(offsetof(XpbdHairCosseratConfig, rest_darboux_xyz) == 48);
static_assert(sizeof(XpbdHairCosseratConfig) == 64);
static_assert(offsetof(XpbdTopologyEvent, type) == 4);
static_assert(offsetof(XpbdTopologyEvent, entity_id) == 8);
static_assert(offsetof(XpbdTopologyEvent, topology_epoch) == 16);
static_assert(sizeof(XpbdTopologyEvent) == 48);
static_assert(offsetof(XpbdTopologyInfo, reserved_epoch) == 12);
static_assert(offsetof(XpbdTopologyInfo, topology_epoch) == 16);
static_assert(sizeof(XpbdTopologyInfo) == 56);
#endif
