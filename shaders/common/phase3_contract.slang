// Unified XPBD Phase 3 cross-backend contract.
//
// Every push-constant struct below is exactly 128 bytes and uses explicit
// scalar fields only.  Phase 3 solvers are color-scheduled; no Phase 3 kernel
// may introduce a Vulkan float32 atomic operation.
#ifndef XPBD_PHASE3_CONTRACT_DEFINED
#define XPBD_PHASE3_CONTRACT_DEFINED

#include "platform.slang"

static const uint XPBD_PHASE3_CONTRACT_VERSION = 1u;

// SoftBodyModule binding tables.
// Predict: 0 pos, 1 prev_pos, 2 pred_pos, 3 vel, 4 ext_force, 5 meta,
//          6 pin_target, 7 force_data, 8 force_meta.
// Tet solve: 0 pred_pos, 1 tet_indices, 2 dm_inv_col0, 3 dm_inv_col1,
//            4 dm_inv_col2, 5 rest_material, 6 tet_params, 7 tet_lambdas,
//            8 tet_meta.
// Collision: 0 pred_pos, 1 pos, 2 meta, 3 vel, 4 bvh_bounds,
//            5 bvh_topology, 6 bvh_triangles, 7 bvh_vertices,
//            8 bvh_previous_vertices, 9 bvh_surface_velocity, 10 bvh_props,
//            11 bvh_open_masks, 12 bvh_pseudo_normals, 13 bvh_component_masks.
// Plastic update reuses the nine tet-solve slots. Commit: 0 pos, 1 pred_pos,
//            2 vel, 3 meta. Surface scatter: 0 pred_pos, 1 surface_triangles,
//            2 render_pos, 3 render_to_sim.
struct XpbdSoftBodyParams {
    uint particle_count;
    uint particle_offset;
    uint tet_count;
    uint tet_offset;
    uint surface_count;
    uint surface_offset;
    uint tet_color_begin;
    uint tet_color_count;
    uint flags;
    uint phase_mask;
    uint bvh_node_count;
    uint reserved0;
    float dt;
    float inv_dt;
    float time;
    float hydrostatic_compliance;
    float deviatoric_compliance;
    float damping;
    float volume_scale;
    float thickness;
    float friction;
    float ground_z;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float young_modulus;
    float poisson_ratio;
    float reserved1;
    float reserved2;
    float reserved3;
    float surface_cell_size;
    uint surface_hash_size;
};

// RigidJointModule binding tables. Every joint kernel uses this fixed 13-slot
// layout, so the full descriptor plus solver state stays <=20 buffers:
//   0 bodies, 1 joint_bodies, 2 joint_frames, 3 limit_modes,
//   4 limit_bounds, 5 compliance_damping, 6 drive_targets,
//   7 drive_velocities, 8 drive_stiffness, 9 break_thresholds,
//   10 row_lambdas, 11 flags, 12 break_bitset.
// Packed records are documented by RigidJointPool in native/core/pools.h.
struct XpbdRigidJointParams {
    uint joint_count;
    uint joint_offset;
    uint body_count;
    uint joint_color_begin;
    uint joint_color_count;
    uint flags;
    uint reserved0;
    uint reserved1;
    float dt;
    float inv_dt;
    float time;
    float break_force;
    float break_torque;
    float max_position_correction;
    float max_angular_correction;
    float reserved2;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float reserved3;
    float reserved4;
    float reserved5;
    float reserved6;
    float reserved7;
    float reserved8;
    float reserved9;
    float reserved10;
    float reserved11;
    float reserved12;
    float reserved13;
    float reserved14;
    float reserved15;
};

// Cloth/hair Phase 3 uses the existing seven ConstraintBank slots:
//   0 particle_predicted, 1 constraint_indices, 2 constraint_rest,
//   3 constraint_props, 4 constraint_flags, 5 constraint_lambdas,
//   6 pin_targets.
//
// CosseratRodPool binding tables.
// Predict: 0 pos, 1 pred_pos, 2 vel, 3 orientations, 4 pred_orientations,
//          5 prev_orientations, 6 angular_velocities, 7 rest_darboux,
//          8 rod_params, 9 rod_lambdas, 10 rod_meta. rod_lambdas is packed
//          as {stretch/shear row, bend row, twist row, reserved}.
struct XpbdCosseratParams {
    uint particle_count;
    uint particle_offset;
    uint segment_count;
    uint segment_offset;
    uint segment_color_begin;
    uint segment_color_count;
    uint flags;
    uint phase_mask;
    float dt;
    float inv_dt;
    float time;
    float stretch_shear_compliance;
    float bend_compliance;
    float twist_compliance;
    float angular_damping;
    float frame_inertia_scale;
    float rest_twist_rate;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float reserved0;
    float reserved1;
    float reserved2;
    float reserved3;
    float reserved4;
    float reserved5;
    float reserved6;
    float reserved7;
    float reserved8;
    float reserved9;
    float reserved10;
    float reserved11;
};

float4 xpbd_p3_quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

float4 xpbd_p3_quat_normalize(float4 q) {
    float n2 = dot(q, q);
    return n2 > 1e-20 ? q * rsqrt(n2) : float4(0.0, 0.0, 0.0, 1.0);
}

float4 xpbd_p3_quat_conjugate(float4 q) {
    return float4(-q.xyz, q.w);
}

float3 xpbd_p3_quat_rotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 xpbd_p3_quat_integrate(float4 q, float3 omega, float dt) {
    return xpbd_p3_quat_normalize(q + 0.5 * dt * xpbd_p3_quat_mul(float4(omega, 0.0), q));
}

float4 xpbd_p3_quat_shortest(float4 q) {
    return q.w < 0.0 ? -q : q;
}

float3 xpbd_p3_quat_log(float4 q) {
    q = xpbd_p3_quat_shortest(xpbd_p3_quat_normalize(q));
    float s = length(q.xyz);
    if (s <= 1e-8) return 2.0 * q.xyz;
    return q.xyz * (2.0 * atan2(s, clamp(q.w, -1.0, 1.0)) / s);
}

float4 xpbd_p3_quat_exp(float3 v) {
    float angle = length(v);
    if (angle <= 1e-8) return xpbd_p3_quat_normalize(float4(0.5 * v, 1.0));
    float s = sin(0.5 * angle) / angle;
    return float4(v * s, cos(0.5 * angle));
}

float3 xpbd_p3_darboux(float4 q0, float4 q1, float rest_length) {
    float4 rel = xpbd_p3_quat_shortest(
        xpbd_p3_quat_mul(xpbd_p3_quat_conjugate(q0), q1));
    return xpbd_p3_quat_log(rel) / max(rest_length, 1e-8);
}

float3 xpbd_p3_mat3_mul(float3 c0, float3 c1, float3 c2, float3 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z;
}

float xpbd_p3_mat3_det(float3 c0, float3 c1, float3 c2) {
    return dot(c0, cross(c1, c2));
}

bool xpbd_p3_mat3_inverse(
    float3 c0, float3 c1, float3 c2,
    out float3 i0, out float3 i1, out float3 i2
) {
    float det = xpbd_p3_mat3_det(c0, c1, c2);
    if (abs(det) <= 1e-12) {
        i0 = float3(0.0, 0.0, 0.0);
        i1 = float3(0.0, 0.0, 0.0);
        i2 = float3(0.0, 0.0, 0.0);
        return false;
    }
    float inv_det = 1.0 / det;
    // The cross products are rows of the inverse. Repack them as columns
    // because xpbd_p3_mat3_mul consumes column vectors.
    float3 r0 = cross(c1, c2) * inv_det;
    float3 r1 = cross(c2, c0) * inv_det;
    float3 r2 = cross(c0, c1) * inv_det;
    i0 = float3(r0.x, r1.x, r2.x);
    i1 = float3(r0.y, r1.y, r2.y);
    i2 = float3(r0.z, r1.z, r2.z);
    return true;
}

#endif
