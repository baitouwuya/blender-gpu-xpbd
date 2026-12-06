#include "fluid_contract.slang"

struct XpbdRigidBodyState {
    float4 com_inv_mass;
    float4 rot_xyzw;
    float4 vel_flags;
    float4 omega_shape;
    float4 pred_com_sdf_off;
    float4 pred_rot_xyzw;
    float4 shape_params;
    float4 sdf_origin;
    float inertia_body[9];
    float inv_inertia_body[9];
    uint entity_id;
    uint sdf_count;
    uint hull_offset;
    uint hull_count;
    uint sdf_nx;
    uint sdf_ny;
    uint sdf_nz;
    uint shape_type;
    // Explicit 8-byte tail pad so Slang's MSL natural layout (packed_float4, 4-byte align)
    // matches the 240-byte C++/SPIR-V/CUDA RigidBodyGpuState stride.
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] StructuredBuffer<uint> active;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(4, 0)]] RWStructuredBuffer<XpbdRigidBodyState> bodies;
[[vk::binding(5, 0)]] StructuredBuffer<float> sdf_pool;
[[vk::binding(6, 0)]] RWStructuredBuffer<XpbdAtomicScalar> schur_A;
[[vk::binding(7, 0)]] RWStructuredBuffer<XpbdAtomicScalar> schur_g;
[[vk::binding(8, 0)]] RWStructuredBuffer<XpbdAtomicScalar> drag_impulse;

static const float XPBD_SCHUR_NORM = 1.0 / 64.0;

float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 quat_normalize(float4 q) {
    float len = length(q);
    return len > 1e-20 ? q / len : float4(0.0, 0.0, 0.0, 1.0);
}

float4 quat_integrate(float4 q, float3 omega, float dt) {
    float4 dq = quat_mul(float4(omega, 0.0), q);
    return quat_normalize(q + 0.5 * dt * dq);
}

bool body_is_dynamic(XpbdRigidBodyState body) {
    uint flags = asuint(body.vel_flags.w);
    return ((flags & 1u) == 0u) && (body.com_inv_mass.w > 0.0);
}

float3 world_inv_inertia_rot(XpbdRigidBodyState body, float4 q, float3 v) {
    float3 local = quat_rotate(float4(-q.xyz, q.w), v);
    float3 result = float3(
        body.inv_inertia_body[0] * local.x + body.inv_inertia_body[1] * local.y + body.inv_inertia_body[2] * local.z,
        body.inv_inertia_body[3] * local.x + body.inv_inertia_body[4] * local.y + body.inv_inertia_body[5] * local.z,
        body.inv_inertia_body[6] * local.x + body.inv_inertia_body[7] * local.y + body.inv_inertia_body[8] * local.z);
    return quat_rotate(q, result);
}

float3 world_inertia_rot(XpbdRigidBodyState body, float4 q, float3 v) {
    float3 local = quat_rotate(float4(-q.xyz, q.w), v);
    float3 result = float3(
        body.inertia_body[0] * local.x + body.inertia_body[1] * local.y + body.inertia_body[2] * local.z,
        body.inertia_body[3] * local.x + body.inertia_body[4] * local.y + body.inertia_body[5] * local.z,
        body.inertia_body[6] * local.x + body.inertia_body[7] * local.y + body.inertia_body[8] * local.z);
    return quat_rotate(q, result);
}

float sdf_sample(XpbdRigidBodyState body, float3 local) {
    if (body.sdf_count == 0u || body.sdf_nx < 2u || body.sdf_ny < 2u || body.sdf_nz < 2u) return 1e6;
    float3 g = (local - body.sdf_origin.xyz) * body.shape_params.y;
    if (any(g < 0.0) || g.x >= float(body.sdf_nx - 1u) || g.y >= float(body.sdf_ny - 1u) || g.z >= float(body.sdf_nz - 1u)) return 1e6;
    uint3 i = uint3(floor(g));
    float3 f = frac(g);
    uint nx = body.sdf_nx, ny = body.sdf_ny;
    uint base = asuint(body.pred_com_sdf_off.w);
    uint i000 = base + i.x + nx * (i.y + ny * i.z);
    uint i100 = i000 + 1u;
    uint i010 = i000 + nx;
    uint i110 = i010 + 1u;
    uint i001 = i000 + nx * ny;
    uint i101 = i001 + 1u;
    uint i011 = i001 + nx;
    uint i111 = i011 + 1u;
    float x00 = lerp(sdf_pool[i000], sdf_pool[i100], f.x);
    float x10 = lerp(sdf_pool[i010], sdf_pool[i110], f.x);
    float x01 = lerp(sdf_pool[i001], sdf_pool[i101], f.x);
    float x11 = lerp(sdf_pool[i011], sdf_pool[i111], f.x);
    return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
}

float3 body_contact_normal_pose(XpbdRigidBodyState body, float3 body_com, float4 body_rot, float3 p) {
    float3 local = quat_rotate(float4(-body_rot.xyz, body_rot.w), p - body_com);
    if (body.shape_type == 0u) return normalize(quat_rotate(body_rot, local + float3(1e-20, 0.0, 0.0)));
    float h = 1.0 / max(body.shape_params.y, 1e-6);
    float dx = sdf_sample(body, local + float3(h, 0.0, 0.0)) - sdf_sample(body, local - float3(h, 0.0, 0.0));
    float dy = sdf_sample(body, local + float3(0.0, h, 0.0)) - sdf_sample(body, local - float3(0.0, h, 0.0));
    float dz = sdf_sample(body, local + float3(0.0, 0.0, h)) - sdf_sample(body, local - float3(0.0, 0.0, h));
    float3 grad = float3(dx, dy, dz);
    if (dot(grad, grad) <= 1e-16) grad = local + float3(1e-20, 0.0, 0.0);
    return normalize(quat_rotate(body_rot, grad));
}

uint schur_index(uint row, uint col) {
    if (row > col) { uint t = row; row = col; col = t; }
    if (row == 0u) return col;
    if (row == 1u) return 6u + (col - 1u);
    if (row == 2u) return 11u + (col - 2u);
    if (row == 3u) return 15u + (col - 3u);
    if (row == 4u) return 18u + (col - 4u);
    return 20u;
}

void schur_add(uint body_index, float3 linear_j, float3 angular_j, float rhs, float scale) {
    uint base_a = body_index * 21u;
    uint base_g = body_index * 6u;
    float j[6] = {linear_j.x, linear_j.y, linear_j.z, angular_j.x, angular_j.y, angular_j.z};
    for (uint i = 0u; i < 6u; ++i) atomic_add_float(schur_g, base_g + i, rhs * j[i] * scale);
    for (uint row = 0u; row < 6u; ++row) {
        for (uint col = row; col < 6u; ++col) {
            atomic_add_float(schur_A, base_a + schur_index(row, col), j[row] * j[col] * scale);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_reset(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    uint base_g = b * 6u;
    uint base_a = b * 21u;
    for (uint i = 0u; i < 6u; ++i) schur_g[base_g + i] = 0;
    for (uint i = 0u; i < 21u; ++i) schur_A[base_a + i] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    if (!body_is_dynamic(body)) {
        body.pred_com_sdf_off.xyz = body.com_inv_mass.xyz;
        body.pred_rot_xyzw = body.rot_xyzw;
        bodies[b] = body;
        return;
    }
    body.vel_flags.xyz += float3(fluid_params.gravity_x, fluid_params.gravity_y, fluid_params.gravity_z) * fluid_params.dt;
    body.pred_com_sdf_off.xyz = body.com_inv_mass.xyz + body.vel_flags.xyz * fluid_params.dt;
    body.pred_rot_xyzw = quat_integrate(body.rot_xyzw, body.omega_shape.xyz, fluid_params.dt);
    bodies[b] = body;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_solve(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float3 p = particle_predicted[i].xyz;
    float fluid_r = max(fluid_params.particle_radius, 1e-4);
    float fluid_mass = max(fluid_params.rest_density, 1e-4) * (8.0 * fluid_r * fluid_r * fluid_r);
    float wf = 1.0 / max(fluid_mass, 1e-8);
    for (uint b = 0u; b < fluid_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        float3 body_p = body.pred_com_sdf_off.xyz;
        float3 local = quat_rotate(float4(-body.pred_rot_xyzw.xyz, body.pred_rot_xyzw.w), p - body_p);
        float phi = body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local);
        float depth = fluid_r - phi;
        if (depth <= 0.0) continue;
        float3 n = body_contact_normal_pose(body, body_p, body.pred_rot_xyzw, p);
        float corr = min(depth, fluid_r * 2.0);
        float3 r = p - body_p;
        float3 angular_j = cross(r, n);
        bool dyn = body_is_dynamic(body);
        float body_w = dyn ? (body.com_inv_mass.w + dot(angular_j, world_inv_inertia_rot(body, body.pred_rot_xyzw, angular_j))) : 0.0;
        float denom = max(1e-6, wf + body_w);
        p += n * (corr * (wf / denom));
        if (dyn) {
            float kappa = min(body.com_inv_mass.w / max(wf, body_w * 0.05 + 1e-6), 8.0);
            schur_add(b, n, angular_j, -corr, kappa * XPBD_SCHUR_NORM);
        }
    }
    p = clamp(p, fluid_domain_min() + fluid_r, fluid_domain_max() - fluid_r);
    particle_predicted[i].xyz = p;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_project(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    uint base_g = b * 6u;
    uint base_a = b * 21u;
    XpbdRigidBodyState body = bodies[b];
    if (body_is_dynamic(body)) {
        float g[6];
        float max_g = 0.0;
        for (uint i = 0u; i < 6u; ++i) {
            g[i] = decode_atomic_float(schur_g, base_g + i);
            max_g = max(max_g, abs(g[i]));
        }
        if (max_g > 1e-10) {
            float a[6][6];
            for (uint r = 0u; r < 6u; ++r) {
                for (uint c = r; c < 6u; ++c) {
                    float value = decode_atomic_float(schur_A, base_a + schur_index(r, c));
                    a[r][c] = value;
                    a[c][r] = value;
                }
            }
            float w_m = body.com_inv_mass.w;
            a[0][0] += XPBD_SCHUR_NORM;
            a[1][1] += XPBD_SCHUR_NORM;
            a[2][2] += XPBD_SCHUR_NORM;
            float3 iw0 = world_inertia_rot(body, body.pred_rot_xyzw, float3(1.0, 0.0, 0.0)) * (w_m * XPBD_SCHUR_NORM);
            float3 iw1 = world_inertia_rot(body, body.pred_rot_xyzw, float3(0.0, 1.0, 0.0)) * (w_m * XPBD_SCHUR_NORM);
            float3 iw2 = world_inertia_rot(body, body.pred_rot_xyzw, float3(0.0, 0.0, 1.0)) * (w_m * XPBD_SCHUR_NORM);
            a[3][3] += iw0.x + 1e-6 * XPBD_SCHUR_NORM; a[3][4] += iw1.x; a[3][5] += iw2.x;
            a[4][3] += iw0.y; a[4][4] += iw1.y + 1e-6 * XPBD_SCHUR_NORM; a[4][5] += iw2.y;
            a[5][3] += iw0.z; a[5][4] += iw1.z; a[5][5] += iw2.z + 1e-6 * XPBD_SCHUR_NORM;

            float l[6][6];
            for (uint r = 0u; r < 6u; ++r) for (uint c = 0u; c < 6u; ++c) l[r][c] = 0.0;
            for (uint r = 0u; r < 6u; ++r) {
                for (uint c = 0u; c <= r; ++c) {
                    float sum = a[r][c];
                    for (uint k = 0u; k < c; ++k) sum -= l[r][k] * l[c][k];
                    if (r == c) l[r][c] = sqrt(max(sum, 1e-10));
                    else l[r][c] = sum / max(l[c][c], 1e-10);
                }
            }
            float y[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (uint r = 0u; r < 6u; ++r) {
                float sum = g[r];
                for (uint k = 0u; k < r; ++k) sum -= l[r][k] * y[k];
                y[r] = sum / max(l[r][r], 1e-10);
            }
            float x[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int r = 5; r >= 0; --r) {
                float sum = y[r];
                for (uint k = uint(r + 1); k < 6u; ++k) sum -= l[k][uint(r)] * x[k];
                x[uint(r)] = sum / max(l[uint(r)][uint(r)], 1e-10);
            }
            float3 linear = float3(x[0], x[1], x[2]);
            float3 angular = float3(x[3], x[4], x[5]);
            float lin_len = length(linear);
            float lin_cap = max(fluid_params.particle_radius * 2.0, 0.05);
            if (lin_len > lin_cap) linear *= lin_cap / lin_len;
            float ang_len = length(angular);
            if (ang_len > 0.25) angular *= 0.25 / ang_len;
            if (all(isfinite(linear)) && all(isfinite(angular))) {
                body.pred_com_sdf_off.xyz += linear;
                body.pred_rot_xyzw = quat_integrate(body.pred_rot_xyzw, angular, 1.0);
                bodies[b] = body;
            }
        }
    }
    for (uint i = 0u; i < 6u; ++i) schur_g[base_g + i] = 0;
    for (uint i = 0u; i < 21u; ++i) schur_A[base_a + i] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_commit(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    if (!body_is_dynamic(body)) return;
    float3 old_com = body.com_inv_mass.xyz;
    float4 old_rot = body.rot_xyzw;
    float4 new_rot = quat_normalize(body.pred_rot_xyzw);
    body.vel_flags.xyz = (body.pred_com_sdf_off.xyz - old_com) * fluid_params.inv_dt;
    float4 dq = quat_mul(new_rot, float4(-old_rot.xyz, old_rot.w));
    float sign_w = dq.w < 0.0 ? -1.0 : 1.0;
    body.omega_shape.xyz = (2.0 * sign_w * fluid_params.inv_dt) * dq.xyz;
    body.com_inv_mass.xyz = body.pred_com_sdf_off.xyz;
    body.rot_xyzw = new_rot;
    bodies[b] = body;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_drag_gather(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float3 p = particle_predicted[i].xyz;
    float3 v = particle_velocities[i].xyz;
    float fluid_r = max(fluid_params.particle_radius, 1e-4);
    float fluid_mass = max(fluid_params.rest_density, 1e-4) * (8.0 * fluid_r * fluid_r * fluid_r);
    for (uint b = 0u; b < fluid_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        float3 local = quat_rotate(float4(-body.rot_xyzw.xyz, body.rot_xyzw.w), p - body.com_inv_mass.xyz);
        float phi = body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local);
        if (phi > fluid_r + 0.08) continue;
        float3 n = body_contact_normal_pose(body, body.com_inv_mass.xyz, body.rot_xyzw, p);
        float3 r = p - body.com_inv_mass.xyz;
        float3 body_v = body.vel_flags.xyz + cross(body.omega_shape.xyz, r);
        float3 rel = v - body_v;
        float3 tangent = rel - n * dot(rel, n);
        float3 dv_f = -tangent * 0.05;
        v += dv_f;
        if (body_is_dynamic(body)) {
            float3 imp = -dv_f * fluid_mass;
            float imp_len = length(imp);
            if (imp_len > 20.0) imp *= 20.0 / imp_len;
            float3 torque = cross(r, imp);
            uint base = b * 6u;
            atomic_add_float(drag_impulse, base + 0u, imp.x);
            atomic_add_float(drag_impulse, base + 1u, imp.y);
            atomic_add_float(drag_impulse, base + 2u, imp.z);
            atomic_add_float(drag_impulse, base + 3u, torque.x);
            atomic_add_float(drag_impulse, base + 4u, torque.y);
            atomic_add_float(drag_impulse, base + 5u, torque.z);
        }
    }
    particle_velocities[i].xyz = v;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_drag_apply(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    uint base = b * 6u;
    if (body_is_dynamic(body)) {
        float3 impulse = float3(
            decode_atomic_float(drag_impulse, base + 0u),
            decode_atomic_float(drag_impulse, base + 1u),
            decode_atomic_float(drag_impulse, base + 2u));
        float3 torque = float3(
            decode_atomic_float(drag_impulse, base + 3u),
            decode_atomic_float(drag_impulse, base + 4u),
            decode_atomic_float(drag_impulse, base + 5u));
        float3 dv = impulse * body.com_inv_mass.w;
        float3 dw = world_inv_inertia_rot(body, body.rot_xyzw, torque);
        float dv_len = length(dv);
        if (dv_len > 2.0) dv *= 2.0 / dv_len;
        float dw_len = length(dw);
        if (dw_len > 5.0) dw *= 5.0 / dw_len;
        if (all(isfinite(dv)) && all(isfinite(dw))) {
            body.vel_flags.xyz += dv;
            body.omega_shape.xyz += dw;
            bodies[b] = body;
        }
    }
    for (uint i = 0u; i < 6u; ++i) drag_impulse[base + i] = 0;
}
