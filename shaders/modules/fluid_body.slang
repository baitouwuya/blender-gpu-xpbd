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

float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 quat_normalize(float4 q) {
    return q / max(length(q), 1e-20);
}

float4 quat_integrate(float4 q, float3 omega, float dt) {
    float4 dq = float4(omega, 0.0) * q;
    return quat_normalize(q + 0.5 * dt * float4(
        dq.w, dq.y, -dq.x, dq.z));
}

float3 world_inv_inertia(XpbdRigidBodyState body, float3 v) {
    float3 local = quat_rotate(float4(-body.rot_xyzw.xyz, body.rot_xyzw.w), v);
    float3 result = float3(
        body.inv_inertia_body[0] * local.x + body.inv_inertia_body[1] * local.y + body.inv_inertia_body[2] * local.z,
        body.inv_inertia_body[3] * local.x + body.inv_inertia_body[4] * local.y + body.inv_inertia_body[5] * local.z,
        body.inv_inertia_body[6] * local.x + body.inv_inertia_body[7] * local.y + body.inv_inertia_body[8] * local.z);
    return quat_rotate(body.rot_xyzw, result);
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

float3 body_contact_normal(XpbdRigidBodyState body, float3 p) {
    float3 local = quat_rotate(float4(-body.rot_xyzw.xyz, body.rot_xyzw.w), p - body.pred_com_sdf_off.xyz);
    if (body.shape_type == 0u) return normalize(local + float3(1e-20, 0.0, 0.0));
    float h = 1.0 / max(body.shape_params.y, 1e-6);
    float dx = sdf_sample(body, local + float3(h, 0.0, 0.0)) - sdf_sample(body, local - float3(h, 0.0, 0.0));
    float dy = sdf_sample(body, local + float3(0.0, h, 0.0)) - sdf_sample(body, local - float3(0.0, h, 0.0));
    float dz = sdf_sample(body, local + float3(0.0, 0.0, h)) - sdf_sample(body, local - float3(0.0, 0.0, h));
    return normalize(quat_rotate(body.rot_xyzw, float3(dx, dy, dz) + float3(1e-20, 0.0, 0.0)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    uint flags = asuint(body.vel_flags.w);
    if ((flags & (1u << 0u)) != 0u || body.com_inv_mass.w <= 0.0) {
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
    float particle_inv_mass = max(particle_predicted[i].w, 1e-6);
    for (uint b = 0u; b < fluid_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        float3 body_p = body.pred_com_sdf_off.xyz;
        float3 local = quat_rotate(float4(-body.pred_rot_xyzw.xyz, body.pred_rot_xyzw.w), p - body_p);
        float phi = body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local);
        float depth = fluid_params.particle_radius - phi;
        if (depth <= 0.0) continue;
        float3 n = body_contact_normal(body, p);
        float3 correction = n * depth;
        float3 r = p - body_p;
        float3 angular_j = cross(r, n);
        float body_w = body.com_inv_mass.w + dot(angular_j, world_inv_inertia(body, angular_j));
        float denom = max(1e-6, particle_inv_mass + body_w);
        particle_predicted[i].xyz += correction * (particle_inv_mass / denom);
        uint base_g = b * 6u;
        uint base_a = b * 21u;
        atomic_add_float(schur_g, base_g + 0u, -correction.x * body.com_inv_mass.w / denom);
        atomic_add_float(schur_g, base_g + 1u, -correction.y * body.com_inv_mass.w / denom);
        atomic_add_float(schur_g, base_g + 2u, -correction.z * body.com_inv_mass.w / denom);
        atomic_add_float(schur_g, base_g + 3u, -angular_j.x / denom);
        atomic_add_float(schur_g, base_g + 4u, -angular_j.y / denom);
        atomic_add_float(schur_g, base_g + 5u, -angular_j.z / denom);
        atomic_add_float(schur_A, base_a + 0u, body.com_inv_mass.w / denom + 1e-5);
        atomic_add_float(schur_A, base_a + 6u, body.com_inv_mass.w / denom + 1e-5);
        atomic_add_float(schur_A, base_a + 11u, body.com_inv_mass.w / denom + 1e-5);
        atomic_add_float(schur_A, base_a + 15u, 1.0 / denom + 1e-5);
        atomic_add_float(schur_A, base_a + 18u, 1.0 / denom + 1e-5);
        atomic_add_float(schur_A, base_a + 20u, 1.0 / denom + 1e-5);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_project(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    uint base_g = b * 6u;
    uint base_a = b * 21u;
    float x[6];
    for (uint i = 0u; i < 6u; ++i) x[i] = decode_atomic_float(schur_g, base_g + i);
    float diag[6] = {
        decode_atomic_float(schur_A, base_a + 0u), decode_atomic_float(schur_A, base_a + 6u),
        decode_atomic_float(schur_A, base_a + 11u), decode_atomic_float(schur_A, base_a + 15u),
        decode_atomic_float(schur_A, base_a + 18u), decode_atomic_float(schur_A, base_a + 20u)};
    XpbdRigidBodyState body = bodies[b];
    float3 linear = float3(x[0] / max(diag[0], 1e-5), x[1] / max(diag[1], 1e-5), x[2] / max(diag[2], 1e-5));
    float3 angular = float3(x[3] / max(diag[3], 1e-5), x[4] / max(diag[4], 1e-5), x[5] / max(diag[5], 1e-5));
    body.pred_com_sdf_off.xyz += linear;
    body.pred_rot_xyzw = quat_integrate(body.pred_rot_xyzw, angular, 1.0);
    bodies[b] = body;
    for (uint i = 0u; i < 6u; ++i) schur_g[base_g + i] = 0;
    for (uint i = 0u; i < 21u; ++i) schur_A[base_a + i] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_commit(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    float3 old_com = body.com_inv_mass.xyz;
    body.vel_flags.xyz = (body.pred_com_sdf_off.xyz - old_com) * fluid_params.inv_dt;
    body.com_inv_mass.xyz = body.pred_com_sdf_off.xyz;
    body.rot_xyzw = body.pred_rot_xyzw;
    bodies[b] = body;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_drag_gather(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float3 p = particle_predicted[i].xyz;
    float3 v = particle_velocities[i].xyz;
    for (uint b = 0u; b < fluid_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        float3 local = quat_rotate(float4(-body.rot_xyzw.xyz, body.rot_xyzw.w), p - body.com_inv_mass.xyz);
        float phi = body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local);
        if (phi > fluid_params.particle_radius + 0.1) continue;
        float3 n = body_contact_normal(body, p);
        float3 tangent = v - n * dot(v, n);
        float3 impulse = -tangent * 0.05;
        particle_velocities[i].xyz += impulse;
        uint base = b * 6u;
        atomic_add_float(drag_impulse, base + 0u, -impulse.x);
        atomic_add_float(drag_impulse, base + 1u, -impulse.y);
        atomic_add_float(drag_impulse, base + 2u, -impulse.z);
        float3 torque = cross(p - body.com_inv_mass.xyz, -impulse);
        atomic_add_float(drag_impulse, base + 3u, torque.x);
        atomic_add_float(drag_impulse, base + 4u, torque.y);
        atomic_add_float(drag_impulse, base + 5u, torque.z);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_body_drag_apply(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= fluid_params.rigid_count) return;
    XpbdRigidBodyState body = bodies[b];
    uint base = b * 6u;
    float3 impulse = float3(decode_atomic_float(drag_impulse, base + 0u), decode_atomic_float(drag_impulse, base + 1u), decode_atomic_float(drag_impulse, base + 2u));
    float3 torque = float3(decode_atomic_float(drag_impulse, base + 3u), decode_atomic_float(drag_impulse, base + 4u), decode_atomic_float(drag_impulse, base + 5u));
    body.vel_flags.xyz += impulse * body.com_inv_mass.w;
    body.omega_shape.xyz += world_inv_inertia(body, torque);
    bodies[b] = body;
    for (uint i = 0u; i < 6u; ++i) drag_impulse[base + i] = 0;
}
