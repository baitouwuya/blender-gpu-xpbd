#include "../common/platform.slang"

struct CouplingParams {
    uint particle_count;
    uint particle_capacity;
    uint surface_count;
    uint surface_table_size;
    uint rigid_count;
    uint attachment_count;
    uint flags;
    uint stage;
    float dt;
    float inv_dt;
    float surface_cell_size;
    float surface_thickness;
    float compliance;
    float fluid_drag;
    float buoyancy;
    float wetness_rate;
    float wetness_mass_multiplier;
    float max_effective_mass_ratio;
    float rigid_compliance;
    float rigid_friction;
    float max_rigid_mass_ratio;
    float max_position_correction;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float domain_min_x;
    float domain_min_y;
    float domain_min_z;
    float domain_max_x;
    float domain_max_y;
    float domain_max_z;
    float fluid_inv_mass;
};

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

[[vk::push_constant]] ConstantBuffer<CouplingParams> coupling_params;
[[vk::binding(0, 0)]] StructuredBuffer<uint4> surface_primitives;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(2, 0)]] StructuredBuffer<float4> particle_positions;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(5, 0)]] StructuredBuffer<uint> active;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> wetness;
[[vk::binding(7, 0)]] RWStructuredBuffer<XpbdAtomicScalar> accum;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> surface_hash_heads;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> surface_hash_next;
[[vk::binding(10, 0)]] RWStructuredBuffer<XpbdRigidBodyState> bodies;
[[vk::binding(11, 0)]] RWStructuredBuffer<XpbdAtomicScalar> schur_A;
[[vk::binding(12, 0)]] RWStructuredBuffer<XpbdAtomicScalar> schur_g;
[[vk::binding(13, 0)]] RWStructuredBuffer<XpbdAtomicScalar> drag_impulse;
[[vk::binding(14, 0)]] StructuredBuffer<uint4> attachment_meta;
[[vk::binding(15, 0)]] StructuredBuffer<float4> attachment_offsets;
[[vk::binding(16, 0)]] StructuredBuffer<float> sdf_pool;
[[vk::binding(17, 0)]] StructuredBuffer<float4> pin_targets;

static const uint COUPLING_FLUID_CLOTH = 1u << 0u;
static const uint COUPLING_FLUID_HAIR = 1u << 1u;
static const uint COUPLING_CLOTH_RIGID = 1u << 2u;
static const uint COUPLING_HAIR_RIGID = 1u << 3u;
static const uint XPBD_PHASE_CLOTH = 1u << 0u;
static const uint XPBD_PHASE_HAIR = 1u << 1u;
static const uint XPBD_PHASE_FLUID = 1u << 2u;
static const float XPBD_SCHUR_NORM = 1.0 / 64.0;
static const uint COUPLING_MAX_CHAIN = 128u;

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

float3 body_normal_pose(XpbdRigidBodyState body, float3 body_com, float4 body_rot, float3 p) {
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

float effective_surface_inv_mass(uint idx, float raw_w) {
    float pin_w = pin_targets[idx].w;
    if (pin_w >= 0.999) return 0.0;
    return max(raw_w, 0.0) * (1.0 - saturate(pin_w));
}

uint coupling_hash_cell(int3 cell) {
    uint h = uint(cell.x) * 73856093u;
    h ^= uint(cell.y) * 19349663u;
    h ^= uint(cell.z) * 83492791u;
    return h & max(coupling_params.surface_table_size - 1u, 0u);
}

bool fluid_surface_enabled(uint phase) {
    if ((phase & XPBD_PHASE_CLOTH) != 0u) return (coupling_params.flags & COUPLING_FLUID_CLOTH) != 0u;
    if ((phase & XPBD_PHASE_HAIR) != 0u) return (coupling_params.flags & COUPLING_FLUID_HAIR) != 0u;
    return false;
}

bool rigid_surface_enabled(uint phase) {
    if ((phase & XPBD_PHASE_CLOTH) != 0u) return (coupling_params.flags & COUPLING_CLOTH_RIGID) != 0u;
    if ((phase & XPBD_PHASE_HAIR) != 0u) return (coupling_params.flags & COUPLING_HAIR_RIGID) != 0u;
    return false;
}

bool closest_surface_in_range(float3 p, uint4 tri, float distance_limit,
                              out float3 weights, out float3 normal, out float distance) {
    float3 a = particle_predicted[tri.x].xyz;
    float3 b = particle_predicted[tri.y].xyz;
    float3 c = particle_predicted[tri.z].xyz;
#if XPBD_TARGET_METAL
    // The bounds contain the triangle and the hair segment. Allow roundoff in the closest-point math.
    float3 lower = min(a, min(b, c));
    float3 upper = max(a, max(b, c));
    float3 roundoff = 1e-6 * max(abs(p), max(abs(lower), abs(upper)));
    if (any(max(lower - p, p - upper) > distance_limit + roundoff)) {
        weights = float3(0.0, 0.0, 0.0);
        normal = float3(0.0, 0.0, 0.0);
        distance = distance_limit;
        return false;
    }
#endif
    float3 q;
    if (tri.y == tri.z) {
        float3 ab = b - a;
        float denom = max(dot(ab, ab), 1e-20);
        float t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
        q = a + t * ab;
        weights = float3(1.0 - t, t, 0.0);
        float3 delta = p - q;
        distance = length(delta);
        normal = distance > 1e-8 ? delta / distance : normalize(cross(ab, float3(0.0, 0.0, 1.0)) + float3(1e-20, 0.0, 0.0));
        return distance < distance_limit;
    }

    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        q = a; weights = float3(1.0, 0.0, 0.0);
    } else {
        float3 bp = p - b;
        float d3 = dot(ab, bp);
        float d4 = dot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) {
            q = b; weights = float3(0.0, 1.0, 0.0);
        } else {
            float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                float v = d1 / max(d1 - d3, 1e-20);
                q = a + v * ab; weights = float3(1.0 - v, v, 0.0);
            } else {
                float3 cp = p - c;
                float d5 = dot(ab, cp);
                float d6 = dot(ac, cp);
                if (d6 >= 0.0 && d5 <= d6) {
                    q = c; weights = float3(0.0, 0.0, 1.0);
                } else {
                    float vb = d5 * d2 - d1 * d6;
                    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                        float w = d2 / max(d2 - d6, 1e-20);
                        q = a + w * ac; weights = float3(1.0 - w, 0.0, w);
                    } else {
                        float va = d3 * d6 - d5 * d4;
                        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
                            float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
                            q = b + w * (c - b); weights = float3(0.0, 1.0 - w, w);
                        } else {
                            float denom = max(va + vb + vc, 1e-20);
                            float v = vb / denom;
                            float w = vc / denom;
                            q = a + ab * v + ac * w; weights = float3(1.0 - v - w, v, w);
                        }
                    }
                }
            }
        }
    }
    float3 delta = p - q;
    distance = length(delta);
    float3 face_normal = normalize(cross(ab, ac) + float3(1e-20, 0.0, 0.0));
    normal = distance > 1e-8 ? delta / distance : face_normal;
    return distance < distance_limit;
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

void add_particle_delta(uint index, float3 delta, float weight) {
    atomic_add_float(accum, index * 8u + 0u, delta.x);
    atomic_add_float(accum, index * 8u + 1u, delta.y);
    atomic_add_float(accum, index * 8u + 2u, delta.z);
    atomic_add_float(accum, index * 8u + 7u, weight);
}

void add_velocity_delta(uint index, float3 delta, float weight) {
    atomic_add_float(accum, index * 8u + 3u, delta.x);
    atomic_add_float(accum, index * 8u + 4u, delta.y);
    atomic_add_float(accum, index * 8u + 5u, delta.z);
    atomic_add_float(accum, index * 8u + 7u, weight);
}

void add_wetness_delta(uint index, float value) {
    atomic_add_float(accum, index * 8u + 6u, value);
}

void rigid_contact_pose(XpbdRigidBodyState body, float3 body_com, float4 body_rot, float3 p, out float depth, out float3 n, out float3 r) {
    float3 local = quat_rotate(float4(-body_rot.xyz, body_rot.w), p - body_com);
    float phi = body.shape_type == 0u ? length(local) - body.shape_params.x : sdf_sample(body, local);
    depth = coupling_params.surface_thickness - phi;
    n = body_normal_pose(body, body_com, body_rot, p);
    r = p - body_com;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_surface_clear(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.surface_table_size) return;
    surface_hash_heads[i] = 0xFFFFFFFFu;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_surface_build(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.surface_count) return;
    uint4 tri = surface_primitives[i];
    float3 a = particle_predicted[tri.x].xyz;
    float3 b = particle_predicted[tri.y].xyz;
    float3 c = particle_predicted[tri.z].xyz;
    float3 centroid = (tri.y == tri.z) ? (0.5 * (a + b)) : ((a + b + c) / 3.0);
    int3 cell = int3(floor(centroid / max(coupling_params.surface_cell_size, 1e-6)));
    uint slot = coupling_hash_cell(cell);
    uint old_head = 0xFFFFFFFFu;
    InterlockedExchange(surface_hash_heads[slot], i, old_head);
    surface_hash_next[i] = old_head;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_wetness_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.particle_count) return;
    uint phase = particle_meta[i].z;
    if ((phase & (XPBD_PHASE_CLOTH | XPBD_PHASE_HAIR)) == 0u) return;
    float wp = effective_surface_inv_mass(i, particle_predicted[i].w);
    if (wp <= 0.0) return;
    float wet = clamp(wetness[i], 0.0, 1.0);
    if (wet <= 0.0) return;
    float mass_ratio = clamp(1.0 + wet * coupling_params.wetness_mass_multiplier, 1.0, max(coupling_params.max_effective_mass_ratio, 1.0));
    float4 v4 = particle_velocities[i];
    float3 old_v = v4.xyz;
    float3 gravity = float3(coupling_params.gravity_x, coupling_params.gravity_y, coupling_params.gravity_z);
    v4.xyz += gravity * ((mass_ratio - 1.0) * coupling_params.dt);
    v4.xyz *= 1.0 / (1.0 + wet * max(coupling_params.fluid_drag, 0.0) * coupling_params.dt);
    particle_velocities[i] = v4;
    particle_predicted[i].xyz += (v4.xyz - old_v) * coupling_params.dt;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_fluid_cloth_solve(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.particle_capacity || active[i] == 0u) return;
    if ((particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float4 fluid_p = particle_predicted[i];
    // pos.w / pred_pos.w stores fluid particle_radius (NOT inverse mass).
    float radius = max(fluid_p.w, 0.001);
    float wf = max(coupling_params.fluid_inv_mass, 1e-6);
    float3 p = fluid_p.xyz;
    int3 center = int3(floor(p / max(coupling_params.surface_cell_size, 1e-6)));
    float alpha = max(coupling_params.compliance, 0.0) * coupling_params.inv_dt * coupling_params.inv_dt;
    float max_step = max(coupling_params.max_position_correction, 0.0);
    float ratio = max(coupling_params.max_effective_mass_ratio, 1.0);
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                uint tri_id = surface_hash_heads[coupling_hash_cell(center + int3(x, y, z))];
                uint guard = 0u;
                while (tri_id != 0xFFFFFFFFu && guard++ < COUPLING_MAX_CHAIN) {
                    uint4 tri = surface_primitives[tri_id];
                    uint phase = particle_meta[tri.x].z;
                    if (fluid_surface_enabled(phase)) {
                        float3 weights, n;
                        float distance;
                        float contact_radius = radius + coupling_params.surface_thickness;
                        if (closest_surface_in_range(p, tri, contact_radius, weights, n, distance)) {
                            float penetration = contact_radius - distance;
                            float wa = effective_surface_inv_mass(tri.x, particle_predicted[tri.x].w);
                            float wb = effective_surface_inv_mass(tri.y, particle_predicted[tri.y].w);
                            float wc = (tri.y == tri.z) ? 0.0 : effective_surface_inv_mass(tri.z, particle_predicted[tri.z].w);
                            float raw_surface_w = weights.x * weights.x * wa + weights.y * weights.y * wb + weights.z * weights.z * wc;
                            float surface_w = raw_surface_w;
                            float surface_scale = 1.0;
                            if (raw_surface_w > 0.0 && wf > 0.0) {
                                surface_w = clamp(raw_surface_w, wf / ratio, wf * ratio);
                                surface_scale = surface_w / raw_surface_w;
                            }
                            float denom = max(wf + surface_w + alpha, 1e-6);
                            float correction = (max_step > 0.0) ? min(penetration, max_step) : penetration;
                            float s = correction / denom;
                            add_particle_delta(i, s * wf * n, 1.0);
                            if (wa > 0.0 && weights.x > 0.0) add_particle_delta(tri.x, -s * weights.x * (wa * surface_scale) * n, weights.x);
                            if (wb > 0.0 && weights.y > 0.0) add_particle_delta(tri.y, -s * weights.y * (wb * surface_scale) * n, weights.y);
                            if (wc > 0.0 && weights.z > 0.0) add_particle_delta(tri.z, -s * weights.z * (wc * surface_scale) * n, weights.z);
                        }
                    }
                    tri_id = surface_hash_next[tri_id];
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_cloth_rigid_solve(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;

    // Stage 1: Schur back-substitution for rigid-body attachments after rigid project.
    if (coupling_params.stage != 0u) {
        if (i >= coupling_params.attachment_count) return;
        uint4 meta = attachment_meta[i];
        uint particle = meta.x;
        uint body_index = meta.y;
        float wp = effective_surface_inv_mass(particle, particle_predicted[particle].w);
        if (wp <= 0.0) return;
        XpbdRigidBodyState body = bodies[body_index];
        float3 q = body.pred_com_sdf_off.xyz + quat_rotate(body.pred_rot_xyzw, attachment_offsets[i].xyz);
        float3 delta = particle_predicted[particle].xyz - q;
        float alpha = max(attachment_offsets[i].w, 0.0) * coupling_params.inv_dt * coupling_params.inv_dt;
        float frac_move = wp / max(wp + alpha, 1e-6);
        particle_predicted[particle].xyz -= delta * frac_move;
        return;
    }

    uint work = max(coupling_params.particle_count, coupling_params.attachment_count);
    if (i >= work) return;

    float max_step = max(coupling_params.max_position_correction, 0.0);
    float ratio = max(coupling_params.max_rigid_mass_ratio, 1.0);

    if (i < coupling_params.particle_count) {
        uint phase = particle_meta[i].z;
        if (rigid_surface_enabled(phase)) {
            float3 p = particle_predicted[i].xyz;
            float wp = effective_surface_inv_mass(i, particle_predicted[i].w);
            for (uint b = 0u; b < coupling_params.rigid_count; ++b) {
                XpbdRigidBodyState body = bodies[b];
                if (!body_is_dynamic(body)) continue;
                float depth;
                float3 n, r;
                rigid_contact_pose(body, body.pred_com_sdf_off.xyz, body.pred_rot_xyzw, p, depth, n, r);
                if (depth <= 0.0) continue;
                float3 angular_j = cross(r, n);
                float body_w = body.com_inv_mass.w + dot(angular_j, world_inv_inertia_rot(body, body.pred_rot_xyzw, angular_j));
                float eff_wp = (wp > 0.0 && body_w > 0.0) ? clamp(wp, body_w / ratio, body_w * ratio) : wp;
                float alpha = max(coupling_params.rigid_compliance, 0.0) * coupling_params.inv_dt * coupling_params.inv_dt;
                float w_soft = max(eff_wp + alpha, body_w / ratio + 1e-6);
                float kappa = min(body.com_inv_mass.w / w_soft, ratio);
                float corr = (max_step > 0.0) ? min(depth, max_step) : depth;
                schur_add(b, n, angular_j, -corr, kappa * XPBD_SCHUR_NORM);
            }
        }
    }

    if (i < coupling_params.attachment_count) {
        uint4 meta = attachment_meta[i];
        uint particle = meta.x;
        uint body_index = meta.y;
        XpbdRigidBodyState body = bodies[body_index];
        if (body_is_dynamic(body)) {
            float3 local = attachment_offsets[i].xyz;
            float3 q = body.pred_com_sdf_off.xyz + quat_rotate(body.pred_rot_xyzw, local);
            float3 delta = particle_predicted[particle].xyz - q;
            float distance = length(delta);
            if (distance > 1e-8) {
                float3 n = delta / distance;
                float wp = effective_surface_inv_mass(particle, particle_predicted[particle].w);
                float3 r = q - body.pred_com_sdf_off.xyz;
                float3 angular_j = cross(r, n);
                float body_w = body.com_inv_mass.w + dot(angular_j, world_inv_inertia_rot(body, body.pred_rot_xyzw, angular_j));
                float eff_wp = (wp > 0.0 && body_w > 0.0) ? clamp(wp, body_w / ratio, body_w * ratio) : wp;
                float alpha = max(attachment_offsets[i].w, 0.0) * coupling_params.inv_dt * coupling_params.inv_dt;
                float w_soft = max(eff_wp + alpha, body_w / ratio + 1e-6);
                float kappa = min(body.com_inv_mass.w / w_soft, ratio);
                float corr = (max_step > 0.0) ? min(distance, max_step) : distance;
                schur_add(body_index, n, angular_j, corr, kappa * XPBD_SCHUR_NORM);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_rigid_project(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= coupling_params.rigid_count) return;
    uint base_a = b * 21u;
    uint base_g = b * 6u;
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
            float3 linear_step = float3(x[0], x[1], x[2]);
            float linear_length = length(linear_step);
            float linear_cap = max(coupling_params.max_position_correction, 0.0);
            if (linear_cap > 0.0 && linear_length > linear_cap) linear_step *= linear_cap / linear_length;
            float3 angular_step = float3(x[3], x[4], x[5]);
            float angular_length = length(angular_step);
            float angular_cap = max(linear_cap * 4.0, 0.25);
            if (angular_length > angular_cap) angular_step *= angular_cap / angular_length;
            if (all(isfinite(linear_step)) && all(isfinite(angular_step))) {
                body.pred_com_sdf_off.xyz += linear_step;
                body.pred_rot_xyzw = quat_integrate(body.pred_rot_xyzw, angular_step, 1.0);
                bodies[b] = body;
            }
        }
    }
    for (uint i = 0u; i < 6u; ++i) schur_g[base_g + i] = 0;
    for (uint i = 0u; i < 21u; ++i) schur_A[base_a + i] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_apply_accum(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.particle_capacity) return;
    float weight = max(decode_atomic_float(accum, i * 8u + 7u), 1.0);
    float max_step = max(coupling_params.max_position_correction, 0.0);

    if (coupling_params.stage == 0u) {
        float4 p = particle_predicted[i];
        float3 dp = float3(
            decode_atomic_float(accum, i * 8u + 0u),
            decode_atomic_float(accum, i * 8u + 1u),
            decode_atomic_float(accum, i * 8u + 2u)) / weight;
        float dp_length = length(dp);
        if (max_step > 0.0 && dp_length > max_step) dp *= max_step / dp_length;
        if (all(isfinite(dp))) p.xyz += dp;

        uint phase = particle_meta[i].z;
        if ((phase & XPBD_PHASE_FLUID) != 0u) {
            float r = max(p.w, 0.001);
            float3 dmin = float3(coupling_params.domain_min_x, coupling_params.domain_min_y, coupling_params.domain_min_z) + r;
            float3 dmax = float3(coupling_params.domain_max_x, coupling_params.domain_max_y, coupling_params.domain_max_z) - r;
            p.xyz = clamp(p.xyz, dmin, dmax);
        } else if (i < coupling_params.particle_count && coupling_params.rigid_count > 0u && rigid_surface_enabled(phase)) {
            // Exact Schur back-substitution: project cloth/hair particle out of updated rigid bodies.
            float wp = effective_surface_inv_mass(i, p.w);
            if (wp > 0.0) {
                float alpha = max(coupling_params.rigid_compliance, 0.0) * coupling_params.inv_dt * coupling_params.inv_dt;
                float frac_move = wp / max(wp + alpha, 1e-6);
                for (uint b = 0u; b < coupling_params.rigid_count; ++b) {
                    XpbdRigidBodyState body = bodies[b];
                    float depth;
                    float3 n, r;
                    rigid_contact_pose(body, body.pred_com_sdf_off.xyz, body.pred_rot_xyzw, p.xyz, depth, n, r);
                    if (depth > 0.0) {
                        float corr = depth * frac_move;
                        if (max_step > 0.0) corr = min(corr, max_step);
                        p.xyz += n * corr;
                    }
                }
            }
        }
        particle_predicted[i] = p;
    } else {
        float4 v = particle_velocities[i];
        float3 dv = float3(
            decode_atomic_float(accum, i * 8u + 3u),
            decode_atomic_float(accum, i * 8u + 4u),
            decode_atomic_float(accum, i * 8u + 5u)) / weight;
        float dv_len = length(dv);
        if (dv_len > 50.0) dv *= 50.0 / dv_len;
        if (all(isfinite(dv))) v.xyz += dv;
        particle_velocities[i] = v;
        if (coupling_params.stage == 2u) {
            float max_dw = max(coupling_params.wetness_rate * coupling_params.dt, 0.0);
            float dw = clamp(decode_atomic_float(accum, i * 8u + 6u), 0.0, max_dw);
            wetness[i] = clamp(wetness[i] + dw, 0.0, 1.0);
        }
    }
    for (uint k = 0u; k < 8u; ++k) accum[i * 8u + k] = 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_post_velocity(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.particle_capacity || active[i] == 0u) return;
    if ((particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float4 fluid_p = particle_positions[i];
    float3 p = fluid_p.xyz;
    float radius = max(fluid_p.w, 0.001);
    float wf = max(coupling_params.fluid_inv_mass, 1e-6);
    float3 fluid_v = particle_velocities[i].xyz;
    float interact_r = radius * 2.5 + coupling_params.surface_thickness;
    float ratio = max(coupling_params.max_effective_mass_ratio, 1.0);
    int3 center = int3(floor(p / max(coupling_params.surface_cell_size, 1e-6)));
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                uint tri_id = surface_hash_heads[coupling_hash_cell(center + int3(x, y, z))];
                uint guard = 0u;
                while (tri_id != 0xFFFFFFFFu && guard++ < COUPLING_MAX_CHAIN) {
                    uint4 tri = surface_primitives[tri_id];
                    uint phase = particle_meta[tri.x].z;
                    if (fluid_surface_enabled(phase)) {
                        float3 weights, n;
                        float distance;
                        if (closest_surface_in_range(p, tri, interact_r, weights, n, distance)) {
                            float contact = clamp((interact_r - distance) / max(interact_r, 1e-6), 0.0, 1.0);
                            float wet_step = coupling_params.wetness_rate * coupling_params.dt * contact;
                            if (weights.x > 0.0) add_wetness_delta(tri.x, wet_step * weights.x);
                            if (weights.y > 0.0) add_wetness_delta(tri.y, wet_step * weights.y);
                            if (tri.y != tri.z && weights.z > 0.0) add_wetness_delta(tri.z, wet_step * weights.z);

                            float wa = effective_surface_inv_mass(tri.x, particle_positions[tri.x].w);
                            float wb = effective_surface_inv_mass(tri.y, particle_positions[tri.y].w);
                            float wc = (tri.y == tri.z) ? 0.0 : effective_surface_inv_mass(tri.z, particle_positions[tri.z].w);
                            float raw_surface_w = weights.x * weights.x * wa + weights.y * weights.y * wb + weights.z * weights.z * wc;
                            float surface_w = raw_surface_w;
                            float surface_scale = 1.0;
                            if (raw_surface_w > 0.0 && wf > 0.0) {
                                surface_w = clamp(raw_surface_w, wf / ratio, wf * ratio);
                                surface_scale = surface_w / raw_surface_w;
                            }
                            float blend = clamp(coupling_params.fluid_drag * coupling_params.dt, 0.0, 0.5) * contact;
                            float3 surface_v = weights.x * particle_velocities[tri.x].xyz
                                             + weights.y * particle_velocities[tri.y].xyz
                                             + weights.z * particle_velocities[tri.z].xyz;
                            float3 relative = surface_v - fluid_v;
                            float inv_sum_w = 1.0 / max(wf + surface_w, 1e-6);
                            float3 impulse = relative * (blend * inv_sum_w);
                            add_velocity_delta(i, impulse * wf, 1.0);
                            float3 buoy = -float3(coupling_params.gravity_x, coupling_params.gravity_y, coupling_params.gravity_z)
                                          * (coupling_params.buoyancy * coupling_params.dt * contact);
                            if (wa > 0.0 && weights.x > 0.0) {
                                add_velocity_delta(tri.x, -impulse * (weights.x * wa * surface_scale) + buoy * weights.x, weights.x);
                            }
                            if (wb > 0.0 && weights.y > 0.0) {
                                add_velocity_delta(tri.y, -impulse * (weights.y * wb * surface_scale) + buoy * weights.y, weights.y);
                            }
                            if (wc > 0.0 && weights.z > 0.0) {
                                add_velocity_delta(tri.z, -impulse * (weights.z * wc * surface_scale) + buoy * weights.z, weights.z);
                            }
                        }
                    }
                    tri_id = surface_hash_next[tri_id];
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_rigid_velocity(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.particle_count) return;
    uint phase = particle_meta[i].z;
    if (!rigid_surface_enabled(phase)) return;
    float3 p = particle_positions[i].xyz;
    float wp = effective_surface_inv_mass(i, particle_positions[i].w);
    float3 v = particle_velocities[i].xyz;
    float ratio = max(coupling_params.max_rigid_mass_ratio, 1.0);
    float blend = clamp(coupling_params.rigid_friction * coupling_params.dt, 0.0, 0.25);
    if (blend <= 0.0) return;

    for (uint b = 0u; b < coupling_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        float depth;
        float3 n, r;
        rigid_contact_pose(body, body.com_inv_mass.xyz, body.rot_xyzw, p, depth, n, r);
        if (depth < -coupling_params.surface_thickness) continue;
        float3 body_v = body.vel_flags.xyz + cross(body.omega_shape.xyz, r);
        float3 relative = v - body_v;
        float3 tangent = relative - n * dot(relative, n);
        float tan_len = length(tangent);
        if (tan_len <= 1e-8) continue;
        float3 t_dir = tangent / tan_len;
        bool dyn = body_is_dynamic(body);
        if (!dyn) {
            if (wp > 0.0) add_velocity_delta(i, -tangent * blend, 1.0);
            continue;
        }
        float3 r_cross_t = cross(r, t_dir);
        float body_w = body.com_inv_mass.w + dot(r_cross_t, world_inv_inertia_rot(body, body.rot_xyzw, r_cross_t));
        float eff_wp = (wp > 0.0 && body_w > 0.0) ? clamp(wp, body_w / ratio, body_w * ratio) : wp;
        float denom = max(eff_wp + body_w, 1e-6);
        float j_mag = min(blend * tan_len / denom, 20.0);
        float3 impulse = t_dir * j_mag;
        if (wp > 0.0) add_velocity_delta(i, -impulse * eff_wp, 1.0);
        float3 torque = cross(r, impulse);
        uint base = b * 6u;
        atomic_add_float(drag_impulse, base + 0u, impulse.x);
        atomic_add_float(drag_impulse, base + 1u, impulse.y);
        atomic_add_float(drag_impulse, base + 2u, impulse.z);
        atomic_add_float(drag_impulse, base + 3u, torque.x);
        atomic_add_float(drag_impulse, base + 4u, torque.y);
        atomic_add_float(drag_impulse, base + 5u, torque.z);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_attachment_velocity(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= coupling_params.attachment_count) return;
    uint4 meta = attachment_meta[i];
    uint particle = meta.x;
    uint body_index = meta.y;
    XpbdRigidBodyState body = bodies[body_index];
    float3 r = quat_rotate(body.rot_xyzw, attachment_offsets[i].xyz);
    float3 body_v = body.vel_flags.xyz + cross(body.omega_shape.xyz, r);
    float3 relative = particle_velocities[particle].xyz - body_v;
    float rel_len = length(relative);
    float blend = clamp(coupling_params.rigid_friction * coupling_params.dt, 0.0, 0.25);
    if (rel_len <= 1e-8 || blend <= 0.0) return;
    float3 dir = relative / rel_len;
    float wp = effective_surface_inv_mass(particle, particle_positions[particle].w);
    bool dyn = body_is_dynamic(body);
    if (!dyn) {
        if (wp > 0.0) add_velocity_delta(particle, -relative * blend, 1.0);
        return;
    }
    float ratio = max(coupling_params.max_rigid_mass_ratio, 1.0);
    float3 r_cross_d = cross(r, dir);
    float body_w = body.com_inv_mass.w + dot(r_cross_d, world_inv_inertia_rot(body, body.rot_xyzw, r_cross_d));
    float eff_wp = (wp > 0.0 && body_w > 0.0) ? clamp(wp, body_w / ratio, body_w * ratio) : wp;
    float denom = max(eff_wp + body_w, 1e-6);
    float j_mag = min(blend * rel_len / denom, 20.0);
    float3 impulse = dir * j_mag;
    if (wp > 0.0) add_velocity_delta(particle, -impulse * eff_wp, 1.0);
    float3 torque = cross(r, impulse);
    uint base = body_index * 6u;
    atomic_add_float(drag_impulse, base + 0u, impulse.x);
    atomic_add_float(drag_impulse, base + 1u, impulse.y);
    atomic_add_float(drag_impulse, base + 2u, impulse.z);
    atomic_add_float(drag_impulse, base + 3u, torque.x);
    atomic_add_float(drag_impulse, base + 4u, torque.y);
    atomic_add_float(drag_impulse, base + 5u, torque.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void coupling_rigid_drag_apply(uint3 dispatch_id : SV_DispatchThreadID) {
    uint b = dispatch_id.x;
    if (b >= coupling_params.rigid_count) return;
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
