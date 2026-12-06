// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"

[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(1,0)]] StructuredBuffer<float4> prev_pos;
[[vk::binding(2,0)]] StructuredBuffer<uint4> meta;
[[vk::binding(3,0)]] StructuredBuffer<uint4> surface_triangles;
[[vk::binding(4,0)]] StructuredBuffer<uint> surface_hash_heads;
[[vk::binding(5,0)]] StructuredBuffer<uint> surface_hash_next;
[[vk::binding(6,0)]] StructuredBuffer<float4> surface_props;
[[vk::binding(7,0)]] RWStructuredBuffer<XpbdAtomicScalar> accum;

static const uint XPBD_PARTICLE_ACTIVE = 256u;
static const uint XPBD_PARTICLE_SURFACE = 1024u;
static const uint SOFT_BODY_HASH_RADIUS = 1u;
static const uint SOFT_BODY_MAX_HASH_CHAIN = 64u;

uint soft_body_surface_hash_cell(int3 cell) {
    uint h = uint(cell.x) * 73856093u;
    h ^= uint(cell.y) * 19349663u;
    h ^= uint(cell.z) * 83492791u;
    return h & max(sb.surface_hash_size > 1u ? sb.surface_hash_size - 1u : 0u, 0u);
}

void closest_surface(
    float3 p,
    uint4 tri,
    out float3 q,
    out float3 weights,
    out float3 face_normal,
    out float distance,
    out float signed_distance,
    out bool face_interior
) {
    float3 a = pred[tri.x].xyz;
    float3 b = pred[tri.y].xyz;
    float3 c = pred[tri.z].xyz;

    if (tri.y == tri.z) {
        float3 ab = b - a;
        float denom = max(dot(ab, ab), 1e-20);
        float t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
        q = a + t * ab;
        weights = float3(1.0 - t, t, 0.0);
        float3 delta = p - q;
        distance = length(delta);
        face_normal = distance > 1e-8
            ? delta / distance
            : normalize(cross(ab, float3(0.0, 0.0, 1.0)) + float3(1e-20, 0.0, 0.0));
        signed_distance = distance;
        face_interior = false;
        return;
    }

    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);

    if (d1 <= 0.0 && d2 <= 0.0) {
        q = a;
        weights = float3(1.0, 0.0, 0.0);
    } else {
        float3 bp = p - b;
        float d3 = dot(ab, bp);
        float d4 = dot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) {
            q = b;
            weights = float3(0.0, 1.0, 0.0);
        } else {
            float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                float v = d1 / max(d1 - d3, 1e-20);
                q = a + v * ab;
                weights = float3(1.0 - v, v, 0.0);
            } else {
                float3 cp = p - c;
                float d5 = dot(ab, cp);
                float d6 = dot(ac, cp);
                if (d6 >= 0.0 && d5 <= d6) {
                    q = c;
                    weights = float3(0.0, 0.0, 1.0);
                } else {
                    float vb = d5 * d2 - d1 * d6;
                    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                        float w = d2 / max(d2 - d6, 1e-20);
                        q = a + w * ac;
                        weights = float3(1.0 - w, 0.0, w);
                    } else {
                        float va = d3 * d6 - d5 * d4;
                        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
                            float w = (d4 - d3) /
                                      max((d4 - d3) + (d5 - d6), 1e-20);
                            q = b + w * (c - b);
                            weights = float3(0.0, 1.0 - w, w);
                        } else {
                            float denom = max(va + vb + vc, 1e-20);
                            float v = vb / denom;
                            float w = vc / denom;
                            q = a + ab * v + ac * w;
                            weights = float3(1.0 - v - w, v, w);
                        }
                    }
                }
            }
        }
    }

    float3 delta = p - q;
    distance = length(delta);
    float3 raw_normal = cross(ab, ac);
    float face_length = length(raw_normal);
    face_normal = face_length > 1e-8
        ? raw_normal / face_length
        : float3(0.0, 0.0, 1.0);

    signed_distance = dot(delta, face_normal);
    face_interior =
        weights.x > 1e-4 &&
        weights.y > 1e-4 &&
        weights.z > 1e-4;
}

void add_surface_delta(uint index, float3 delta, float contrib) {
    if (contrib <= 1e-4 || !all(isfinite(delta))) return;
    atomic_add_float(accum, index * 8u + 0u, delta.x);
    atomic_add_float(accum, index * 8u + 1u, delta.y);
    atomic_add_float(accum, index * 8u + 2u, delta.z);
    atomic_add_float(accum, index * 8u + 7u, contrib);
}

[shader("compute")] [numthreads(256,1,1)]
void soft_body_surface_collision(uint3 tid:SV_DispatchThreadID) {
    if (tid.x >= sb.particle_count || sb.surface_hash_size == 0u)
        return;

    uint i = sb.particle_offset + tid.x;
    uint particle_flags = meta[i].w;
    if ((particle_flags & (XPBD_PARTICLE_ACTIVE | XPBD_PARTICLE_SURFACE)) !=
        (XPBD_PARTICLE_ACTIVE | XPBD_PARTICLE_SURFACE))
        return;

    float4 source = pred[i];
    float source_inv_mass = max(source.w, 0.0);
    uint source_entity = meta[i].x;
    float3 point = source.xyz;

    float best_distance = 1e30;
    float best_penetration = 0.0;
    float best_alignment = -1e30;
    uint4 best_triangle = uint4(0u, 0u, 0u, 0u);
    float3 best_weights = float3(0.0, 0.0, 0.0);
    float3 best_normal = float3(0.0, 0.0, 1.0);
    float best_target_friction = 0.0;

    float3 prev_point = prev_pos[i].xyz;
    float source_thickness = max(surface_props[i].x, 0.0);
    int3 center = int3(floor(point / max(sb.surface_cell_size, 1e-6)));

    for (int z = -int(SOFT_BODY_HASH_RADIUS); z <= int(SOFT_BODY_HASH_RADIUS); ++z) {
        for (int y = -int(SOFT_BODY_HASH_RADIUS); y <= int(SOFT_BODY_HASH_RADIUS); ++y) {
            for (int x = -int(SOFT_BODY_HASH_RADIUS); x <= int(SOFT_BODY_HASH_RADIUS); ++x) {
                uint tri_id = surface_hash_heads[
                    soft_body_surface_hash_cell(center + int3(x, y, z))];
                uint guard = 0u;

                while (tri_id != 0xffffffffu && guard++ < SOFT_BODY_MAX_HASH_CHAIN) {
                    uint4 tri = surface_triangles[tri_id];

                    if (tri.w != source_entity &&
                        (meta[tri.x].w & XPBD_PARTICLE_ACTIVE) != 0u) {
                        float3 q;
                        float3 weights;
                        float3 face_normal;
                        float distance;
                        float signed_distance;
                        bool face_interior;
                        closest_surface(point, tri, q, weights, face_normal, distance, signed_distance, face_interior);

                        float target_thickness =
                            weights.x * max(surface_props[tri.x].x, 0.0) +
                            weights.y * max(surface_props[tri.y].x, 0.0) +
                            weights.z * max(surface_props[tri.z].x, 0.0);
                        float reach = source_thickness + target_thickness;
                        float max_pen = max(reach * 3.0, 0.45 * sb.surface_cell_size);

                        bool valid_contact = false;
                        float3 contact_normal = face_normal;
                        float penetration = 0.0;
                        float alignment = 0.0;

                        if (signed_distance < 0.0) {
                            // Point is behind the triangle plane (interior, edge, or vertex).
                            // Accept shallow crossings of front-facing triangles using prev_pos to reject far back-faces.
                            if (distance <= max_pen && (-signed_distance) <= max_pen) {
                                float3 pa = prev_pos[tri.x].xyz;
                                float3 pb = prev_pos[tri.y].xyz;
                                float3 pc = prev_pos[tri.z].xyz;
                                float3 pq = weights.x * pa + weights.y * pb + weights.z * pc;
                                float3 pn_raw = cross(pb - pa, pc - pa);
                                float pn_len = length(pn_raw);
                                float3 pn = pn_len > 1e-8 ? pn_raw / pn_len : face_normal;
                                float prev_sd = dot(prev_point - pq, pn);
                                if (prev_sd >= -max(reach, 0.25 * sb.surface_cell_size)) {
                                    valid_contact = true;
                                    contact_normal = face_normal;
                                    penetration = reach - signed_distance;
                                    alignment = prev_sd + (face_interior ? 0.02 : 0.0);
                                }
                            }
                        } else if (distance < reach) {
                            // Point is in front of the outward-wound triangle plane within contact thickness.
                            float3 delta = point - q;
                            if (distance > 1e-8) {
                                float3 dir = delta / distance;
                                float nd = dot(dir, face_normal);
                                valid_contact = true;
                                contact_normal = nd > 0.15 ? dir : face_normal;
                                penetration = reach - distance;
                                alignment = nd + (face_interior ? 0.5 : 0.0);
                            } else {
                                valid_contact = true;
                                contact_normal = face_normal;
                                penetration = reach;
                                alignment = 1.0 + (face_interior ? 0.5 : 0.0);
                            }
                        }

                        bool better = false;
                        if (valid_contact && penetration > 0.0) {
                            if (distance < best_distance - 1e-4) {
                                better = true;
                            } else if (abs(distance - best_distance) <= 1e-4 &&
                                       (penetration > best_penetration + 1e-5 ||
                                        (abs(penetration - best_penetration) <= 1e-5 && alignment > best_alignment))) {
                                better = true;
                            }
                        }
                        if (better) {
                            best_distance = distance;
                            best_penetration = penetration;
                            best_alignment = alignment;
                            best_triangle = tri;
                            best_weights = weights;
                            best_normal = contact_normal;
                            best_target_friction =
                                weights.x * max(surface_props[tri.x].y, 0.0) +
                                weights.y * max(surface_props[tri.y].y, 0.0) +
                                weights.z * max(surface_props[tri.z].y, 0.0);
                        }
                    }

                    tri_id = surface_hash_next[tri_id];
                }
            }
        }
    }

    if (best_penetration <= 0.0)
        return;

    uint i0 = best_triangle.x;
    uint i1 = best_triangle.y;
    uint i2 = best_triangle.z;

    float w0 = max(pred[i0].w, 0.0);
    float w1 = max(pred[i1].w, 0.0);
    float w2 = max(pred[i2].w, 0.0);

    float denom =
        source_inv_mass +
        best_weights.x * best_weights.x * w0 +
        best_weights.y * best_weights.y * w1 +
        best_weights.z * best_weights.z * w2;

    if (denom <= 1e-8)
        return;

    float max_correction = max(0.015, 0.45 * max(sb.surface_cell_size, 0.02));
    float normal_correction = min(0.72 * best_penetration, max_correction);

    float3 source_motion = point - prev_pos[i].xyz;
    float3 target_motion =
        best_weights.x * (pred[i0].xyz - prev_pos[i0].xyz) +
        best_weights.y * (pred[i1].xyz - prev_pos[i1].xyz) +
        best_weights.z * (pred[i2].xyz - prev_pos[i2].xyz);

    float3 relative_motion = source_motion - target_motion;
    float3 tangent = relative_motion -
                     best_normal * dot(relative_motion, best_normal);
    float tangent_length = length(tangent);

    float friction =
        clamp(0.5 * (max(surface_props[i].y, 0.0) + best_target_friction), 0.0, 2.0);
    float friction_length = min(tangent_length, friction * normal_correction);
    float3 friction_correction =
        tangent_length > 1e-8
            ? -tangent * (friction_length / tangent_length)
            : float3(0.0, 0.0, 0.0);

    float3 correction = best_normal * normal_correction + friction_correction;
    float correction_length = length(correction);
    if (correction_length > max_correction)
        correction *= max_correction / correction_length;

    float3 weighted_correction = correction / denom;
    add_surface_delta(i, source_inv_mass * weighted_correction, 1.0);
    add_surface_delta(
        i0,
        -best_weights.x * w0 * weighted_correction,
        best_weights.x);
    add_surface_delta(
        i1,
        -best_weights.y * w1 * weighted_correction,
        best_weights.y);
    add_surface_delta(
        i2,
        -best_weights.z * w2 * weighted_correction,
        best_weights.z);
}
