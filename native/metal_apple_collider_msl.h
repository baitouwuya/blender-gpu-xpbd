// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "metal_apple_kernels.h"

#if defined(__APPLE__) && defined(__OBJC__)

static constexpr char apple_msl_collider_common[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float3 collider_normalize_or(float3 v, float3 fallback) {
    float d2 = dot(v, v);
    return d2 > 1e-18f ? v * rsqrt(d2) : fallback;
}
)MSL";

static constexpr char apple_msl_interp_collider[] = R"MSL(
struct InterpColliderPC {
    int num_coll_verts, num_weld_coll_verts;
    float alpha_prev, alpha, inv_frame_dt;
};

kernel void xpbd_interp_collider(
    const device packed_float3* prev          [[buffer(0)]],
    const device packed_float3* curr          [[buffer(1)]],
    device packed_float3* prev_sub            [[buffer(2)]],
    device packed_float3* pos                 [[buffer(3)]],
    device packed_float3* vel                 [[buffer(4)]],
    device packed_int3* weld_accum            [[buffer(5)]],
    constant InterpColliderPC& pc             [[buffer(30)]],
    uint i                                   [[thread_position_in_grid]]) {
    if (i < uint(pc.num_weld_coll_verts)) weld_accum[i] = packed_int3(0);
    if (i >= uint(pc.num_coll_verts)) return;
    float3 a = float3(prev[i]), b = float3(curr[i]);
    prev_sub[i] = packed_float3(mix(a, b, pc.alpha_prev));
    pos[i] = packed_float3(mix(a, b, pc.alpha));
    vel[i] = packed_float3((b - a) * pc.inv_frame_dt);
}
)MSL";

static constexpr char apple_msl_build_coll_leaves[] = R"MSL(
struct BuildColliderLeavesPC { int num_coll_tris; float aabb_pad; };

inline void add_collider_weld_normal(device atomic_int* accum, int id, float3 normal, float angle) {
    int3 fp = int3(rint(normal * (angle * 1048576.0f)));
    device atomic_int* dst = accum + 3 * id;
    atomic_fetch_add_explicit(dst + 0, fp.x, memory_order_relaxed);
    atomic_fetch_add_explicit(dst + 1, fp.y, memory_order_relaxed);
    atomic_fetch_add_explicit(dst + 2, fp.z, memory_order_relaxed);
}

kernel void xpbd_build_coll_leaves(
    const device packed_int3* tris           [[buffer(0)]],
    const device int* raw_to_weld            [[buffer(1)]],
    const device packed_float3* pos          [[buffer(2)]],
    const device int* tri_to_leaf            [[buffer(3)]],
    device packed_float3* tri_normals        [[buffer(4)]],
    device atomic_int* weld_accum            [[buffer(5)]],
    device packed_float3* bvh_min            [[buffer(6)]],
    device packed_float3* bvh_max            [[buffer(7)]],
    constant BuildColliderLeavesPC& pc       [[buffer(30)]],
    uint t                                  [[thread_position_in_grid]]) {
    if (t >= uint(pc.num_coll_tris)) return;
    int3 ids = int3(tris[t]);
    float3 a = float3(pos[ids.x]), b = float3(pos[ids.y]), c = float3(pos[ids.z]);
    float3 ab = b - a, ac = c - a, bc = c - b;
    float3 nf = collider_normalize_or(cross(ab, ac), float3(0.0f, 0.0f, 1.0f));
    tri_normals[t] = packed_float3(nf);

    float3 u_ab = collider_normalize_or(ab, float3(1.0f, 0.0f, 0.0f));
    float3 u_ac = collider_normalize_or(ac, float3(0.0f, 1.0f, 0.0f));
    float3 u_bc = collider_normalize_or(bc, float3(0.0f, 0.0f, 1.0f));
    float ang_a = acos(clamp(dot(u_ab, u_ac), -1.0f, 1.0f));
    float ang_b = acos(clamp(-dot(u_ab, u_bc), -1.0f, 1.0f));
    float ang_c = max(0.0f, 3.14159265f - ang_a - ang_b);
    add_collider_weld_normal(weld_accum, raw_to_weld[ids.x], nf, ang_a);
    add_collider_weld_normal(weld_accum, raw_to_weld[ids.y], nf, ang_b);
    add_collider_weld_normal(weld_accum, raw_to_weld[ids.z], nf, ang_c);

    int leaf = tri_to_leaf[t];
    bvh_min[leaf] = packed_float3(min(a, min(b, c)) - pc.aabb_pad);
    bvh_max[leaf] = packed_float3(max(a, max(b, c)) + pc.aabb_pad);
}
)MSL";

static constexpr char apple_msl_norm_coll[] = R"MSL(
kernel void xpbd_norm_coll(
    const device packed_int3* weld_accum      [[buffer(0)]],
    device packed_float3* weld_normals        [[buffer(1)]],
    constant int& num_weld_coll_verts         [[buffer(30)]],
    uint i                                   [[thread_position_in_grid]]) {
    if (i >= uint(num_weld_coll_verts)) return;
    float3 n = float3(int3(weld_accum[i])) * (1.0f / 1048576.0f);
    weld_normals[i] = packed_float3(collider_normalize_or(n, float3(0.0f, 0.0f, 1.0f)));
}
)MSL";

static constexpr char apple_msl_refit_bvh_level[] = R"MSL(
struct RefitColliderPC { int offset, count; };

kernel void xpbd_refit_bvh_level(
    const device int* internal_nodes          [[buffer(0)]],
    const device int* bvh_left                [[buffer(1)]],
    const device int* bvh_right               [[buffer(2)]],
    device packed_float3* bvh_min             [[buffer(3)]],
    device packed_float3* bvh_max             [[buffer(4)]],
    constant RefitColliderPC& pc              [[buffer(30)]],
    uint k                                   [[thread_position_in_grid]]) {
    if (k >= uint(pc.count)) return;
    int node = internal_nodes[pc.offset + k];
    int l = bvh_left[node], r = bvh_right[node];
    bvh_min[node] = packed_float3(min(float3(bvh_min[l]), float3(bvh_min[r])));
    bvh_max[node] = packed_float3(max(float3(bvh_max[l]), float3(bvh_max[r])));
}
)MSL";

inline constexpr auto g_apple_msl_interp_collider = apple_msl_source(apple_msl_collider_common, apple_msl_interp_collider);
inline constexpr auto g_apple_msl_build_coll_leaves = apple_msl_source(apple_msl_collider_common, apple_msl_build_coll_leaves);
inline constexpr auto g_apple_msl_norm_coll = apple_msl_source(apple_msl_collider_common, apple_msl_norm_coll);
inline constexpr auto g_apple_msl_refit_bvh_level = apple_msl_source(apple_msl_collider_common, apple_msl_refit_bvh_level);

#endif
