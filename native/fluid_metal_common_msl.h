// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "fluid_types.h"
#include <stddef.h>

namespace fluid_metal {

// One frame's constants for setBytes at index 0. Spatial quantities are in
// particle spacings; angular velocity is still in radians per second.
struct DispatchParams {
    FluidGrid grid;
    FluidVec3 gravity;
    int capacity, frame_index, num_bvh_nodes, num_bodies, num_outflows, num_samples;
    float dt, inv_dt, alpha, pair_sep, obs_clearance, obs_friction, xsph_blend, vort_eps_dt;
};
static_assert(sizeof(DispatchParams) == 92 && alignof(DispatchParams) == 4);
static_assert(offsetof(DispatchParams, grid) == 0 && offsetof(DispatchParams, gravity) == 24 &&
              offsetof(DispatchParams, capacity) == 36 && offsetof(DispatchParams, frame_index) == 40 &&
              offsetof(DispatchParams, num_bvh_nodes) == 44 && offsetof(DispatchParams, num_bodies) == 48 &&
              offsetof(DispatchParams, num_outflows) == 52 && offsetof(DispatchParams, num_samples) == 56 &&
              offsetof(DispatchParams, dt) == 60 && offsetof(DispatchParams, inv_dt) == 64 &&
              offsetof(DispatchParams, alpha) == 68 && offsetof(DispatchParams, pair_sep) == 72 &&
              offsetof(DispatchParams, obs_clearance) == 76 && offsetof(DispatchParams, obs_friction) == 80 &&
              offsetof(DispatchParams, xsph_blend) == 84 && offsetof(DispatchParams, vort_eps_dt) == 88);

// Stable slot numbers in the kernel signatures below and in the other fragments.
// Bin receives the current position buffer in buf_pred. All sorted buffers
// are scratch; the fixed particle slots and prediction/velocity swaps remain
// canonical. Cell starts has a terminal entry containing the active count.
enum BufferIndex : unsigned {
    buf_params = 0, buf_active = 1, buf_pos = 2, buf_vel = 3, buf_pred = 4,
    buf_corrected = 5, buf_lambda = 6, buf_pos_delta = 7, buf_cell_counts = 8, buf_slot_bin = 9,
    buf_free_slots = 10, buf_free_top = 11, buf_outflows = 12, buf_samples = 13,
    buf_bvh_nodes = 14, buf_tris = 15, buf_bodies = 16, buf_sdf_pool = 17,
    buf_status = 18, buf_omega = 19, buf_out_vel = 20, buf_cell_starts = 21,
    buf_sorted_slots = 22, buf_sorted_pos = 23, buf_sorted_vel = 24, buf_block_offsets = 25,
};

// Both scan levels dispatch exactly eight 32-wide SIMD groups per block.
inline constexpr unsigned scan_threads = 256;
inline constexpr unsigned scan_tile = 4 * scan_threads;
inline constexpr unsigned scan_max_blocks = 16 * scan_threads;
static_assert(GPUXPBD_FLUID_MAX_CELLS <= scan_tile * scan_max_blocks);

// Concatenate common_msl, particles_msl, bodies_msl in that order. Use MSL 3.0
// and safe/precise math. The host clears cell counts before each bin and status
// to zero before the frame, and orders dependent dispatches (including fills).
// Bind every declared argument; dummy storage for count-zero scene buffers and
// the disabled vorticity input is never dereferenced. CPU readback after GPU
// completion handles world-space fma, inactive slots, counts and body poses.
inline constexpr char common_msl[] = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct FluidMat3 { float m[9]; };
struct GpuXpbdFluidEmitterSample {
    packed_float3 pos, vel;
    int frame_start, frame_end;
};
struct GpuXpbdFluidOutflow {
    packed_float3 center;
    FluidMat3 inv_basis;
    int frame_start, frame_end;
};
struct FluidGrid {
    packed_float3 size;
    int nx, ny, nz;
};
struct FluidBvhNode {
    packed_float3 bmin;
    int left_or_tri;
    packed_float3 bmax;
    int right;
};
struct FluidTri {
    packed_float3 a, b, c, normal;
    uint flags;
};

// GPU-only atomic views of the float/int fields of the host's FluidBodyState.
// All accesses to these fields in the shaders, including resets, are atomic.
struct FluidAtomicVec3 { atomic_float x, y, z; };
struct FluidBodyState {
    int shape_type, hull_count;
    int sdf_nx, sdf_ny, sdf_nz, sdf_offset;
    float sdf_inv_h;
    packed_float3 sdf_origin;
    float radius, bound_radius, inv_mass, friction;
    FluidMat3 inertia_body, inv_inertia_body;
    packed_float3 com;
    packed_float4 rot; // xyzw
    packed_float3 vel, omega;
    packed_float3 pred_com;
    packed_float4 pred_rot;
    packed_float3 contact_com;
    packed_float4 contact_rot;
    packed_float3 delta_lin, delta_ang;
    atomic_float g_rhs[6], A_mat[21];
    FluidAtomicVec3 dv_linear_sum, dv_angular_sum;
    atomic_float weight_sum;
    float contact_scale;
    atomic_int contacts;
    packed_float3 hull_local[64];
};

struct DispatchParams {
    FluidGrid grid;
    packed_float3 gravity;
    int capacity, frame_index, num_bvh_nodes, num_bodies, num_outflows, num_samples;
    float dt, inv_dt, alpha, pair_sep, obs_clearance, obs_friction, xsph_blend, vort_eps_dt;
};

#define ABI_LAYOUT(T, S) static_assert(sizeof(T) == S && alignof(T) == 4, #T " ABI layout")
#define ABI_OFFSET(T, F, O) static_assert(__builtin_offsetof(T, F) == O, #T "::" #F " ABI offset")
ABI_LAYOUT(packed_float3, 12);
ABI_LAYOUT(packed_float4, 16);
ABI_LAYOUT(atomic_int, 4);
ABI_LAYOUT(atomic_uint, 4);
ABI_LAYOUT(atomic_float, 4);
ABI_LAYOUT(FluidAtomicVec3, 12);
ABI_OFFSET(FluidAtomicVec3, x, 0); ABI_OFFSET(FluidAtomicVec3, y, 4); ABI_OFFSET(FluidAtomicVec3, z, 8);
ABI_LAYOUT(FluidMat3, 36);
ABI_OFFSET(FluidMat3, m, 0);
ABI_LAYOUT(GpuXpbdFluidEmitterSample, 32);
ABI_OFFSET(GpuXpbdFluidEmitterSample, pos, 0); ABI_OFFSET(GpuXpbdFluidEmitterSample, vel, 12);
ABI_OFFSET(GpuXpbdFluidEmitterSample, frame_start, 24); ABI_OFFSET(GpuXpbdFluidEmitterSample, frame_end, 28);
ABI_LAYOUT(GpuXpbdFluidOutflow, 56);
ABI_OFFSET(GpuXpbdFluidOutflow, center, 0); ABI_OFFSET(GpuXpbdFluidOutflow, inv_basis, 12);
ABI_OFFSET(GpuXpbdFluidOutflow, frame_start, 48); ABI_OFFSET(GpuXpbdFluidOutflow, frame_end, 52);
ABI_LAYOUT(FluidGrid, 24);
ABI_OFFSET(FluidGrid, size, 0);
ABI_OFFSET(FluidGrid, nx, 12); ABI_OFFSET(FluidGrid, ny, 16); ABI_OFFSET(FluidGrid, nz, 20);
ABI_LAYOUT(FluidBvhNode, 32);
ABI_OFFSET(FluidBvhNode, bmin, 0); ABI_OFFSET(FluidBvhNode, left_or_tri, 12);
ABI_OFFSET(FluidBvhNode, bmax, 16); ABI_OFFSET(FluidBvhNode, right, 28);
ABI_LAYOUT(FluidTri, 52);
ABI_OFFSET(FluidTri, a, 0); ABI_OFFSET(FluidTri, b, 12); ABI_OFFSET(FluidTri, c, 24);
ABI_OFFSET(FluidTri, normal, 36); ABI_OFFSET(FluidTri, flags, 48);
ABI_LAYOUT(FluidBodyState, 1172);
#define BODY_OFFSET(F, O) ABI_OFFSET(FluidBodyState, F, O)
BODY_OFFSET(shape_type, 0); BODY_OFFSET(hull_count, 4);
BODY_OFFSET(sdf_nx, 8); BODY_OFFSET(sdf_ny, 12); BODY_OFFSET(sdf_nz, 16); BODY_OFFSET(sdf_offset, 20);
BODY_OFFSET(sdf_inv_h, 24); BODY_OFFSET(sdf_origin, 28);
BODY_OFFSET(radius, 40); BODY_OFFSET(bound_radius, 44); BODY_OFFSET(inv_mass, 48); BODY_OFFSET(friction, 52);
BODY_OFFSET(inertia_body, 56); BODY_OFFSET(inv_inertia_body, 92);
BODY_OFFSET(com, 128); BODY_OFFSET(rot, 140); BODY_OFFSET(vel, 156); BODY_OFFSET(omega, 168);
BODY_OFFSET(pred_com, 180); BODY_OFFSET(pred_rot, 192);
BODY_OFFSET(contact_com, 208); BODY_OFFSET(contact_rot, 220);
BODY_OFFSET(delta_lin, 236); BODY_OFFSET(delta_ang, 248);
BODY_OFFSET(g_rhs, 260); BODY_OFFSET(A_mat, 284);
BODY_OFFSET(dv_linear_sum, 368); BODY_OFFSET(dv_angular_sum, 380); BODY_OFFSET(weight_sum, 392);
BODY_OFFSET(contact_scale, 396); BODY_OFFSET(contacts, 400); BODY_OFFSET(hull_local, 404);
#undef BODY_OFFSET
ABI_LAYOUT(DispatchParams, 92);
#define PARAM_OFFSET(F, O) ABI_OFFSET(DispatchParams, F, O)
PARAM_OFFSET(grid, 0); PARAM_OFFSET(gravity, 24); PARAM_OFFSET(capacity, 36); PARAM_OFFSET(frame_index, 40);
PARAM_OFFSET(num_bvh_nodes, 44); PARAM_OFFSET(num_bodies, 48); PARAM_OFFSET(num_outflows, 52); PARAM_OFFSET(num_samples, 56);
PARAM_OFFSET(dt, 60); PARAM_OFFSET(inv_dt, 64); PARAM_OFFSET(alpha, 68); PARAM_OFFSET(pair_sep, 72);
PARAM_OFFSET(obs_clearance, 76); PARAM_OFFSET(obs_friction, 80); PARAM_OFFSET(xsph_blend, 84); PARAM_OFFSET(vort_eps_dt, 88);
#undef PARAM_OFFSET
#undef ABI_OFFSET
#undef ABI_LAYOUT

constant int FLUID_BODY_SPHERE = 0;
constant uint FLUID_TRI_CLOSED_SOLID = 1u;
constant uint FLUID_MAX_CELL_SCAN = 256u;
constant float SUPPORT_R2 = 4.0f;
constant float INV_H = 0.5f;
constant float INV_H2 = INV_H * INV_H;
constant float INV_REST_SUM = 1.0f / 5.15625f;
constant float SPIKY_GRAD_SCALE = 1024.0f / 1155.0f;
constant float PAIR_SEP_CUTOFF = 0.88f;
constant float WALL_CLEARANCE = 0.5f;
constant float SPHERE_CLEARANCE = 0.5f;
constant float DRAG_BAND = SPHERE_CLEARANCE + 0.30f;
constant float INACTIVE_Z = -16.0f;

inline float3 mat3_mul(const device FluidMat3& m, float3 v) {
    return float3(m.m[0] * v.x + m.m[1] * v.y + m.m[2] * v.z,
                  m.m[3] * v.x + m.m[4] * v.y + m.m[5] * v.z,
                  m.m[6] * v.x + m.m[7] * v.y + m.m[8] * v.z);
}

inline float4 quat_conj(float4 q) { return float4(-q.xyz, q.w); }

inline float4 quat_mul(float4 a, float4 b) {
    return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                  a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

inline float4 quat_normalize(float4 q) {
    const float n2 = dot(q, q);
    if (n2 < 1e-20f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    return q * rsqrt(n2);
}

inline float3 quat_rotate(float4 q, float3 v) {
    const float3 t = cross(q.xyz, v) * 2.0f;
    return v + t * q.w + cross(q.xyz, t);
}

inline float3 quat_inv_rotate(float4 q, float3 v) { return quat_rotate(quat_conj(q), v); }

inline float4 quat_integrate(float4 q, float3 dtheta) {
    const float a2 = dot(dtheta, dtheta);
    float4 dq;
    if (a2 > 1e-10f) {
        const float angle = sqrt(a2);
        const float half_angle = 0.5f * angle;
        dq = float4(dtheta * (sin(half_angle) / angle), cos(half_angle));
    } else {
        dq = float4(0.5f * dtheta, 1.0f);
    }
    return quat_normalize(quat_mul(dq, q));  // world-space increment, on the left
}

inline float3 quat_angular_velocity(float4 q_new, float4 q_old, float inv_dt) {
    float4 dq = quat_mul(q_new, quat_conj(q_old));
    if (dq.w < 0.0f) dq = -dq;
    const float s = length(dq.xyz);
    if (s < 1e-7f) return dq.xyz * (2.0f * inv_dt);
    const float angle = 2.0f * atan2(s, fmax(0.0f, dq.w));
    return dq.xyz * ((angle * inv_dt) / s);
}

// Both inertia and inverse inertia use the same body-local, row-major transform.
inline float3 world_inertia_mul(float4 q, const device FluidMat3& tensor, float3 v) {
    return quat_rotate(q, mat3_mul(tensor, quat_inv_rotate(q, v)));
}

inline int sym6_index(int r, int c) { return r * 6 - (r * (r - 1)) / 2 + (c - r); }

inline void flag_nonfinite(device atomic_uint* status) {
    atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
}

inline float3 box_project(float3 p, float3 size, device atomic_uint* status, float r = WALL_CLEARANCE) {
    if (!all(isfinite(p))) {
        flag_nonfinite(status);
        return float3(r);
    }
    return fmin(fmax(p, float3(r)), size - r);
}

inline float3 wall_velocity(float3 v, float3 p, float3 size, float r = WALL_CLEARANCE) {
    return select(v, float3(0.0f), ((p <= r + 1e-4f) & (v < 0.0f)) |
                                   ((p >= size - r - 1e-4f) & (v > 0.0f)));
}

inline int3 cell_coord(float3 p, FluidGrid grid) {
    return clamp(int3(floor(p * INV_H)), int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

inline uint grid_cells(FluidGrid grid) { return uint(grid.nx * grid.ny * grid.nz); }

inline float3 closest_point_triangle(float3 p, float3 a, float3 b, float3 c, thread bool& interior) {
    const float3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    interior = false;
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const float3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        const float v = denom > 1e-20f ? d1 / denom : 0.0f;
        return a + ab * v;
    }

    const float3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        const float w = denom > 1e-20f ? d2 / denom : 0.0f;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        const float w = denom > 1e-20f ? (d4 - d3) / denom : 0.0f;
        return b + (c - b) * w;
    }

    const float sum = va + vb + vc;
    if (sum <= 1e-20f) return a;
    const float inv = 1.0f / sum;
    const float v = vb * inv, w = vc * inv;
    interior = v > 1e-4f && w > 1e-4f && v + w < 0.9999f;
    return a + ab * v + ac * w;
}

inline bool bvh_deepest_contact(
    float3 q, float clearance, const device FluidBvhNode* nodes, int num_nodes, const device FluidTri* tris,
    thread float3& out_normal, thread float& out_depth
) {
    if (num_nodes <= 0 || clearance <= 0.0f) return false;
    const float3 qmin = q - clearance, qmax = q + clearance;
    const float r2 = clearance * clearance;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    float best_pen = 0.0f;
    float3 best_n(0.0f, 0.0f, 1.0f);
    while (sp > 0) {
        const device FluidBvhNode& node = nodes[stack[--sp]];
        if (any(qmax < float3(node.bmin)) || any(qmin > float3(node.bmax))) continue;
        const int left = node.left_or_tri;
        if (left < 0) {
            const device FluidTri& tri = tris[~left];
            const float3 a = float3(tri.a);
            bool interior;
            const float3 cp = closest_point_triangle(q, a, float3(tri.b), float3(tri.c), interior);
            const float3 diff = q - cp;
            const float d2 = dot(diff, diff);
            if (d2 >= r2) continue;

            float pen;
            const float3 normal = float3(tri.normal);
            float3 n_push;
            if ((tri.flags & FLUID_TRI_CLOSED_SOLID) != 0u && interior) {
                const float signed_d = dot(q - a, normal);
                if (signed_d >= clearance || signed_d < -clearance) continue;
                pen = clearance - signed_d;
                n_push = normal;
            } else if (d2 > 1e-12f) {
                const float dist = sqrt(d2);
                pen = clearance - dist;
                n_push = diff * (1.0f / dist);
            } else {
                pen = clearance;
                n_push = (dot(diff, normal) >= 0.0f) ? normal : -normal;
            }
            if (pen > best_pen) {
                best_pen = pen;
                best_n = n_push;
            }
        } else if (sp <= 62) {
            stack[sp++] = left;
            stack[sp++] = node.right;
        }
    }

    if (best_pen <= 0.0f) return false;
    out_normal = best_n;
    out_depth = best_pen;
    return true;
}

inline float3 project_obstacles_and_box(
    float3 prev_p, float3 target_p, float3 size, float obs_clearance,
    const device FluidBvhNode* nodes, int num_nodes, const device FluidTri* tris, device atomic_uint* status
) {
    if (!all(isfinite(target_p))) {
        flag_nonfinite(status);
        return box_project(prev_p, size, status);
    }
    if (num_nodes <= 0) return box_project(target_p, size, status);

    const float3 move = target_p - prev_p;
    const float step_max = fmax(0.20f, 0.45f * obs_clearance);
    // Clamp before converting: even a finite target can overflow length().
    const int sweeps = int(fmin(4.0f, fmax(1.0f, ceil(length(move) / step_max))));
    const float3 delta_step = move * (1.0f / float(sweeps));
    float3 q = prev_p;
    for (int s = 0; s < sweeps; ++s) {
        q = box_project(q + delta_step, size, status);
        for (int gs = 0; gs < 3; ++gs) {
            float3 n;
            float depth;
            if (!bvh_deepest_contact(q, obs_clearance, nodes, num_nodes, tris, n, depth)) break;
            q = box_project(q + n * depth, size, status);
        }
    }
    return q;
}

struct NeighborRanges {
    uint row, nx, plane_step, width, x, y0, y1, z1, y, z;
};

inline NeighborRanges neighbors(float3 p, FluidGrid grid) {
    const int3 c = cell_coord(p, grid);
    const int3 lo = max(int3(0), c - 1);
    const int3 hi = min(c + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    return {uint(lo.x + grid.nx * (lo.y + grid.ny * lo.z)), uint(grid.nx),
            uint(grid.nx * (grid.ny - (hi.y - lo.y))), uint(hi.x - lo.x + 1),
            0u, uint(lo.y), uint(hi.y), uint(hi.z), uint(lo.y), uint(lo.z)};
}

inline uint2 take_range(thread NeighborRanges& n, const device uint* starts) {
    const uint begin = starts[n.row + n.x];
    const uint end = starts[n.row + n.width];
    // A short x-run cannot contain an overflowing cell. Otherwise split in
    // x-fastest order and cap each cell separately (self consumes an entry).
    if (end - begin > FLUID_MAX_CELL_SCAN && n.x + 1u < n.width) {
        return uint2(begin, min(starts[n.row + ++n.x], begin + FLUID_MAX_CELL_SCAN));
    }
    n.x = 0;
    if (++n.y > n.y1) { n.y = n.y0; ++n.z; n.row += n.plane_step; }
    else n.row += n.nx;
    return uint2(begin, min(end, begin + FLUID_MAX_CELL_SCAN));
}

inline float poly6_base(float r2) { return fmax(0.0f, 1.0f - r2 * INV_H2); }

// The stencil gathers cull outside-support distances before calling this.
inline float3 spiky_gradient(float3 r, float r2, int i, uint j_sorted, const device uint* sorted_slots) {
    if (r2 < 1e-10f) {
        const int j = int(sorted_slots[j_sorted]);
        const uint lo = uint(min(i, j)), hi = uint(max(i, j));
        const uint hash = lo * 1664525u + hi * 1013904223u;
        const float s = ((i < j) != ((hash & 0x80u) != 0u)) ? -SPIKY_GRAD_SCALE : SPIKY_GRAD_SCALE;
        const uint axis = (hash >> 14) % 3u;
        return float3(axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f);
    }
    const float inv_r = rsqrt(r2);
    const float dist = r2 * inv_r;
    const float u = fmax(0.0f, 1.0f - dist * INV_H);
    return r * (-SPIKY_GRAD_SCALE * u * u * inv_r);
}

inline bool sample_body_sdf(
    const device FluidBodyState& body, const device float* sdf_pool, float3 p_loc,
    thread float& out_phi, thread float3& out_grad_loc
) {
    const float3 g = (p_loc - float3(body.sdf_origin)) * body.sdf_inv_h;
    const int3 dims(body.sdf_nx, body.sdf_ny, body.sdf_nz);
    // Prove the coordinates address a full voxel, including before float-to-int conversion.
    if (!all(g >= 0.0f) || !all(g < float3(dims - 1))) return false;
    const int3 i = clamp(int3(floor(g)), int3(0), dims - 2);
    const float3 f = g - float3(i);
    const float fx = f.x, fy = f.y, fz = f.z;
    const int sy = dims.x, sz = dims.x * dims.y;
    const device float* base = sdf_pool + body.sdf_offset + i.x + i.y * sy + i.z * sz;

    const float c000 = base[0], c100 = base[1], c010 = base[sy], c110 = base[sy + 1];
    const float c001 = base[sz], c101 = base[sz + 1], c011 = base[sz + sy], c111 = base[sz + sy + 1];
    const float c00 = c000 + fx * (c100 - c000), c10 = c010 + fx * (c110 - c010);
    const float c01 = c001 + fx * (c101 - c001), c11 = c011 + fx * (c111 - c011);
    const float c0 = c00 + fy * (c10 - c00), c1 = c01 + fy * (c11 - c01);
    out_phi = c0 + fz * (c1 - c0);

    const float wx0 = 1.0f - fx, wx1 = fx;
    const float wy0 = 1.0f - fy, wy1 = fy;
    const float wz0 = 1.0f - fz, wz1 = fz;
    out_grad_loc = float3((wy0 * wz0) * (c100 - c000) + (wy1 * wz0) * (c110 - c010) +
                         (wy0 * wz1) * (c101 - c001) + (wy1 * wz1) * (c111 - c011),
                         (wx0 * wz0) * (c010 - c000) + (wx1 * wz0) * (c110 - c100) +
                         (wx0 * wz1) * (c011 - c001) + (wx1 * wz1) * (c111 - c101),
                         c1 - c0) * body.sdf_inv_h;
    return true;
}

inline bool body_contact_at_pose(
    float3 p, const device FluidBodyState& body, float3 pose_com, float4 pose_rot,
    const device float* sdf_pool, float clearance, int seed_id,
    thread float3& correction, thread float3& normal, thread float3& surf_pt
) {
    const float3 d = p - pose_com;
    const float dist2 = dot(d, d);
    const float max_r = body.bound_radius + clearance;
    if (dist2 >= max_r * max_r) return false;

    if (body.shape_type == FLUID_BODY_SPHERE) {
        const float edge = body.radius + clearance;
        if (dist2 >= edge * edge) return false;
        if (dist2 > 1e-12f) {
            const float inv_dist = rsqrt(dist2);
            normal = d * inv_dist;
            correction = normal * (edge - dist2 * inv_dist);
        } else {
            const uint hash = uint(seed_id) * 1664525u + 1013904223u;
            const float s = (hash & 0x10000u) ? 1.0f : -1.0f;
            const uint axis = hash % 3u;
            normal = float3(axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f);
            correction = normal * edge;
        }
        surf_pt = pose_com + normal * body.radius;
        return true;
    }

    const float3 p_loc = quat_inv_rotate(pose_rot, d);
    float phi;
    float3 grad_loc;
    if (!sample_body_sdf(body, sdf_pool, p_loc, phi, grad_loc) || phi >= clearance) return false;
    const float g2 = dot(grad_loc, grad_loc);
    const float p2 = dot(p_loc, p_loc);
    const float3 n_loc = g2 > 1e-10f ? grad_loc * rsqrt(g2) :
                         p2 > 1e-10f ? p_loc * rsqrt(p2) : float3(0.0f, 0.0f, 1.0f);
    normal = quat_rotate(pose_rot, n_loc);
    correction = normal * (clearance - phi);
    surf_pt = p - normal * phi;
    return true;
}

inline float3 tangential_velocity(float3 particle_v, float3 body_v, float3 body_w, float3 r, float3 n) {
    const float3 relative = particle_v - (body_v + cross(body_w, r));
    return relative - n * dot(relative, n);
}
)MSL";

} // namespace fluid_metal
