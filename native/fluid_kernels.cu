// SPDX-License-Identifier: GPL-2.0-or-later
#include "fluid_types.h"

using V3 = FluidVec3;
using Q4 = FluidQuat;

constexpr float INV_H = 1.0f / FLUID_SUPPORT_RADIUS;
constexpr float INV_H2 = INV_H * INV_H;
// Poly6 weights on the unit cubic rest lattice (including self): 1 + 6*(27/64) + 12*(8/64) + 8*(1/64) = 165/32.
constexpr float REST_POLY6_SUM = 5.15625f;
constexpr float INV_REST_SUM = 1.0f / REST_POLY6_SUM;
// Continuum 3D ratio |nabla W_spiky| / rho_0_poly6 at h = 2: 45/(pi*16) / (315/(512*pi) * 165/32) = 1024/1155.
constexpr float SPIKY_GRAD_SCALE = 1024.0f / 1155.0f;
constexpr float PAIR_SEP_CUTOFF = 0.88f;

__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ V3 operator*(V3 a, float b) { return {a.x * b, a.y * b, a.z * b}; }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__device__ __forceinline__ V3 cross(V3 a, V3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

__device__ __forceinline__ float length_sq(V3 v) { return dot(v, v); }
__device__ __forceinline__ float length_v3(V3 v) { return sqrtf(dot(v, v)); }

__device__ __forceinline__ V3 mat3_mul(const FluidMat3& M, V3 v) {
    return {
        M.m[0] * v.x + M.m[1] * v.y + M.m[2] * v.z,
        M.m[3] * v.x + M.m[4] * v.y + M.m[5] * v.z,
        M.m[6] * v.x + M.m[7] * v.y + M.m[8] * v.z
    };
}

__device__ __forceinline__ Q4 quat_conj(Q4 q) { return {-q.x, -q.y, -q.z, q.w}; }

__device__ __forceinline__ Q4 quat_mul(Q4 a, Q4 b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
}

__device__ __forceinline__ Q4 quat_normalize(Q4 q) {
    const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (n2 < 1e-20f) return {0.0f, 0.0f, 0.0f, 1.0f};
    const float inv = rsqrtf(n2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

__device__ __forceinline__ V3 quat_rotate(Q4 q, V3 v) {
    const V3 u{q.x, q.y, q.z};
    const V3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

__device__ __forceinline__ V3 quat_inv_rotate(Q4 q, V3 v) {
    return quat_rotate(quat_conj(q), v);
}

__device__ __forceinline__ Q4 quat_integrate(Q4 q, V3 dtheta) {
    const float a2 = length_sq(dtheta);
    Q4 dq;
    if (a2 > 1e-10f) {
        const float angle = sqrtf(a2);
        const float half = 0.5f * angle;
        const float s = sinf(half) / angle;
        dq = {dtheta.x * s, dtheta.y * s, dtheta.z * s, cosf(half)};
    } else {
        dq = {0.5f * dtheta.x, 0.5f * dtheta.y, 0.5f * dtheta.z, 1.0f};
    }
    return quat_normalize(quat_mul(dq, q));
}

__device__ __forceinline__ V3 quat_angular_velocity(Q4 q_new, Q4 q_old, float inv_dt) {
    Q4 dq = quat_mul(q_new, quat_conj(q_old));
    if (dq.w < 0.0f) dq = {-dq.x, -dq.y, -dq.z, -dq.w};
    const V3 axis{dq.x, dq.y, dq.z};
    const float s = length_v3(axis);
    if (s < 1e-7f) return axis * (2.0f * inv_dt);
    const float angle = 2.0f * atan2f(s, fmaxf(0.0f, dq.w));
    return axis * ((angle * inv_dt) / s);
}

__device__ __forceinline__ V3 world_inv_inertia_mul(Q4 q, const FluidMat3& inv_I_body, V3 v_world) {
    return quat_rotate(q, mat3_mul(inv_I_body, quat_inv_rotate(q, v_world)));
}

__device__ __forceinline__ V3 world_inertia_mul(Q4 q, const FluidMat3& I_body, V3 v_world) {
    return quat_rotate(q, mat3_mul(I_body, quat_inv_rotate(q, v_world)));
}

__device__ __forceinline__ int sym6_index(int r, int c) {
    return r * 6 - (r * (r - 1)) / 2 + (c - r);
}

__device__ __forceinline__ bool is_finite_v3(V3 p) {
    return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}

__device__ __forceinline__ V3 box_project(V3 p, V3 size, unsigned int* status, float r = FLUID_WALL_CLEARANCE) {
    if (!is_finite_v3(p)) {
        atomicOr(status, 2u);
        return {r, r, r};
    }
    return {
        fminf(fmaxf(p.x, r), size.x - r),
        fminf(fmaxf(p.y, r), size.y - r),
        fminf(fmaxf(p.z, r), size.z - r)
    };
}

__device__ __forceinline__ V3 wall_velocity(V3 v, V3 p, V3 size, float r = FLUID_WALL_CLEARANCE) {
    if ((p.x <= r + 1e-4f && v.x < 0.0f) || (p.x >= size.x - r - 1e-4f && v.x > 0.0f)) v.x = 0.0f;
    if ((p.y <= r + 1e-4f && v.y < 0.0f) || (p.y >= size.y - r - 1e-4f && v.y > 0.0f)) v.y = 0.0f;
    if ((p.z <= r + 1e-4f && v.z < 0.0f) || (p.z >= size.z - r - 1e-4f && v.z > 0.0f)) v.z = 0.0f;
    return v;
}

__device__ __forceinline__ int cell_coord(float p, int n) {
    return min(max(int(floorf(p * INV_H)), 0), n - 1);
}

// Closest point on triangle (a, b, c) with interior-face flag for closed-solid sign disambiguation.
__device__ __forceinline__ V3 closest_point_triangle(V3 p, V3 a, V3 b, V3 c, bool& is_interior) {
    const V3 ab = b - a;
    const V3 ac = c - a;
    const V3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    is_interior = false;
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const V3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        const float v = denom > 1e-20f ? (d1 / denom) : 0.0f;
        return a + ab * v;
    }

    const V3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        const float w = denom > 1e-20f ? (d2 / denom) : 0.0f;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        const float w = denom > 1e-20f ? ((d4 - d3) / denom) : 0.0f;
        return b + (c - b) * w;
    }

    const float sum = va + vb + vc;
    if (sum <= 1e-20f) return a;
    const float inv = 1.0f / sum;
    const float v = vb * inv;
    const float w = vc * inv;
    is_interior = (v > 1e-4f && w > 1e-4f && (v + w) < 0.9999f);
    return a + ab * v + ac * w;
}

__device__ __forceinline__ bool bvh_deepest_contact(
    V3 q, float clearance, const FluidBvhNode* nodes, int num_nodes, const FluidTri* tris,
    V3& out_normal, float& out_depth
) {
    if (!nodes || num_nodes <= 0 || clearance <= 0.0f) return false;
    const float qmin_x = q.x - clearance, qmax_x = q.x + clearance;
    const float qmin_y = q.y - clearance, qmax_y = q.y + clearance;
    const float qmin_z = q.z - clearance, qmax_z = q.z + clearance;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    float best_pen = 0.0f;
    V3 best_n{0.0f, 0.0f, 1.0f};
    bool hit = false;

    while (sp > 0) {
        const int idx = stack[--sp];
        const FluidBvhNode node = nodes[idx];
        if (qmax_x < node.bmin.x || qmin_x > node.bmax.x ||
            qmax_y < node.bmin.y || qmin_y > node.bmax.y ||
            qmax_z < node.bmin.z || qmin_z > node.bmax.z) {
            continue;
        }
        if (node.left_or_tri < 0) {
            const FluidTri tri = tris[~node.left_or_tri];
            bool interior = false;
            const V3 cp = closest_point_triangle(q, tri.a, tri.b, tri.c, interior);
            const V3 diff = q - cp;
            const float d2 = length_sq(diff);
            if (d2 >= clearance * clearance) continue;

            float pen = 0.0f;
            V3 n_push = tri.normal;
            if ((tri.flags & FLUID_TRI_CLOSED_SOLID) != 0u && interior) {
                const float signed_d = dot(q - tri.a, tri.normal);
                if (signed_d >= clearance || signed_d < -clearance) continue;
                pen = clearance - signed_d;
                n_push = tri.normal;
            } else if (d2 > 1e-12f) {
                const float dist = sqrtf(d2);
                pen = clearance - dist;
                n_push = diff * (1.0f / dist);
            } else {
                pen = clearance;
                n_push = (dot(diff, tri.normal) >= 0.0f) ? tri.normal : (tri.normal * -1.0f);
            }

            if (pen > best_pen) {
                best_pen = pen;
                best_n = n_push;
                hit = true;
            }
        } else if (sp <= 62) {
            stack[sp++] = node.left_or_tri;
            stack[sp++] = node.right;
        }
    }

    if (hit) {
        out_normal = best_n;
        out_depth = best_pen;
    }
    return hit;
}

__device__ __forceinline__ V3 project_obstacles_and_box(
    V3 prev_p, V3 target_p, V3 size, float obs_clearance,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    unsigned int* status
) {
    if (!is_finite_v3(target_p)) {
        atomicOr(status, 2u);
        return box_project(prev_p, size, status);
    }
    if (!bvh_nodes || num_bvh_nodes <= 0) {
        return box_project(target_p, size, status);
    }

    const V3 move = target_p - prev_p;
    const float move_len = length_v3(move);
    const float step_max = fmaxf(0.20f, 0.45f * obs_clearance);
    const int sweeps = min(4, max(1, int(ceilf(move_len / step_max))));

    V3 q = prev_p;
    const V3 delta_step = move * (1.0f / float(sweeps));
    for (int s = 0; s < sweeps; ++s) {
        q = box_project(q + delta_step, size, status);
        for (int gs = 0; gs < 3; ++gs) {
            V3 n;
            float depth = 0.0f;
            if (!bvh_deepest_contact(q, obs_clearance, bvh_nodes, num_bvh_nodes, tris, n, depth)) break;
            q = box_project(q + n * depth, size, status);
        }
    }
    return q;
}

struct Neighbors {
    const int* heads;
    const int* links;
    int nx, ny, x0, y0, x1, y1, z1, x, y, z;
    int id = -1;
    int count = 0;

    __device__ Neighbors(V3 p, FluidGrid grid, const int* h, const int* l)
        : heads(h), links(l), nx(grid.nx), ny(grid.ny) {
        const int cx = cell_coord(p.x, nx), cy = cell_coord(p.y, ny), cz = cell_coord(p.z, grid.nz);
        x = x0 = max(0, cx - 1);
        y = y0 = max(0, cy - 1);
        z = max(0, cz - 1);
        x1 = min(cx + 1, nx - 1);
        y1 = min(cy + 1, ny - 1);
        z1 = min(cz + 1, grid.nz - 1);
    }

    __device__ __forceinline__ int take() {
        while (id < 0 || count >= FLUID_MAX_CELL_SCAN) {
            if (z > z1) return -1;
            id = heads[x + nx * (y + ny * z)];
            count = 0;
            if (++x > x1) {
                x = x0;
                if (++y > y1) { y = y0; ++z; }
            }
        }
        ++count;
        const int j = id;
        id = links[j];
        return j;
    }
};

__device__ __forceinline__ float poly6_base(float r2) {
    return fmaxf(0.0f, 1.0f - r2 * INV_H2);
}

__device__ __forceinline__ V3 spiky_gradient(V3 r, float r2, int i, int j) {
    if (r2 >= FLUID_SUPPORT_RADIUS * FLUID_SUPPORT_RADIUS) return {0.0f, 0.0f, 0.0f};
    if (r2 < 1e-10f) {
        const unsigned int lo = static_cast<unsigned int>(min(i, j));
        const unsigned int hi = static_cast<unsigned int>(max(i, j));
        const unsigned int hash = lo * 1664525u + hi * 1013904223u;
        const float s = ((i < j) ^ ((hash >> 7) & 1u)) ? -SPIKY_GRAD_SCALE : SPIKY_GRAD_SCALE;
        const unsigned int axis = (hash >> 14) % 3u;
        return {axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f};
    }
    const float inv_r = rsqrtf(r2);
    const float dist = r2 * inv_r;
    const float u = fmaxf(0.0f, 1.0f - dist * INV_H);
    return r * (-SPIKY_GRAD_SCALE * u * u * inv_r);
}

__device__ __forceinline__ bool sample_body_sdf(
    const FluidBodyState& body, const float* sdf_pool, V3 p_loc, float& out_phi, V3& out_grad_loc
) {
    const V3 g = (p_loc - body.sdf_origin) * body.sdf_inv_h;
    if (g.x < 0.0f || g.y < 0.0f || g.z < 0.0f ||
        g.x >= float(body.sdf_nx - 1) || g.y >= float(body.sdf_ny - 1) || g.z >= float(body.sdf_nz - 1)) {
        return false;
    }
    const int ix = min(max(int(floorf(g.x)), 0), body.sdf_nx - 2);
    const int iy = min(max(int(floorf(g.y)), 0), body.sdf_ny - 2);
    const int iz = min(max(int(floorf(g.z)), 0), body.sdf_nz - 2);
    const float fx = g.x - float(ix);
    const float fy = g.y - float(iy);
    const float fz = g.z - float(iz);

    const int stride_y = body.sdf_nx;
    const int stride_z = body.sdf_nx * body.sdf_ny;
    const float* base = sdf_pool + body.sdf_offset + ix + iy * stride_y + iz * stride_z;

    const float c000 = base[0];
    const float c100 = base[1];
    const float c010 = base[stride_y];
    const float c110 = base[stride_y + 1];
    const float c001 = base[stride_z];
    const float c101 = base[stride_z + 1];
    const float c011 = base[stride_z + stride_y];
    const float c111 = base[stride_z + stride_y + 1];

    const float c00 = c000 + fx * (c100 - c000);
    const float c10 = c010 + fx * (c110 - c010);
    const float c01 = c001 + fx * (c101 - c001);
    const float c11 = c011 + fx * (c111 - c011);
    const float c0 = c00 + fy * (c10 - c00);
    const float c1 = c01 + fy * (c11 - c01);
    out_phi = c0 + fz * (c1 - c0);

    const float wx0 = 1.0f - fx, wx1 = fx;
    const float wy0 = 1.0f - fy, wy1 = fy;
    const float wz0 = 1.0f - fz, wz1 = fz;
    out_grad_loc = {
        ((wy0 * wz0) * (c100 - c000) + (wy1 * wz0) * (c110 - c010) +
         (wy0 * wz1) * (c101 - c001) + (wy1 * wz1) * (c111 - c011)) * body.sdf_inv_h,
        ((wx0 * wz0) * (c010 - c000) + (wx1 * wz0) * (c110 - c100) +
         (wx0 * wz1) * (c011 - c001) + (wx1 * wz1) * (c111 - c101)) * body.sdf_inv_h,
        (c1 - c0) * body.sdf_inv_h
    };
    return true;
}

__device__ __forceinline__ bool body_contact_at_pose(
    V3 p, const FluidBodyState& body, V3 pose_com, Q4 pose_rot, const float* sdf_pool,
    float clearance, int seed_id, V3& out_correction, V3& out_normal, V3& out_surf_pt
) {
    const V3 d = p - pose_com;
    const float dist2 = length_sq(d);
    const float max_r = body.bound_radius + clearance;
    if (dist2 >= max_r * max_r) return false;

    if (body.shape_type == FLUID_BODY_SPHERE) {
        const float edge = body.radius + clearance;
        if (dist2 >= edge * edge) return false;
        if (dist2 > 1e-12f) {
            const float inv_dist = rsqrtf(dist2);
            out_normal = d * inv_dist;
            const float depth = edge - dist2 * inv_dist;
            out_correction = out_normal * depth;
        } else {
            const unsigned int hash = static_cast<unsigned int>(seed_id) * 1664525u + 1013904223u;
            const float s = (hash & 0x10000u) ? 1.0f : -1.0f;
            const unsigned int axis = hash % 3u;
            out_normal = {axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f};
            out_correction = out_normal * edge;
        }
        out_surf_pt = pose_com + out_normal * body.radius;
        return true;
    }

    if (!sdf_pool || body.sdf_nx < 2) return false;
    const V3 p_loc = quat_inv_rotate(pose_rot, d);
    float phi = 0.0f;
    V3 grad_loc{};
    if (!sample_body_sdf(body, sdf_pool, p_loc, phi, grad_loc)) return false;
    if (phi >= clearance) return false;

    const float g2 = length_sq(grad_loc);
    V3 n_loc;
    if (g2 > 1e-10f) {
        n_loc = grad_loc * rsqrtf(g2);
    } else if (length_sq(p_loc) > 1e-10f) {
        n_loc = p_loc * rsqrtf(length_sq(p_loc));
    } else {
        n_loc = {0.0f, 0.0f, 1.0f};
    }
    out_normal = quat_rotate(pose_rot, n_loc);
    const float depth = clearance - phi;
    out_correction = out_normal * depth;
    out_surf_pt = p - out_normal * phi;
    return true;
}

__device__ __forceinline__ int pop_free_slot(int* free_top, const int* free_slots) {
    int old = atomicAdd(free_top, 0);
    while (old > 0) {
        const int prev = atomicCAS(free_top, old, old - 1);
        if (prev == old) return free_slots[old - 1];
        old = prev;
    }
    return -1;
}

extern "C" __global__ void fluid_outflow(
    int capacity, int frame_index, int* active, V3* pos, V3* vel,
    int* free_slots, int* free_top, const GpuXpbdFluidOutflow* outflows, int num_outflows
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pos[i];
    for (int o = 0; o < num_outflows; ++o) {
        const GpuXpbdFluidOutflow box = outflows[o];
        if (frame_index < box.frame_start || frame_index > box.frame_end) continue;
        const V3 u = mat3_mul(box.inv_basis, p - box.center);
        if (fabsf(u.x) <= 1.0f && fabsf(u.y) <= 1.0f && fabsf(u.z) <= 1.0f) {
            active[i] = 0;
            pos[i] = {0.0f, 0.0f, FLUID_INACTIVE_Z};
            vel[i] = {0.0f, 0.0f, 0.0f};
            const int slot = atomicAdd(free_top, 1);
            free_slots[slot] = i;
            return;
        }
    }
}

extern "C" __global__ void fluid_bin(
    int capacity, const int* active, const V3* positions, FluidGrid grid, int* heads, int* links
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = positions[i];
    const int cell = cell_coord(p.x, grid.nx) + grid.nx *
        (cell_coord(p.y, grid.ny) + grid.ny * cell_coord(p.z, grid.nz));
    links[i] = atomicExch(&heads[cell], i);
}

extern "C" __global__ void fluid_inflow(
    int num_samples, int frame_index, const GpuXpbdFluidEmitterSample* samples,
    FluidGrid grid, const int* heads, const int* links, const V3* pos_read,
    int* active, V3* pos, V3* vel, int* free_slots, int* free_top,
    float obs_clearance, const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    const FluidBodyState* bodies, int num_bodies, const float* sdf_pool
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_samples) return;
    const GpuXpbdFluidEmitterSample sample = samples[s];
    if (frame_index < sample.frame_start || frame_index > sample.frame_end) return;

    const V3 p = sample.pos;
    if (p.x < FLUID_WALL_CLEARANCE || p.x > grid.size.x - FLUID_WALL_CLEARANCE ||
        p.y < FLUID_WALL_CLEARANCE || p.y > grid.size.y - FLUID_WALL_CLEARANCE ||
        p.z < FLUID_WALL_CLEARANCE || p.z > grid.size.z - FLUID_WALL_CLEARANCE) {
        return;
    }
    if (bvh_nodes && num_bvh_nodes > 0) {
        V3 n;
        float depth = 0.0f;
        if (bvh_deepest_contact(p, obs_clearance, bvh_nodes, num_bvh_nodes, tris, n, depth)) return;
    }
    for (int b = 0; b < num_bodies; ++b) {
        V3 corr, n_out, p_surf;
        if (body_contact_at_pose(p, bodies[b], bodies[b].com, bodies[b].rot, sdf_pool,
                                 FLUID_SPHERE_CLEARANCE, s, corr, n_out, p_surf)) {
            return;
        }
    }

    constexpr float min_sep2 = 0.90f * 0.90f;
    Neighbors adjacent(p, grid, heads, links);
    for (int j; (j = adjacent.take()) >= 0;) {
        if (length_sq(p - pos_read[j]) < min_sep2) return;
    }

    const int slot = pop_free_slot(free_top, free_slots);
    if (slot < 0) return;
    pos[slot] = p;
    vel[slot] = sample.vel;
    active[slot] = 1;
}

extern "C" __global__ void fluid_predict(
    int capacity, const int* active, const V3* pos, const V3* vel, V3* pred, float* lambda,
    V3 gravity, float dt, FluidGrid grid, float obs_clearance,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    unsigned int* status
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity) return;
    if (!active[i]) {
        lambda[i] = 0.0f;
        return;
    }
    const V3 p0 = pos[i];
    const V3 target = p0 + (vel[i] + gravity * dt) * dt;
    pred[i] = project_obstacles_and_box(p0, target, grid.size, obs_clearance, bvh_nodes, num_bvh_nodes, tris, status);
    lambda[i] = 0.0f;
}

extern "C" __global__ void fluid_density(
    int capacity, const int* active, const V3* pred, FluidGrid grid, const int* heads, const int* links,
    float alpha, float* lambda, float* delta
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pred[i];
    float rho = 1.0f;
    float denom = 0.0f;
    V3 grad_i{};
    Neighbors adjacent(p, grid, heads, links);
    for (int j; (j = adjacent.take()) >= 0;) {
        if (i == j) continue;
        const V3 r = p - pred[j];
        const float r2 = length_sq(r);
        const float w = poly6_base(r2);
        if (w <= 0.0f) continue;
        rho += w * w * w;
        const V3 g = spiky_gradient(r, r2, i, j);
        grad_i = grad_i + g;
        denom += dot(g, g);
    }
    const float c = rho * INV_REST_SUM - 1.0f;
    const float previous = lambda[i];
    const float dl = (-c - alpha * previous) / (denom + dot(grad_i, grad_i) + alpha + 1e-6f);
    // Unilateral XPBD constraint: positive density error repels; free surfaces do not implode.
    const float current = fminf(0.0f, previous + 0.8f * dl);
    lambda[i] = current;
    delta[i] = current - previous;
}

extern "C" __global__ void fluid_correct(
    int capacity, const int* active, const V3* pred, V3* corrected, FluidGrid grid,
    const int* heads, const int* links, const float* delta, float pair_sep,
    float obs_clearance, const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    FluidBodyState* bodies, int num_bodies, const float* sdf_pool, unsigned int* status
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pred[i];
    V3 dx{};
    Neighbors adjacent(p, grid, heads, links);
    for (int j; (j = adjacent.take()) >= 0;) {
        if (i == j) continue;
        const V3 r = p - pred[j];
        const float r2 = length_sq(r);
        if (r2 >= FLUID_SUPPORT_RADIUS * FLUID_SUPPORT_RADIUS) continue;

        const float dl = delta[i] + delta[j];
        if (dl != 0.0f) {
            dx = dx + spiky_gradient(r, r2, i, j) * dl;
        }
        // Hard unilateral short-range pair separation (zero force on rest lattice r >= 1.0 > 0.88).
        if (pair_sep > 0.0f && r2 < PAIR_SEP_CUTOFF * PAIR_SEP_CUTOFF) {
            if (r2 > 1e-10f) {
                const float inv_r = rsqrtf(r2);
                const float dist = r2 * inv_r;
                dx = dx + r * (0.5f * pair_sep * (PAIR_SEP_CUTOFF - dist) * inv_r);
            } else {
                const V3 g0 = spiky_gradient(r, r2, i, j);
                dx = dx - g0 * (0.5f * pair_sep * PAIR_SEP_CUTOFF / SPIKY_GRAD_SCALE);
            }
        }
    }

    constexpr float limit = 0.35f;
    const float len2 = length_sq(dx);
    if (len2 > limit * limit) dx = dx * (limit * rsqrtf(len2));
    const V3 q = project_obstacles_and_box(p, p + dx, grid.size, obs_clearance, bvh_nodes, num_bvh_nodes, tris, status);
    corrected[i] = q;

    for (int b = 0; b < num_bodies; ++b) {
        V3 contact{}, n_out{}, p_surf{};
        if (body_contact_at_pose(q, bodies[b], bodies[b].pred_com, bodies[b].pred_rot, sdf_pool,
                                 FLUID_SPHERE_CLEARANCE, i, contact, n_out, p_surf)) {
            const float c_pen = length_v3(contact);
            const V3 r_b = p_surf - bodies[b].pred_com;
            const V3 rn = cross(r_b, n_out);
            const float j_row[6] = {n_out.x, n_out.y, n_out.z, rn.x, rn.y, rn.z};
            for (int r_idx = 0; r_idx < 6; ++r_idx) {
                atomicAdd(&bodies[b].g_rhs[r_idx], c_pen * j_row[r_idx]);
                for (int c_idx = r_idx; c_idx < 6; ++c_idx) {
                    atomicAdd(&bodies[b].A_mat[sym6_index(r_idx, c_idx)], j_row[r_idx] * j_row[c_idx]);
                }
            }
            atomicAdd(&bodies[b].contacts, 1);
        }
    }
}

__device__ __forceinline__ void apply_rigid_point_constraint(
    FluidBodyState& body, V3 r_world, V3 n_push, float pen, float compliance_bias = 0.85f
) {
    if (pen <= 0.0f) return;
    const V3 rn = cross(r_world, n_push);
    const V3 Iinv_rn = world_inv_inertia_mul(body.pred_rot, body.inv_inertia_body, rn);
    const float w = body.inv_mass + fmaxf(0.0f, dot(rn, Iinv_rn));
    if (w <= 1e-12f) return;
    const float j = (compliance_bias * pen) / w;
    body.pred_com = body.pred_com + n_push * (j * body.inv_mass);
    V3 dtheta = Iinv_rn * j;
    const float dt2 = length_sq(dtheta);
    if (dt2 > 0.25f * 0.25f) dtheta = dtheta * (0.25f * rsqrtf(dt2));
    body.pred_rot = quat_integrate(body.pred_rot, dtheta);
}

__device__ __forceinline__ void project_single_body_environment(
    FluidBodyState& body, FluidGrid grid,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    unsigned int* status
) {
    if (!is_finite_v3(body.pred_com)) {
        atomicOr(status, 2u);
        return;
    }
    if (body.shape_type == FLUID_BODY_SPHERE) {
        body.pred_com = box_project(body.pred_com, grid.size, status, body.radius);
        if (bvh_nodes && num_bvh_nodes > 0) {
            for (int gs = 0; gs < 3; ++gs) {
                V3 n;
                float depth = 0.0f;
                if (!bvh_deepest_contact(body.pred_com, body.radius, bvh_nodes, num_bvh_nodes, tris, n, depth)) break;
                body.pred_com = box_project(body.pred_com + n * depth, grid.size, status, body.radius);
            }
        }
        return;
    }

    constexpr float hull_margin = 0.05f;
    for (int pass = 0; pass < 3; ++pass) {
        for (int k = 0; k < body.hull_count; ++k) {
            const V3 r_w = quat_rotate(body.pred_rot, body.hull_local[k]);
            const V3 p_w = body.pred_com + r_w;
            if (p_w.x < hull_margin) apply_rigid_point_constraint(body, r_w, {1.0f, 0.0f, 0.0f}, hull_margin - p_w.x);
            if (p_w.x > grid.size.x - hull_margin) apply_rigid_point_constraint(body, r_w, {-1.0f, 0.0f, 0.0f}, p_w.x - (grid.size.x - hull_margin));
            if (p_w.y < hull_margin) apply_rigid_point_constraint(body, r_w, {0.0f, 1.0f, 0.0f}, hull_margin - p_w.y);
            if (p_w.y > grid.size.y - hull_margin) apply_rigid_point_constraint(body, r_w, {0.0f, -1.0f, 0.0f}, p_w.y - (grid.size.y - hull_margin));
            if (p_w.z < hull_margin) apply_rigid_point_constraint(body, r_w, {0.0f, 0.0f, 1.0f}, hull_margin - p_w.z);
            if (p_w.z > grid.size.z - hull_margin) apply_rigid_point_constraint(body, r_w, {0.0f, 0.0f, -1.0f}, p_w.z - (grid.size.z - hull_margin));

            if (bvh_nodes && num_bvh_nodes > 0) {
                const V3 r_w2 = quat_rotate(body.pred_rot, body.hull_local[k]);
                const V3 p_w2 = body.pred_com + r_w2;
                V3 n_obs;
                float depth = 0.0f;
                if (bvh_deepest_contact(p_w2, 0.30f, bvh_nodes, num_bvh_nodes, tris, n_obs, depth)) {
                    apply_rigid_point_constraint(body, r_w2, n_obs, depth);
                }
            }
        }
    }
}

__device__ __forceinline__ void resolve_body_pairs(
    FluidBodyState* bodies, int num_bodies, const float* sdf_pool
) {
    for (int a = 0; a < num_bodies; ++a) {
        for (int b = a + 1; b < num_bodies; ++b) {
            FluidBodyState& ba = bodies[a];
            FluidBodyState& bb = bodies[b];
            const V3 dab = bb.pred_com - ba.pred_com;
            const float r_sum = ba.bound_radius + bb.bound_radius + 0.1f;
            if (length_sq(dab) >= r_sum * r_sum) continue;

            if (ba.shape_type == FLUID_BODY_SPHERE && bb.shape_type == FLUID_BODY_SPHERE) {
                const float min_d = ba.radius + bb.radius;
                const float d2 = length_sq(dab);
                if (d2 < min_d * min_d) {
                    const float dist = d2 > 1e-10f ? sqrtf(d2) : 0.0f;
                    const V3 n = dist > 1e-5f ? (dab * (1.0f / dist)) : V3{0.0f, 0.0f, 1.0f};
                    const float w_tot = ba.inv_mass + bb.inv_mass;
                    if (w_tot > 1e-12f) {
                        const float j = (min_d - dist) / w_tot;
                        ba.pred_com = ba.pred_com - n * (j * ba.inv_mass);
                        bb.pred_com = bb.pred_com + n * (j * bb.inv_mass);
                    }
                }
                continue;
            }

            // Sample hull points of A against B, and hull points of B against A.
            for (int dir = 0; dir < 2; ++dir) {
                FluidBodyState& src = (dir == 0) ? ba : bb;
                FluidBodyState& dst = (dir == 0) ? bb : ba;
                const int count = (src.shape_type == FLUID_BODY_SPHERE) ? 1 : src.hull_count;
                const float clear = (src.shape_type == FLUID_BODY_SPHERE) ? src.radius : 0.08f;
                for (int k = 0; k < count; ++k) {
                    const V3 r_src = (src.shape_type == FLUID_BODY_SPHERE) ? V3{0.0f, 0.0f, 0.0f}
                        : quat_rotate(src.pred_rot, src.hull_local[k]);
                    const V3 p_test = src.pred_com + r_src;
                    V3 corr{}, n_out{}, p_surf{};
                    if (!body_contact_at_pose(p_test, dst, dst.pred_com, dst.pred_rot, sdf_pool,
                                              clear, k, corr, n_out, p_surf)) {
                        continue;
                    }
                    const float pen = length_v3(corr);
                    if (pen <= 1e-5f) continue;
                    const V3 r_dst = p_surf - dst.pred_com;
                    const V3 rn_s = cross(r_src, n_out);
                    const V3 rn_d = cross(r_dst, n_out);
                    const V3 I_rn_s = world_inv_inertia_mul(src.pred_rot, src.inv_inertia_body, rn_s);
                    const V3 I_rn_d = world_inv_inertia_mul(dst.pred_rot, dst.inv_inertia_body, rn_d);
                    const float w_s = src.inv_mass + fmaxf(0.0f, dot(rn_s, I_rn_s));
                    const float w_d = dst.inv_mass + fmaxf(0.0f, dot(rn_d, I_rn_d));
                    if (w_s + w_d <= 1e-12f) continue;
                    const float j = (0.7f * pen) / (w_s + w_d);
                    src.pred_com = src.pred_com + n_out * (j * src.inv_mass);
                    dst.pred_com = dst.pred_com - n_out * (j * dst.inv_mass);
                    src.pred_rot = quat_integrate(src.pred_rot, I_rn_s * j);
                    dst.pred_rot = quat_integrate(dst.pred_rot, I_rn_d * (-j));
                }
            }
        }
    }
}

__device__ __forceinline__ void clear_body_contact_accumulators(FluidBodyState& body) {
    for (int k = 0; k < 6; ++k) body.g_rhs[k] = 0.0f;
    for (int k = 0; k < 21; ++k) body.A_mat[k] = 0.0f;
    body.contacts = 0;
}

extern "C" __global__ void fluid_body_predict(
    FluidBodyState* bodies, int num_bodies, V3 gravity, float dt, FluidGrid grid,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    const float* sdf_pool, unsigned int* status
) {
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    for (int b = 0; b < num_bodies; ++b) {
        FluidBodyState& body = bodies[b];
        body.pred_com = body.com + (body.vel + gravity * dt) * dt;
        // Torque-free gyroscopic prediction preserving world angular momentum L_world.
        const V3 L_world = world_inertia_mul(body.rot, body.inertia_body, body.omega);
        const Q4 q_mid = quat_integrate(body.rot, body.omega * (0.5f * dt));
        const V3 omega_mid = world_inv_inertia_mul(q_mid, body.inv_inertia_body, L_world);
        body.pred_rot = quat_integrate(body.rot, omega_mid * dt);
        project_single_body_environment(body, grid, bvh_nodes, num_bvh_nodes, tris, status);
        body.delta_lin = {};
        body.delta_ang = {};
        body.dv_linear_sum = {};
        body.dv_angular_sum = {};
        body.weight_sum = 0.0f;
        body.contact_scale = 0.0f;
        clear_body_contact_accumulators(body);
    }
    if (num_bodies > 1) resolve_body_pairs(bodies, num_bodies, sdf_pool);
}

extern "C" __global__ void fluid_body_solve(
    FluidBodyState* bodies, int num_bodies, FluidGrid grid,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    const float* sdf_pool, unsigned int* status
) {
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    for (int b = 0; b < num_bodies; ++b) {
        FluidBodyState& body = bodies[b];
        body.contact_com = body.pred_com;
        body.contact_rot = body.pred_rot;
        body.delta_lin = {};
        body.delta_ang = {};

        if (body.contacts > 0) {
            // Exact 6x6 SPD Schur complement (M_b + J^T J) dq_b = -J^T c:
            // Eliminates cross-directional contact-count dilution while conserving 6-DOF momentum.
            float S[6][6] = {};
            for (int r = 0; r < 6; ++r) {
                for (int c = r; c < 6; ++c) {
                    const float a_rc = body.A_mat[sym6_index(r, c)];
                    S[r][c] = a_rc;
                    S[c][r] = a_rc;
                }
            }
            const float mass = 1.0f / fmaxf(body.inv_mass, 1e-12f);
            S[0][0] += mass;
            S[1][1] += mass;
            S[2][2] += mass;

            const V3 c0 = world_inertia_mul(body.contact_rot, body.inertia_body, {1.0f, 0.0f, 0.0f});
            const V3 c1 = world_inertia_mul(body.contact_rot, body.inertia_body, {0.0f, 1.0f, 0.0f});
            const V3 c2 = world_inertia_mul(body.contact_rot, body.inertia_body, {0.0f, 0.0f, 1.0f});
            const float Iw[3][3] = {
                {c0.x, c1.x, c2.x},
                {c0.y, c1.y, c2.y},
                {c0.z, c1.z, c2.z}
            };
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    S[3 + r][3 + c] += 0.5f * (Iw[r][c] + Iw[c][r]);
                }
            }

            float L[6][6] = {};
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c <= r; ++c) {
                    float sum = S[r][c];
                    for (int k = 0; k < c; ++k) sum -= L[r][k] * L[c][k];
                    if (r == c) L[r][r] = sqrtf(fmaxf(sum, 1e-10f));
                    else L[r][c] = sum / L[c][c];
                }
            }
            float y[6], dq[6];
            for (int r = 0; r < 6; ++r) {
                float sum = -body.g_rhs[r];
                for (int k = 0; k < r; ++k) sum -= L[r][k] * y[k];
                y[r] = sum / L[r][r];
            }
            for (int r = 5; r >= 0; --r) {
                float sum = y[r];
                for (int k = r + 1; k < 6; ++k) sum -= L[k][r] * dq[k];
                dq[r] = sum / L[r][r];
            }

            V3 dlin{dq[0], dq[1], dq[2]};
            V3 dang{dq[3], dq[4], dq[5]};
            const float ang2 = length_sq(dang);
            if (ang2 > 0.35f * 0.35f) {
                // Scale both linear and angular updates uniformly to keep matched impulses consistent.
                const float scale = 0.35f * rsqrtf(ang2);
                dlin = dlin * scale;
                dang = dang * scale;
            }
            body.delta_lin = dlin;
            body.delta_ang = dang;
            body.pred_com = body.contact_com + dlin;
            body.pred_rot = quat_integrate(body.contact_rot, dang);
        }
        project_single_body_environment(body, grid, bvh_nodes, num_bvh_nodes, tris, status);
        clear_body_contact_accumulators(body);
    }
    if (num_bodies > 1) {
        resolve_body_pairs(bodies, num_bodies, sdf_pool);
        for (int b = 0; b < num_bodies; ++b) {
            project_single_body_environment(bodies[b], grid, bvh_nodes, num_bvh_nodes, tris, status);
        }
    }
}

extern "C" __global__ void fluid_body_project(
    int capacity, const int* active, V3* pred, const FluidBodyState* bodies, int num_bodies,
    const float* sdf_pool, FluidGrid grid, float obs_clearance,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris,
    unsigned int* status
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p_start = pred[i];
    V3 dp_sum{};
    bool touched = false;

    // 1. Evaluate Schur-complement matched impulses from the frozen pre-solve snapshot p_start.
    for (int b = 0; b < num_bodies; ++b) {
        const FluidBodyState& body = bodies[b];
        V3 contact{}, n_out{}, p_surf{};
        if (body_contact_at_pose(p_start, body, body.contact_com, body.contact_rot, sdf_pool,
                                 FLUID_SPHERE_CLEARANCE, i, contact, n_out, p_surf)) {
            const float c_pen = length_v3(contact);
            const V3 r_b = p_surf - body.contact_com;
            const float j_dq = dot(n_out, body.delta_lin) + dot(cross(r_b, n_out), body.delta_ang);
            const float lambda_i = fmaxf(0.0f, c_pen + j_dq);
            dp_sum = dp_sum + n_out * lambda_i;
            touched = true;
        }
    }

    V3 p = p_start + dp_sum;
    // 2. Enforce final hull non-penetration if body-wall/body-body clamping adjusted pred_com/pred_rot.
    for (int b = 0; b < num_bodies; ++b) {
        const FluidBodyState& body = bodies[b];
        V3 res{}, n_res{}, p_surf_res{};
        if (body_contact_at_pose(p, body, body.pred_com, body.pred_rot, sdf_pool,
                                 FLUID_SPHERE_CLEARANCE, i, res, n_res, p_surf_res)) {
            p = p + res;
            touched = true;
        }
    }

    if (touched) {
        pred[i] = project_obstacles_and_box(p_start, p, grid.size, obs_clearance, bvh_nodes, num_bvh_nodes, tris, status);
    }
}

extern "C" __global__ void fluid_commit(
    int capacity, const int* active, const V3* final_pos, V3* pos, V3* vel, FluidGrid grid,
    float inv_dt, float obs_clearance, float obs_friction,
    const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = final_pos[i];
    V3 v = wall_velocity((p - pos[i]) * inv_dt, p, grid.size);
    if (bvh_nodes && num_bvh_nodes > 0) {
        V3 n_obs;
        float depth = 0.0f;
        if (bvh_deepest_contact(p, obs_clearance + 0.03f, bvh_nodes, num_bvh_nodes, tris, n_obs, depth)) {
            const float vn = dot(v, n_obs);
            if (vn < 0.0f) v = v - n_obs * vn;
            if (obs_friction > 0.0f) {
                const V3 vn_vec = n_obs * dot(v, n_obs);
                const V3 vt = v - vn_vec;
                v = vn_vec + vt * fmaxf(0.0f, 1.0f - obs_friction);
            }
        }
    }
    vel[i] = v;
    pos[i] = p;
}

extern "C" __global__ void fluid_body_commit(
    FluidBodyState* bodies, int num_bodies, FluidGrid grid, float inv_dt
) {
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    for (int b = 0; b < num_bodies; ++b) {
        FluidBodyState& body = bodies[b];
        const V3 p = body.pred_com;
        V3 v = (p - body.com) * inv_dt;
        if (body.shape_type == FLUID_BODY_SPHERE) {
            v = wall_velocity(v, p, grid.size, body.radius);
        }
        body.vel = v;
        body.omega = quat_angular_velocity(body.pred_rot, body.rot, inv_dt);
        const float w2 = length_sq(body.omega);
        const float max_w = 0.8f * inv_dt;
        if (w2 > max_w * max_w) body.omega = body.omega * (max_w * rsqrtf(w2));
        body.com = p;
        body.rot = body.pred_rot;
        body.dv_linear_sum = {};
        body.dv_angular_sum = {};
        body.weight_sum = 0.0f;
        body.contacts = 0;
    }
}

extern "C" __global__ void fluid_body_drag_gather(
    int capacity, const int* active, const V3* pos, const V3* vel,
    FluidBodyState* bodies, int num_bodies, const float* sdf_pool
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pos[i];
    const V3 vp = vel[i];
    constexpr float drag_band = FLUID_SPHERE_CLEARANCE + 0.30f;
    for (int b = 0; b < num_bodies; ++b) {
        if (bodies[b].friction <= 0.0f) continue;
        V3 corr{}, n_out{}, p_surf{};
        if (!body_contact_at_pose(p, bodies[b], bodies[b].com, bodies[b].rot, sdf_pool,
                                  drag_band, i, corr, n_out, p_surf)) {
            continue;
        }
        // Use particle center lever arm (p - com) on both sides so linear and angular impulses cancel identically.
        const V3 r_b = p - bodies[b].com;
        const V3 v_surf = bodies[b].vel + cross(bodies[b].omega, r_b);
        const V3 v_rel = vp - v_surf;
        const V3 v_tan = v_rel - n_out * dot(v_rel, n_out);
        const float vt2 = length_sq(v_tan);
        if (vt2 <= 1e-12f) continue;
        const V3 t_hat = v_tan * rsqrtf(vt2);
        const V3 j_visc = v_tan * bodies[b].friction;
        const V3 rt = cross(r_b, t_hat);
        const V3 Iinv_rt = world_inv_inertia_mul(bodies[b].rot, bodies[b].inv_inertia_body, rt);
        const float w_bi = bodies[b].inv_mass + fmaxf(0.0f, dot(rt, Iinv_rt));
        const V3 tau = cross(r_b, j_visc);
        atomicAdd(&bodies[b].dv_linear_sum.x, j_visc.x);
        atomicAdd(&bodies[b].dv_linear_sum.y, j_visc.y);
        atomicAdd(&bodies[b].dv_linear_sum.z, j_visc.z);
        atomicAdd(&bodies[b].dv_angular_sum.x, tau.x);
        atomicAdd(&bodies[b].dv_angular_sum.y, tau.y);
        atomicAdd(&bodies[b].dv_angular_sum.z, tau.z);
        atomicAdd(&bodies[b].weight_sum, w_bi);
        atomicAdd(&bodies[b].contacts, 1);
    }
}

extern "C" __global__ void fluid_body_drag_apply_bodies(FluidBodyState* bodies, int num_bodies) {
    if (threadIdx.x > 0 || blockIdx.x > 0) return;
    for (int b = 0; b < num_bodies; ++b) {
        FluidBodyState& body = bodies[b];
        body.contact_com = body.vel;
        body.contact_rot = {body.omega.x, body.omega.y, body.omega.z, 0.0f};
        body.contact_scale = (body.contacts > 0) ? (1.0f / (1.0f + body.weight_sum)) : 0.0f;
        if (body.contacts > 0 && body.friction > 0.0f) {
            body.vel = body.vel + body.dv_linear_sum * (body.contact_scale * body.inv_mass);
            body.omega = body.omega + world_inv_inertia_mul(body.rot, body.inv_inertia_body, body.dv_angular_sum) * body.contact_scale;
        }
    }
}

extern "C" __global__ void fluid_body_drag_apply_particles(
    int capacity, const int* active, const V3* pos, V3* vel,
    const FluidBodyState* bodies, int num_bodies, const float* sdf_pool, FluidGrid grid
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pos[i];
    V3 vp = vel[i];
    const V3 vp0 = vp;
    constexpr float drag_band = FLUID_SPHERE_CLEARANCE + 0.30f;
    bool changed = false;
    for (int b = 0; b < num_bodies; ++b) {
        const FluidBodyState& body = bodies[b];
        if (body.friction <= 0.0f || body.contacts <= 0) continue;
        V3 corr{}, n_out{}, p_surf{};
        if (!body_contact_at_pose(p, body, body.com, body.rot, sdf_pool,
                                  drag_band, i, corr, n_out, p_surf)) {
            continue;
        }
        const V3 r_b = p - body.com;
        const V3 v_body_old = body.contact_com;
        const V3 w_body_old{body.contact_rot.x, body.contact_rot.y, body.contact_rot.z};
        const V3 v_surf = v_body_old + cross(w_body_old, r_b);
        const V3 v_rel = vp0 - v_surf;
        const V3 v_tan = v_rel - n_out * dot(v_rel, n_out);
        if (length_sq(v_tan) <= 1e-12f) continue;
        vp = vp - v_tan * (body.friction * body.contact_scale);
        changed = true;
    }
    if (changed) vel[i] = wall_velocity(vp, p, grid.size);
}

extern "C" __global__ void fluid_vorticity(
    int capacity, const int* active, const V3* pos, const V3* vel, V3* omega_out,
    FluidGrid grid, const int* heads, const int* links
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity) return;
    if (!active[i]) {
        omega_out[i] = {0.0f, 0.0f, 0.0f};
        return;
    }
    const V3 p = pos[i], v = vel[i];
    V3 curl{};
    Neighbors adjacent(p, grid, heads, links);
    for (int j; (j = adjacent.take()) >= 0;) {
        if (i == j) continue;
        const V3 r = p - pos[j];
        const float r2 = length_sq(r);
        if (r2 >= FLUID_SUPPORT_RADIUS * FLUID_SUPPORT_RADIUS) continue;
        const V3 g = spiky_gradient(r, r2, i, j);
        curl = curl + cross(g, vel[j] - v);
    }
    omega_out[i] = curl;
}

extern "C" __global__ void fluid_velocity_post(
    int capacity, const int* active, const V3* pos, const V3* vel, const V3* omega_in,
    V3* out_vel, FluidGrid grid, const int* heads, const int* links,
    float xsph_blend, float vort_eps_dt,
    float obs_clearance, const FluidBvhNode* bvh_nodes, int num_bvh_nodes, const FluidTri* tris
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || !active[i]) return;
    const V3 p = pos[i], v = vel[i];
    V3 xsph_sum{};
    float xsph_total = 1.0f;
    V3 eta{};
    int nb_count = 0;
    float max_nb_speed2 = length_sq(v);
    const float w_self = omega_in ? length_v3(omega_in[i]) : 0.0f;

    Neighbors adjacent(p, grid, heads, links);
    for (int j; (j = adjacent.take()) >= 0;) {
        if (i == j) continue;
        const V3 r = p - pos[j];
        const float r2 = length_sq(r);
        const float base = poly6_base(r2);
        if (base <= 0.0f) continue;
        ++nb_count;
        const V3 vj = vel[j];
        max_nb_speed2 = fmaxf(max_nb_speed2, length_sq(vj));
        if (xsph_blend > 0.0f) {
            const float w = base * base * base;
            xsph_total += w;
            xsph_sum = xsph_sum + (vj - v) * w;
        }
        if (omega_in && vort_eps_dt > 0.0f) {
            const float dw = length_v3(omega_in[j]) - w_self;
            eta = eta + spiky_gradient(r, r2, i, j) * dw;
        }
    }

    V3 v_next = v;
    if (xsph_blend > 0.0f) {
        v_next = v_next + xsph_sum * (xsph_blend / xsph_total);
    }
    if (omega_in && vort_eps_dt > 0.0f && nb_count >= 8) {
        const float eta_len2 = length_sq(eta);
        if (eta_len2 > 1e-8f) {
            const V3 N = eta * rsqrtf(eta_len2);
            V3 dv_vort = cross(N, omega_in[i]) * vort_eps_dt;
            const float cap = 0.25f * sqrtf(max_nb_speed2);
            const float dv2 = length_sq(dv_vort);
            if (dv2 > cap * cap && dv2 > 1e-12f) {
                dv_vort = dv_vort * (cap * rsqrtf(dv2));
            }
            v_next = v_next + dv_vort;
        }
    }

    v_next = wall_velocity(v_next, p, grid.size);
    if (bvh_nodes && num_bvh_nodes > 0) {
        V3 n_obs;
        float depth = 0.0f;
        if (bvh_deepest_contact(p, obs_clearance + 0.03f, bvh_nodes, num_bvh_nodes, tris, n_obs, depth)) {
            const float vn = dot(v_next, n_obs);
            if (vn < 0.0f) v_next = v_next - n_obs * vn;
        }
    }
    out_vel[i] = v_next;
}
