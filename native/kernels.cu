// SPDX-License-Identifier: GPL-2.0-or-later
// High-Performance CUDA XPBD Garment & Cloth Solver Kernels (Blender 5.3+ v1.6)
// Compiled via NVRTC with shared_types.h to native SASS cubin (sm_89) + PTX fallback.

#include "shared_types.h"

__device__ __forceinline__ bool is_strand_garment(const GpuXpbdGarmentConfig& gp) {
    return __float_as_uint(gp.rest_volume) == 0xb3800000u;
}

// Kinematically attached grooms can have intentional contacts in their rest shape.
__device__ __forceinline__ bool use_strand_rest_contacts(const GpuXpbdGarmentConfig& gp) {
    return is_strand_garment(gp) && gp.hard_pin_mode != 0;
}

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 make_v3(float x, float y, float z) {
    Vec3 v; v.x = x; v.y = y; v.z = z; return v;
}
__device__ __forceinline__ Vec3 load_v3(const float* p, int idx) {
    int o = idx * 3;
    return make_v3(p[o], p[o + 1], p[o + 2]);
}
__device__ __forceinline__ void store_v3(float* p, int idx, Vec3 v) {
    int o = idx * 3;
    p[o] = v.x; p[o + 1] = v.y; p[o + 2] = v.z;
}
__device__ __forceinline__ void atomic_add_v3(float* p, int idx, Vec3 v) {
    int o = idx * 3;
    atomicAdd(&p[o], v.x);
    atomicAdd(&p[o + 1], v.y);
    atomicAdd(&p[o + 2], v.z);
}

__device__ __forceinline__ Vec3 v3_add(Vec3 a, Vec3 b) { return make_v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ Vec3 v3_sub(Vec3 a, Vec3 b) { return make_v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ Vec3 v3_mul(Vec3 a, float s) { return make_v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ Vec3 v3_min(Vec3 a, Vec3 b) { return make_v3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__device__ __forceinline__ Vec3 v3_max(Vec3 a, Vec3 b) { return make_v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__device__ __forceinline__ float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3 v3_cross(Vec3 a, Vec3 b) {
    return make_v3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__device__ __forceinline__ float v3_len_sq(Vec3 a) { return v3_dot(a, a); }
__device__ __forceinline__ float v3_len(Vec3 a) { return sqrtf(v3_len_sq(a)); }
__device__ __forceinline__ Vec3 v3_normalize_safe(Vec3 a, Vec3 fallback) {
    float l2 = v3_len_sq(a);
    return (l2 > 1e-18f) ? v3_mul(a, rsqrtf(l2)) : fallback;
}
__device__ __forceinline__ Vec3 v3_lerp(Vec3 a, Vec3 b, float t) {
    return make_v3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

// ---------------------------------------------------------------------------
// 1. Gather Skinned Target Positions & Array Copy
// ---------------------------------------------------------------------------
extern "C" __global__ void gather_skinned_pins_kernel(
    int num_sim_verts,
    const int* __restrict__ sim_to_render_rep,
    const float* __restrict__ render_pin_curr,
    float* __restrict__ sim_pin_curr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_sim_verts) return;
    int r = sim_to_render_rep[i];
    store_v3(sim_pin_curr, i, load_v3(render_pin_curr, r));
}

extern "C" __global__ void copy_vec3_array_kernel(
    int n,
    const float* __restrict__ src,
    float* __restrict__ dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    store_v3(dst, i, load_v3(src, i));
}

// ---------------------------------------------------------------------------
// 2. Collider Interpolation, Angle-Weighted Pseudonormals & SAH BVH Refit
// ---------------------------------------------------------------------------
extern "C" __global__ void interp_collider_verts_kernel(
    int num_coll_verts,
    int num_weld_coll_verts,
    float alpha_prev,
    float alpha,
    float inv_frame_dt,
    const float* __restrict__ coll_prev,
    const float* __restrict__ coll_curr,
    float* __restrict__ coll_pos_prev_sub,
    float* __restrict__ coll_pos,
    float* __restrict__ coll_vel,
    float* __restrict__ coll_weld_normals
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_weld_coll_verts) {
        store_v3(coll_weld_normals, i, make_v3(0.0f, 0.0f, 0.0f));
    }
    if (i >= num_coll_verts) return;
    Vec3 p0 = load_v3(coll_prev, i);
    Vec3 p1 = load_v3(coll_curr, i);
    store_v3(coll_pos_prev_sub, i, v3_lerp(p0, p1, alpha_prev));
    store_v3(coll_pos, i, v3_lerp(p0, p1, alpha));
    store_v3(coll_vel, i, v3_mul(v3_sub(p1, p0), inv_frame_dt));
}

extern "C" __global__ void build_collider_leaves_and_normals_kernel(
    int num_coll_tris,
    float aabb_pad,
    const int* __restrict__ coll_tris,
    const int* __restrict__ coll_raw_to_weld,
    const int* __restrict__ coll_tri_open_mask,
    const float* __restrict__ coll_pos,
    const int* __restrict__ tri_to_leaf_node,
    float* __restrict__ coll_tri_normals,
    float* __restrict__ coll_weld_normals,
    float* __restrict__ bvh_min,
    float* __restrict__ bvh_max
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_coll_tris) return;

    int i0 = coll_tris[t * 3 + 0];
    int i1 = coll_tris[t * 3 + 1];
    int i2 = coll_tris[t * 3 + 2];

    Vec3 a = load_v3(coll_pos, i0);
    Vec3 b = load_v3(coll_pos, i1);
    Vec3 c = load_v3(coll_pos, i2);

    Vec3 ab = v3_sub(b, a);
    Vec3 ac = v3_sub(c, a);
    Vec3 bc = v3_sub(c, b);

    Vec3 raw_fn = v3_cross(ab, ac);
    Vec3 nf = v3_normalize_safe(raw_fn, make_v3(0.0f, 0.0f, 1.0f));
    store_v3(coll_tri_normals, t, nf);

    Vec3 u_ab = v3_normalize_safe(ab, make_v3(1.0f, 0.0f, 0.0f));
    Vec3 u_ac = v3_normalize_safe(ac, make_v3(0.0f, 1.0f, 0.0f));
    Vec3 u_bc = v3_normalize_safe(bc, make_v3(0.0f, 0.0f, 1.0f));

    float cos_a = fminf(1.0f, fmaxf(-1.0f, v3_dot(u_ab, u_ac)));
    float cos_b = fminf(1.0f, fmaxf(-1.0f, -v3_dot(u_ab, u_bc)));
    float ang_a = acosf(cos_a);
    float ang_b = acosf(cos_b);
    float ang_c = fmaxf(0.0f, 3.14159265f - ang_a - ang_b);

    int* norm_accum = reinterpret_cast<int*>(coll_weld_normals);
    int w_ids[3] = {coll_raw_to_weld[i0], coll_raw_to_weld[i1], coll_raw_to_weld[i2]};
    float angs[3] = {ang_a, ang_b, ang_c};
    for (int k = 0; k < 3; ++k) {
        int base = w_ids[k] * 3;
        float s = angs[k] * GPUXPBD_FP_SCALE;
        atomicAdd(&norm_accum[base + 0], __float2int_rn(nf.x * s));
        atomicAdd(&norm_accum[base + 1], __float2int_rn(nf.y * s));
        atomicAdd(&norm_accum[base + 2], __float2int_rn(nf.z * s));
    }

    Vec3 pad = make_v3(aabb_pad, aabb_pad, aabb_pad);
    Vec3 bmin = v3_sub(v3_min(a, v3_min(b, c)), pad);
    Vec3 bmax = v3_add(v3_max(a, v3_max(b, c)), pad);

    int leaf = tri_to_leaf_node[t];
    store_v3(bvh_min, leaf, bmin);
    store_v3(bvh_max, leaf, bmax);
}

extern "C" __global__ void normalize_collider_normals_kernel(
    int num_weld_coll_verts,
    float* __restrict__ coll_weld_normals
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_weld_coll_verts) return;
    const int* norm_accum = reinterpret_cast<const int*>(coll_weld_normals);
    Vec3 n = make_v3(
        (float)norm_accum[i * 3 + 0] * GPUXPBD_INV_FP_SCALE,
        (float)norm_accum[i * 3 + 1] * GPUXPBD_INV_FP_SCALE,
        (float)norm_accum[i * 3 + 2] * GPUXPBD_INV_FP_SCALE
    );
    store_v3(coll_weld_normals, i, v3_normalize_safe(n, make_v3(0.0f, 0.0f, 1.0f)));
}

extern "C" __global__ void refit_bvh_bottom_up_kernel(
    int num_coll_tris,
    const int* __restrict__ tri_to_leaf_node,
    const int* __restrict__ bvh_parent,
    const int* __restrict__ bvh_left,
    const int* __restrict__ bvh_right,
    int* __restrict__ bvh_visit_flags,
    volatile float* bvh_min,
    volatile float* bvh_max
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_coll_tris) return;

    int curr = bvh_parent[tri_to_leaf_node[t]];
    while (curr >= 0) {
        __threadfence();
        int prev = atomicAdd(&bvh_visit_flags[curr], 1);
        if (prev == 0) return;
        __threadfence();
        int lc = bvh_left[curr] * 3;
        int rc = bvh_right[curr] * 3;
        float mnx = fminf(bvh_min[lc + 0], bvh_min[rc + 0]);
        float mny = fminf(bvh_min[lc + 1], bvh_min[rc + 1]);
        float mnz = fminf(bvh_min[lc + 2], bvh_min[rc + 2]);
        float mxx = fmaxf(bvh_max[lc + 0], bvh_max[rc + 0]);
        float mxy = fmaxf(bvh_max[lc + 1], bvh_max[rc + 1]);
        float mxz = fmaxf(bvh_max[lc + 2], bvh_max[rc + 2]);
        int co = curr * 3;
        bvh_min[co + 0] = mnx; bvh_min[co + 1] = mny; bvh_min[co + 2] = mnz;
        bvh_max[co + 0] = mxx; bvh_max[co + 1] = mxy; bvh_max[co + 2] = mxz;
        curr = bvh_parent[curr];
    }
}

// ---------------------------------------------------------------------------
// 3. Per-Garment Aerodynamics, Surface Pressure, Force Fields & Prediction
// ---------------------------------------------------------------------------
__device__ __forceinline__ float hash3_f32(int ix, int iy, int iz, unsigned int seed) {
    unsigned int h = (unsigned int)ix * 374761393u + (unsigned int)iy * 668265263u + (unsigned int)iz * 2147483647u + seed;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return (float)(h & 0x00FFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
}

__device__ __forceinline__ float smooth_value_noise3d(Vec3 p, unsigned int seed) {
    int ix = (int)floorf(p.x);
    int iy = (int)floorf(p.y);
    int iz = (int)floorf(p.z);
    float fx = p.x - (float)ix;
    float fy = p.y - (float)iy;
    float fz = p.z - (float)iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);

    float c000 = hash3_f32(ix, iy, iz, seed);
    float c100 = hash3_f32(ix + 1, iy, iz, seed);
    float c010 = hash3_f32(ix, iy + 1, iz, seed);
    float c110 = hash3_f32(ix + 1, iy + 1, iz, seed);
    float c001 = hash3_f32(ix, iy, iz + 1, seed);
    float c101 = hash3_f32(ix + 1, iy, iz + 1, seed);
    float c011 = hash3_f32(ix, iy + 1, iz + 1, seed);
    float c111 = hash3_f32(ix + 1, iy + 1, iz + 1, seed);

    float x00 = c000 + (c100 - c000) * ux;
    float x10 = c010 + (c110 - c010) * ux;
    float x01 = c001 + (c101 - c001) * ux;
    float x11 = c011 + (c111 - c011) * ux;
    float y0 = x00 + (x10 - x00) * uy;
    float y1 = x01 + (x11 - x01) * uy;
    return y0 + (y1 - y0) * uz;
}

__device__ __forceinline__ Vec3 eval_turbulence_vec3(Vec3 q) {
    Vec3 q2 = v3_mul(q, 2.03f);
    float nx = smooth_value_noise3d(q, 0u) + 0.5f * smooth_value_noise3d(q2, 17u);
    float ny = smooth_value_noise3d(q, 1013904223u) + 0.5f * smooth_value_noise3d(q2, 1013904241u);
    float nz = smooth_value_noise3d(q, 2246822519u) + 0.5f * smooth_value_noise3d(q2, 2246822533u);
    return make_v3(nx, ny, nz);
}

__device__ __forceinline__ Vec3 eval_spatial_effectors_acc(
    Vec3 x,
    Vec3 v,
    int gid,
    unsigned int g_eff_mask,
    int num_effectors,
    const GpuXpbdForceEffector* __restrict__ effectors
) {
    Vec3 acc = make_v3(0.0f, 0.0f, 0.0f);
    bool use_explicit_mask = ((g_eff_mask & 0x80000000u) != 0u);
    if (use_explicit_mask && (g_eff_mask & 0x7FFFFFFFu) == 0u) {
        return acc;
    }
    unsigned int legacy_g_bit = (gid < 31) ? (1u << (unsigned int)gid) : 0x80000000u;

    for (int e = 0; e < num_effectors; ++e) {
        const GpuXpbdForceEffector ef = effectors[e];
        if (ef.kind <= 0) continue;
        if (use_explicit_mask) {
            if (e >= 31 || (g_eff_mask & (1u << (unsigned int)e)) == 0u) continue;
        } else if (ef.garment_mask != 0u && (ef.garment_mask & legacy_g_bit) == 0u) {
            continue;
        }
        Vec3 epos = make_v3(ef.pos[0], ef.pos[1], ef.pos[2]);
        Vec3 edir = make_v3(ef.dir[0], ef.dir[1], ef.dir[2]);
        Vec3 r_vec = v3_sub(x, epos);
        float r_len = v3_len(r_vec);
        if (ef.max_dist > 0.0f && r_len > ef.max_dist) continue;

        float atten = 1.0f;
        if (ef.falloff_exp > 0.0f) {
            float d_eff = fmaxf(0.0f, r_len - fmaxf(0.0f, ef.min_dist));
            atten = powf(1.0f + d_eff, -ef.falloff_exp);
        }
        if (atten <= 1e-6f) continue;

        if (ef.kind == GPUXPBD_EFF_WIND) {
            Vec3 w_vel = v3_mul(edir, ef.strength * atten);
            if (ef.noise > 0.0f) {
                float inv_sz = 1.0f / fmaxf(0.05f, ef.size);
                Vec3 q = v3_add(v3_mul(x, inv_sz), make_v3(ef.phase * 1.3f, ef.phase * 0.9f, ef.phase * 1.7f));
                w_vel = v3_add(w_vel, v3_mul(eval_turbulence_vec3(q), ef.noise * fabsf(ef.strength) * 0.35f * atten));
            }
            Vec3 v_rel = v3_sub(w_vel, v);
            acc = v3_add(acc, v3_mul(v_rel, 0.45f * v3_len(v_rel)));
        } else if (ef.kind == GPUXPBD_EFF_FORCE) {
            Vec3 r_hat = (r_len > 1e-4f) ? v3_mul(r_vec, 1.0f / r_len) : make_v3(0.0f, 0.0f, 1.0f);
            float core = r_len / (r_len + 0.02f);
            acc = v3_add(acc, v3_mul(v3_sub(v3_mul(r_hat, ef.strength * core), v3_mul(v, ef.flow)), atten));
        } else if (ef.kind == GPUXPBD_EFF_VORTEX) {
            float ax_proj = v3_dot(r_vec, edir);
            Vec3 r_perp = v3_sub(r_vec, v3_mul(edir, ax_proj));
            float rp_len = v3_len(r_perp);
            float r_core = fmaxf(0.04f, ef.size * 0.20f);
            Vec3 swirl = v3_mul(v3_cross(edir, r_perp), 1.0f / fmaxf(rp_len, r_core));
            Vec3 in_dir = (rp_len > 1e-4f) ? v3_mul(r_perp, -1.0f / rp_len) : make_v3(0.0f, 0.0f, 0.0f);
            Vec3 f_vor = v3_add(v3_mul(swirl, ef.strength), v3_mul(in_dir, ef.flow * fabsf(ef.strength)));
            acc = v3_add(acc, v3_mul(f_vor, atten));
        } else if (ef.kind == GPUXPBD_EFF_TURBULENCE) {
            float inv_sz = 1.0f / fmaxf(0.02f, ef.size);
            Vec3 q = v3_add(v3_mul(x, inv_sz), make_v3(ef.phase * 1.7f, ef.phase * 1.3f, ef.phase * 2.1f));
            Vec3 turb = eval_turbulence_vec3(q);
            acc = v3_add(acc, v3_mul(v3_sub(v3_mul(turb, ef.strength), v3_mul(v, ef.flow)), atten));
        } else if (ef.kind == GPUXPBD_EFF_HARMONIC) {
            acc = v3_add(acc, v3_mul(v3_sub(v3_mul(r_vec, -ef.strength), v3_mul(v, ef.flow)), atten));
        }
    }
    return acc;
}

extern "C" __global__ void compute_aerodynamics_kernel(AeroKernelArgs a) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.num_tris) return;

    int i0 = a.sim_tris[t * 3 + 0];
    int gid = a.garment_id[i0];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    bool do_wind = (gp.enable_wind != 0);
    bool do_press = (gp.enable_pressure != 0 && fabsf(gp.pressure) > 1e-6f);
    if (!do_wind && !do_press) return;

    int i1 = a.sim_tris[t * 3 + 1];
    int i2 = a.sim_tris[t * 3 + 2];

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    int* ext_fp = reinterpret_cast<int*>(a.ext_force);
    auto add_fp = [&](int vid, Vec3 fv) {
        int o = vid * 3;
        atomicAdd(&ext_fp[o + 0], __float2int_rn(fv.x * GPUXPBD_FP_SCALE));
        atomicAdd(&ext_fp[o + 1], __float2int_rn(fv.y * GPUXPBD_FP_SCALE));
        atomicAdd(&ext_fp[o + 2], __float2int_rn(fv.z * GPUXPBD_FP_SCALE));
    };
    if (i1 == i2) {
        if (!do_wind) return;
        Vec3 e = v3_sub(p1, p0);
        float len = v3_len(e);
        if (len < 1e-8f) return;
        Vec3 tangent = v3_mul(e, 1.0f / len);
        Vec3 wind = make_v3(gp.wind_vel[0], gp.wind_vel[1], gp.wind_vel[2]);
        Vec3 midpoint_vel = v3_mul(v3_add(load_v3(a.vel, i0), load_v3(a.vel, i1)), 0.5f);
        Vec3 rel = v3_sub(wind, midpoint_vel);
        Vec3 along = v3_mul(tangent, v3_dot(rel, tangent));
        Vec3 across = v3_sub(rel, along);
        float area = fmaxf(2.0f * fmaxf(1e-4f, gp.cloth_thickness), 0.002f) * len;
        Vec3 half = v3_mul(v3_add(v3_mul(across, gp.air_drag * v3_len(across)),
                                  v3_mul(along, gp.air_lift * v3_len(rel))), 0.5f * area);
        // A guide point has at most two incident capsules. Reserve half the signed fixed-point range for each.
        Vec3 limit = make_v3(1023.0f, 1023.0f, 1023.0f);
        half = v3_min(v3_max(half, v3_mul(limit, -1.0f)), limit);
        add_fp(i0, half);
        add_fp(i1, half);
        return;
    }
    Vec3 p2 = load_v3(a.pos, i2);

    Vec3 cross_e = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
    float double_area = v3_len(cross_e);
    if (double_area < 1e-10f) return;

    Vec3 f_tot = do_press ? v3_mul(cross_e, 0.5f * gp.pressure) : make_v3(0.0f, 0.0f, 0.0f);

    if (do_wind) {
        Vec3 n = v3_mul(cross_e, 1.0f / double_area);
        float area = 0.5f * double_area;
        Vec3 v_tri = v3_mul(v3_add(load_v3(a.vel, i0), v3_add(load_v3(a.vel, i1), load_v3(a.vel, i2))), 1.0f / 3.0f);
        Vec3 v_wind = make_v3(gp.wind_vel[0], gp.wind_vel[1], gp.wind_vel[2]);
        Vec3 v_rel = v3_sub(v_wind, v_tri);
        float v_speed = v3_len(v_rel);
        if (v_speed >= 1e-5f) {
            float vn = v3_dot(v_rel, n);
            Vec3 f_normal = v3_mul(n, gp.air_drag * area * v_speed * vn);
            Vec3 v_tan = v3_sub(v_rel, v3_mul(n, vn));
            Vec3 f_lift = v3_mul(v_tan, gp.air_lift * area * v_speed * fabsf(vn));
            f_tot = v3_add(f_tot, v3_add(f_normal, f_lift));
        }
    }

    Vec3 f_third = v3_mul(f_tot, 1.0f / 3.0f);
    add_fp(i0, f_third);
    add_fp(i1, f_third);
    add_fp(i2, f_third);
}

extern "C" __global__ void predict_positions_kernel(PredictKernelArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    a.sc_pushed[i] = 0.0f;

    Vec3 x = load_v3(a.pos, i);
    store_v3(a.prev_pos, i, x);

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];

    float pw = a.pin_weight[i];
    float w = a.inv_mass[i];
    int* ext_fp = reinterpret_cast<int*>(a.ext_force);
    int eo = i * 3;
    Vec3 f_ext = make_v3(
        (float)ext_fp[eo + 0] * GPUXPBD_INV_FP_SCALE,
        (float)ext_fp[eo + 1] * GPUXPBD_INV_FP_SCALE,
        (float)ext_fp[eo + 2] * GPUXPBD_INV_FP_SCALE
    );
    ext_fp[eo + 0] = 0;
    ext_fp[eo + 1] = 0;
    ext_fp[eo + 2] = 0;

    if (w <= 0.0f || (gp.hard_pin_mode && pw >= 0.999f)) {
        Vec3 target = v3_lerp(load_v3(a.pin_prev, i), load_v3(a.pin_curr, i), a.alpha);
        store_v3(a.pos, i, target);
        Vec3 v_kin = (a.dt > 1e-8f) ? v3_mul(v3_sub(target, x), 1.0f / a.dt) : make_v3(0.0f, 0.0f, 0.0f);
        store_v3(a.vel, i, v_kin);
        store_v3(a.vel_pred, i, v_kin);
        a.inv_mass_eff[i] = 0.0f;
        return;
    }

    a.inv_mass_eff[i] = w;
    Vec3 v = load_v3(a.vel, i);

    float damp_factor = fmaxf(0.0f, 1.0f - gp.damping * a.dt);
    v = v3_mul(v, damp_factor);

    Vec3 g = make_v3(gp.gravity[0], gp.gravity[1], gp.gravity[2]);
    Vec3 acc = v3_add(g, v3_mul(f_ext, w));
    if (a.num_effectors > 0) {
        unsigned int g_eff_mask = a.garment_eff_mask ? a.garment_eff_mask[gid] : 0u;
        acc = v3_add(acc, eval_spatial_effectors_acc(x, v, gid, g_eff_mask, a.num_effectors, a.effectors));
    }
    v = v3_add(v, v3_mul(acc, a.dt));

    float sp2 = v3_len_sq(v);
    if (gp.max_speed > 0.0f && sp2 > gp.max_speed * gp.max_speed) {
        v = v3_mul(v, gp.max_speed * rsqrtf(sp2));
    }

    store_v3(a.vel, i, v);
    store_v3(a.vel_pred, i, v);
    store_v3(a.pos, i, v3_add(x, v3_mul(v, a.dt)));
}

// ---------------------------------------------------------------------------
// 4. Graph-Colored XPBD Distance Constraints (Stretch & Pattern Sewing)
// ---------------------------------------------------------------------------
extern "C" __global__ void solve_distance_color_gs_kernel(DistanceSolveArgs a) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.count) return;

    int cid = a.offset + k;
    int i0 = a.pairs[cid * 2 + 0];
    int i1 = a.pairs[cid * 2 + 1];

    float w0 = a.inv_mass_eff[i0];
    float w1 = a.inv_mass_eff[i1];
    float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 diff = v3_sub(p0, p1);
    const float raw_l0 = a.rest_lengths[cid];
    const GpuXpbdGarmentConfig gp = a.garments[a.garment_id[i0]];
    if (raw_l0 == 0.0f && a.constraint_kind != 1 && is_strand_garment(gp)) {
        Vec3 corr = v3_mul(diff, 1.0f / w_sum);
        if (w0 > 0.0f) store_v3(a.pos, i0, v3_sub(p0, v3_mul(corr, w0)));
        if (w1 > 0.0f) store_v3(a.pos, i1, v3_add(p1, v3_mul(corr, w1)));
        return;
    }
    float len = v3_len(diff);
    if (len < 1e-8f) return;

    bool is_sew = (a.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((a.sew_scale_override >= 0.0f) ? a.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
    float omega = (a.constraint_kind == 0) ? gp.sor_omega : 1.0f;

    bool is_diag_unilateral = (raw_l0 < 0.0f);
    float l0 = fabsf(raw_l0) * rest_scale;
    float C = len - l0;
    if (a.constraint_kind == 2 && C <= 0.0f) return;

    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    if (is_diag_unilateral && C <= 0.0f && lam == 0.0f) {
        if (a.is_first_iter) a.lambdas[cid] = 0.0f;
        return;
    }

    float eff_comp = (base_comp * a.inv_dt2) * a.comp_mult[cid];
    float gamma = (a.constraint_kind == 2) ? 0.0f : fmaxf(0.0f, gp.constraint_damping);
    float dlam;
    if (gamma > 0.0f) {
        Vec3 dv = v3_sub(v3_sub(p0, load_v3(a.prev_pos, i0)), v3_sub(p1, load_v3(a.prev_pos, i1)));
        float damp_c = gamma * (v3_dot(diff, dv) / len);
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    }
    if (is_diag_unilateral) {
        float new_lam = fminf(0.0f, lam + dlam);
        dlam = new_lam - lam;
        a.lambdas[cid] = new_lam;
        if (fabsf(dlam) <= 1e-12f) return;
    } else {
        a.lambdas[cid] = lam + dlam;
    }

    Vec3 corr = v3_mul(diff, (omega * dlam) / len);
    if (w0 > 0.0f) store_v3(a.pos, i0, v3_add(p0, v3_mul(corr, w0)));
    if (w1 > 0.0f) store_v3(a.pos, i1, v3_sub(p1, v3_mul(corr, w1)));
}

extern "C" __global__ void solve_distance_overflow_jacobi_kernel(DistanceSolveArgs a) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.count) return;

    int cid = a.offset + k;
    int i0 = a.pairs[cid * 2 + 0];
    int i1 = a.pairs[cid * 2 + 1];

    float w0 = a.inv_mass_eff[i0];
    float w1 = a.inv_mass_eff[i1];
    float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 diff = v3_sub(p0, p1);
    const float raw_l0 = a.rest_lengths[cid];
    const GpuXpbdGarmentConfig gp = a.garments[a.garment_id[i0]];
    if (raw_l0 == 0.0f && a.constraint_kind != 1 && is_strand_garment(gp)) {
        Vec3 corr = v3_mul(diff, 1.0f / w_sum);
        if (w0 > 0.0f) {
            atomic_add_v3(a.jacobi_delta, i0, v3_mul(corr, -w0));
            atomicAdd(&a.jacobi_counts[i0], 1);
        }
        if (w1 > 0.0f) {
            atomic_add_v3(a.jacobi_delta, i1, v3_mul(corr, w1));
            atomicAdd(&a.jacobi_counts[i1], 1);
        }
        return;
    }
    float len = v3_len(diff);
    if (len < 1e-8f) return;

    bool is_sew = (a.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((a.sew_scale_override >= 0.0f) ? a.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;

    bool is_diag_unilateral = (raw_l0 < 0.0f);
    float C = len - fabsf(raw_l0) * rest_scale;
    if (a.constraint_kind == 2 && C <= 0.0f) return;

    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    if (is_diag_unilateral && C <= 0.0f && lam == 0.0f) {
        if (a.is_first_iter) a.lambdas[cid] = 0.0f;
        return;
    }
    float eff_comp = (base_comp * a.inv_dt2) * a.comp_mult[cid];
    float gamma = (a.constraint_kind == 2) ? 0.0f : fmaxf(0.0f, gp.constraint_damping);
    float dlam;
    if (gamma > 0.0f) {
        Vec3 dv = v3_sub(v3_sub(p0, load_v3(a.prev_pos, i0)), v3_sub(p1, load_v3(a.prev_pos, i1)));
        float damp_c = gamma * (v3_dot(diff, dv) / len);
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    }
    if (is_diag_unilateral) {
        float new_lam = fminf(0.0f, lam + dlam);
        dlam = new_lam - lam;
        a.lambdas[cid] = new_lam;
        if (fabsf(dlam) <= 1e-12f) return;
    } else {
        a.lambdas[cid] = lam + dlam;
    }

    Vec3 corr = v3_mul(diff, dlam / len);
    if (w0 > 0.0f) {
        atomic_add_v3(a.jacobi_delta, i0, v3_mul(corr, w0));
        atomicAdd(&a.jacobi_counts[i0], 1);
    }
    if (w1 > 0.0f) {
        atomic_add_v3(a.jacobi_delta, i1, v3_mul(corr, -w1));
        atomicAdd(&a.jacobi_counts[i1], 1);
    }
}

// ---------------------------------------------------------------------------
// 4b. True Out-of-Plane Dihedral Angle XPBD Bending (Zero In-Plane Stretch Lock!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool eval_dihedral_hinge(
    Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3,
    float theta0, float h_hinge, bool strand,
    float* out_C,
    Vec3* out_g0, Vec3* out_g1, Vec3* out_g2, Vec3* out_g3
) {
    Vec3 e = v3_sub(p1, p0);
    float elen2 = v3_len_sq(e);
    if (elen2 < (strand ? 1e-16f : 1e-14f)) return false;
    float inv_elen = rsqrtf(elen2);
    float elen = elen2 * inv_elen;
    Vec3 ehat = v3_mul(e, inv_elen);

    Vec3 d2 = v3_sub(p2, p0);
    Vec3 d3 = v3_sub(p3, p0);

    Vec3 raw_n1 = v3_cross(e, d2);
    Vec3 raw_n2 = v3_cross(d3, e);
    float a1 = v3_len(raw_n1);
    float a2 = v3_len(raw_n2);
    float min_area = 0.05f * elen * h_hinge;
    float area_floor = strand ? 1e-18f : 1e-12f;
    if (a1 < min_area || a2 < min_area || a1 < area_floor || a2 < area_floor) return false;

    Vec3 n1 = v3_mul(raw_n1, 1.0f / a1);
    Vec3 n2 = v3_mul(raw_n2, 1.0f / a2);

    float sin_t = v3_dot(v3_cross(n1, n2), ehat);
    float cos_t = fminf(1.0f, fmaxf(-1.0f, v3_dot(n1, n2)));
    float theta = atan2f(sin_t, cos_t);

    float dtheta = theta - theta0;
    if (dtheta > 3.14159265f) dtheta -= 6.28318530f;
    else if (dtheta < -3.14159265f || (strand && dtheta == -3.14159265f)) dtheta += 6.28318530f;

    // Continuous S1 taper near +-pi + compressed cross-diagonal taper prevents flip chatter on >130-deg folds
    float abs_dt = fabsf(dtheta);
    float elen_taper = fminf(1.0f, fmaxf(0.0f, (elen - 0.35f * h_hinge) / fmaxf(1e-6f, 0.45f * h_hinge)));
    float taper = strand ? 1.0f : fminf(1.0f, fmaxf(0.0f, (3.10f - abs_dt) * 2.0f)) * elen_taper;
    if (taper <= 1e-5f) return false;

    *out_C = h_hinge * dtheta * taper;

    float inv_elen2 = inv_elen * inv_elen;
    float s2 = v3_dot(d2, e) * inv_elen2, s3 = v3_dot(d3, e) * inv_elen2;
    float k2 = (h_hinge * elen) / a1, k3 = (h_hinge * elen) / a2;
    if (!strand) {
        s2 = fminf(2.0f, fmaxf(-1.0f, s2));
        s3 = fminf(2.0f, fmaxf(-1.0f, s3));
        k2 = fminf(3.0f, k2);
        k3 = fminf(3.0f, k3);
    }

    Vec3 g2 = v3_mul(n1, -k2);
    Vec3 g3 = v3_mul(n2, -k3);
    Vec3 g1 = v3_sub(v3_mul(g2, -s2), v3_mul(g3, s3));
    Vec3 g0 = v3_sub(v3_sub(make_v3(0.0f, 0.0f, 0.0f), g1), v3_add(g2, g3));

    *out_g0 = g0;
    *out_g1 = g1;
    *out_g2 = g2;
    *out_g3 = g3;
    return true;
}

// Rotation-minimizing transport; a collapsed or reversed axis is ambiguous.
__device__ __forceinline__ bool transport_shortest_arc(Vec3 before, Vec3 after, Vec3& q) {
    float a2 = v3_len_sq(before), b2 = v3_len_sq(after);
    if (fminf(a2, b2) <= 1e-16f) return false;
    Vec3 a = v3_mul(before, rsqrtf(a2)), b = v3_mul(after, rsqrtf(b2));
    float c = v3_dot(a, b);
    if (c < -0.999f) return false;
    Vec3 axis = v3_cross(a, b), first = v3_cross(axis, q);
    q = v3_add(q, v3_add(first, v3_mul(v3_cross(axis, first), 1.0f / (1.0f + c))));
    return true;
}

template <bool Jacobi>
__device__ __forceinline__ void solve_bend(DihedralBendArgs a, int k) {
    if (k >= a.count) return;

    int cid = a.offset + k;
    int i0 = a.quads[cid * 4 + 0];
    int i1 = a.quads[cid * 4 + 1];
    int i2 = a.quads[cid * 4 + 2];
    int i3 = a.quads[cid * 4 + 3];
    bool rod = i2 == i3;
    const GpuXpbdGarmentConfig gp = a.garments[a.garment_id[i0]];
    bool strand = is_strand_garment(gp);

    float w0 = a.inv_mass_eff[i0];
    float w1 = a.inv_mass_eff[i1];
    float w2 = a.inv_mass_eff[i2];
    float w3 = rod ? 0.0f : a.inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 p2 = load_v3(a.pos, i2);
    float r0 = a.rest_info[cid * 2 + 0], r1 = a.rest_info[cid * 2 + 1];
    float gamma = fmaxf(0.0f, gp.constraint_damping);
    float C, damp_c = 0.0f;
    Vec3 g0, g1, g2, g3;
    Vec3 transverse = make_v3(0.0f, 0.0f, 0.0f);
    if (rod) {
        Vec3 chord = v3_sub(p1, p0);
        Vec3 q = v3_sub(v3_sub(p2, p0), v3_mul(chord, r0));
        float qlen = v3_len(q);
        if (gamma == 0.0f && r1 == 0.0f && qlen <= 1e-8f) {
            a.lambdas[cid] = 0.0f;
            return;
        }
        Vec3 q_prev = q;
        bool transported = false;
        float prev_len = qlen;
        if (gamma > 0.0f || qlen <= 1e-8f) {
            Vec3 pp0 = load_v3(a.prev_pos, i0);
            Vec3 chord_prev = v3_sub(load_v3(a.prev_pos, i1), pp0);
            q_prev = v3_sub(v3_sub(load_v3(a.prev_pos, i2), pp0),
                            v3_mul(chord_prev, r0));
            prev_len = v3_len(q_prev);
            if (a.is_first_iter || qlen <= 1e-8f) {
                transported = transport_shortest_arc(chord_prev, chord, q_prev);
            }
        }
        Vec3 n;
        if (qlen > 1e-8f) {
            n = v3_mul(q, 1.0f / qlen);
        } else {
            // Pick a transverse subgradient from the previous bend at exact straightening.
            float chord2 = v3_len_sq(chord);
            Vec3 past = chord2 > 1e-16f
                ? v3_sub(q_prev, v3_mul(chord, v3_dot(q_prev, chord) / chord2)) : q_prev;
            float past2 = v3_len_sq(past);
            if (past2 <= 1e-16f) {
                a.lambdas[cid] = 0.0f;
                return;
            }
            n = v3_mul(past, rsqrtf(past2));
        }
        C = qlen - r1 * gp.shrink_factor;
        g0 = v3_mul(n, r0 - 1.0f);
        g1 = v3_mul(n, -r0);
        g2 = n;
        g3 = make_v3(0.0f, 0.0f, 0.0f);
        // Scalar strain is invariant under rigid roll. A centerline alone only
        // defines a rotation-minimizing frame for the transverse rate.
        damp_c = gamma * (qlen - prev_len);
        if (transported && a.is_first_iter && gamma > 0.0f) {
            Vec3 dq = v3_sub(q, q_prev);
            Vec3 tangent = v3_mul(chord, rsqrtf(v3_len_sq(chord)));
            // A rest-straight rod has no preferred bend plane. Keep both
            // transverse rates there, including the rate through the axis.
            transverse = v3_sub(dq, v3_mul(tangent, v3_dot(tangent, dq)));
            Vec3 azimuth = v3_cross(tangent, q);
            float azimuth2 = v3_len_sq(azimuth);
            if (r1 > 0.0f && azimuth2 > 1e-16f) {
                transverse = v3_mul(azimuth, v3_dot(azimuth, transverse) / azimuth2);
            }
        }
    } else {
        Vec3 p3 = load_v3(a.pos, i3);
        if (!eval_dihedral_hinge(p0, p1, p2, p3, r0, r1, strand, &C, &g0, &g1, &g2, &g3)) {
            if (strand) a.lambdas[cid] = 0.0f;
            return;
        }
        if (gamma > 0.0f) {
            damp_c = gamma * (
                v3_dot(g0, v3_sub(p0, load_v3(a.prev_pos, i0))) +
                v3_dot(g1, v3_sub(p1, load_v3(a.prev_pos, i1))) +
                v3_dot(g2, v3_sub(p2, load_v3(a.prev_pos, i2))) +
                v3_dot(g3, v3_sub(p3, load_v3(a.prev_pos, i3))));
        }
    }
    float w_sum = w0 * v3_len_sq(g0) + w1 * v3_len_sq(g1) + w2 * v3_len_sq(g2) + w3 * v3_len_sq(g3);
    if (w_sum <= 1e-12f) return;
    float base_bend = gp.bend_compliance * (strand ? 32.0f : 64.0f);
    float eff_comp = (base_bend * a.inv_dt2) * a.comp_mult[cid];
    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    float dlam = !strand && gamma <= 0.0f
        ? (-C - eff_comp * lam) / (w_sum + eff_comp)
        : (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    float step_lam = (Jacobi ? 0.15f : (rod ? 0.85f : 0.30f)) * dlam;
    if (rod && r1 == 0.0f) {
        // The straight constraint pulls radially and cannot cross the axis in one projection.
        step_lam = fminf(-lam, fmaxf(-C / w_sum, step_lam));
    }
    a.lambdas[cid] = lam + step_lam;
    Vec3 rate = v3_mul(transverse, -gamma / ((1.0f + gamma) * w_sum));
    Vec3 d0 = v3_mul(rate, r0 - 1.0f), d1 = v3_mul(rate, -r0);
    if (Jacobi) {
        float apply_lam = strand ? step_lam : dlam;
        auto accum_fp = [&](int vid, Vec3 d) {
            atomicAdd(&a.bend_accum_xyz[vid * 3 + 0], __float2int_rn(d.x * GPUXPBD_FP_SCALE));
            atomicAdd(&a.bend_accum_xyz[vid * 3 + 1], __float2int_rn(d.y * GPUXPBD_FP_SCALE));
            atomicAdd(&a.bend_accum_xyz[vid * 3 + 2], __float2int_rn(d.z * GPUXPBD_FP_SCALE));
            atomicAdd(&a.bend_accum_cnt[vid], 1);
        };
        if (w0 > 0.0f) accum_fp(i0, v3_add(v3_mul(g0, w0 * apply_lam), v3_mul(d0, w0)));
        if (w1 > 0.0f) accum_fp(i1, v3_add(v3_mul(g1, w1 * apply_lam), v3_mul(d1, w1)));
        if (w2 > 0.0f) accum_fp(i2, v3_add(v3_mul(g2, w2 * apply_lam), v3_mul(rate, w2)));
        if (w3 > 0.0f) accum_fp(i3, v3_mul(g3, w3 * apply_lam));
    } else {
        if (w0 > 0.0f) store_v3(a.pos, i0, v3_add(p0, v3_add(v3_mul(g0, w0 * step_lam), v3_mul(d0, w0))));
        if (w1 > 0.0f) store_v3(a.pos, i1, v3_add(p1, v3_add(v3_mul(g1, w1 * step_lam), v3_mul(d1, w1))));
        if (w2 > 0.0f) store_v3(a.pos, i2, v3_add(p2, v3_add(v3_mul(g2, w2 * step_lam), v3_mul(rate, w2))));
        if (w3 > 0.0f) store_v3(a.pos, i3, v3_add(load_v3(a.pos, i3), v3_mul(g3, w3 * step_lam)));
    }
}

extern "C" __global__ void solve_dihedral_bend_gs_kernel(DihedralBendArgs a) {
    solve_bend<false>(a, blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void solve_dihedral_bend_jacobi_kernel(DihedralBendArgs a) {
    solve_bend<true>(a, blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void apply_dihedral_bend_deltas_kernel(
    int num_verts,
    float bend_omega,
    int* __restrict__ bend_accum_xyz,
    int* __restrict__ bend_accum_cnt,
    float* __restrict__ pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    int c = bend_accum_cnt[i];
    if (c > 0) {
        float scale = (bend_omega * GPUXPBD_INV_FP_SCALE) / (float)c;
        Vec3 d = make_v3(
            (float)bend_accum_xyz[i * 3 + 0] * scale,
            (float)bend_accum_xyz[i * 3 + 1] * scale,
            (float)bend_accum_xyz[i * 3 + 2] * scale
        );
        store_v3(pos, i, v3_add(load_v3(pos, i), d));
        bend_accum_xyz[i * 3 + 0] = 0;
        bend_accum_xyz[i * 3 + 1] = 0;
        bend_accum_xyz[i * 3 + 2] = 0;
        bend_accum_cnt[i] = 0;
    }
}

extern "C" __global__ void apply_jacobi_deltas_kernel(
    int num_verts,
    float jacobi_omega,
    float* __restrict__ jacobi_delta,
    int* __restrict__ jacobi_counts,
    float* __restrict__ pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    int c = jacobi_counts[i];
    if (c > 0) {
        Vec3 d = load_v3(jacobi_delta, i);
        Vec3 p = load_v3(pos, i);
        store_v3(pos, i, v3_add(p, v3_mul(d, jacobi_omega / (float)c)));
        store_v3(jacobi_delta, i, make_v3(0.0f, 0.0f, 0.0f));
        jacobi_counts[i] = 0;
    }
}

// ---------------------------------------------------------------------------
// 5. Soft Skinned Pinning + Compliance-Aware Geodesic LRA Tethers
// ---------------------------------------------------------------------------
extern "C" __global__ void solve_pins_and_tethers_kernel(PinTetherArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    float w = a.inv_mass_eff[i];
    if (w <= 0.0f) return;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];

    Vec3 p = load_v3(a.pos, i);
    float pw = a.pin_weight[i];

    if (pw > 1e-4f) {
        Vec3 target = v3_lerp(load_v3(a.pin_prev, i), load_v3(a.pin_curr, i), a.alpha);
        Vec3 diff = v3_sub(p, target);
        float dist = v3_len(diff);
        if (dist > 1e-8f) {
            float pin_tilde = gp.pin_compliance * a.inv_dt2;
            float eff_comp = pin_tilde * fmaxf(0.0f, (1.0f - pw)) / (pw * pw + 1e-5f) + pin_tilde * 0.01f;
            float lam = a.is_first_iter ? 0.0f : a.pin_lambdas[i];
            float dlam = (-dist - eff_comp * lam) / (w + eff_comp);
            a.pin_lambdas[i] = lam + dlam;
            p = v3_add(p, v3_mul(diff, (w * dlam) / dist));
        }
    }

    if (gp.enable_tether) {
        int anchor = a.tether_anchor[i];
        if (anchor >= 0) {
            Vec3 anchor_pos = v3_lerp(load_v3(a.pin_prev, anchor), load_v3(a.pin_curr, anchor), a.alpha);
            Vec3 dvec = v3_sub(p, anchor_pos);
            float d = v3_len(dvec);

            // Allow intentional Hookean elongation when stretch_compliance is dialed into elastic regime
            float d_geo = a.tether_dist[i];
            float eff_alpha = gp.stretch_compliance * a.stretch_vert_mult[i];
            float avg_e = fmaxf(1e-5f, gp.avg_edge_length);
            float m_vert = 1.0f / fmaxf(a.inv_mass[i], 1e-7f);
            float g_mag = v3_len(make_v3(gp.gravity[0], gp.gravity[1], gp.gravity[2]));
            float elastic_allow = is_strand_garment(gp)
                ? fminf(8.0f, eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * d_geo)
                : (eff_alpha > 5e-4f)
                ? fminf(8.0f, 2.5f * eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * (d_geo / avg_e))
                : 0.0f;

            float max_d = d_geo * (fmaxf(1.0f, gp.tether_max_scale) + elastic_allow);
            if (d > max_d && d > 1e-7f) {
                float excess = d - max_d;
                float t_stiff = fminf(1.0f, fmaxf(0.0f, gp.tether_stiffness));
                p = v3_sub(p, v3_mul(dvec, (excess * t_stiff) / d));
            }
        }
    }

    store_v3(a.pos, i, p);
}

// ---------------------------------------------------------------------------
// 6. Multilevel AABB Hash for Point-Triangle & Segment-Triangle Collision
// ---------------------------------------------------------------------------
__device__ __forceinline__ int sc_hash_coord(int ix, int iy, int iz, int level, int table_mask) {
    unsigned int h = ((unsigned int)ix * 92837111u) ^
                     ((unsigned int)iy * 689287499u) ^
                     ((unsigned int)iz * 283923481u) ^ ((unsigned int)level * 0x9e3779b9u);
    return (int)(h & (unsigned int)table_mask);
}

__device__ __forceinline__ Vec3 closest_point_on_triangle(
    Vec3 p, Vec3 a, Vec3 b, Vec3 c,
    float* out_u, float* out_v, float* out_w
) {
    Vec3 ab = v3_sub(b, a);
    Vec3 ac = v3_sub(c, a);
    Vec3 ap = v3_sub(p, a);
    float d1 = v3_dot(ab, ap);
    float d2 = v3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        *out_u = 1.0f; *out_v = 0.0f; *out_w = 0.0f;
        return a;
    }

    Vec3 bp = v3_sub(p, b);
    float d3 = v3_dot(ab, bp);
    float d4 = v3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        *out_u = 0.0f; *out_v = 1.0f; *out_w = 0.0f;
        return b;
    }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        *out_u = 1.0f - v; *out_v = v; *out_w = 0.0f;
        return v3_add(a, v3_mul(ab, v));
    }

    Vec3 cp = v3_sub(p, c);
    float d5 = v3_dot(ab, cp);
    float d6 = v3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        *out_u = 0.0f; *out_v = 0.0f; *out_w = 1.0f;
        return c;
    }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        *out_u = 1.0f - w; *out_v = 0.0f; *out_w = w;
        return v3_add(a, v3_mul(ac, w));
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        *out_u = 0.0f; *out_v = 1.0f - w; *out_w = w;
        return v3_add(b, v3_mul(v3_sub(c, b), w));
    }

    float denom = 1.0f / (va + vb + vc + 1e-20f);
    float v = vb * denom;
    float w = vc * denom;
    float u = 1.0f - v - w;
    *out_u = u; *out_v = v; *out_w = w;
    return v3_add(a, v3_add(v3_mul(ab, v), v3_mul(ac, w)));
}

__device__ __forceinline__ bool sc_is_in_sorted_2ring(
    int v_query,
    int start,
    int end,
    const int* __restrict__ nbr_ids
) {
    int lo = start;
    int hi = end - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int val = nbr_ids[mid];
        if (val == v_query) return true;
        if (val < v_query) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__device__ __forceinline__ float sc_grid_inv_cell(float base, int level) {
    // The final level is one cell for boxes too wide for the dyadic levels.
    return level == 31 ? 0.0f : base * __int_as_float((127 - level) << 23);
}

__device__ __forceinline__ int sc_grid_axis(float p, float inv_cell) {
    if (inv_cell == 0.0f) return 0;
    // Saturate monotonically, retaining 24 signed bits for the exact reference key.
    return (int)floorf(fminf(8388607.0f, fmaxf(-8388608.0f, p * inv_cell)));
}

__device__ __forceinline__ int3 sc_grid_cell(Vec3 p, float inv_cell) {
    return make_int3(sc_grid_axis(p.x, inv_cell), sc_grid_axis(p.y, inv_cell), sc_grid_axis(p.z, inv_cell));
}

__device__ __forceinline__ bool sc_clip_axis(float p0, float dp, float lo, float hi, float& t0, float& t1) {
    if (fabsf(dp) <= 1e-20f) return p0 >= lo && p0 <= hi;
    float a = (lo - p0) / dp;
    float b = (hi - p0) / dp;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    t0 = fmaxf(t0, a);
    t1 = fminf(t1, b);
    return t0 <= t1;
}

__device__ __forceinline__ bool sc_tube_visits_cell(
    int cx, int cy, int cz, int3 query_from, int3 query_to,
    Vec3 p0, Vec3 edge, float pad, float inv
) {
    if (cx < query_from.x || cx > query_to.x ||
        cy < query_from.y || cy > query_to.y ||
        cz < query_from.z || cz > query_to.z) return false;
    float tz0 = 0.0f, tz1 = 1.0f;
    float zlo = static_cast<float>(cz) / inv - pad;
    float zhi = static_cast<float>(cz + 1) / inv + pad;
    if (!sc_clip_axis(p0.z, edge.z, zlo, zhi, tz0, tz1)) return false;
    float ya = p0.y + edge.y * tz0, yb = p0.y + edge.y * tz1;
    int iy_from = max(query_from.y, sc_grid_axis(fminf(ya, yb) - pad, inv));
    int iy_to = min(query_to.y, sc_grid_axis(fmaxf(ya, yb) + pad, inv));
    if (cy < iy_from || cy > iy_to) return false;
    float ty0 = tz0, ty1 = tz1;
    float ylo = static_cast<float>(cy) / inv - pad;
    float yhi = static_cast<float>(cy + 1) / inv + pad;
    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) return false;
    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
    int ix_from = max(query_from.x, sc_grid_axis(fminf(xa, xb) - pad, inv));
    int ix_to = min(query_to.x, sc_grid_axis(fmaxf(xa, xb) + pad, inv));
    return cx >= ix_from && cx <= ix_to;
}

__device__ __forceinline__ bool sc_tube_has_earlier_cell(
    int3 current, int3 tri_first, int3 tri_extent,
    int3 query_from, int3 query_to, Vec3 p0, Vec3 edge, float pad, float inv
) {
    for (int z = 0; z <= tri_extent.z; ++z) {
        int cz = tri_first.z + z;
        for (int y = 0; y <= tri_extent.y; ++y) {
            int cy = tri_first.y + y;
            for (int x = 0; x <= tri_extent.x; ++x) {
                int cx = tri_first.x + x;
                if (cz > current.z || (cz == current.z &&
                    (cy > current.y || (cy == current.y && cx >= current.x)))) continue;
                if (sc_tube_visits_cell(cx, cy, cz, query_from, query_to, p0, edge, pad, inv)) return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ unsigned int sc_ref_x(int ix, int level) {
    return (static_cast<unsigned int>(ix) << 8) | (static_cast<unsigned int>(level) << 3);
}

extern "C" __global__ void sh_count_cells_kernel(
    unsigned int tri_count_flags,
    int table_size,
    float inv_base_cell,
    float inter_edge_cap,
    const int* __restrict__ sim_tris,
    const int* __restrict__ garment_id,
    const float* __restrict__ pos,
    int* __restrict__ cell_counts,
    const float* __restrict__ garment_padding
) {
    __shared__ unsigned int levels;
    if (threadIdx.x == 0) levels = 0u;
    __syncthreads();

    int t = blockIdx.x * blockDim.x + threadIdx.x;
    bool any_inter = (tri_count_flags & 0x80000000u) != 0u;
    bool inter_only = (tri_count_flags & 0x40000000u) != 0u;
    if (t == 0) {
        cell_counts[1] = static_cast<int>(tri_count_flags);
        cell_counts[2] = __float_as_int(inv_base_cell);
        cell_counts[3] = __float_as_int(inter_edge_cap);
    }
    if (t < static_cast<int>(tri_count_flags & 0x3fffffffu)) {
        int key = 4 + 2 * table_size + 4 * t;
        int a = sim_tris[t * 3];
        int gid = garment_id[a];
        float pad = 1.000001f * fmaxf(inter_only ? 0.0f : garment_padding[2 * gid],
                                       any_inter ? garment_padding[2 * gid + 1] : 0.0f);
        if (pad > 0.0f) {
            Vec3 pa = load_v3(pos, a);
            Vec3 pb = load_v3(pos, sim_tris[t * 3 + 1]), pc = load_v3(pos, sim_tris[t * 3 + 2]);
            Vec3 r = make_v3(pad, pad, pad);
            Vec3 lo = v3_sub(v3_min(pa, v3_min(pb, pc)), r), hi = v3_add(v3_max(pa, v3_max(pb, pc)), r);
            Vec3 span = v3_sub(hi, lo);
            float scaled = fmaxf(span.x, fmaxf(span.y, span.z)) * inv_base_cell;
            int level = scaled > 1.0f ? min(31, int((__float_as_uint(scaled) + 0x007fffffu) >> 23) - 127) : 0;
            int3 first, last;
            // Promote if rounded endpoints still span >2 cells on any axis.
            for (;;) {
                float inv = sc_grid_inv_cell(inv_base_cell, level);
                first = sc_grid_cell(lo, inv); last = sc_grid_cell(hi, inv);
                if (last.x - first.x <= 1 && last.y - first.y <= 1 && last.z - first.z <= 1) break;
                ++level;
            }
            cell_counts[key] = first.x;
            cell_counts[key + 1] = first.y;
            cell_counts[key + 2] = first.z;
            cell_counts[key + 3] = (level << 3) | (last.x - first.x) |
                                    ((last.y - first.y) << 1) | ((last.z - first.z) << 2);
            atomicOr(&levels, 1u << level);
            unsigned int gbit = 1u << min(gid, 31);
            for (int z = first.z; z <= last.z; ++z) {
                for (int y = first.y; y <= last.y; ++y) {
                    for (int x = first.x; x <= last.x; ++x) {
                        int h = sc_hash_coord(x, y, z, level, table_size - 1);
                        atomicAdd(&cell_counts[4 + h], 1);
                        if (any_inter) atomicOr(reinterpret_cast<unsigned int*>(cell_counts + 4 + table_size + h), gbit);
                    }
                }
            }
        } else {
            cell_counts[key + 3] = -1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicOr(reinterpret_cast<unsigned int*>(cell_counts), levels);
}

extern "C" __global__ void sh_scan_blocks_kernel(
    const int* __restrict__ cell_counts,
    int* __restrict__ cell_starts,
    int* __restrict__ block_sums
) {
    __shared__ int temp[1024];
    int tid = threadIdx.x;
    int base = blockIdx.x * 1024;

    int ai = tid;
    int bi = tid + 512;
    temp[ai] = cell_counts[base + ai + 4];
    temp[bi] = cell_counts[base + bi + 4];

    int offset = 1;
    for (int d = 512; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            temp[i2] += temp[i1];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        block_sums[blockIdx.x] = temp[1023];
        temp[1023] = 0;
    }

    for (int d = 1; d < 1024; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            int t = temp[i1];
            temp[i1] = temp[i2];
            temp[i2] += t;
        }
    }
    __syncthreads();

    cell_starts[base + ai] = temp[ai];
    cell_starts[base + bi] = temp[bi];
}

extern "C" __global__ void sh_scan_top_kernel(
    int* __restrict__ block_sums,
    int num_blocks
) {
    __shared__ int temp[1024];
    int tid = threadIdx.x;
    int i0 = tid;
    int i1 = tid + 512;
    temp[i0] = (i0 < num_blocks) ? block_sums[i0] : 0;
    temp[i1] = (i1 < num_blocks) ? block_sums[i1] : 0;

    int offset = 1;
    for (int d = 512; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int a = offset * (2 * tid + 1) - 1;
            int b = offset * (2 * tid + 2) - 1;
            temp[b] += temp[a];
        }
        offset <<= 1;
    }
    if (tid == 0) temp[1023] = 0;

    for (int d = 1; d < 1024; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int a = offset * (2 * tid + 1) - 1;
            int b = offset * (2 * tid + 2) - 1;
            int t = temp[a];
            temp[a] = temp[b];
            temp[b] += t;
        }
    }
    __syncthreads();
    if (i0 < num_blocks) block_sums[i0] = temp[i0];
    if (i1 < num_blocks) block_sums[i1] = temp[i1];
}

extern "C" __global__ void sh_scan_add_kernel(
    const int* __restrict__ block_sums,
    int* __restrict__ cell_starts,
    int* __restrict__ cell_write_heads
) {
    int base = blockIdx.x * 1024;
    int add_val = block_sums[blockIdx.x];
    int i0 = base + threadIdx.x;
    int i1 = i0 + 512;
    int s0 = cell_starts[i0] + add_val;
    int s1 = cell_starts[i1] + add_val;
    cell_starts[i0] = s0;
    cell_starts[i1] = s1;
    cell_write_heads[i0] = s0;
    cell_write_heads[i1] = s1;
}

extern "C" __global__ void sh_scatter_particles_kernel(
    unsigned int tri_count_flags,
    int table_size,
    float inter_edge_cap,
    const int* __restrict__ cell_counts,
    int* __restrict__ cell_write_heads,
    uint4* __restrict__ sorted_refs
) {
    (void)inter_edge_cap;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= static_cast<int>(tri_count_flags & 0x3fffffffu)) return;
    int key = 4 + 2 * table_size + 4 * t;
    int code = cell_counts[key + 3];
    if (code < 0) return;
    int level = code >> 3;
    int3 first = make_int3(cell_counts[key], cell_counts[key + 1], cell_counts[key + 2]);
    for (int z = 0; z <= ((code >> 2) & 1); ++z) {
        for (int y = 0; y <= ((code >> 1) & 1); ++y) {
            for (int x = 0; x <= (code & 1); ++x) {
                int ix = first.x + x, iy = first.y + y, iz = first.z + z;
                int h = sc_hash_coord(ix, iy, iz, level, table_size - 1);
                int dst = atomicAdd(&cell_write_heads[h], 1);
                sorted_refs[dst] = make_uint4(sc_ref_x(ix, level) | (x | (y << 1) | (z << 2)), iy, iz, t);
            }
        }
    }
}

__device__ __forceinline__ float sc_clamp01(float x) { return fminf(1.0f, fmaxf(0.0f, x)); }

// Keep cross(a,b) == -cross(b,a) with fast math, including near-degenerate faces.
__device__ __forceinline__ Vec3 sc_cross(Vec3 a, Vec3 b) {
    return make_v3(__fsub_rn(__fmul_rn(a.y, b.z), __fmul_rn(a.z, b.y)),
                   __fsub_rn(__fmul_rn(a.z, b.x), __fmul_rn(a.x, b.z)),
                   __fsub_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
}

__device__ __forceinline__ void sc_closest_segments(Vec3 p0, Vec3 e, Vec3 a, Vec3 b, float& s, float& t) {
    Vec3 f = v3_sub(b, a), r = v3_sub(p0, a);
    float ee = v3_dot(e, e), ff = v3_dot(f, f);
    s = t = 0.0f;
    if (ee <= 1e-20f) {
        if (ff > 1e-20f) t = sc_clamp01(v3_dot(f, r) / ff);
        return;
    }
    float er = v3_dot(e, r);
    if (ff <= 1e-20f) {
        s = sc_clamp01(-er / ee);
        return;
    }
    Vec3 n = sc_cross(e, f);
    float den = v3_len_sq(n);
    if (den > 0.0f) {
        s = sc_clamp01(v3_dot(sc_cross(f, r), n) / den);
    } else {
        float s0 = -er / ee, s1 = (v3_dot(e, f) - er) / ee;
        s = 0.5f * (sc_clamp01(fminf(s0, s1)) + sc_clamp01(fmaxf(s0, s1)));
    }
    t = (v3_dot(e, f) * s + v3_dot(f, r)) / ff;
    if (t < 0.0f || t > 1.0f) {
        t = sc_clamp01(t);
        s = sc_clamp01((v3_dot(e, f) * t - er) / ee);
    }
}

__device__ __forceinline__ void sc_segment_candidate(float d2, float alpha, Vec3 bary,
    float& best, float& first, float& last, Vec3& b_first, Vec3& b_last) {
    float tol = fmaxf(1e-20f, 1e-6f * fminf(best, d2));
    if (d2 < best - tol) {
        first = last = alpha; b_first = b_last = bary;
    } else if (d2 <= best + tol) {
        if (alpha < first) { first = alpha; b_first = bary; }
        if (alpha > last) { last = alpha; b_last = bary; }
    } else return;
    best = fminf(best, d2);
}

__device__ __forceinline__ bool sc_clip_face(float a, float b, float& lo, float& hi) {
    if (a < 0.0f && b < 0.0f) return false;
    if (a < 0.0f) lo = fmaxf(lo, a / (a - b));
    if (b < 0.0f) hi = fminf(hi, a / (a - b));
    return lo <= hi;
}

__device__ __forceinline__ Vec3 sc_projected_bary(Vec3 p, Vec3 ab, Vec3 ac, Vec3 fn, float inv_fn2) {
    float v = v3_dot(sc_cross(p, ac), fn) * inv_fn2;
    float w = v3_dot(sc_cross(ab, p), fn) * inv_fn2;
    return make_v3(1.0f - (v + w), v, w);
}

__device__ __forceinline__ void sc_closest_segment_triangle(
    Vec3 p0, Vec3 p1, Vec3 b, Vec3 c, Vec3 fn, float fn2, float h0, float h1, float& s, Vec3& bary
) {
    Vec3 edge = v3_sub(p1, p0);
    float first = 0.0f, last = 0.0f;
    Vec3 b_first = make_v3(1.0f, 0.0f, 0.0f), b_last = b_first;
    float best = 1e30f;
    if (fn2 > 1e-20f) {
        // Clip the projected segment to the face, then minimize its linear signed height.
        // This also handles parallel/coplanar overlaps without picking a triangle edge.
        float inv_fn2 = __frcp_rn(fn2);
        Vec3 b0 = sc_projected_bary(p0, b, c, fn, inv_fn2), b1 = sc_projected_bary(p1, b, c, fn, inv_fn2);
        float lo = 0.0f, hi = 1.0f;
        if (sc_clip_face(b0.x, b1.x, lo, hi) && sc_clip_face(b0.y, b1.y, lo, hi) && sc_clip_face(b0.z, b1.z, lo, hi)) {
            float ideal = h0 == h1 ? 0.5f * (lo + hi) : sc_clamp01(h0 / (h0 - h1));
            float hit = fminf(hi, fmaxf(lo, ideal));
            Vec3 bhit = v3_add(v3_mul(b0, 1.0f - hit), v3_mul(b1, hit));
            bhit = v3_max(bhit, make_v3(0.0f, 0.0f, 0.0f));
            bhit = v3_mul(bhit, 1.0f / (bhit.x + (bhit.y + bhit.z)));
            if (hit == ideal) {
                s = hit; bary = bhit;
                return;
            }
            Vec3 diff = v3_sub(v3_lerp(p0, p1, hit), v3_add(v3_mul(b, bhit.y), v3_mul(c, bhit.z)));
            sc_segment_candidate(v3_len_sq(diff), hit, bhit, best, first, last, b_first, b_last);
        }
    }
    Vec3 tri[3] = {make_v3(0.0f, 0.0f, 0.0f), b, c};
    for (int k = 0; k < 3; ++k) {
        int j = (k + 1) % 3;
        float sk, tk;
        sc_closest_segments(p0, edge, tri[k], tri[j], sk, tk);
        Vec3 r = v3_sub(v3_add(v3_sub(p0, tri[k]), v3_mul(edge, sk)), v3_mul(v3_sub(tri[j], tri[k]), tk));
        Vec3 bk = k == 0 ? make_v3(1.0f - tk, tk, 0.0f)
                         : k == 1 ? make_v3(0.0f, 1.0f - tk, tk) : make_v3(tk, 0.0f, 1.0f - tk);
        sc_segment_candidate(v3_len_sq(r), sk, bk, best, first, last, b_first, b_last);
    }
    // The closest set is convex: choose the middle of a tied interval, not an edge-list winner.
    s = 0.5f * (first + last);
    bary = v3_mul(v3_add(b_first, b_last), 0.5f);
}

__device__ __forceinline__ bool sc_near_triangle(int start, int end, int a, int b, int c, const int* nbr_ids) {
    return sc_is_in_sorted_2ring(a, start, end, nbr_ids) ||
           sc_is_in_sorted_2ring(b, start, end, nbr_ids) ||
           sc_is_in_sorted_2ring(c, start, end, nbr_ids);
}

__device__ __forceinline__ float sc_radius(float base, float tm, float avg_e, bool inter, float floor, float cap) {
    return inter ? base * tm : fminf(fmaxf(base * tm, floor * avg_e), cap * avg_e);
}

__device__ __forceinline__ float sc_inv_length(float d2) {
    return __frcp_rn(__fsqrt_rn(d2));
}

__device__ __forceinline__ uint4 sc_contact_delta(float w, Vec3 imp, float limit) {
    Vec3 d = v3_mul(imp, w);
    float d2 = v3_len_sq(d);
    if (d2 > limit * limit) d = v3_mul(d, limit * sc_inv_length(d2));
    return make_uint4(__float2int_rn(d.x * GPUXPBD_FP_SCALE), __float2int_rn(d.y * GPUXPBD_FP_SCALE),
                      __float2int_rn(d.z * GPUXPBD_FP_SCALE), 1u);
}

__device__ __forceinline__ void sc_flush(SelfCollisionArgs s, int i, uint4 sum) {
    if (sum.w == 0u) return;
    atomicAdd(s.sc_accum_xyz + i * 3, static_cast<int>(sum.x));
    atomicAdd(s.sc_accum_xyz + i * 3 + 1, static_cast<int>(sum.y));
    atomicAdd(s.sc_accum_xyz + i * 3 + 2, static_cast<int>(sum.z));
    atomicAdd(s.sc_accum_cnt + i, static_cast<int>(sum.w));
}

__device__ __forceinline__ void sc_local_add(uint4& sum, float w, Vec3 imp, float limit) {
    if (w == 0.0f) return;
    uint4 d = sc_contact_delta(w, imp, limit);
    sum.x += d.x; sum.y += d.y; sum.z += d.z; ++sum.w;
}

template <bool EdgeQuery>
__device__ __forceinline__ void sh_solve_cloth_contact(SelfCollisionArgs s, int item) {
    if (item >= s.num_items) return;
    int u = EdgeQuery ? s.edge_pairs[item * 2 + 0] : item;
    int v = EdgeQuery ? s.edge_pairs[item * 2 + 1] : u;
    int gu = s.garment_id[u];
    const GpuXpbdGarmentConfig gp = s.garments[gu];
    const bool strand = is_strand_garment(gp);
    unsigned int flags = static_cast<unsigned int>(s.cell_counts[1]);
    bool any_inter = (flags & 0x80000000u) != 0u;
    bool only_inter = s.inter_only != 0 || !gp.enable_self_collision;
    bool only_intra = !any_inter || !gp.collide_other_garments;
    if (only_intra && (only_inter || (!EdgeQuery && strand))) return;
    unsigned int self_bit = gu < 31 ? (1u << gu) : 0x80000000u;
    unsigned int excl_bit = gu < 31 ? self_bit : 0u;
    int comp = s.comp_id[u];
    if (comp == (-2147483647 - 1)) return; // Strand sample without arclength, not a collision primitive.
    // The endpoints of a structural mesh edge belong to the same component.
    int u_start = s.sc_nbr_offsets[u], u_end = s.sc_nbr_offsets[u + 1];
    int v_start = EdgeQuery ? s.sc_nbr_offsets[v] : u_start, v_end = EdgeQuery ? s.sc_nbr_offsets[v + 1] : u_end;
    const bool standalone_cloth_point = !EdgeQuery && !strand && !only_intra &&
        u_start < u_end && s.sc_nbr_ids[u_start] == -1;

    Vec3 p0 = load_v3(s.pos, u), p1 = load_v3(s.pos, v);
    Vec3 p0_prev = load_v3(s.prev_pos, u), p1_prev = load_v3(s.prev_pos, v);
    Vec3 pmin = v3_min(p0, p1), pmax = v3_max(p0, p1);
    Vec3 edge = v3_sub(p1, p0);
    Vec3 edge0 = v3_sub(p1_prev, p0_prev);
    float wi = s.inv_mass_eff[u], wj = EdgeQuery ? s.inv_mass_eff[v] : 0.0f;
    float e0 = fmaxf(1e-5f, gp.avg_edge_length);
    float base0 = fmaxf(1e-4f, gp.cloth_thickness);
    float tm0 = s.thick_mult[u], tm1 = s.thick_mult[v];
    float fm0 = s.fric_mult[u], fm1 = s.fric_mult[v];
    float inter0 = base0 * tm0, inter1 = base0 * tm1;
    float intra0 = strand ? inter0 : sc_radius(base0, tm0, e0, false, s.inter_min_diameter, s.query_reach);
    float intra1 = !EdgeQuery ? intra0 : (strand ? inter1 : sc_radius(base0, tm1, e0, false, s.inter_min_diameter, s.query_reach));
    unsigned int levels = static_cast<unsigned int>(s.cell_counts[0]);
    if (levels == 0u) return;
    float base_inv = __int_as_float(s.cell_counts[2]);
    float inter_cap = __int_as_float(s.cell_counts[3]);
    float intra_pad = fmaxf(intra0, intra1);
    float floor0 = strand ? 0.0f : s.inv_cell_size * fminf(e0, inter_cap);
    float inter_pad = fmaxf(inter0, floor0);
    if (EdgeQuery) inter_pad = fmaxf(inter_pad, fmaxf(inter1, floor0));
    uint4 sum_u = make_uint4(0, 0, 0, 0), sum_v = sum_u;
    const uint4* refs = reinterpret_cast<const uint4*>(s.sorted_tri_ids);

    int table_size = s.sh_table_mask + 1;
    while (levels != 0u) {
        int level = __ffs(levels) - 1;
        levels &= levels - 1u;
        float inv = sc_grid_inv_cell(base_inv, level);
        if (only_intra && !strand && inv * intra_pad > 1.00001f) continue;
        float pad = (strand && only_intra) ? intra_pad : ((only_inter || (!strand && inv * intra_pad > 1.00001f))
            ? inter_pad : fmaxf(intra_pad, inter_pad));
        pad *= 1.000001f;
        Vec3 pad3 = make_v3(pad, pad, pad);
        Vec3 query_min = v3_sub(pmin, pad3), query_max = v3_add(pmax, pad3);
        int3 query_from = inv == 0.0f ? make_int3(0, 0, 0) : sc_grid_cell(query_min, inv);
        int3 query_to = inv == 0.0f ? make_int3(0, 0, 0) : sc_grid_cell(query_max, inv);
        float box_cells = static_cast<float>(query_to.x - query_from.x + 1) *
                          static_cast<float>(query_to.y - query_from.y + 1) *
                          static_cast<float>(query_to.z - query_from.z + 1);
        bool clip_tube = EdgeQuery && inv != 0.0f && box_cells > 64.0f;
        for (int iz = query_from.z; iz <= query_to.z; ++iz) {
            int iy_from = query_from.y, iy_to = query_to.y;
            float tz0 = 0.0f, tz1 = 1.0f;
            if (clip_tube) {
                float zlo = static_cast<float>(iz) / inv - pad;
                float zhi = static_cast<float>(iz + 1) / inv + pad;
                if (!sc_clip_axis(p0.z, edge.z, zlo, zhi, tz0, tz1)) continue;
                float ya = p0.y + edge.y * tz0, yb = p0.y + edge.y * tz1;
                iy_from = max(query_from.y, sc_grid_axis(fminf(ya, yb) - pad, inv));
                iy_to = min(query_to.y, sc_grid_axis(fmaxf(ya, yb) + pad, inv));
            }
            for (int iy = iy_from; iy <= iy_to; ++iy) {
                int ix_from = query_from.x, ix_to = query_to.x;
                float ty0 = tz0, ty1 = tz1;
                if (clip_tube) {
                    float ylo = static_cast<float>(iy) / inv - pad;
                    float yhi = static_cast<float>(iy + 1) / inv + pad;
                    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) continue;
                    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
                    ix_from = max(query_from.x, sc_grid_axis(fminf(xa, xb) - pad, inv));
                    ix_to = min(query_to.x, sc_grid_axis(fmaxf(xa, xb) + pad, inv));
                }
                for (int ix = ix_from; ix <= ix_to; ++ix) {
                    int h = sc_hash_coord(ix, iy, iz, level, s.sh_table_mask);
                    int count = s.cell_counts[h + 4];
                    if (count == 0) continue;
                    if (any_inter && (only_inter || only_intra)) {
                        unsigned int mask = s.cell_garment_mask[4 + table_size + h];
                        if (only_inter ? (mask & ~excl_bit) == 0u : (mask & self_bit) == 0u) continue;
                    }
                    int start = s.cell_starts[h], end = start + count;
                    unsigned int key_x = sc_ref_x(ix, level);
                    for (int k = start; k < end; ++k) {
                        uint4 ref = refs[k];
                        if ((ref.x & ~7u) != key_x || ref.y != static_cast<unsigned int>(iy) ||
                            ref.z != static_cast<unsigned int>(iz)) continue;
                        int t = static_cast<int>(ref.w);
                        int3 tri_first = make_int3(
                            ix - static_cast<int>(ref.x & 1u),
                            iy - static_cast<int>((ref.x >> 1) & 1u),
                            iz - static_cast<int>((ref.x >> 2) & 1u)
                        );
                        if (!clip_tube) {
                            int3 canonical = make_int3(
                                max(query_from.x, tri_first.x),
                                max(query_from.y, tri_first.y),
                                max(query_from.z, tri_first.z)
                            );
                            if (ix != canonical.x || iy != canonical.y || iz != canonical.z) continue;
                        } else {
                            int meta = 4 + 2 * table_size + 4 * t;
                            int code = s.cell_counts[meta + 3];
                            int3 tri_extent = make_int3(code & 1, (code >> 1) & 1, (code >> 2) & 1);
                            if (sc_tube_has_earlier_cell(
                                make_int3(ix, iy, iz), tri_first, tri_extent,
                                query_from, query_to, p0, edge, pad, inv)) continue;
                        }
                        int a = s.sim_tris[t * 3 + 0], b = s.sim_tris[t * 3 + 1], c = s.sim_tris[t * 3 + 2];
                        if (u == a || u == b || u == c || v == a || v == b || v == c) continue;
                        bool capsule = b == c;
                        if (capsule) {
                            // Capsule pairs have one canonical edge owner, including endpoint contacts.
                            // Mixed pairs are queried from the strand side, except cloth points with no face.
                            if (EdgeQuery ? (!strand || u > a) : !standalone_cloth_point) continue;
                        }
                        int ga = s.garment_id[a];
                        bool inter = ga != gu;
                        if (inter ? only_intra || !s.garments[ga].collide_other_garments : only_inter) continue;

                        Vec3 pa = load_v3(s.pos, a), pb = load_v3(s.pos, b), pc = load_v3(s.pos, c);
                        Vec3 lo = v3_min(pa, v3_min(pb, pc)), hi = v3_max(pa, v3_max(pb, pc));
                        const GpuXpbdGarmentConfig gt = inter ? s.garments[ga] : gp;
                        float e1 = inter ? fmaxf(1e-5f, gt.avg_edge_length) : e0;
                        float base1 = inter ? fmaxf(1e-4f, gt.cloth_thickness) : base0;
                        float r0 = inter ? inter0 : intra0, r1 = inter ? inter1 : intra1;
                        bool raw_target = capsule || inter;
                        Vec3 rt = make_v3(sc_radius(base1, s.thick_mult[a], e1, raw_target, s.inter_min_diameter, s.query_reach),
                                          sc_radius(base1, s.thick_mult[b], e1, raw_target, s.inter_min_diameter, s.query_reach),
                                          sc_radius(base1, s.thick_mult[c], e1, raw_target, s.inter_min_diameter, s.query_reach));
                        float floor1 = capsule ? 0.0f : s.inv_cell_size * fminf(e1, inter_cap);
                        bool mixed = inter && (strand != capsule);
                        float inter_min = inter && !strand && !capsule
                            ? s.inv_cell_size * (fminf(e0, inter_cap) + fminf(e1, inter_cap)) : 0.0f;
                        float query_rmax = fmaxf(r0, r1), target_rmax = fmaxf(rt.x, fmaxf(rt.y, rt.z));
                        if (mixed) {
                            query_rmax = fmaxf(query_rmax, floor0);
                            target_rmax = fmaxf(target_rmax, floor1);
                        }
                        float d_bound = 1.000001f * fmaxf(inter_min, query_rmax + target_rmax);
                        // Most shared-cell references are outside the actual contact reach.
                        if (pmax.x < lo.x - d_bound || pmin.x > hi.x + d_bound ||
                            pmax.y < lo.y - d_bound || pmin.y > hi.y + d_bound ||
                            pmax.z < lo.z - d_bound || pmin.z > hi.z + d_bound) continue;

                        float wa = s.inv_mass_eff[a], wb = s.inv_mass_eff[b], wc = capsule ? 0.0f : s.inv_mass_eff[c];
                        if (wi + wj + wa + wb + wc <= 0.0f) continue;
                        if (comp == s.comp_id[a] && (sc_near_triangle(u_start, u_end, a, b, c, s.sc_nbr_ids) ||
                            (EdgeQuery && sc_near_triangle(v_start, v_end, a, b, c, s.sc_nbr_ids)))) continue;

                        Vec3 ab = v3_sub(pb, pa), ac = v3_sub(pc, pa);
                        Vec3 x0 = v3_sub(p0, pa), x1 = EdgeQuery ? v3_sub(p1, pa) : x0;
                        Vec3 fn = sc_cross(ab, ac);
                        float fn2 = v3_len_sq(fn);
                        float h0 = v3_dot(x0, fn), h1 = EdgeQuery ? v3_dot(x1, fn) : h0;
                        float nearest_h = fminf(fabsf(h0), fabsf(h1));
                        bool same_side = (h0 > 0.0f && h1 > 0.0f) || (h0 < 0.0f && h1 < 0.0f);
                        if (same_side && nearest_h * nearest_h > d_bound * d_bound * fn2) continue;

                        Vec3 zero = make_v3(0.0f, 0.0f, 0.0f), bary;
                        float alpha = 0.0f;
                        if (capsule) {
                            float t_seg;
                            sc_closest_segments(x0, edge, zero, ab, alpha, t_seg);
                            bary = make_v3(1.0f - t_seg, t_seg, 0.0f);
                        } else if (EdgeQuery || fn2 <= 1e-20f) {
                            sc_closest_segment_triangle(x0, x1, ab, ac, fn, fn2, h0, h1, alpha, bary);
                        } else {
                            closest_point_on_triangle(x0, zero, ab, ac, &bary.x, &bary.y, &bary.z);
                        }
                        // The point-triangle pass owns exact segment endpoint contacts.
                        if (EdgeQuery && !capsule && (alpha == 0.0f || alpha == 1.0f)) continue;
                        float beta = 1.0f - alpha;
                        Vec3 diff = v3_sub(v3_add(x0, v3_mul(edge, alpha)), v3_add(v3_mul(ab, bary.y), v3_mul(ac, bary.z)));
                        float d2 = v3_len_sq(diff);
                        float d = mixed ? fmaxf(beta * r0 + alpha * r1, floor0) + fmaxf(v3_dot(bary, rt), floor1)
                                        : fmaxf(inter_min, beta * r0 + alpha * r1 + v3_dot(bary, rt));
                        if (d2 >= d * d) continue;

                        float den = beta * beta * wi + alpha * alpha * wj +
                                    bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
                        if (den <= 1e-12f) continue;

                        Vec3 pa0 = load_v3(s.prev_pos, a), pb0 = load_v3(s.prev_pos, b), pc0 = load_v3(s.prev_pos, c);
                        Vec3 ab0 = v3_sub(pb0, pa0), ac0 = v3_sub(pc0, pa0);
                        Vec3 diff0 = v3_sub(v3_add(v3_sub(p0_prev, pa0), v3_mul(edge0, alpha)),
                                           v3_add(v3_mul(ab0, bary.y), v3_mul(ac0, bary.z)));
                        float eps = 0.05f * d;
                        float dir_eps = 1e-5f * d;
                        bool coincident = d2 <= dir_eps * dir_eps;
                        Vec3 n;
                        if (fn2 > 1e-20f && ((bary.x > 1e-4f && bary.y > 1e-4f && bary.z > 1e-4f) || coincident)) {
                            float inv_fn = sc_inv_length(fn2);
                            fn = v3_mul(fn, inv_fn);
                            Vec3 prev_fn = sc_cross(ab0, ac0);
                            float prev_fn2 = v3_len_sq(prev_fn);
                            float sep = (beta * h0 + alpha * h1) * inv_fn;
                            float sep0 = prev_fn2 > 1e-20f ? v3_dot(diff0, prev_fn) * sc_inv_length(prev_fn2) : 0.0f;
                            float side = sep;
                            if (fabsf(sep) <= dir_eps ? fabsf(sep0) > dir_eps : fabsf(sep0) > eps && sep0 * sep < 0.0f) side = sep0;
                            if (EdgeQuery && fabsf(side) <= dir_eps) side = (0.5f * h0 + 0.5f * h1) * inv_fn;
                            if (fabsf(side) <= dir_eps) continue; // No geometric or motion evidence for a side.
                            n = v3_mul(fn, side < 0.0f ? -1.0f : 1.0f);
                        } else if (!coincident) {
                            n = v3_mul(diff, sc_inv_length(d2));
                            float prev2 = v3_len_sq(diff0);
                            if (prev2 > eps * eps && v3_dot(diff, diff0) < 0.0f) {
                                Vec3 step = v3_sub(diff, diff0);
                                float f = sc_clamp01(-v3_dot(diff0, step) / v3_len_sq(step));
                                if (v3_len_sq(v3_lerp(diff0, diff, f)) < 0.0625f * d * d) n = v3_mul(diff0, sc_inv_length(prev2));
                            }
                        } else if (v3_len_sq(diff0) > eps * eps) {
                            n = v3_mul(diff0, sc_inv_length(v3_len_sq(diff0)));
                        } else if (EdgeQuery && capsule) {
                            // At a stationary crossing the canonical pair fixes the sign of the common normal.
                            Vec3 cross_t = sc_cross(edge, ab);
                            float n2 = v3_len_sq(cross_t);
                            if (n2 <= fmaxf(1e-30f, 1e-12f * v3_len_sq(edge) * v3_len_sq(ab))) continue;
                            n = v3_mul(cross_t, sc_inv_length(n2));
                        } else {
                            continue; // coincident degenerate geometry has no contact direction
                        }

                        float pen = fminf(d - v3_dot(diff, n), 1.5f * d);
                        if (pen <= 0.0f) continue;
                        float push = (inter ? 0.85f : 0.65f) * pen;
                        Vec3 imp = v3_mul(n, push / den);
                        float fric = 0.5f * (gp.self_friction * (beta * fm0 + alpha * fm1) +
                            gt.self_friction * v3_dot(bary, make_v3(s.fric_mult[a], s.fric_mult[b], s.fric_mult[c])));
                        Vec3 step = v3_sub(diff, diff0);
                        Vec3 tan = v3_sub(step, v3_mul(n, v3_dot(step, n)));
                        float tan_len = __fsqrt_rn(v3_len_sq(tan));
                        if (tan_len > 1e-7f && fric > 0.0f) imp = v3_sub(imp, v3_mul(tan, fminf(1.0f, fric * push / tan_len) / den));

                        // Clipping before fixed-point accumulation bounds the Jacobi average too.
                        sc_local_add(sum_u, beta * wi, imp, 0.45f * e0);
                        if (EdgeQuery) sc_local_add(sum_v, alpha * wj, imp, 0.45f * e0);
                        if (bary.x * wa != 0.0f) sc_flush(s, a, sc_contact_delta(-bary.x * wa, imp, 0.45f * e1));
                        if (bary.y * wb != 0.0f) sc_flush(s, b, sc_contact_delta(-bary.y * wb, imp, 0.45f * e1));
                        if (bary.z * wc != 0.0f) sc_flush(s, c, sc_contact_delta(-bary.z * wc, imp, 0.45f * e1));
                    }
                }
            }
        }
    }
    sc_flush(s, u, sum_u);
    if (EdgeQuery) sc_flush(s, v, sum_v);
}

extern "C" __global__ void sh_solve_self_collision_kernel(SelfCollisionArgs s) {
    sh_solve_cloth_contact<false>(s, blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void sh_solve_edge_edge_self_collision_kernel(SelfCollisionArgs s) {
    sh_solve_cloth_contact<true>(s, blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void sh_apply_self_collision_kernel(
    int num_verts,
    const int* __restrict__ sc_accum_xyz,
    const int* __restrict__ sc_accum_cnt,
    float* __restrict__ pos,
    float* __restrict__ sc_normal,
    float* __restrict__ sc_pushed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    int cnt = sc_accum_cnt[i];
    if (cnt <= 0) return;

    float inv_c = GPUXPBD_INV_FP_SCALE / (float)cnt;
    Vec3 delta = make_v3(
        (float)sc_accum_xyz[i * 3 + 0] * inv_c,
        (float)sc_accum_xyz[i * 3 + 1] * inv_c,
        (float)sc_accum_xyz[i * 3 + 2] * inv_c
    );
    float dlen = v3_len(delta);
    if (dlen > 1e-7f) {
        store_v3(pos, i, v3_add(load_v3(pos, i), delta));
        store_v3(sc_normal, i, v3_mul(delta, 1.0f / dlen));
        sc_pushed[i] += dlen;
    }
}

// ---------------------------------------------------------------------------
// 7. Scale-Invariant Pseudonormal BVH Body Contact & Coupled Plane Solver
// ---------------------------------------------------------------------------
__device__ __forceinline__ float point_aabb_dist_sq(Vec3 p, Vec3 mn, Vec3 mx) {
    float dx = fmaxf(0.0f, fmaxf(mn.x - p.x, p.x - mx.x));
    float dy = fmaxf(0.0f, fmaxf(mn.y - p.y, p.y - mx.y));
    float dz = fmaxf(0.0f, fmaxf(mn.z - p.z, p.z - mx.z));
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ void eval_surface_feature_normal(
    int tri,
    float u, float v, float w,
    const int* __restrict__ coll_tris,
    const int* __restrict__ coll_raw_to_weld,
    const int* __restrict__ coll_tri_adj,
    const int* __restrict__ coll_tri_open_mask,
    const float* __restrict__ coll_tri_normals,
    const float* __restrict__ coll_weld_normals,
    Vec3* out_face_n,
    Vec3* out_pseudo_n,
    Vec3* out_smooth_n,
    int* out_adj_tri,
    bool* out_is_open
) {
    Vec3 nf = load_v3(coll_tri_normals, tri);
    *out_face_n = nf;
    *out_adj_tri = -1;

    int c0 = coll_tris[tri * 3 + 0];
    int c1 = coll_tris[tri * 3 + 1];
    int c2 = coll_tris[tri * 3 + 2];

    Vec3 nw0 = load_v3(coll_weld_normals, coll_raw_to_weld[c0]);
    Vec3 nw1 = load_v3(coll_weld_normals, coll_raw_to_weld[c1]);
    Vec3 nw2 = load_v3(coll_weld_normals, coll_raw_to_weld[c2]);

    Vec3 ns = v3_normalize_safe(
        v3_add(v3_mul(nw0, u), v3_add(v3_mul(nw1, v), v3_mul(nw2, w))),
        nf
    );
    if (v3_dot(ns, nf) < 0.0f) ns = nf;
    *out_smooth_n = ns;

    int open_mask = coll_tri_open_mask[tri];
    const float eps = 1e-4f;

    if (u >= 1.0f - eps) {
        *out_is_open = ((open_mask & 8) != 0);
        *out_pseudo_n = nw0;
        *out_adj_tri = -2;
        return;
    }
    if (v >= 1.0f - eps) {
        *out_is_open = ((open_mask & 16) != 0);
        *out_pseudo_n = nw1;
        *out_adj_tri = -2;
        return;
    }
    if (w >= 1.0f - eps) {
        *out_is_open = ((open_mask & 32) != 0);
        *out_pseudo_n = nw2;
        *out_adj_tri = -2;
        return;
    }

    if (w <= eps) {
        int adj = coll_tri_adj[tri * 3 + 0];
        *out_is_open = ((open_mask & 1) != 0) || (adj < 0);
        *out_adj_tri = adj;
        *out_pseudo_n = (adj >= 0) ? v3_normalize_safe(v3_add(nf, load_v3(coll_tri_normals, adj)), nf) : nf;
        return;
    }
    if (u <= eps) {
        int adj = coll_tri_adj[tri * 3 + 1];
        *out_is_open = ((open_mask & 2) != 0) || (adj < 0);
        *out_adj_tri = adj;
        *out_pseudo_n = (adj >= 0) ? v3_normalize_safe(v3_add(nf, load_v3(coll_tri_normals, adj)), nf) : nf;
        return;
    }
    if (v <= eps) {
        int adj = coll_tri_adj[tri * 3 + 2];
        *out_is_open = ((open_mask & 4) != 0) || (adj < 0);
        *out_adj_tri = adj;
        *out_pseudo_n = (adj >= 0) ? v3_normalize_safe(v3_add(nf, load_v3(coll_tri_normals, adj)), nf) : nf;
        return;
    }

    *out_is_open = false;
    *out_pseudo_n = nf;
}

static constexpr int BODY_LINING_VOTE = 1;
__device__ __forceinline__ int decode_collider_source_id(int id) {
    return id < 0 ? ~id : id;
}

__device__ __forceinline__ bool strand_has_body_host(
    int host_code, int cid, int i, int num_verts, int num_solid_comps, const int* overflow
) {
    if (cid < 0 || cid >= num_solid_comps) return false;
    // Unsigned negation also handles the overflow-only marker INT_MIN.
    if (cid < 31) return ((0u - static_cast<unsigned int>(host_code)) & (1u << cid)) != 0u;
    const int bit = cid - 31;
    const unsigned int word = static_cast<unsigned int>(overflow[(bit / 32) * num_verts + i]);
    return (word & (1u << (bit % 32))) != 0u;
}

// Internal bvh_tri payload layout is defined in collider_bvh.h.
static constexpr unsigned int BVH_HOMOGENEOUS = 1u << 30;
static constexpr unsigned int BVH_QUERY_ELIGIBLE = 1u << 29;
static constexpr unsigned int BVH_ANY_NON_SOLID = 1u << 28;
static constexpr unsigned int BVH_ANY_SOLID = 1u << 27;
static constexpr unsigned int BVH_CID_MASK = (1u << 27) - 1u;

__device__ __forceinline__ int find_closest_collider_point_bvh(
    Vec3 p,
    float max_search_dist,
    int cid, // -1: any component
    bool solid_only,
    const int* __restrict__ coll_tris,
    const int* __restrict__ coll_tri_open_mask,
    const float* __restrict__ coll_pos,
    const float* __restrict__ bvh_min,
    const float* __restrict__ bvh_max,
    const int* __restrict__ bvh_left,
    const int* __restrict__ bvh_right,
    const int* __restrict__ bvh_tri,
    Vec3* out_q,
    float* out_u, float* out_v, float* out_w,
    float* out_dist_sq,
    float probe_dist = 0.0f
) {
    const bool probing = probe_dist > 0.0f && probe_dist < max_search_dist;
    const float max_d2 = max_search_dist * max_search_dist;
    float best_d2 = probing ? probe_dist * probe_dist : max_d2;
    int best_tri = -1;
    Vec3 best_q = p;
    float bu = 1.0f, bv = 0.0f, bw = 0.0f;
    const unsigned int cid_bit = cid < 0 ? 0u : 1u << (cid % 30);

    int stack[64];
    int sp = 0;
    int next_node = point_aabb_dist_sq(p, load_v3(bvh_min, 0), load_v3(bvh_max, 0)) <= best_d2 ? 0 : -1;

    while (next_node >= 0 || sp > 0) {
        int node;
        if (next_node >= 0) {
            node = next_node;
            next_node = -1;
        } else {
            node = stack[--sp];
            if (point_aabb_dist_sq(p, load_v3(bvh_min, node), load_v3(bvh_max, node)) > best_d2) continue;
        }

        int tri = bvh_tri[node];
        if (tri >= 0) {
            if (cid >= 0) {
                int mask = coll_tri_open_mask[tri];
                if ((mask >> 8) != cid || (solid_only && (mask & 192) != 0)) continue;
            }
            Vec3 a = load_v3(coll_pos, coll_tris[tri * 3 + 0]);
            Vec3 b = load_v3(coll_pos, coll_tris[tri * 3 + 1]);
            Vec3 c = load_v3(coll_pos, coll_tris[tri * 3 + 2]);
            float u, v, w;
            Vec3 q = closest_point_on_triangle(p, a, b, c, &u, &v, &w);
            float d2 = v3_len_sq(v3_sub(p, q));
            if (d2 < best_d2 || (d2 == best_d2 && tri < best_tri)) {
                best_d2 = d2;
                best_tri = tri;
                best_q = q;
                bu = u; bv = v; bw = w;
            }
        } else {
            if (cid_bit != 0u) {
                const unsigned int payload = static_cast<unsigned int>(~tri);
                if ((payload & BVH_HOMOGENEOUS) != 0u) {
                    if ((payload & BVH_CID_MASK) != static_cast<unsigned int>(cid) ||
                        (payload & BVH_QUERY_ELIGIBLE) == 0u || (solid_only && (payload & BVH_ANY_SOLID) == 0u)) continue;
                } else if ((payload & cid_bit) == 0u) continue;
            }
            int lc = bvh_left[node];
            int rc = bvh_right[node];
            float dl = point_aabb_dist_sq(p, load_v3(bvh_min, lc), load_v3(bvh_max, lc));
            float dr = point_aabb_dist_sq(p, load_v3(bvh_min, rc), load_v3(bvh_max, rc));
            const bool left_first = dl < dr;
            // Admit the deferred child first as before, including at the stack cap.
            // The immediate child's bound cannot go stale before its visit.
            // Until the probe hits, keep the wide search's deferred stack pressure.
            // A wide-search hit outside the probe could only free more stack slots.
            const float admit_d2 = probing && best_tri < 0 ? max_d2 : best_d2;
            if ((left_first ? dr : dl) <= admit_d2 && sp < 63) stack[sp++] = left_first ? rc : lc;
            if (probing && sp == 63) {
                best_tri = -1; // Retry without the probe if the stack cap could affect the result.
                break;
            }
            if ((left_first ? dl : dr) <= best_d2 && sp < 63) next_node = left_first ? lc : rc;
        }
    }

    *out_q = best_q;
    *out_u = bu; *out_v = bv; *out_w = bw;
    *out_dist_sq = best_d2;
    return best_tri;
}

extern "C" __global__ void init_cloth_collider_side_kernel(
    int num_verts,
    int rc_slots,
    int pass,
    float max_coll_margin,
    int num_coll_comps,
    const float* __restrict__ pos,
    const int* __restrict__ coll_tris,
    const int* __restrict__ coll_raw_to_weld,
    const int* __restrict__ coll_tri_adj,
    const int* __restrict__ coll_tri_open_mask,
    const float* __restrict__ coll_pos,
    const float* __restrict__ coll_tri_normals,
    const float* __restrict__ coll_weld_normals,
    const float* __restrict__ bvh_min,
    const float* __restrict__ bvh_max,
    const int* __restrict__ bvh_left,
    const int* __restrict__ bvh_right,
    const int* __restrict__ bvh_tri,
    int* __restrict__ components,
    float* __restrict__ rest_clearance,
    const int* __restrict__ garment_id,
    const GpuXpbdGarmentConfig* __restrict__ garments,
    const float* __restrict__ thick_mult,
    const float* __restrict__ coll_tri_mat
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int pass_code = static_cast<unsigned int>(pass);
    const int pass_op = static_cast<int>(pass_code & 3u);
    const int num_solid_comps = static_cast<int>(pass_code >> 2);
    const int overflow_words = num_solid_comps / 32;
    int* overflow = components + 4 * num_verts;
    int* source_ids = overflow + overflow_words * num_verts;
    int* votes = source_ids + num_coll_comps;
    if (pass_op == 0) {
        if (i < rc_slots) {
            int* row = votes + i * num_solid_comps;
            for (int cid = 0; cid < num_solid_comps; ++cid) row[cid] = BODY_LINING_VOTE;
        }
        return;
    }
    if (i >= num_verts) return;
    const GpuXpbdGarmentConfig gp = garments[garment_id[i]];
    bool strand = is_strand_garment(gp);
    if (pass_op == 2) {
        if (strand) return; // Strand hosts are classified per vertex in pass 1.
        int* row = votes + components[i] * num_solid_comps;
        unsigned int lining_mask = 0u;
        bool has_lining_host = false;
        for (int cid = 0; cid < num_solid_comps; ++cid) {
            if ((row[cid] & BODY_LINING_VOTE) != 0) {
                has_lining_host = true;
                if (cid < 31) lining_mask |= 1u << cid;
            }
        }
        components[num_verts + i] = has_lining_host ? 0 : 1;
        if (has_lining_host) {
            components[2 * num_verts + i] = (num_solid_comps > 31)
                ? (-2147483647 - 1)
                : -static_cast<int>(lining_mask);
        }
        return;
    }

    float tm = thick_mult[i];
    float avg_e = fmaxf(1e-5f, gp.avg_edge_length);
    float contact_scale = strand ? fminf(avg_e, fmaxf(1e-6f, gp.cloth_thickness * tm)) : avg_e;
    float min_rc = strand ? 1e-6f : 0.13f * avg_e;
    float rc_pad = 0.033f * contact_scale;
    float max_base_m = fmaxf(gp.collision_margin, max_coll_margin);
    float max_raw_m = fmaxf(1e-6f, max_base_m + gp.cloth_thickness * tm);
    float init_search = fmaxf(avg_e * 17.0f, max_raw_m + avg_e);
    float fall_rc = fmaxf(avg_e * 65.0f, max_raw_m * 4.0f);

    int n_rc = (rc_slots > 1) ? rc_slots : 1;
    for (int s = 0; s < n_rc; ++s) {
        rest_clearance[s * num_verts + i] = fall_rc;
    }

    Vec3 p = load_v3(pos, i);
    Vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(
        p, init_search, -1, false, coll_tris, coll_tri_open_mask, coll_pos,
        bvh_min, bvh_max, bvh_left, bvh_right, bvh_tri,
        &q, &u, &v, &w, &d2
    );

    int best_inside_cid = -1;
    float best_inside_d2 = 1e30f;
    unsigned int lining_mask = 0u;
    bool has_overflow_host = false;
    const float strand_depth = fminf(1e-3f, fmaxf(2e-4f, 0.10f * avg_e));
    if (strand) {
        for (int w = 0; w < overflow_words; ++w) overflow[w * num_verts + i] = 0;
    }
    if (num_solid_comps > 0 && point_aabb_dist_sq(p, load_v3(bvh_min, 0), load_v3(bvh_max, 0)) == 0.0f) {
        for (int cid = 0; cid < num_solid_comps; ++cid) {
            if (use_strand_rest_contacts(gp) && source_ids[cid] < 0) continue;
            Vec3 sq;
            float su, sv, sw, sd2;
            // Closed-component embedding uses the actual nearest face, including crevices.
            const bool can_host = strand && source_ids[cid] >= 0;
            int solid = find_closest_collider_point_bvh(
                p, 1e15f, cid, !can_host, coll_tris, coll_tri_open_mask, coll_pos,
                bvh_min, bvh_max, bvh_left, bvh_right, bvh_tri, &sq, &su, &sv, &sw, &sd2
            );
            bool deep_inside = false;
            if (solid >= 0) {
                Vec3 fn, pn, sn;
                int adj;
                bool open;
                eval_surface_feature_normal(solid, su, sv, sw, coll_tris, coll_raw_to_weld,
                    coll_tri_adj, coll_tri_open_mask, coll_tri_normals, coll_weld_normals,
                    &fn, &pn, &sn, &adj, &open);
                float signed_dist = v3_dot(v3_sub(p, sq), pn);
                if (!open && signed_dist < 0.0f) {
                    if (can_host && signed_dist < -strand_depth) {
                        if (cid < 31) {
                            lining_mask |= 1u << cid;
                        } else {
                            const int bit = cid - 31;
                            int& word = overflow[(bit / 32) * num_verts + i];
                            word = static_cast<int>(static_cast<unsigned int>(word) | (1u << (bit % 32)));
                            has_overflow_host = true;
                        }
                    } else if ((sd2 < best_inside_d2 || (sd2 == best_inside_d2 && best_inside_cid >= 0 &&
                               decode_collider_source_id(source_ids[cid]) < decode_collider_source_id(source_ids[best_inside_cid]))) &&
                               (!can_host || (coll_tri_open_mask[solid] & 192) == 0)) {
                        best_inside_d2 = sd2;
                        best_inside_cid = cid;
                    }
                    deep_inside = signed_dist < -0.20f * avg_e;
                }
            }
            if (!strand && !deep_inside) atomicAnd(votes + components[i] * num_solid_comps + cid, ~BODY_LINING_VOTE);
        }
    } else if (!strand) {
        for (int cid = 0; cid < num_solid_comps; ++cid) atomicAnd(votes + components[i] * num_solid_comps + cid, ~BODY_LINING_VOTE);
    }
    const int recovery_hint = best_inside_cid + 1;
    const bool strand_lining = lining_mask != 0u || has_overflow_host;
    if (strand) components[num_verts + i] = strand_lining ? 0 : 1;
    const int host_code = strand_lining
        ? (lining_mask != 0u ? -static_cast<int>(lining_mask) : (-2147483647 - 1))
        : recovery_hint;
    components[2 * num_verts + i] = host_code;
    if (strand_lining) components[3 * num_verts + i] = recovery_hint;
    if (tri < 0 || (strand_lining && num_coll_comps == 1)) return;

    Vec3 face_n, pseudo_n, smooth_n;
    int adj_tri = -1;
    bool is_open = false;
    eval_surface_feature_normal(
        tri, u, v, w, coll_tris, coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask,
        coll_tri_normals, coll_weld_normals, &face_n, &pseudo_n, &smooth_n, &adj_tri, &is_open
    );

    bool is_thin_shell = ((coll_tri_open_mask[tri] & 128) != 0);
    // Store per-collider-component rest clearance so a starting obstacle near `p` never clamps other colliders.
    if (n_rc == 1 && max_coll_margin <= 0.0f && !strand_lining) {
        float best_rc = fall_rc;
        float d0 = sqrtf(d2);
        if (is_open || is_thin_shell) {
            if (strand || d0 > 0.10f * avg_e) {
                best_rc = fmaxf(min_rc, d0 - rc_pad);
            }
        } else {
            float s0 = v3_dot(v3_sub(p, q), pseudo_n);
            if (strand ? s0 >= 0.0f : s0 > 0.065f * avg_e) {
                best_rc = fmaxf(min_rc, d0 - rc_pad);
            }
        }
        rest_clearance[i] = best_rc;
    } else {
        float r_check = max_raw_m + rc_pad;
        float r_check2 = r_check * r_check;
        int rc_cids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int rc_mqs[8] = {-2, -2, -2, -2, -2, -2, -2, -2};
        int rc_tris[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float rc_d2[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
        float rc_gaps[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
        Vec3 rc_q[8];
        float rc_u[8], rc_v[8], rc_w[8];
        int rc_n = 0;

        int stack[64];
        int sp = 0;
        if (point_aabb_dist_sq(p, load_v3(bvh_min, 0), load_v3(bvh_max, 0)) <= r_check2) {
            stack[sp++] = 0;
        }
        while (sp > 0) {
            int node = stack[--sp];
            if (point_aabb_dist_sq(p, load_v3(bvh_min, node), load_v3(bvh_max, node)) > r_check2) {
                continue;
            }
            int ltri = bvh_tri[node];
            if (ltri >= 0) {
                int cid = coll_tri_open_mask[ltri] >> 8;
                if (strand_lining && strand_has_body_host(host_code, cid, i, num_verts, num_solid_comps, overflow)) continue;
                float tri_m = coll_tri_mat[ltri * 2 + 0];
                float base_m = (tri_m >= 0.0f) ? tri_m : gp.collision_margin;
                float raw_m = fmaxf(1e-6f, base_m + gp.cloth_thickness * tm);
                float lim_d = raw_m + rc_pad;
                Vec3 la = load_v3(coll_pos, coll_tris[ltri * 3 + 0]);
                Vec3 lb = load_v3(coll_pos, coll_tris[ltri * 3 + 1]);
                Vec3 lc_v = load_v3(coll_pos, coll_tris[ltri * 3 + 2]);
                float lu, lv, lw;
                Vec3 lq = closest_point_on_triangle(p, la, lb, lc_v, &lu, &lv, &lw);
                float ld2 = v3_len_sq(v3_sub(p, lq));
                if (ld2 >= lim_d * lim_d) continue;

                float lgap = sqrtf(ld2) - raw_m;
                int mq = (tri_m >= 0.0f) ? (int)(tri_m * 10000.0f + 0.5f) : -1;
                int slot = -1;
                for (int s = 0; s < rc_n; ++s) {
                    if (rc_cids[s] == cid && rc_mqs[s] == mq) {
                        slot = s;
                        break;
                    }
                }
                if (slot >= 0) {
                    if (ld2 < rc_d2[slot]) {
                        rc_tris[slot] = ltri; rc_d2[slot] = ld2; rc_gaps[slot] = lgap; rc_q[slot] = lq;
                        rc_u[slot] = lu; rc_v[slot] = lv; rc_w[slot] = lw;
                    }
                } else if (rc_n < 8) {
                    slot = rc_n++;
                    rc_cids[slot] = cid; rc_mqs[slot] = mq; rc_tris[slot] = ltri;
                    rc_d2[slot] = ld2; rc_gaps[slot] = lgap; rc_q[slot] = lq;
                    rc_u[slot] = lu; rc_v[slot] = lv; rc_w[slot] = lw;
                } else {
                    int worst = 0;
                    for (int s = 1; s < 8; ++s) {
                        if (rc_gaps[s] > rc_gaps[worst]) worst = s;
                    }
                    if (lgap < rc_gaps[worst]) {
                        rc_cids[worst] = cid; rc_mqs[worst] = mq; rc_tris[worst] = ltri;
                        rc_d2[worst] = ld2; rc_gaps[worst] = lgap; rc_q[worst] = lq;
                        rc_u[worst] = lu; rc_v[worst] = lv; rc_w[worst] = lw;
                    }
                }
            } else {
                int lc = bvh_left[node];
                int rc = bvh_right[node];
                if (point_aabb_dist_sq(p, load_v3(bvh_min, lc), load_v3(bvh_max, lc)) <= r_check2 && sp < 63) stack[sp++] = lc;
                if (point_aabb_dist_sq(p, load_v3(bvh_min, rc), load_v3(bvh_max, rc)) <= r_check2 && sp < 63) stack[sp++] = rc;
            }
        }

        for (int k = 0; k < rc_n; ++k) {
            int cid = rc_cids[k];
            int dst_slot = (n_rc > 1) ? decode_collider_source_id(source_ids[cid]) : 0;
            if (dst_slot < 0 || dst_slot >= n_rc) continue;

            int ltri = rc_tris[k];
            float ld0 = sqrtf(rc_d2[k]);
            Vec3 lq = rc_q[k];
            Vec3 lfn, lpn, lsn;
            int ladj = -1;
            bool lopen = false;
            eval_surface_feature_normal(
                ltri, rc_u[k], rc_v[k], rc_w[k], coll_tris, coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask,
                coll_tri_normals, coll_weld_normals, &lfn, &lpn, &lsn, &ladj, &lopen
            );
            bool lthin = ((coll_tri_open_mask[ltri] & 128) != 0);
            float cand_rc = fall_rc;
            if (lopen || lthin) {
                if (strand || ld0 > 0.10f * avg_e) {
                    cand_rc = fmaxf(min_rc, ld0 - rc_pad);
                }
            } else {
                float ls = v3_dot(v3_sub(p, lq), lpn);
                if (strand ? ls >= 0.0f : ls > 0.065f * avg_e) {
                    cand_rc = fmaxf(min_rc, ld0 - rc_pad);
                }
            }
            int rc_idx = dst_slot * num_verts + i;
            if (cand_rc < rest_clearance[rc_idx]) {
                rest_clearance[rc_idx] = cand_rc;
            }
        }
    }
}

__device__ __forceinline__ float load_comp_rc_allow(
    int slot,
    int vert_idx,
    int num_verts,
    int rc_slots,
    const float* __restrict__ rest_clearance,
    float rc_extra
) {
    float base_rc = 1e6f;
    if (rc_slots <= 1) {
        base_rc = rest_clearance[vert_idx];
    } else if (slot >= 0 && slot < rc_slots) {
        base_rc = rest_clearance[slot * num_verts + vert_idx];
    }
    return base_rc + rc_extra;
}

__device__ __forceinline__ bool body_inside_lining_host(
    const BodyDetectArgs& a, int vert_idx, int inside_hint, int collider_cid
) {
    if (inside_hint >= 0 || collider_cid < 0 || collider_cid >= a.num_solid_comps) return false;
    if (inside_hint == (-2147483647 - 1)) {
        const int cloth_cid = a.component_id[vert_idx];
        return (a.component_votes[cloth_cid * a.num_solid_comps + collider_cid] & BODY_LINING_VOTE) != 0;
    }
    if (collider_cid >= 31) return false;
    const unsigned int host_mask = static_cast<unsigned int>(-inside_hint);
    return (host_mask & (1u << collider_cid)) != 0u;
}

__device__ __forceinline__ bool body_candidate_beats(
    bool inside, float rank, int tri, bool best_inside, float best_rank, int best_tri
) {
    if (inside != best_inside) return inside;
    return rank < best_rank - 1e-7f || (fabsf(rank - best_rank) <= 1e-7f && tri < best_tri);
}

extern "C" __global__ void detect_body_contacts_kernel(BodyDetectArgs a, int* __restrict__ body_inside) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    a.contact_pushed[i] = 0.0f;
    int i1 = a.num_verts + i;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    const bool strand = is_strand_garment(gp);
    const int inside_hint = body_inside[i];
    const bool strand_lining = strand && inside_hint < 0;
    if (!a.has_collider_bvh || !gp.enable_body_collision || a.inv_mass_eff[i] <= 0.0f ||
        (strand_lining && a.num_coll_comps == 1)) {
        a.contact_active[i] = 0;
        a.contact_active[i1] = 0;
        return;
    }

    Vec3 p = load_v3(a.pos, i);
    Vec3 p_prev = load_v3(a.prev_pos, i);
    float tm = a.thick_mult[i];
    float avg_e = fmaxf(1e-5f, gp.avg_edge_length);
    float contact_scale = strand ? fminf(avg_e, fmaxf(1e-6f, gp.cloth_thickness * tm)) : avg_e;
    // Keep the measured per-point clearance as an upper bound for strands.
    float rc_extra = (!strand && tm > 1.001f) ? gp.cloth_thickness * (tm - 1.0f) : 0.0f;
    float solver_margin = fmaxf(1e-6f, gp.collision_margin + gp.cloth_thickness * tm);
    float step_move = v3_len(v3_sub(p, p_prev));
    float lookahead = fmaxf(step_move, fminf(avg_e * 2.7f, fmaxf(avg_e, step_move * 2.0f + avg_e * 0.8f)));
    int& recovery = body_inside[strand_lining ? a.num_verts + i : i];
    const int recovery_hint = recovery;
    int next_inside = min(0, inside_hint);
    if (strand_lining) next_inside = 0;
    float inside_d2 = 1e30f;

    int comp_ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int comp_mqs[8] = {-2, -2, -2, -2, -2, -2, -2, -2};
    int comp_tris[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float comp_d2[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
    float comp_gaps[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
    Vec3 comp_q[8];
    float comp_u[8], comp_v[8], comp_w[8];
    int num_comps = 0;

    const int* source_ids = a.component_votes - a.num_coll_comps;
    // Only a tracked interior needs a nearest-solid query beyond the lookahead.
    int tracked_cid = -1;
    if (recovery_hint > 0 && recovery_hint <= a.num_solid_comps &&
        point_aabb_dist_sq(p, load_v3(a.bvh_min, 0), load_v3(a.bvh_max, 0)) == 0.0f) {
        const int cid = recovery_hint - 1;
        const float near_rad = fmaxf(solver_margin * 2.5f + lookahead, avg_e * 4.0f);
        int tri = find_closest_collider_point_bvh(
            p, 1e15f, cid, true, a.coll_tris, a.coll_tri_open_mask, a.coll_pos,
            a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
            &comp_q[0], &comp_u[0], &comp_v[0], &comp_w[0], &comp_d2[0], near_rad
        );
        if (tri < 0 && near_rad < 1e15f) {
            tri = find_closest_collider_point_bvh(
                p, 1e15f, cid, true, a.coll_tris, a.coll_tri_open_mask, a.coll_pos,
                a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
                &comp_q[0], &comp_u[0], &comp_v[0], &comp_w[0], &comp_d2[0]
            );
        }
        if (tri >= 0) {
            tracked_cid = cid;
            comp_tris[0] = tri;
            comp_gaps[0] = -1e30f;
            num_comps = 1;
        }
    }
    if (a.has_collider_bvh == 1 && num_comps == 0) {
        float rc_allow0 = load_comp_rc_allow(0, i, a.num_verts, a.rc_slots, a.rest_clearance, rc_extra);
        float tri0_m = a.coll_tri_mat[0];
        float base0_m = (tri0_m >= 0.0f) ? tri0_m : gp.collision_margin;
        float raw0_m = fmaxf(1e-6f, base0_m + gp.cloth_thickness * tm);
        float eff0_m = fminf(raw0_m, rc_allow0);
        float single_rad = (tri0_m >= 0.0f) ? fmaxf(eff0_m * 1.8f, eff0_m + lookahead) : (eff0_m + lookahead);
        Vec3 q0;
        float u0, v0, w0, d2_0;
        int tri0 = find_closest_collider_point_bvh(
            p, single_rad, -1, false, a.coll_tris, a.coll_tri_open_mask, a.coll_pos,
            a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
            &q0, &u0, &v0, &w0, &d2_0
        );
        if (tri0 >= 0) {
            comp_tris[0] = tri0;
            comp_d2[0] = d2_0;
            comp_q[0] = q0;
            comp_u[0] = u0; comp_v[0] = v0; comp_w[0] = w0;
            num_comps = 1;
        }
    } else if (a.has_collider_bvh != 1) {
        float search_base_m = fmaxf(gp.collision_margin, a.max_coll_margin);
        float max_raw_m = fmaxf(1e-6f, search_base_m + gp.cloth_thickness * tm);
        float global_max_rad = fmaxf(max_raw_m * 1.8f, max_raw_m + lookahead);
        float global_max_rad2 = global_max_rad * global_max_rad;
        // Mode 2 excludes a mix of default and custom margins, not all-custom input.
        const bool tighten = a.has_collider_bvh == 2 && a.coll_tri_mat[0] < 0.0f;

        int stack[64];
        int sp = 0;
        float next_d2 = point_aabb_dist_sq(p, load_v3(a.bvh_min, 0), load_v3(a.bvh_max, 0));
        int next_node = next_d2 <= global_max_rad2 ? 0 : -1;

        while (next_node >= 0 || sp > 0) {
            const bool deferred = next_node < 0;
            const int node = deferred ? stack[--sp] : next_node;
            next_node = -1;

            const int tri = a.bvh_tri[node];
            const int mask = tri >= 0 ? a.coll_tri_open_mask[tri] : 0;
            const unsigned int payload = static_cast<unsigned int>(~tri);
            const int cid = tri >= 0 ? mask >> 8 :
                ((payload & BVH_HOMOGENEOUS) != 0u ? static_cast<int>(payload & BVH_CID_MASK) : -1);
            // Preserve stack admission; a deferred node's matching slot can change before its visit.
            if (cid >= 0 && (cid == tracked_cid || (strand_lining &&
                strand_has_body_host(inside_hint, cid, i, a.num_verts, a.num_solid_comps, a.component_id + 4 * a.num_verts)))) continue;
            constexpr unsigned int surface_bits = BVH_ANY_SOLID | BVH_ANY_NON_SOLID;
            if (tighten && tri < 0 && cid >= 0 && (payload & surface_bits) != surface_bits) {
                const int mq = (payload & BVH_ANY_SOLID) != 0u ? -2 : -1;
                int slot = -1;
                for (int s = 0; s < num_comps; ++s) {
                    if (comp_ids[s] == cid && comp_mqs[s] == mq) {
                        slot = s;
                        break;
                    }
                }
                if (slot >= 0) {
                    const float node_d2 = deferred ? point_aabb_dist_sq(p, load_v3(a.bvh_min, node), load_v3(a.bvh_max, node)) : next_d2;
                    if (node_d2 > comp_d2[slot]) continue;
                }
            }
            if (tri >= 0) {
                bool solid = (mask & 192) == 0;
                const int rc_slot = a.rc_slots > 1 ? decode_collider_source_id(source_ids[cid]) : 0;
                float rc_allow_c = load_comp_rc_allow(rc_slot, i, a.num_verts, a.rc_slots, a.rest_clearance, rc_extra);
                float tri_m = a.coll_tri_mat[tri * 2 + 0];
                float true_base_m = (tri_m >= 0.0f) ? tri_m : gp.collision_margin;
                float raw_m = fmaxf(1e-6f, true_base_m + gp.cloth_thickness * tm);
                float eff_margin = fminf(raw_m, rc_allow_c);
                float tri_rad = solid ? global_max_rad : fmaxf(eff_margin * 1.8f, eff_margin + lookahead);

                int c0 = a.coll_tris[tri * 3 + 0];
                int c1 = a.coll_tris[tri * 3 + 1];
                int c2 = a.coll_tris[tri * 3 + 2];
                float u, v, w;
                Vec3 q = closest_point_on_triangle(
                    p, load_v3(a.coll_pos, c0), load_v3(a.coll_pos, c1), load_v3(a.coll_pos, c2), &u, &v, &w
                );
                float d2 = v3_len_sq(v3_sub(p, q));
                if (d2 >= tri_rad * tri_rad) continue;

                // Material regions cannot nominate a farther escape face on a solid.
                int mq = solid ? -2 : ((tri_m >= 0.0f) ? (int)(tri_m * 10000.0f + 0.5f) : -1);
                int slot = -1;
                for (int s = 0; s < num_comps; ++s) {
                    if (comp_ids[s] == cid && comp_mqs[s] == mq) {
                        slot = s;
                        break;
                    }
                }
                if (slot >= 0 && !(d2 < comp_d2[slot] || (d2 == comp_d2[slot] && tri < comp_tris[slot]))) continue;
                float eff_gap = sqrtf(d2) - eff_margin;
                if (slot < 0) {
                    if (num_comps < 8) {
                        slot = num_comps++;
                    } else {
                        int worst = 0;
                        for (int s = 1; s < 8; ++s) {
                            if (comp_gaps[s] > comp_gaps[worst]) worst = s;
                        }
                        if (!(eff_gap < comp_gaps[worst])) continue;
                        slot = worst;
                    }
                    comp_ids[slot] = cid;
                    comp_mqs[slot] = mq;
                }
                comp_tris[slot] = tri;
                comp_d2[slot] = d2;
                comp_gaps[slot] = eff_gap;
                comp_q[slot] = q;
                comp_u[slot] = u; comp_v[slot] = v; comp_w[slot] = w;
            } else {
                int lc = a.bvh_left[node];
                int rc = a.bvh_right[node];
                float dl = point_aabb_dist_sq(p, load_v3(a.bvh_min, lc), load_v3(a.bvh_max, lc));
                float dr = point_aabb_dist_sq(p, load_v3(a.bvh_min, rc), load_v3(a.bvh_max, rc));
                const bool left_first = dl < dr;
                if ((left_first ? dr : dl) <= global_max_rad2 && sp < 63) stack[sp++] = left_first ? rc : lc;
                const float near_d2 = left_first ? dl : dr;
                if (near_d2 <= global_max_rad2 && sp < 63) {
                    next_node = left_first ? lc : rc;
                    next_d2 = near_d2;
                }
            }
        }
    }

    int best0_act = 0, best0_tri = 0x7fffffff;
    bool best0_inside = false;
    float best0_gap = 1e30f;
    Vec3 best0_pt = p, best0_n = make_v3(0.0f, 0.0f, 1.0f), best0_vel = make_v3(0.0f, 0.0f, 0.0f);

    int best1_act = 0, best1_tri = 0x7fffffff;
    bool best1_inside = false;
    float best1_gap = 1e30f;
    Vec3 best1_pt = p, best1_n = make_v3(0.0f, 0.0f, 1.0f), best1_vel = make_v3(0.0f, 0.0f, 0.0f);

    for (int k = 0; k < num_comps; ++k) {
        int tri = comp_tris[k];
        int open_mask = a.coll_tri_open_mask[tri];
        int cid = open_mask >> 8;
        Vec3 q = comp_q[k];
        float u = comp_u[k], v = comp_v[k], w = comp_w[k];
        float d2 = comp_d2[k];
        float dist = sqrtf(d2);
        Vec3 dvec = v3_sub(p, q);

        const int slot = a.rc_slots > 1 ? decode_collider_source_id(source_ids[cid]) : 0;
        float rc_allow_k = load_comp_rc_allow(slot, i, a.num_verts, a.rc_slots, a.rest_clearance, rc_extra);
        float tri_m = a.coll_tri_mat[tri * 2 + 0];
        float true_base_m = (tri_m >= 0.0f) ? tri_m : gp.collision_margin;
        float raw_m = fmaxf(1e-6f, true_base_m + gp.cloth_thickness * tm);
        float eff_margin = fminf(raw_m, rc_allow_k);

        Vec3 face_n, pseudo_n, smooth_n;
        int adj_tri = -1;
        bool is_open = false;
        eval_surface_feature_normal(
            tri, u, v, w, a.coll_tris, a.coll_raw_to_weld, a.coll_tri_adj, a.coll_tri_open_mask,
            a.coll_tri_normals, a.coll_weld_normals, &face_n, &pseudo_n, &smooth_n, &adj_tri, &is_open
        );

        int c0 = a.coll_tris[tri * 3 + 0];
        int c1 = a.coll_tris[tri * 3 + 1];
        int c2 = a.coll_tris[tri * 3 + 2];
        Vec3 v_coll = v3_add(
            v3_mul(load_v3(a.coll_vel, c0), u),
            v3_add(v3_mul(load_v3(a.coll_vel, c1), v), v3_mul(load_v3(a.coll_vel, c2), w))
        );

        bool is_thin_shell = ((open_mask & 128) != 0);

        bool cand_ok = false;
        bool cand_inside = false;
        float cand_gap = 1e30f;
        Vec3 cand_pt = q;
        Vec3 cand_n = smooth_n;

        if (is_open || is_thin_shell) {
            float rim_margin = (is_thin_shell && tri_m < 0.0f) ? fminf(eff_margin, fmaxf(0.26f * contact_scale, eff_margin * 0.55f)) : eff_margin;
            if (dist < rim_margin * 1.6f) {
                Vec3 a_prev = load_v3(a.coll_pos_prev_sub, c0);
                Vec3 b_prev = load_v3(a.coll_pos_prev_sub, c1);
                Vec3 c_prev = load_v3(a.coll_pos_prev_sub, c2);
                Vec3 q_prev = v3_add(v3_mul(a_prev, u), v3_add(v3_mul(b_prev, v), v3_mul(c_prev, w)));
                Vec3 dvec_prev = v3_sub(p_prev, q_prev);
                float prev_len = v3_len(dvec_prev);

                Vec3 n_rim = (dist > 0.005f * contact_scale) ? v3_mul(dvec, 1.0f / dist) : smooth_n;
                if (prev_len > 0.005f * contact_scale && v3_dot(n_rim, dvec_prev) < 0.0f) {
                    n_rim = v3_mul(dvec_prev, 1.0f / prev_len);
                }
                float target_gap = rim_margin;
                if (use_strand_rest_contacts(gp)) {
                    target_gap = fminf(target_gap, v3_dot(n_rim, dvec_prev));
                    if (v3_dot(n_rim, dvec) >= target_gap) continue;
                }
                cand_ok = true;
                cand_gap = strand ? v3_dot(n_rim, dvec) - target_gap : dist - rim_margin;
                cand_pt = v3_sub(q, v3_mul(n_rim, solver_margin - target_gap));
                cand_n = n_rim;
            }
        } else {
            float signed_dist = v3_dot(dvec, pseudo_n);
            float margin_shift = solver_margin - eff_margin;
            if (use_strand_rest_contacts(gp) && source_ids[cid] < 0) {
                // An open component cannot certify an interior. Its local face
                // may block inward travel, not project to an arbitrary exit.
                if (signed_dist >= eff_margin) continue;
                Vec3 pa = load_v3(a.coll_pos_prev_sub, c0);
                Vec3 pb = load_v3(a.coll_pos_prev_sub, c1);
                Vec3 pc = load_v3(a.coll_pos_prev_sub, c2);
                Vec3 q_prev = v3_add(v3_mul(pa, u), v3_add(v3_mul(pb, v), v3_mul(pc, w)));
                Vec3 prev_face_n = v3_normalize_safe(v3_cross(v3_sub(pb, pa), v3_sub(pc, pa)), face_n);
                Vec3 prev_pseudo_n = pseudo_n;
                transport_shortest_arc(face_n, prev_face_n, prev_pseudo_n);
                float prev_side = v3_dot(v3_sub(p_prev, q_prev), prev_pseudo_n);
                float target_gap = fminf(eff_margin, prev_side);
                if (signed_dist >= target_gap) continue;
                cand_ok = true;
                cand_gap = signed_dist - target_gap;
                cand_n = pseudo_n;
                cand_pt = v3_sub(q, v3_mul(cand_n, solver_margin - target_gap));
            } else if (signed_dist >= 0.0f) {
                if (dist < eff_margin * 1.8f) {
                    Vec3 n_out = (dist > 1e-6f) ? v3_mul(dvec, 1.0f / dist) : smooth_n;
                    if (v3_dot(n_out, pseudo_n) < 0.1f) {
                        n_out = smooth_n;
                    }
                    cand_ok = true;
                    cand_gap = dist - eff_margin;
                    cand_pt = v3_sub(q, v3_mul(n_out, margin_shift));
                    cand_n = n_out;
                }
            } else if ((open_mask & 64) == 0 && (strand || a.cloth_side[i] > 0 ||
                       !body_inside_lining_host(a, i, inside_hint, cid))) {
                if ((strand || inside_hint >= 0) && d2 < inside_d2) {
                    next_inside = cid + 1;
                    inside_d2 = d2;
                }
                cand_ok = cand_inside = true;
                cand_gap = dist; // rank interior exits by distance, not penetration depth
                cand_n = (v3_dot(smooth_n, pseudo_n) > 0.0f && v3_dot(dvec, smooth_n) < 0.5f * (eff_margin + signed_dist)) ? smooth_n : pseudo_n;
                cand_pt = v3_sub(q, v3_mul(cand_n, margin_shift));
                Vec3 p_safe = v3_add(p_prev, v3_mul(v_coll, a.dt));
                Vec3 back = v3_sub(p_safe, p);
                if (v3_dot(back, pseudo_n) < -1e-5f * contact_scale &&
                    v3_len_sq(back) > fmaxf(d2, 0.16f * contact_scale * contact_scale)) {
                    // Use the old point's nearest feature, not the current tangent plane.
                    Vec3 sq;
                    float su, sv, sw, sd2;
                    const float near_safe = v3_len(v3_sub(p_safe, q)) * 1.05f + solver_margin;
                    int st = find_closest_collider_point_bvh(
                        p_safe, 1e15f, cid, true, a.coll_tris, a.coll_tri_open_mask, a.coll_pos,
                        a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
                        &sq, &su, &sv, &sw, &sd2, near_safe
                    );
                    if (st < 0 && near_safe < 1e15f) {
                        st = find_closest_collider_point_bvh(
                            p_safe, 1e15f, cid, true, a.coll_tris, a.coll_tri_open_mask, a.coll_pos,
                            a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
                            &sq, &su, &sv, &sw, &sd2
                        );
                    }
                    if (st >= 0) {
                        Vec3 sfn, spn, ssn;
                        int sadj;
                        bool sopen;
                        eval_surface_feature_normal(st, su, sv, sw, a.coll_tris, a.coll_raw_to_weld,
                            a.coll_tri_adj, a.coll_tri_open_mask, a.coll_tri_normals, a.coll_weld_normals,
                            &sfn, &spn, &ssn, &sadj, &sopen);
                        if (v3_dot(v3_sub(p_safe, sq), spn) >= 0.0f) {
                            cand_n = v3_mul(back, 1.0f / v3_len(back));
                            cand_pt = v3_sub(p_safe, v3_mul(cand_n, solver_margin));
                        }
                    }
                }
            }
        }

        if (!cand_ok) continue;

        float tri_f = a.coll_tri_mat[tri * 2 + 1];
        float eff_base_fric = (tri_f < 0.0f)
            ? gp.body_friction
            : ((gp.body_friction <= 0.0f || tri_f <= 0.0f) ? 0.0f : sqrtf(gp.body_friction * tri_f));
        int act_code = (tri_f < 0.0f) ? 1 : (2 + (int)rintf(fminf(10.0f, fmaxf(0.0f, eff_base_fric)) * 65536.0f));

        bool beats0 = (best0_act == 0) || body_candidate_beats(cand_inside, cand_gap, tri, best0_inside, best0_gap, best0_tri);
        if (beats0) {
            if (best0_act > 0 && v3_dot(cand_n, best0_n) < 0.70f) {
                best1_act = best0_act; best1_tri = best0_tri; best1_gap = best0_gap;
                best1_inside = best0_inside;
                best1_pt = best0_pt; best1_n = best0_n; best1_vel = best0_vel;
            } else if (best1_act > 0 && v3_dot(cand_n, best1_n) >= 0.70f) {
                best1_act = 0; best1_tri = 0x7fffffff; best1_gap = 1e30f;
            }
            best0_act = act_code; best0_tri = tri; best0_gap = cand_gap;
            best0_inside = cand_inside;
            best0_pt = cand_pt; best0_n = cand_n; best0_vel = v_coll;
        } else if (v3_dot(cand_n, best0_n) < 0.70f) {
            bool beats1 = (best1_act == 0) || body_candidate_beats(cand_inside, cand_gap, tri, best1_inside, best1_gap, best1_tri);
            if (beats1) {
                best1_act = act_code; best1_tri = tri; best1_gap = cand_gap;
                best1_inside = cand_inside;
                best1_pt = cand_pt; best1_n = cand_n; best1_vel = v_coll;
            }
        }
    }

    recovery = next_inside;
    a.contact_active[i] = best0_act;
    if (best0_act > 0) {
        store_v3(a.contact_point, i, best0_pt);
        store_v3(a.contact_normal, i, best0_n);
        store_v3(a.contact_vel, i, best0_vel);
    }
    a.contact_active[i1] = best1_act;
    if (best1_act > 0) {
        store_v3(a.contact_point, i1, best1_pt);
        store_v3(a.contact_normal, i1, best1_n);
        store_v3(a.contact_vel, i1, best1_vel);
    }
}

extern "C" __global__ void solve_body_contact_planes_kernel(BodySolveArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;
    if (a.inv_mass_eff[i] <= 0.0f) return;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];

    Vec3 p = load_v3(a.pos, i);
    Vec3 p_prev = load_v3(a.prev_pos, i);
    float margin = fmaxf(1e-6f, gp.collision_margin + gp.cloth_thickness * a.thick_mult[i]);
    float fm = a.fric_mult[i];
    if (gp.enable_body_collision) {
        const bool rest_contacts = use_strand_rest_contacts(gp);
        for (int slot = 0; slot < 2; ++slot) {
            int cidx = i + slot * a.num_verts;
            int act_code = a.contact_active[cidx];
            if (act_code <= 0) break;

            Vec3 qc = load_v3(a.contact_point, cidx);
            Vec3 nc = load_v3(a.contact_normal, cidx);
            float dist_n = v3_dot(v3_sub(p, qc), nc);

            if (dist_n < margin) {
                // A plane is reused through the substep. Bound its accumulated
                // positional correction so it cannot pull a rod apart as the
                // stretch constraints are iterated against the frozen plane.
                float limit = rest_contacts ? fmaxf(0.0f, 0.08f * gp.avg_edge_length - a.contact_pushed[i]) : a.max_push_iter;
                float pen = fminf(limit, margin - dist_n);
                p = v3_add(p, v3_mul(nc, pen));
                a.contact_pushed[i] += pen;

                float base_bfric = (act_code == 1) ? gp.body_friction : ((float)(act_code - 2) * (1.0f / 65536.0f));
                float v_bfric = base_bfric * fm;
                if (v_bfric > 0.0f) {
                    Vec3 vc = load_v3(a.contact_vel, cidx);
                    Vec3 dx_rel = v3_sub(v3_sub(p, p_prev), v3_mul(vc, a.dt));
                    Vec3 dx_tan = v3_sub(dx_rel, v3_mul(nc, v3_dot(dx_rel, nc)));
                    float tan_len = v3_len(dx_tan);
                    if (tan_len > 1e-8f) {
                        float f_scale = fminf(1.0f, (v_bfric * pen) / tan_len);
                        p = v3_sub(p, v3_mul(dx_tan, f_scale));
                    }
                }
            }
        }
    }

    if (gp.enable_ground) {
        float min_z = gp.ground_z + margin;
        if (p.z < min_z) {
            float pen = fminf(a.max_push_iter, min_z - p.z);
            p.z += pen;
            a.contact_pushed[i] += pen;

            float v_gfric = gp.ground_friction * fm;
            if (v_gfric > 0.0f) {
                float dx = p.x - p_prev.x;
                float dy = p.y - p_prev.y;
                float tlen = sqrtf(dx * dx + dy * dy);
                if (tlen > 1e-8f) {
                    float f_scale = fminf(1.0f, (v_gfric * pen) / tlen);
                    p.x -= dx * f_scale;
                    p.y -= dy * f_scale;
                }
            }
        }
    }

    store_v3(a.pos, i, p);
}

// ---------------------------------------------------------------------------
// 7b. Closed-Garment Global Volume Preservation / Inflation XPBD Constraint
// ---------------------------------------------------------------------------
extern "C" __global__ void vol_accum_tris_kernel(VolAccumArgs a) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.num_tris) return;

    int i0 = a.sim_tris[t * 3 + 0];
    int gid = a.garment_id[i0];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    float abs_v0 = fabsf(gp.rest_volume);
    if (!gp.enable_pressure || abs_v0 <= 1e-7f || gp.volume_compliance < 0.0f) return;

    int i1 = a.sim_tris[t * 3 + 1];
    int i2 = a.sim_tris[t * 3 + 2];
    Vec3 r = load_v3(a.pos, a.garment_ref_vert[gid]);
    Vec3 pa = v3_sub(load_v3(a.pos, i0), r);
    Vec3 pb = v3_sub(load_v3(a.pos, i1), r);
    Vec3 pc_v = v3_sub(load_v3(a.pos, i2), r);

    Vec3 bc = v3_cross(pb, pc_v);
    Vec3 ca = v3_cross(pc_v, pa);
    Vec3 ab = v3_cross(pa, pb);

    float v_tri = v3_dot(pa, bc) * (1.0f / 6.0f);
    int v_fp = (int)rintf((v_tri / abs_v0) * GPUXPBD_FP_SCALE);
    if (v_fp != 0) {
        atomicAdd(&a.vol_accum_fp[gid * 2 + 0], v_fp);
    }

    float area_ref = fmaxf(1e-8f, gp.avg_edge_length * gp.avg_edge_length);
    float g_scale = (GPUXPBD_FP_SCALE / area_ref) * (1.0f / 6.0f);
    auto accum_g = [&](int vid, Vec3 cvec) {
        atomicAdd(&a.vol_grad_fp[vid * 3 + 0], (int)rintf(cvec.x * g_scale));
        atomicAdd(&a.vol_grad_fp[vid * 3 + 1], (int)rintf(cvec.y * g_scale));
        atomicAdd(&a.vol_grad_fp[vid * 3 + 2], (int)rintf(cvec.z * g_scale));
    };
    accum_g(i0, bc);
    accum_g(i1, ca);
    accum_g(i2, ab);
}

extern "C" __global__ void vol_sum_denom_kernel(VolDenomArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    if (!gp.enable_pressure || fabsf(gp.rest_volume) <= 1e-7f || gp.volume_compliance < 0.0f) return;

    float wi = a.inv_mass_eff[i];
    if (wi <= 0.0f) return;

    float area_ref = fmaxf(1e-8f, gp.avg_edge_length * gp.avg_edge_length);
    float fp_to_g = area_ref * GPUXPBD_INV_FP_SCALE;
    Vec3 gi = make_v3(
        (float)a.vol_grad_fp[i * 3 + 0] * fp_to_g,
        (float)a.vol_grad_fp[i * 3 + 1] * fp_to_g,
        (float)a.vol_grad_fp[i * 3 + 2] * fp_to_g
    );
    float term = wi * v3_len_sq(gi);
    float d_ref = fmaxf(1e-14f, a.garment_denom_ref[gid]);
    int d_fp = (int)rintf((term / d_ref) * 65536.0f);
    if (d_fp > 0) {
        atomicAdd(&a.vol_accum_fp[gid * 2 + 1], d_fp);
    }
}

extern "C" __global__ void vol_apply_kernel(VolApplyArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    float abs_v0 = fabsf(gp.rest_volume);
    if (!gp.enable_pressure || abs_v0 <= 1e-7f || gp.volume_compliance < 0.0f) return;

    int gx = a.vol_grad_fp[i * 3 + 0];
    int gy = a.vol_grad_fp[i * 3 + 1];
    int gz = a.vol_grad_fp[i * 3 + 2];
    a.vol_grad_fp[i * 3 + 0] = 0;
    a.vol_grad_fp[i * 3 + 1] = 0;
    a.vol_grad_fp[i * 3 + 2] = 0;

    float wi = a.inv_mass_eff[i];
    if (wi <= 0.0f) return;

    float area_ref = fmaxf(1e-8f, gp.avg_edge_length * gp.avg_edge_length);
    float fp_to_g = area_ref * GPUXPBD_INV_FP_SCALE;
    Vec3 gi = make_v3((float)gx * fp_to_g, (float)gy * fp_to_g, (float)gz * fp_to_g);

    float cur_vol = (float)a.vol_accum_fp[gid * 2 + 0] * GPUXPBD_INV_FP_SCALE * abs_v0;
    float target_vol = gp.rest_volume * fmaxf(0.05f, gp.volume_scale);
    float C = cur_vol - target_vol;

    float w_sum = (float)a.vol_accum_fp[gid * 2 + 1] * (1.0f / 65536.0f) * fmaxf(1e-14f, a.garment_denom_ref[gid]);
    if (w_sum <= 1e-18f) return;

    float vol_scale_m4 = abs_v0 * cbrtf(abs_v0);
    float eff_comp = gp.volume_compliance * vol_scale_m4 * a.inv_dt2;
    float dlam = -C / (w_sum + eff_comp);
    Vec3 dp = v3_mul(gi, wi * dlam);
    float dlen = v3_len(dp);
    float max_step = 0.35f * fmaxf(1e-4f, gp.avg_edge_length);
    if (dlen > max_step) {
        dp = v3_mul(dp, max_step / dlen);
    }
    store_v3(a.pos, i, v3_add(load_v3(a.pos, i), dp));
}

// ---------------------------------------------------------------------------
// 8. Inelastic Velocity Update, GPU Stretch Telemetry & Render Scatter
// ---------------------------------------------------------------------------
extern "C" __global__ void update_velocities_kernel(VelocityUpdateArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    float g_mag = v3_len(make_v3(gp.gravity[0], gp.gravity[1], gp.gravity[2]));
    float avg_e = fmaxf(1e-5f, gp.avg_edge_length);

    Vec3 x = load_v3(a.pos, i);
    Vec3 x_prev = load_v3(a.prev_pos, i);
    Vec3 v = v3_mul(v3_sub(x, x_prev), a.inv_dt);

    float pushed = a.contact_pushed[i];
    float sc_p = a.sc_pushed[i];

    if (pushed > 0.0f || sc_p > 0.0f) {
        Vec3 vp = load_v3(a.vel_pred, i);
        float margin = fmaxf(1e-6f, gp.collision_margin + gp.cloth_thickness * a.thick_mult[i]);
        float fm = a.fric_mult[i];

        if (sc_p > 0.0f) {
            Vec3 n_sc = load_v3(a.sc_normal, i);
            float vn = v3_dot(v, n_sc);
            float vn_allowed = fmaxf(0.0f, v3_dot(vp, n_sc));
            if (vn > vn_allowed) {
                v = v3_sub(v, v3_mul(n_sc, vn - vn_allowed));
            }
            float eff_sc_fric = gp.self_friction * fm;
            if (eff_sc_fric > 1e-5f && vn_allowed <= 1e-4f) {
                Vec3 v_tan = v3_sub(v, v3_mul(n_sc, v3_dot(v, n_sc)));
                float v_tan_len = v3_len(v_tan);
                float v_stick_sc = eff_sc_fric * g_mag * a.dt * 2.0f + 0.25f * avg_e;
                if (v_tan_len < v_stick_sc) {
                    v = v3_sub(v, v3_mul(v_tan, 0.5f));
                }
            }
        }

        int act0 = a.contact_active[i];
        if (pushed > 0.0f && gp.enable_body_collision && act0 > 0) {
            for (int slot = 0; slot < 2; ++slot) {
                int cidx = i + slot * a.num_verts;
                int act_code = a.contact_active[cidx];
                if (act_code <= 0) break;
                Vec3 nc = load_v3(a.contact_normal, cidx);
                Vec3 vc = load_v3(a.contact_vel, cidx);
                Vec3 v_rel = v3_sub(v, vc);
                Vec3 vp_rel = v3_sub(vp, vc);

                float vn = v3_dot(v_rel, nc);
                float vn_allowed = fmaxf(0.0f, v3_dot(vp_rel, nc));
                if (vn > vn_allowed) {
                    v_rel = v3_sub(v_rel, v3_mul(nc, vn - vn_allowed));
                } else if (vn < 0.0f) {
                    v_rel = v3_sub(v_rel, v3_mul(nc, vn));
                }

                float base_bfric = (act_code == 1) ? gp.body_friction : ((float)(act_code - 2) * (1.0f / 65536.0f));
                float eff_bfric = base_bfric * fm;
                if (eff_bfric > 1e-5f && vn_allowed <= 1e-4f) {
                    Vec3 v_tan = v3_sub(v_rel, v3_mul(nc, v3_dot(v_rel, nc)));
                    float v_tan_len = v3_len(v_tan);
                    float v_stick = eff_bfric * g_mag * a.dt * 3.0f + 0.40f * avg_e;
                    if (v_tan_len < v_stick) {
                        v_rel = v3_sub(v_rel, v_tan);
                    }
                }
                v = v3_add(vc, v_rel);
            }
        } else if (pushed > 0.0f && gp.enable_ground && x.z <= gp.ground_z + margin + 0.01f * avg_e) {
            float vn_allowed = fmaxf(0.0f, vp.z);
            if (v.z > vn_allowed) {
                v.z = vn_allowed;
            } else if (v.z < 0.0f) {
                v.z = 0.0f;
            }
            float eff_gfric = gp.ground_friction * fm;
            if (eff_gfric > 1e-5f && vn_allowed <= 1e-4f) {
                float v_tan_len = sqrtf(v.x * v.x + v.y * v.y);
                float v_stick = eff_gfric * g_mag * a.dt * 3.0f + 0.40f * avg_e;
                if (v_tan_len < v_stick) {
                    v.x = 0.0f;
                    v.y = 0.0f;
                }
            }
        }
    }

    float eff_sleep = fminf(gp.sleep_threshold, 0.35f * g_mag * a.dt);
    if (eff_sleep > 0.0f && v3_len_sq(v) < eff_sleep * eff_sleep) {
        v = make_v3(0.0f, 0.0f, 0.0f);
    }
    store_v3(a.vel, i, v);
}

extern "C" __global__ void reduce_garment_stretch_kernel(
    int num_edges,
    const int* __restrict__ pairs,
    const float* __restrict__ rest_lengths,
    const int* __restrict__ garment_id,
    const float* __restrict__ pos,
    int* __restrict__ out_max_ratio_bits,
    int* __restrict__ out_vert_ratio_bits
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;
    float l0 = fabsf(rest_lengths[e]);
    if (l0 <= 1e-6f) return;
    int u = pairs[e * 2 + 0];
    int v = pairs[e * 2 + 1];
    float len = v3_len(v3_sub(load_v3(pos, u), load_v3(pos, v)));
    float ratio = len / l0;
    if (ratio > 0.0f) {
        int rbits = __float_as_int(ratio);
        atomicMax(&out_max_ratio_bits[garment_id[u]], rbits);
        atomicMax(&out_vert_ratio_bits[u], rbits);
        atomicMax(&out_vert_ratio_bits[v], rbits);
    }
}

extern "C" __global__ void scatter_render_positions_kernel(
    int num_render_verts,
    const int* __restrict__ render_to_sim,
    const float* __restrict__ sim_pos,
    float* __restrict__ out_render_pos,
    const int* __restrict__ sim_vert_ratio_bits,
    float* __restrict__ out_render_stretch
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_render_verts) return;
    int s = render_to_sim[r];
    store_v3(out_render_pos, r, load_v3(sim_pos, s));
    int sb = sim_vert_ratio_bits[s];
    float sr = (sb > 0) ? __int_as_float(sb) : 1.0f;
    out_render_stretch[r] = fmaxf(1.0f, sr);
}
