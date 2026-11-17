// SPDX-License-Identifier: GPL-2.0-or-later
// High-Performance CUDA XPBD Garment & Cloth Solver Kernels (Blender 5.3+ v1.6)
// Compiled via NVRTC with shared_types.h to native SASS cubin (sm_89) + PTX fallback.

#include "shared_types.h"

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
// 3. Per-Garment Aerodynamics & Semi-Implicit Prediction
// ---------------------------------------------------------------------------
extern "C" __global__ void compute_aerodynamics_kernel(AeroKernelArgs a) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.num_tris) return;

    int i0 = a.sim_tris[t * 3 + 0];
    int gid = a.garment_id[i0];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    if (!gp.enable_wind) return;

    int i1 = a.sim_tris[t * 3 + 1];
    int i2 = a.sim_tris[t * 3 + 2];

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 p2 = load_v3(a.pos, i2);

    Vec3 cross_e = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
    float double_area = v3_len(cross_e);
    if (double_area < 1e-10f) return;

    Vec3 n = v3_mul(cross_e, 1.0f / double_area);
    float area = 0.5f * double_area;

    Vec3 v_tri = v3_mul(v3_add(load_v3(a.vel, i0), v3_add(load_v3(a.vel, i1), load_v3(a.vel, i2))), 1.0f / 3.0f);
    Vec3 v_wind = make_v3(gp.wind_vel[0], gp.wind_vel[1], gp.wind_vel[2]);
    Vec3 v_rel = v3_sub(v_wind, v_tri);
    float v_speed = v3_len(v_rel);
    if (v_speed < 1e-5f) return;

    float vn = v3_dot(v_rel, n);
    Vec3 f_normal = v3_mul(n, gp.air_drag * area * v_speed * vn);
    Vec3 v_tan = v3_sub(v_rel, v3_mul(n, vn));
    Vec3 f_lift = v3_mul(v_tan, gp.air_lift * area * v_speed * fabsf(vn));

    Vec3 f_third = v3_mul(v3_add(f_normal, f_lift), 1.0f / 3.0f);
    atomic_add_v3(a.ext_force, i0, f_third);
    atomic_add_v3(a.ext_force, i1, f_third);
    atomic_add_v3(a.ext_force, i2, f_third);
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
    Vec3 f_ext = load_v3(a.ext_force, i);
    store_v3(a.ext_force, i, make_v3(0.0f, 0.0f, 0.0f));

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
    float len = v3_len(diff);
    if (len < 1e-8f) return;

    int gid = a.garment_id[i0];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    bool is_sew = (a.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((a.sew_scale_override >= 0.0f) ? a.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
    float omega = (a.constraint_kind == 0) ? gp.sor_omega : 1.0f;

    float raw_l0 = a.rest_lengths[cid];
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
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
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
    float len = v3_len(diff);
    if (len < 1e-8f) return;

    int gid = a.garment_id[i0];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    bool is_sew = (a.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((a.sew_scale_override >= 0.0f) ? a.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;

    float raw_l0 = a.rest_lengths[cid];
    bool is_diag_unilateral = (raw_l0 < 0.0f);
    float C = len - fabsf(raw_l0) * rest_scale;
    if (a.constraint_kind == 2 && C <= 0.0f) return;

    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    if (is_diag_unilateral && C <= 0.0f && lam == 0.0f) {
        if (a.is_first_iter) a.lambdas[cid] = 0.0f;
        return;
    }
    float eff_comp = (base_comp * a.inv_dt2) * a.comp_mult[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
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
    float theta0, float h_hinge,
    float* out_C,
    Vec3* out_g0, Vec3* out_g1, Vec3* out_g2, Vec3* out_g3
) {
    Vec3 e = v3_sub(p1, p0);
    float elen2 = v3_len_sq(e);
    if (elen2 < 1e-14f) return false;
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
    if (a1 < min_area || a2 < min_area || a1 < 1e-12f || a2 < 1e-12f) return false;

    Vec3 n1 = v3_mul(raw_n1, 1.0f / a1);
    Vec3 n2 = v3_mul(raw_n2, 1.0f / a2);

    float sin_t = v3_dot(v3_cross(n1, n2), ehat);
    float cos_t = fminf(1.0f, fmaxf(-1.0f, v3_dot(n1, n2)));
    float theta = atan2f(sin_t, cos_t);

    float dtheta = theta - theta0;
    if (dtheta > 3.14159265f) dtheta -= 6.28318530f;
    else if (dtheta < -3.14159265f) dtheta += 6.28318530f;

    // Continuous S1 taper near +-pi + compressed cross-diagonal taper prevents flip chatter on >130-deg folds
    float abs_dt = fabsf(dtheta);
    float elen_taper = fminf(1.0f, fmaxf(0.0f, (elen - 0.35f * h_hinge) / fmaxf(1e-6f, 0.45f * h_hinge)));
    float taper = fminf(1.0f, fmaxf(0.0f, (3.10f - abs_dt) * 2.0f)) * elen_taper;
    if (taper <= 1e-5f) return false;

    *out_C = h_hinge * dtheta * taper;

    float inv_elen2 = inv_elen * inv_elen;
    float s2 = fminf(2.0f, fmaxf(-1.0f, v3_dot(d2, e) * inv_elen2));
    float s3 = fminf(2.0f, fmaxf(-1.0f, v3_dot(d3, e) * inv_elen2));

    float k2 = fminf(3.0f, (h_hinge * elen) / a1);
    float k3 = fminf(3.0f, (h_hinge * elen) / a2);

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

extern "C" __global__ void solve_dihedral_bend_gs_kernel(DihedralBendArgs a) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.count) return;

    int cid = a.offset + k;
    int i0 = a.quads[cid * 4 + 0];
    int i1 = a.quads[cid * 4 + 1];
    int i2 = a.quads[cid * 4 + 2];
    int i3 = a.quads[cid * 4 + 3];

    float w0 = a.inv_mass_eff[i0];
    float w1 = a.inv_mass_eff[i1];
    float w2 = a.inv_mass_eff[i2];
    float w3 = a.inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 p2 = load_v3(a.pos, i2);
    Vec3 p3 = load_v3(a.pos, i3);

    float theta0 = a.rest_info[cid * 2 + 0];
    float h_hinge = a.rest_info[cid * 2 + 1];

    float C;
    Vec3 g0, g1, g2, g3;
    if (!eval_dihedral_hinge(p0, p1, p2, p3, theta0, h_hinge, &C, &g0, &g1, &g2, &g3)) return;

    float w_sum = w0 * v3_len_sq(g0) + w1 * v3_len_sq(g1) + w2 * v3_len_sq(g2) + w3 * v3_len_sq(g3);
    if (w_sum <= 1e-12f) return;

    int gid = a.garment_id[i0];
    // Calibrate dihedral arc compliance to match preset ladder (SILK=0.25, COTTON=0.04, PLEATED=0.0015, LEATHER=0.0001)
    float base_bend = a.garments[gid].bend_compliance * 64.0f;
    float eff_comp = (base_bend * a.inv_dt2) * a.comp_mult[cid];
    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    const float gs_omega = 0.30f;
    float step_lam = gs_omega * dlam;
    a.lambdas[cid] = lam + step_lam;

    if (w0 > 0.0f) store_v3(a.pos, i0, v3_add(p0, v3_mul(g0, w0 * step_lam)));
    if (w1 > 0.0f) store_v3(a.pos, i1, v3_add(p1, v3_mul(g1, w1 * step_lam)));
    if (w2 > 0.0f) store_v3(a.pos, i2, v3_add(p2, v3_mul(g2, w2 * step_lam)));
    if (w3 > 0.0f) store_v3(a.pos, i3, v3_add(p3, v3_mul(g3, w3 * step_lam)));
}

extern "C" __global__ void solve_dihedral_bend_jacobi_kernel(DihedralBendArgs a) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.count) return;

    int cid = a.offset + k;
    int i0 = a.quads[cid * 4 + 0];
    int i1 = a.quads[cid * 4 + 1];
    int i2 = a.quads[cid * 4 + 2];
    int i3 = a.quads[cid * 4 + 3];

    float w0 = a.inv_mass_eff[i0];
    float w1 = a.inv_mass_eff[i1];
    float w2 = a.inv_mass_eff[i2];
    float w3 = a.inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    Vec3 p0 = load_v3(a.pos, i0);
    Vec3 p1 = load_v3(a.pos, i1);
    Vec3 p2 = load_v3(a.pos, i2);
    Vec3 p3 = load_v3(a.pos, i3);

    float theta0 = a.rest_info[cid * 2 + 0];
    float h_hinge = a.rest_info[cid * 2 + 1];

    float C;
    Vec3 g0, g1, g2, g3;
    if (!eval_dihedral_hinge(p0, p1, p2, p3, theta0, h_hinge, &C, &g0, &g1, &g2, &g3)) return;

    float w_sum = w0 * v3_len_sq(g0) + w1 * v3_len_sq(g1) + w2 * v3_len_sq(g2) + w3 * v3_len_sq(g3);
    if (w_sum <= 1e-12f) return;

    int gid = a.garment_id[i0];
    // Calibrate dihedral arc compliance to match preset ladder (SILK=0.25, COTTON=0.04, PLEATED=0.0015, LEATHER=0.0001)
    float base_bend = a.garments[gid].bend_compliance * 64.0f;
    float eff_comp = (base_bend * a.inv_dt2) * a.comp_mult[cid];
    float lam = a.is_first_iter ? 0.0f : a.lambdas[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    a.lambdas[cid] = lam + 0.15f * dlam;

    auto accum_fp = [&](int vid, Vec3 d) {
        atomicAdd(&a.bend_accum_xyz[vid * 3 + 0], (int)rintf(d.x * GPUXPBD_FP_SCALE));
        atomicAdd(&a.bend_accum_xyz[vid * 3 + 1], (int)rintf(d.y * GPUXPBD_FP_SCALE));
        atomicAdd(&a.bend_accum_xyz[vid * 3 + 2], (int)rintf(d.z * GPUXPBD_FP_SCALE));
        atomicAdd(&a.bend_accum_cnt[vid], 1);
    };

    if (w0 > 0.0f) accum_fp(i0, v3_mul(g0, w0 * dlam));
    if (w1 > 0.0f) accum_fp(i1, v3_mul(g1, w1 * dlam));
    if (w2 > 0.0f) accum_fp(i2, v3_mul(g2, w2 * dlam));
    if (w3 > 0.0f) accum_fp(i3, v3_mul(g3, w3 * dlam));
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
            float elastic_allow = (eff_alpha > 5e-4f)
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
// 6. GPU Spatial Hash Point-Triangle & Cross-Garment Edge-Midpoint Collision
// ---------------------------------------------------------------------------
__device__ __forceinline__ int spatial_hash_coord(int ix, int iy, int iz, int table_mask) {
    unsigned int h = ((unsigned int)ix * 92837111u) ^
                     ((unsigned int)iy * 689287499u) ^
                     ((unsigned int)iz * 283923481u);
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

extern "C" __global__ void sh_count_cells_kernel(
    int num_tris,
    int table_mask,
    float inv_cell_size,
    const int* __restrict__ sim_tris,
    const int* __restrict__ garment_id,
    const float* __restrict__ pos,
    int* __restrict__ cell_counts,
    unsigned int* __restrict__ cell_garment_mask
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tris) return;
    int v0 = sim_tris[t * 3 + 0];
    Vec3 a = load_v3(pos, v0);
    Vec3 b = load_v3(pos, sim_tris[t * 3 + 1]);
    Vec3 c = load_v3(pos, sim_tris[t * 3 + 2]);
    float mx = (a.x + b.x + c.x) * (1.0f / 3.0f);
    float my = (a.y + b.y + c.y) * (1.0f / 3.0f);
    float mz = (a.z + b.z + c.z) * (1.0f / 3.0f);
    int ix = (int)floorf(mx * inv_cell_size);
    int iy = (int)floorf(my * inv_cell_size);
    int iz = (int)floorf(mz * inv_cell_size);
    int h = spatial_hash_coord(ix, iy, iz, table_mask);
    atomicAdd(&cell_counts[h], 1);
    int gid = garment_id[v0];
    unsigned int gbit = (gid < 31) ? (1u << (unsigned int)gid) : 0x80000000u;
    if ((cell_garment_mask[h] & gbit) == 0u) {
        atomicOr(&cell_garment_mask[h], gbit);
    }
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
    temp[ai] = cell_counts[base + ai];
    temp[bi] = cell_counts[base + bi];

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
    int num_tris,
    int table_mask,
    float inv_cell_size,
    const int* __restrict__ sim_tris,
    const float* __restrict__ pos,
    int* __restrict__ cell_write_heads,
    int* __restrict__ sorted_ids
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tris) return;
    Vec3 a = load_v3(pos, sim_tris[t * 3 + 0]);
    Vec3 b = load_v3(pos, sim_tris[t * 3 + 1]);
    Vec3 c = load_v3(pos, sim_tris[t * 3 + 2]);
    float mx = (a.x + b.x + c.x) * (1.0f / 3.0f);
    float my = (a.y + b.y + c.y) * (1.0f / 3.0f);
    float mz = (a.z + b.z + c.z) * (1.0f / 3.0f);
    int ix = (int)floorf(mx * inv_cell_size);
    int iy = (int)floorf(my * inv_cell_size);
    int iz = (int)floorf(mz * inv_cell_size);
    int h = spatial_hash_coord(ix, iy, iz, table_mask);
    int dst = atomicAdd(&cell_write_heads[h], 1);
    sorted_ids[dst] = t;
}

__device__ __forceinline__ void sc_accum_fixed(
    int* __restrict__ accum_xyz,
    int* __restrict__ accum_cnt,
    int vid,
    Vec3 d
) {
    atomicAdd(&accum_xyz[vid * 3 + 0], (int)rintf(d.x * GPUXPBD_FP_SCALE));
    atomicAdd(&accum_xyz[vid * 3 + 1], (int)rintf(d.y * GPUXPBD_FP_SCALE));
    atomicAdd(&accum_xyz[vid * 3 + 2], (int)rintf(d.z * GPUXPBD_FP_SCALE));
    atomicAdd(&accum_cnt[vid], 1);
}

extern "C" __global__ void sh_solve_self_collision_kernel(SelfCollisionArgs s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.num_items) return;

    int gi = s.garment_id[i];
    const GpuXpbdGarmentConfig gpi = s.garments[gi];
    if (s.inter_only) {
        if (!gpi.collide_other_garments) return;
    } else {
        if (!gpi.enable_self_collision && !gpi.collide_other_garments) return;
    }

    float wi = s.inv_mass_eff[i];
    int ci = s.comp_id[i];

    float ri = fmaxf(1e-4f, gpi.cloth_thickness) * s.thick_mult[i];
    float f_i = gpi.self_friction * s.fric_mult[i];
    Vec3 pi = load_v3(s.pos, i);
    Vec3 pi_prev = load_v3(s.prev_pos, i);
    int nbr_start = s.sc_nbr_offsets[i];
    int nbr_end = s.sc_nbr_offsets[i + 1];

    unsigned int excl_bit = (gi < 31) ? (1u << (unsigned int)gi) : 0u;
    unsigned int self_bit = (gi < 31) ? (1u << (unsigned int)gi) : 0x80000000u;
    bool only_inter = (s.inter_only != 0) || (!gpi.enable_self_collision);
    bool only_intra = (!only_inter) && (!gpi.collide_other_garments);

    int cx = (int)floorf(pi.x * s.inv_cell_size);
    int cy = (int)floorf(pi.y * s.inv_cell_size);
    int cz = (int)floorf(pi.z * s.inv_cell_size);
    int x0 = max(cx - 1, (int)floorf((pi.x - s.query_reach) * s.inv_cell_size));
    int x1 = min(cx + 1, (int)floorf((pi.x + s.query_reach) * s.inv_cell_size));
    int y0 = max(cy - 1, (int)floorf((pi.y - s.query_reach) * s.inv_cell_size));
    int y1 = min(cy + 1, (int)floorf((pi.y + s.query_reach) * s.inv_cell_size));
    int z0 = max(cz - 1, (int)floorf((pi.z - s.query_reach) * s.inv_cell_size));
    int z1 = min(cz + 1, (int)floorf((pi.z + s.query_reach) * s.inv_cell_size));

    int self_x = 0, self_y = 0, self_z = 0, self_cnt = 0;
    float coarse_d = s.max_eff_diam;

    for (int iz = z0; iz <= z1; ++iz) {
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int h = spatial_hash_coord(ix, iy, iz, s.sh_table_mask);
                unsigned int cmask = s.cell_garment_mask[h];
                if (cmask == 0u) continue;
                if (only_inter) {
                    if ((cmask & ~excl_bit) == 0u) continue;
                } else if (only_intra) {
                    if ((cmask & self_bit) == 0u) continue;
                }

                int start = s.cell_starts[h];
                int cnt = s.cell_counts[h];
                int end = start + (cnt > GPUXPBD_SH_MAX_CELL_TRIS ? GPUXPBD_SH_MAX_CELL_TRIS : cnt);

                for (int idx = start; idx < end; ++idx) {
                    int t = s.sorted_tri_ids[idx];
                    int a = s.sim_tris[t * 3 + 0];
                    int b = s.sim_tris[t * 3 + 1];
                    int c = s.sim_tris[t * 3 + 2];
                    if (i == a || i == b || i == c) continue;

                    int ga = s.garment_id[a];
                    bool diff_garment = (gi != ga);
                    if (only_inter && !diff_garment) continue;
                    if (diff_garment && (!gpi.collide_other_garments || !s.garments[ga].collide_other_garments)) continue;

                    Vec3 pa = load_v3(s.pos, a);
                    Vec3 pb = load_v3(s.pos, b);
                    Vec3 pc = load_v3(s.pos, c);

                    if (pi.x < fminf(pa.x, fminf(pb.x, pc.x)) - coarse_d ||
                        pi.x > fmaxf(pa.x, fmaxf(pb.x, pc.x)) + coarse_d ||
                        pi.y < fminf(pa.y, fminf(pb.y, pc.y)) - coarse_d ||
                        pi.y > fmaxf(pa.y, fmaxf(pb.y, pc.y)) + coarse_d ||
                        pi.z < fminf(pa.z, fminf(pb.z, pc.z)) - coarse_d ||
                        pi.z > fmaxf(pa.z, fmaxf(pb.z, pc.z)) + coarse_d) {
                        continue;
                    }

                    float wa = s.inv_mass_eff[a];
                    float wb = s.inv_mass_eff[b];
                    float wc = s.inv_mass_eff[c];
                    if (wi <= 0.0f && wa <= 0.0f && wb <= 0.0f && wc <= 0.0f) continue;

                    const GpuXpbdGarmentConfig gpa = s.garments[ga];
                    float base_ta = fmaxf(1e-4f, gpa.cloth_thickness);
                    float tma = s.thick_mult[a], tmb = s.thick_mult[b], tmc = s.thick_mult[c];
                    float intra_cap = 0.78f * fmaxf(1e-5f, gpi.avg_edge_length);
                    float eff_ri = diff_garment ? ri : fminf(ri, intra_cap);
                    float max_rt = base_ta * fmaxf(tma, fmaxf(tmb, tmc));
                    float aabb_d = eff_ri + (diff_garment ? max_rt : fminf(max_rt, intra_cap));
                    if (diff_garment && aabb_d < s.inter_min_diameter) {
                        aabb_d = s.inter_min_diameter;
                    }

                    if (pi.x < fminf(pa.x, fminf(pb.x, pc.x)) - aabb_d ||
                        pi.x > fmaxf(pa.x, fmaxf(pb.x, pc.x)) + aabb_d ||
                        pi.y < fminf(pa.y, fminf(pb.y, pc.y)) - aabb_d ||
                        pi.y > fmaxf(pa.y, fmaxf(pb.y, pc.y)) + aabb_d ||
                        pi.z < fminf(pa.z, fminf(pb.z, pc.z)) - aabb_d ||
                        pi.z > fmaxf(pa.z, fmaxf(pb.z, pc.z)) + aabb_d) {
                        continue;
                    }

                    float u, v, w;
                    Vec3 q = closest_point_on_triangle(pi, pa, pb, pc, &u, &v, &w);
                    Vec3 diff = v3_sub(pi, q);
                    float dist_sq = v3_len_sq(diff);
                    float tri_rt = base_ta * (u * tma + v * tmb + w * tmc);
                    float eff_d = eff_ri + (diff_garment ? tri_rt : fminf(tri_rt, intra_cap));
                    if (diff_garment && eff_d < s.inter_min_diameter) {
                        eff_d = s.inter_min_diameter;
                    }
                    if (dist_sq >= eff_d * eff_d) continue;

                    if (ci == s.comp_id[a]) {
                        if (sc_is_in_sorted_2ring(a, nbr_start, nbr_end, s.sc_nbr_ids) ||
                            sc_is_in_sorted_2ring(b, nbr_start, nbr_end, s.sc_nbr_ids) ||
                            sc_is_in_sorted_2ring(c, nbr_start, nbr_end, s.sc_nbr_ids)) {
                            continue;
                        }
                    }

                    float w_denom = wi + u * u * wa + v * v * wb + w * w * wc;
                    if (w_denom <= 1e-12f) continue;

                    Vec3 fn = v3_cross(v3_sub(pb, pa), v3_sub(pc, pa));
                    float fn_len = v3_len(fn);
                    if (fn_len < 1e-10f) continue;
                    fn = v3_mul(fn, 1.0f / fn_len);

                    Vec3 pa_prev = load_v3(s.prev_pos, a);
                    Vec3 pb_prev = load_v3(s.prev_pos, b);
                    Vec3 pc_prev = load_v3(s.prev_pos, c);
                    Vec3 q_prev = v3_add(v3_mul(pa_prev, u), v3_add(v3_mul(pb_prev, v), v3_mul(pc_prev, w)));
                    Vec3 fn_prev = v3_normalize_safe(v3_cross(v3_sub(pb_prev, pa_prev), v3_sub(pc_prev, pa_prev)), fn);
                    Vec3 d_prev = v3_sub(pi_prev, q_prev);
                    float s_prev = v3_dot(d_prev, fn_prev);

                    float dist = sqrtf(dist_sq);
                    Vec3 n;
                    float pen = 0.0f;
                    float sign_eps = 0.05f * eff_d;

                    bool interior_q = (u > 1e-3f && v > 1e-3f && w > 1e-3f);
                    if (interior_q || dist < 1e-5f) {
                        float side = (fabsf(s_prev) > sign_eps && fabsf(s_prev) < eff_d * 3.0f)
                            ? (s_prev >= 0.0f ? 1.0f : -1.0f)
                            : (v3_dot(diff, fn) >= 0.0f ? 1.0f : -1.0f);
                        n = v3_mul(fn, side);
                        pen = eff_d - v3_dot(diff, n);
                    } else {
                        n = v3_mul(diff, 1.0f / dist);
                        float lp = v3_len(d_prev);
                        if (lp > sign_eps && lp < eff_d * 3.0f && v3_dot(n, d_prev) < 0.0f) {
                            n = v3_mul(d_prev, 1.0f / lp);
                        }
                        pen = eff_d - v3_dot(diff, n);
                    }

                    if (pen <= 0.0f) continue;
                    pen = fminf(pen, eff_d * 1.5f);

                    float stiff = diff_garment ? 0.85f : 0.65f;
                    Vec3 imp = v3_mul(n, (stiff * pen) / w_denom);

                    float f_tri = gpa.self_friction * (u * s.fric_mult[a] + v * s.fric_mult[b] + w * s.fric_mult[c]);
                    float pair_fric = 0.5f * (f_i + f_tri);
                    if (pair_fric > 0.0f) {
                        Vec3 dpi = v3_sub(pi, pi_prev);
                        Vec3 dpq = v3_sub(q, q_prev);
                        Vec3 v_rel = v3_sub(dpi, dpq);
                        Vec3 v_tan = v3_sub(v_rel, v3_mul(n, v3_dot(v_rel, n)));
                        float v_tan_len = v3_len(v_tan);
                        if (v_tan_len > 1e-7f) {
                            float f_scale = fminf(1.0f, (pair_fric * stiff * pen) / v_tan_len) / w_denom;
                            imp = v3_sub(imp, v3_mul(v_tan, f_scale));
                        }
                    }

                    if (wi > 0.0f) {
                        Vec3 di = v3_mul(imp, wi);
                        self_x += (int)rintf(di.x * GPUXPBD_FP_SCALE);
                        self_y += (int)rintf(di.y * GPUXPBD_FP_SCALE);
                        self_z += (int)rintf(di.z * GPUXPBD_FP_SCALE);
                        self_cnt += 1;
                    }
                    if (wa > 0.0f && u > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, a, v3_mul(imp, -u * wa));
                    if (wb > 0.0f && v > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, b, v3_mul(imp, -v * wb));
                    if (wc > 0.0f && w > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, c, v3_mul(imp, -w * wc));
                }
            }
        }
    }

    if (self_cnt > 0) {
        atomicAdd(&s.sc_accum_xyz[i * 3 + 0], self_x);
        atomicAdd(&s.sc_accum_xyz[i * 3 + 1], self_y);
        atomicAdd(&s.sc_accum_xyz[i * 3 + 2], self_z);
        atomicAdd(&s.sc_accum_cnt[i], self_cnt);
    }
}

extern "C" __global__ void sh_solve_edge_edge_self_collision_kernel(SelfCollisionArgs s) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= s.num_items) return;

    int u = s.edge_pairs[e * 2 + 0];
    int v = s.edge_pairs[e * 2 + 1];
    int gu = s.garment_id[u];
    const GpuXpbdGarmentConfig gpu = s.garments[gu];
    if (!gpu.collide_other_garments) return;

    float wu = s.inv_mass_eff[u];
    float wv = s.inv_mass_eff[v];
    float r_edge = fmaxf(1e-4f, gpu.cloth_thickness) * 0.5f * (s.thick_mult[u] + s.thick_mult[v]);
    float f_edge = gpu.self_friction * 0.5f * (s.fric_mult[u] + s.fric_mult[v]);

    Vec3 pu = load_v3(s.pos, u);
    Vec3 pv = load_v3(s.pos, v);
    Vec3 me = v3_mul(v3_add(pu, pv), 0.5f);
    Vec3 me_prev = v3_mul(v3_add(load_v3(s.prev_pos, u), load_v3(s.prev_pos, v)), 0.5f);

    unsigned int excl_bit = (gu < 31) ? (1u << (unsigned int)gu) : 0u;

    int cx = (int)floorf(me.x * s.inv_cell_size);
    int cy = (int)floorf(me.y * s.inv_cell_size);
    int cz = (int)floorf(me.z * s.inv_cell_size);
    int x0 = max(cx - 1, (int)floorf((me.x - s.query_reach) * s.inv_cell_size));
    int x1 = min(cx + 1, (int)floorf((me.x + s.query_reach) * s.inv_cell_size));
    int y0 = max(cy - 1, (int)floorf((me.y - s.query_reach) * s.inv_cell_size));
    int y1 = min(cy + 1, (int)floorf((me.y + s.query_reach) * s.inv_cell_size));
    int z0 = max(cz - 1, (int)floorf((me.z - s.query_reach) * s.inv_cell_size));
    int z1 = min(cz + 1, (int)floorf((me.z + s.query_reach) * s.inv_cell_size));

    int ux = 0, uy = 0, uz = 0, u_cnt = 0;
    int vx = 0, vy = 0, vz = 0, v_cnt = 0;
    float coarse_d = s.max_eff_diam;

    for (int iz = z0; iz <= z1; ++iz) {
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int h = spatial_hash_coord(ix, iy, iz, s.sh_table_mask);
                unsigned int cmask = s.cell_garment_mask[h];
                if ((cmask & ~excl_bit) == 0u) continue;

                int start = s.cell_starts[h];
                int cnt = s.cell_counts[h];
                int end = start + (cnt > GPUXPBD_SH_MAX_CELL_TRIS ? GPUXPBD_SH_MAX_CELL_TRIS : cnt);

                for (int idx = start; idx < end; ++idx) {
                    int t = s.sorted_tri_ids[idx];
                    int a = s.sim_tris[t * 3 + 0];
                    int ga = s.garment_id[a];
                    if (gu == ga) continue;
                    const GpuXpbdGarmentConfig gpa = s.garments[ga];
                    if (!gpa.collide_other_garments) continue;

                    int b = s.sim_tris[t * 3 + 1];
                    int c = s.sim_tris[t * 3 + 2];
                    if (u == a || u == b || u == c || v == a || v == b || v == c) continue;

                    Vec3 pa = load_v3(s.pos, a);
                    Vec3 pb = load_v3(s.pos, b);
                    Vec3 pc = load_v3(s.pos, c);

                    if (me.x < fminf(pa.x, fminf(pb.x, pc.x)) - coarse_d ||
                        me.x > fmaxf(pa.x, fmaxf(pb.x, pc.x)) + coarse_d ||
                        me.y < fminf(pa.y, fminf(pb.y, pc.y)) - coarse_d ||
                        me.y > fmaxf(pa.y, fmaxf(pb.y, pc.y)) + coarse_d ||
                        me.z < fminf(pa.z, fminf(pb.z, pc.z)) - coarse_d ||
                        me.z > fmaxf(pa.z, fmaxf(pb.z, pc.z)) + coarse_d) {
                        continue;
                    }

                    float wa = s.inv_mass_eff[a];
                    float wb = s.inv_mass_eff[b];
                    float wc = s.inv_mass_eff[c];
                    if (wu <= 0.0f && wv <= 0.0f && wa <= 0.0f && wb <= 0.0f && wc <= 0.0f) continue;

                    float base_ta = fmaxf(1e-4f, gpa.cloth_thickness);
                    float tma = s.thick_mult[a], tmb = s.thick_mult[b], tmc = s.thick_mult[c];
                    float aabb_d = fmaxf(s.inter_min_diameter, r_edge + base_ta * fmaxf(tma, fmaxf(tmb, tmc)));

                    if (me.x < fminf(pa.x, fminf(pb.x, pc.x)) - aabb_d ||
                        me.x > fmaxf(pa.x, fmaxf(pb.x, pc.x)) + aabb_d ||
                        me.y < fminf(pa.y, fminf(pb.y, pc.y)) - aabb_d ||
                        me.y > fmaxf(pa.y, fmaxf(pb.y, pc.y)) + aabb_d ||
                        me.z < fminf(pa.z, fminf(pb.z, pc.z)) - aabb_d ||
                        me.z > fmaxf(pa.z, fmaxf(pb.z, pc.z)) + aabb_d) {
                        continue;
                    }

                    float bu, bv, bw;
                    Vec3 q = closest_point_on_triangle(me, pa, pb, pc, &bu, &bv, &bw);
                    Vec3 diff = v3_sub(me, q);
                    float dist_sq = v3_len_sq(diff);
                    float eff_d = fmaxf(s.inter_min_diameter, r_edge + base_ta * (bu * tma + bv * tmb + bw * tmc));
                    if (dist_sq >= eff_d * eff_d) continue;

                    float w_denom = 0.25f * (wu + wv) + bu * bu * wa + bv * bv * wb + bw * bw * wc;
                    if (w_denom <= 1e-12f) continue;

                    Vec3 fn = v3_cross(v3_sub(pb, pa), v3_sub(pc, pa));
                    float fn_len = v3_len(fn);
                    if (fn_len < 1e-10f) continue;
                    fn = v3_mul(fn, 1.0f / fn_len);

                    Vec3 pa_prev = load_v3(s.prev_pos, a);
                    Vec3 pb_prev = load_v3(s.prev_pos, b);
                    Vec3 pc_prev = load_v3(s.prev_pos, c);
                    Vec3 q_prev = v3_add(v3_mul(pa_prev, bu), v3_add(v3_mul(pb_prev, bv), v3_mul(pc_prev, bw)));
                    Vec3 fn_prev = v3_normalize_safe(v3_cross(v3_sub(pb_prev, pa_prev), v3_sub(pc_prev, pa_prev)), fn);
                    Vec3 d_prev = v3_sub(me_prev, q_prev);
                    float s_prev = v3_dot(d_prev, fn_prev);

                    float dist = sqrtf(dist_sq);
                    Vec3 n;
                    float pen = 0.0f;
                    float sign_eps = 0.05f * eff_d;
                    bool interior_q = (bu > 1e-3f && bv > 1e-3f && bw > 1e-3f);
                    if (interior_q || dist < 1e-5f) {
                        float side = (fabsf(s_prev) > sign_eps && fabsf(s_prev) < eff_d * 3.0f)
                            ? (s_prev >= 0.0f ? 1.0f : -1.0f)
                            : (v3_dot(diff, fn) >= 0.0f ? 1.0f : -1.0f);
                        n = v3_mul(fn, side);
                        pen = eff_d - v3_dot(diff, n);
                    } else {
                        n = v3_mul(diff, 1.0f / dist);
                        float lp = v3_len(d_prev);
                        if (lp > sign_eps && lp < eff_d * 3.0f && v3_dot(n, d_prev) < 0.0f) {
                            n = v3_mul(d_prev, 1.0f / lp);
                        }
                        pen = eff_d - v3_dot(diff, n);
                    }

                    if (pen <= 0.0f) continue;
                    pen = fminf(pen, eff_d * 1.5f);

                    float stiff = 0.85f;
                    Vec3 imp = v3_mul(n, (stiff * pen) / w_denom);
                    float f_tri = gpa.self_friction * (bu * s.fric_mult[a] + bv * s.fric_mult[b] + bw * s.fric_mult[c]);
                    float pair_fric = 0.5f * (f_edge + f_tri);
                    if (pair_fric > 0.0f) {
                        Vec3 v_rel = v3_sub(v3_sub(me, me_prev), v3_sub(q, q_prev));
                        Vec3 v_tan = v3_sub(v_rel, v3_mul(n, v3_dot(v_rel, n)));
                        float vt_len = v3_len(v_tan);
                        if (vt_len > 1e-7f) {
                            float f_scale = fminf(1.0f, (pair_fric * stiff * pen) / vt_len) / w_denom;
                            imp = v3_sub(imp, v3_mul(v_tan, f_scale));
                        }
                    }

                    if (wu > 0.0f) {
                        Vec3 du = v3_mul(imp, 0.5f * wu);
                        ux += (int)rintf(du.x * GPUXPBD_FP_SCALE);
                        uy += (int)rintf(du.y * GPUXPBD_FP_SCALE);
                        uz += (int)rintf(du.z * GPUXPBD_FP_SCALE);
                        u_cnt += 1;
                    }
                    if (wv > 0.0f) {
                        Vec3 dv = v3_mul(imp, 0.5f * wv);
                        vx += (int)rintf(dv.x * GPUXPBD_FP_SCALE);
                        vy += (int)rintf(dv.y * GPUXPBD_FP_SCALE);
                        vz += (int)rintf(dv.z * GPUXPBD_FP_SCALE);
                        v_cnt += 1;
                    }
                    if (wa > 0.0f && bu > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, a, v3_mul(imp, -bu * wa));
                    if (wb > 0.0f && bv > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, b, v3_mul(imp, -bv * wb));
                    if (wc > 0.0f && bw > 1e-3f) sc_accum_fixed(s.sc_accum_xyz, s.sc_accum_cnt, c, v3_mul(imp, -bw * wc));
                }
            }
        }
    }

    if (u_cnt > 0) {
        atomicAdd(&s.sc_accum_xyz[u * 3 + 0], ux);
        atomicAdd(&s.sc_accum_xyz[u * 3 + 1], uy);
        atomicAdd(&s.sc_accum_xyz[u * 3 + 2], uz);
        atomicAdd(&s.sc_accum_cnt[u], u_cnt);
    }
    if (v_cnt > 0) {
        atomicAdd(&s.sc_accum_xyz[v * 3 + 0], vx);
        atomicAdd(&s.sc_accum_xyz[v * 3 + 1], vy);
        atomicAdd(&s.sc_accum_xyz[v * 3 + 2], vz);
        atomicAdd(&s.sc_accum_cnt[v], v_cnt);
    }
}

extern "C" __global__ void sh_apply_self_collision_kernel(
    int num_verts,
    float max_diam,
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
    float max_sc_push = 0.45f * max_diam;
    if (dlen > max_sc_push) {
        delta = v3_mul(delta, max_sc_push / dlen);
        dlen = max_sc_push;
    }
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

__device__ __forceinline__ int find_closest_collider_point_bvh(
    Vec3 p,
    float max_search_dist,
    const int* __restrict__ coll_tris,
    const float* __restrict__ coll_pos,
    const float* __restrict__ bvh_min,
    const float* __restrict__ bvh_max,
    const int* __restrict__ bvh_left,
    const int* __restrict__ bvh_right,
    const int* __restrict__ bvh_tri,
    Vec3* out_q,
    float* out_u, float* out_v, float* out_w,
    float* out_dist_sq
) {
    float best_d2 = max_search_dist * max_search_dist;
    int best_tri = -1;
    Vec3 best_q = p;
    float bu = 1.0f, bv = 0.0f, bw = 0.0f;

    int stack[64];
    int sp = 0;
    if (point_aabb_dist_sq(p, load_v3(bvh_min, 0), load_v3(bvh_max, 0)) <= best_d2) {
        stack[sp++] = 0;
    }

    while (sp > 0) {
        int node = stack[--sp];
        if (point_aabb_dist_sq(p, load_v3(bvh_min, node), load_v3(bvh_max, node)) > best_d2) {
            continue;
        }

        int tri = bvh_tri[node];
        if (tri >= 0) {
            Vec3 a = load_v3(coll_pos, coll_tris[tri * 3 + 0]);
            Vec3 b = load_v3(coll_pos, coll_tris[tri * 3 + 1]);
            Vec3 c = load_v3(coll_pos, coll_tris[tri * 3 + 2]);
            float u, v, w;
            Vec3 q = closest_point_on_triangle(p, a, b, c, &u, &v, &w);
            float d2 = v3_len_sq(v3_sub(p, q));
            if (d2 < best_d2) {
                best_d2 = d2;
                best_tri = tri;
                best_q = q;
                bu = u; bv = v; bw = w;
            }
        } else {
            int lc = bvh_left[node];
            int rc = bvh_right[node];
            float dl = point_aabb_dist_sq(p, load_v3(bvh_min, lc), load_v3(bvh_max, lc));
            float dr = point_aabb_dist_sq(p, load_v3(bvh_min, rc), load_v3(bvh_max, rc));
            if (dl < dr) {
                if (dr <= best_d2 && sp < 63) stack[sp++] = rc;
                if (dl <= best_d2 && sp < 63) stack[sp++] = lc;
            } else {
                if (dl <= best_d2 && sp < 63) stack[sp++] = lc;
                if (dr <= best_d2 && sp < 63) stack[sp++] = rc;
            }
        }
    }

    *out_q = best_q;
    *out_u = bu; *out_v = bv; *out_w = bw;
    *out_dist_sq = best_d2;
    return best_tri;
}

extern "C" __global__ void init_cloth_collider_side_kernel(
    int num_verts,
    float cloth_avg_edge,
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
    int* __restrict__ cloth_side,
    float* __restrict__ rest_clearance
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;

    float avg_e = fmaxf(1e-5f, cloth_avg_edge);
    float init_search = avg_e * 17.0f;
    float fall_rc = avg_e * 65.0f;

    Vec3 p = load_v3(pos, i);
    Vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(
        p, init_search, coll_tris, coll_pos,
        bvh_min, bvh_max, bvh_left, bvh_right, bvh_tri,
        &q, &u, &v, &w, &d2
    );

    if (tri < 0) {
        cloth_side[i] = 1;
        rest_clearance[i] = fall_rc;
        return;
    }

    Vec3 face_n, pseudo_n, smooth_n;
    int adj_tri = -1;
    bool is_open = false;
    eval_surface_feature_normal(
        tri, u, v, w, coll_tris, coll_raw_to_weld, coll_tri_adj, coll_tri_open_mask,
        coll_tri_normals, coll_weld_normals, &face_n, &pseudo_n, &smooth_n, &adj_tri, &is_open
    );

    float d0 = sqrtf(d2);
    float min_rc = 0.13f * avg_e;
    float rc_pad = 0.033f * avg_e;
    bool is_thin_shell = ((coll_tri_open_mask[tri] & 128) != 0);
    if (is_open || is_thin_shell) {
        cloth_side[i] = 1;
        rest_clearance[i] = (d0 > 0.10f * avg_e) ? fmaxf(min_rc, d0 - rc_pad) : fall_rc;
        return;
    }

    float s = v3_dot(v3_sub(p, q), pseudo_n);
    cloth_side[i] = (s >= -0.20f * avg_e) ? 1 : 0;
    rest_clearance[i] = (s > 0.065f * avg_e) ? fmaxf(min_rc, d0 - rc_pad) : fall_rc;
}

extern "C" __global__ void detect_body_contacts_kernel(BodyDetectArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.num_verts) return;

    a.contact_pushed[i] = 0.0f;

    int gid = a.garment_id[i];
    const GpuXpbdGarmentConfig gp = a.garments[gid];
    if (!a.has_collider_bvh || !gp.enable_body_collision || a.inv_mass_eff[i] <= 0.0f) {
        a.contact_active[i] = 0;
        return;
    }

    Vec3 p = load_v3(a.pos, i);
    Vec3 p_prev = load_v3(a.prev_pos, i);
    float tm = a.thick_mult[i];
    float avg_e = fmaxf(1e-5f, gp.avg_edge_length);
    float margin = fmaxf(1e-6f, gp.collision_margin + gp.cloth_thickness * tm);
    float rc_allow = (tm > 1.001f) ? (a.rest_clearance[i] + gp.cloth_thickness * (tm - 1.0f)) : a.rest_clearance[i];
    float eff_margin = fminf(margin, rc_allow);
    float margin_shift = margin - eff_margin;
    float step_move = v3_len(v3_sub(p, p_prev));
    float max_search = eff_margin + fminf(avg_e * 2.7f, fmaxf(avg_e * 1.0f, step_move * 2.0f + avg_e * 0.8f));

    Vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(
        p, max_search, a.coll_tris, a.coll_pos,
        a.bvh_min, a.bvh_max, a.bvh_left, a.bvh_right, a.bvh_tri,
        &q, &u, &v, &w, &d2
    );

    if (tri < 0) {
        a.contact_active[i] = 0;
        return;
    }

    Vec3 face_n, pseudo_n, smooth_n;
    int adj_tri = -1;
    bool is_open = false;
    eval_surface_feature_normal(
        tri, u, v, w, a.coll_tris, a.coll_raw_to_weld, a.coll_tri_adj, a.coll_tri_open_mask,
        a.coll_tri_normals, a.coll_weld_normals, &face_n, &pseudo_n, &smooth_n, &adj_tri, &is_open
    );

    Vec3 dvec = v3_sub(p, q);
    float dist = sqrtf(d2);

    int c0 = a.coll_tris[tri * 3 + 0];
    int c1 = a.coll_tris[tri * 3 + 1];
    int c2 = a.coll_tris[tri * 3 + 2];
    Vec3 v_coll = v3_add(
        v3_mul(load_v3(a.coll_vel, c0), u),
        v3_add(v3_mul(load_v3(a.coll_vel, c1), v), v3_mul(load_v3(a.coll_vel, c2), w))
    );

    int open_mask = a.coll_tri_open_mask[tri];
    bool is_thin_shell = ((open_mask & 128) != 0);

    if (is_open || is_thin_shell) {
        float rim_margin = is_thin_shell ? fminf(eff_margin, fmaxf(0.26f * avg_e, eff_margin * 0.55f)) : eff_margin;
        float rim_shift = margin - rim_margin;
        if (dist < rim_margin * 1.6f) {
            Vec3 a_prev = load_v3(a.coll_pos_prev_sub, c0);
            Vec3 b_prev = load_v3(a.coll_pos_prev_sub, c1);
            Vec3 c_prev = load_v3(a.coll_pos_prev_sub, c2);
            Vec3 q_prev = v3_add(v3_mul(a_prev, u), v3_add(v3_mul(b_prev, v), v3_mul(c_prev, w)));
            Vec3 dvec_prev = v3_sub(p_prev, q_prev);
            float prev_len = v3_len(dvec_prev);

            Vec3 n_rim = (dist > 0.005f * avg_e) ? v3_mul(dvec, 1.0f / dist) : smooth_n;
            if (prev_len > 0.005f * avg_e && v3_dot(n_rim, dvec_prev) < 0.0f) {
                n_rim = v3_mul(dvec_prev, 1.0f / prev_len);
            }
            a.contact_active[i] = 1;
            store_v3(a.contact_point, i, v3_sub(q, v3_mul(n_rim, rim_shift)));
            store_v3(a.contact_normal, i, n_rim);
            store_v3(a.contact_vel, i, v_coll);
        } else {
            a.contact_active[i] = 0;
        }
        return;
    }

    float signed_dist = v3_dot(dvec, pseudo_n);
    if (signed_dist >= 0.0f) {
        if (dist < eff_margin * 1.8f) {
            Vec3 n_out = (dist > 1e-6f) ? v3_mul(dvec, 1.0f / dist) : smooth_n;
            if (v3_dot(n_out, pseudo_n) < 0.1f) {
                n_out = smooth_n;
            }
            a.contact_active[i] = 1;
            store_v3(a.contact_point, i, v3_sub(q, v3_mul(n_out, margin_shift)));
            store_v3(a.contact_normal, i, n_out);
            store_v3(a.contact_vel, i, v_coll);
        } else {
            a.contact_active[i] = 0;
        }
    } else {
        if (a.cloth_side[i] <= 0 || (open_mask & 64) != 0) {
            a.contact_active[i] = 0;
            return;
        }

        Vec3 a_prev = load_v3(a.coll_pos_prev_sub, c0);
        Vec3 b_prev = load_v3(a.coll_pos_prev_sub, c1);
        Vec3 c_prev = load_v3(a.coll_pos_prev_sub, c2);
        Vec3 q_prev = v3_add(v3_mul(a_prev, u), v3_add(v3_mul(b_prev, v), v3_mul(c_prev, w)));
        float s_prev = v3_dot(v3_sub(p_prev, q_prev), pseudo_n);

        if (s_prev >= -0.40f * avg_e) {
            a.contact_active[i] = 1;
            store_v3(a.contact_point, i, v3_sub(q, v3_mul(smooth_n, margin_shift)));
            store_v3(a.contact_normal, i, smooth_n);
            store_v3(a.contact_vel, i, v_coll);
        } else {
            Vec3 p_safe = v3_add(p_prev, v3_mul(v_coll, a.dt));
            Vec3 back_dir = v3_sub(p_safe, p);
            float b_len = v3_len(back_dir);
            if (b_len > 1e-6f) {
                Vec3 n_retreat = v3_mul(back_dir, 1.0f / b_len);
                a.contact_active[i] = 1;
                store_v3(a.contact_point, i, v3_sub(p_safe, v3_mul(n_retreat, margin)));
                store_v3(a.contact_normal, i, n_retreat);
                store_v3(a.contact_vel, i, v_coll);
            } else {
                a.contact_active[i] = 0;
            }
        }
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

    if (gp.enable_body_collision && a.contact_active[i]) {
        Vec3 qc = load_v3(a.contact_point, i);
        Vec3 nc = load_v3(a.contact_normal, i);
        float dist_n = v3_dot(v3_sub(p, qc), nc);

        if (dist_n < margin) {
            float pen = fminf(a.max_push_iter, margin - dist_n);
            p = v3_add(p, v3_mul(nc, pen));
            a.contact_pushed[i] += pen;

            float v_bfric = gp.body_friction * fm;
            if (v_bfric > 0.0f) {
                Vec3 vc = load_v3(a.contact_vel, i);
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

        if (pushed > 0.0f && gp.enable_body_collision && a.contact_active[i]) {
            Vec3 nc = load_v3(a.contact_normal, i);
            Vec3 vc = load_v3(a.contact_vel, i);
            Vec3 v_rel = v3_sub(v, vc);
            Vec3 vp_rel = v3_sub(vp, vc);

            float vn = v3_dot(v_rel, nc);
            float vn_allowed = fmaxf(0.0f, v3_dot(vp_rel, nc));
            if (vn > vn_allowed) {
                v_rel = v3_sub(v_rel, v3_mul(nc, vn - vn_allowed));
            } else if (vn < 0.0f) {
                v_rel = v3_sub(v_rel, v3_mul(nc, vn));
            }

            float eff_bfric = gp.body_friction * fm;
            if (eff_bfric > 1e-5f && vn_allowed <= 1e-4f) {
                Vec3 v_tan = v3_sub(v_rel, v3_mul(nc, v3_dot(v_rel, nc)));
                float v_tan_len = v3_len(v_tan);
                float v_stick = eff_bfric * g_mag * a.dt * 3.0f + 0.40f * avg_e;
                if (v_tan_len < v_stick) {
                    v_rel = v3_sub(v_rel, v_tan);
                }
            }
            v = v3_add(vc, v_rel);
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
