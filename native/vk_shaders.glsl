// SPDX-License-Identifier: GPL-2.0-or-later
// Universal Vulkan 1.1+ / MoltenVK / SPIRV-Cross Compute Shaders (GLSL 450)
// Mirrors native/kernels.cu physics 1-to-1 while respecting std430 scalar layout,
// 31-buffer Metal argument-table limits, <=256 workgroup size, and deadlock-free BVH refit.

const int GPUXPBD_SH_TABLE_SIZE = 262144;
const int GPUXPBD_SH_TABLE_MASK = 262143;
const int GPUXPBD_SH_MAX_CELL_TRIS = 256;
const float GPUXPBD_FP_SCALE = 1048576.0;
const float GPUXPBD_INV_FP_SCALE = 1.0 / 1048576.0;

// 34 scalar 4-byte fields (136 bytes) — 100% identical binary layout to C++ GpuXpbdGarmentConfig
struct GarmentConfig {
    float stretch_compliance;
    float bend_compliance;
    float sew_compliance;
    float pin_compliance;
    float shrink_factor;
    float sew_rest_scale;
    float sor_omega;
    int hard_pin_mode;

    int enable_tether;
    float tether_max_scale;
    float tether_stiffness;
    float avg_edge_length;

    float gravity_x;
    float gravity_y;
    float gravity_z;
    float damping;
    float max_speed;
    float sleep_threshold;
    int enable_wind;
    float wind_vel_x;
    float wind_vel_y;
    float wind_vel_z;
    float air_drag;
    float air_lift;

    int enable_self_collision;
    int collide_other_garments;
    float cloth_thickness;
    float self_friction;

    int enable_body_collision;
    float collision_margin;
    float body_friction;
    int enable_ground;
    float ground_z;
    float ground_friction;
};

vec3 v3_normalize_safe(vec3 a, vec3 fallback) {
    float l2 = dot(a, a);
    return (l2 > 1e-18) ? (a * inversesqrt(l2)) : fallback;
}

int spatial_hash_coord(int ix, int iy, int iz, int table_mask) {
    uint h = (uint(ix) * 92837111u) ^ (uint(iy) * 689287499u) ^ (uint(iz) * 283923481u);
    return int(h & uint(table_mask));
}

float point_aabb_dist_sq(vec3 p, vec3 mn, vec3 mx) {
    vec3 d = max(vec3(0.0), max(mn - p, p - mx));
    return dot(d, d);
}

vec3 closest_point_on_triangle(vec3 p, vec3 a, vec3 b, vec3 c, out float out_u, out float out_v, out float out_w) {
    vec3 ab = b - a;
    vec3 ac = c - a;
    vec3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        out_u = 1.0; out_v = 0.0; out_w = 0.0;
        return a;
    }

    vec3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        out_u = 0.0; out_v = 1.0; out_w = 0.0;
        return b;
    }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / (d1 - d3);
        out_u = 1.0 - v; out_v = v; out_w = 0.0;
        return a + ab * v;
    }

    vec3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        out_u = 0.0; out_v = 0.0; out_w = 1.0;
        return c;
    }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / (d2 - d6);
        out_u = 1.0 - w; out_v = 0.0; out_w = w;
        return a + ac * w;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        out_u = 0.0; out_v = 1.0 - w; out_w = w;
        return b + (c - b) * w;
    }

    float denom = 1.0 / (va + vb + vc + 1e-20);
    float v = vb * denom;
    float w = vc * denom;
    float u = 1.0 - v - w;
    out_u = u; out_v = v; out_w = w;
    return a + ab * v + ac * w;
}

bool eval_dihedral_hinge(
    vec3 p0, vec3 p1, vec3 p2, vec3 p3,
    float theta0, float h_hinge,
    out float out_C,
    out vec3 out_g0, out vec3 out_g1, out vec3 out_g2, out vec3 out_g3
) {
    out_C = 0.0;
    out_g0 = vec3(0.0); out_g1 = vec3(0.0); out_g2 = vec3(0.0); out_g3 = vec3(0.0);

    vec3 e = p1 - p0;
    float elen2 = dot(e, e);
    if (elen2 < 1e-14) return false;
    float inv_elen = inversesqrt(elen2);
    float elen = elen2 * inv_elen;
    vec3 ehat = e * inv_elen;

    vec3 d2 = p2 - p0;
    vec3 d3 = p3 - p0;

    vec3 raw_n1 = cross(e, d2);
    vec3 raw_n2 = cross(d3, e);
    float a1 = length(raw_n1);
    float a2 = length(raw_n2);
    float min_area = 0.05 * elen * h_hinge;
    if (a1 < min_area || a2 < min_area || a1 < 1e-12 || a2 < 1e-12) return false;

    vec3 n1 = raw_n1 / a1;
    vec3 n2 = raw_n2 / a2;

    float sin_t = dot(cross(n1, n2), ehat);
    float cos_t = clamp(dot(n1, n2), -1.0, 1.0);
    float theta = atan(sin_t, cos_t);

    float dtheta = theta - theta0;
    if (dtheta > 3.14159265) dtheta -= 6.28318530;
    else if (dtheta < -3.14159265) dtheta += 6.28318530;

    float abs_dt = abs(dtheta);
    float elen_taper = clamp((elen - 0.35 * h_hinge) / max(1e-6, 0.45 * h_hinge), 0.0, 1.0);
    float taper = clamp((3.10 - abs_dt) * 2.0, 0.0, 1.0) * elen_taper;
    if (taper <= 1e-5) return false;

    out_C = h_hinge * dtheta * taper;

    float inv_elen2 = inv_elen * inv_elen;
    float s2 = clamp(dot(d2, e) * inv_elen2, -1.0, 2.0);
    float s3 = clamp(dot(d3, e) * inv_elen2, -1.0, 2.0);

    float k2 = min(3.0, (h_hinge * elen) / a1);
    float k3 = min(3.0, (h_hinge * elen) / a2);

    vec3 g2 = n1 * (-k2);
    vec3 g3 = n2 * (-k3);
    vec3 g1 = g2 * (-s2) - g3 * s3;
    vec3 g0 = -g1 - (g2 + g3);

    out_g0 = g0;
    out_g1 = g1;
    out_g2 = g2;
    out_g3 = g3;
    return true;
}

// ===========================================================================
// 1. Gather Skinned Pins
// ===========================================================================
#ifdef KERNEL_GATHER_PINS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_sim_verts; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_to_render_rep[]; };
layout(std430, binding = 1) readonly buffer B1 { float render_pin_curr[]; };
layout(std430, binding = 2) buffer B2 { float sim_pin_curr[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_sim_verts) return;
    int r = sim_to_render_rep[i] * 3;
    int o = i * 3;
    sim_pin_curr[o + 0] = render_pin_curr[r + 0];
    sim_pin_curr[o + 1] = render_pin_curr[r + 1];
    sim_pin_curr[o + 2] = render_pin_curr[r + 2];
}
#endif

// ===========================================================================
// 2. Collider Interpolation
// ===========================================================================
#ifdef KERNEL_INTERP_COLLIDER
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_coll_verts;
    int num_weld_coll_verts;
    float alpha_prev;
    float alpha;
    float inv_frame_dt;
} pc;
layout(std430, binding = 0) readonly buffer B0 { float coll_prev[]; };
layout(std430, binding = 1) readonly buffer B1 { float coll_curr[]; };
layout(std430, binding = 2) buffer B2 { float coll_pos_prev_sub[]; };
layout(std430, binding = 3) buffer B3 { float coll_pos[]; };
layout(std430, binding = 4) buffer B4 { float coll_vel[]; };
layout(std430, binding = 5) buffer B5 { int coll_weld_norm_accum[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < pc.num_weld_coll_verts) {
        int wo = i * 3;
        coll_weld_norm_accum[wo + 0] = 0;
        coll_weld_norm_accum[wo + 1] = 0;
        coll_weld_norm_accum[wo + 2] = 0;
    }
    if (i >= pc.num_coll_verts) return;
    int o = i * 3;
    vec3 p0 = vec3(coll_prev[o + 0], coll_prev[o + 1], coll_prev[o + 2]);
    vec3 p1 = vec3(coll_curr[o + 0], coll_curr[o + 1], coll_curr[o + 2]);
    vec3 pp = mix(p0, p1, pc.alpha_prev);
    vec3 pq = mix(p0, p1, pc.alpha);
    vec3 vc = (p1 - p0) * pc.inv_frame_dt;
    coll_pos_prev_sub[o + 0] = pp.x; coll_pos_prev_sub[o + 1] = pp.y; coll_pos_prev_sub[o + 2] = pp.z;
    coll_pos[o + 0] = pq.x; coll_pos[o + 1] = pq.y; coll_pos[o + 2] = pq.z;
    coll_vel[o + 0] = vc.x; coll_vel[o + 1] = vc.y; coll_vel[o + 2] = vc.z;
}
#endif

// ===========================================================================
// 3. Build Collider BVH Leaves & Angle-Weighted Pseudonormals
// ===========================================================================
#ifdef KERNEL_BUILD_COLL_LEAVES
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_coll_tris;
    float aabb_pad;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int coll_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { int coll_raw_to_weld[]; };
layout(std430, binding = 2) readonly buffer B2 { float coll_pos[]; };
layout(std430, binding = 3) readonly buffer B3 { int tri_to_leaf_node[]; };
layout(std430, binding = 4) buffer B4 { float coll_tri_normals[]; };
layout(std430, binding = 5) buffer B5 { int coll_weld_norm_accum[]; };
layout(std430, binding = 6) buffer B6 { float bvh_min[]; };
layout(std430, binding = 7) buffer B7 { float bvh_max[]; };

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= pc.num_coll_tris) return;

    int i0 = coll_tris[t * 3 + 0];
    int i1 = coll_tris[t * 3 + 1];
    int i2 = coll_tris[t * 3 + 2];

    vec3 a = vec3(coll_pos[i0 * 3 + 0], coll_pos[i0 * 3 + 1], coll_pos[i0 * 3 + 2]);
    vec3 b = vec3(coll_pos[i1 * 3 + 0], coll_pos[i1 * 3 + 1], coll_pos[i1 * 3 + 2]);
    vec3 c = vec3(coll_pos[i2 * 3 + 0], coll_pos[i2 * 3 + 1], coll_pos[i2 * 3 + 2]);

    vec3 ab = b - a;
    vec3 ac = c - a;
    vec3 bc = c - b;

    vec3 nf = v3_normalize_safe(cross(ab, ac), vec3(0.0, 0.0, 1.0));
    coll_tri_normals[t * 3 + 0] = nf.x;
    coll_tri_normals[t * 3 + 1] = nf.y;
    coll_tri_normals[t * 3 + 2] = nf.z;

    vec3 u_ab = v3_normalize_safe(ab, vec3(1.0, 0.0, 0.0));
    vec3 u_ac = v3_normalize_safe(ac, vec3(0.0, 1.0, 0.0));
    vec3 u_bc = v3_normalize_safe(bc, vec3(0.0, 0.0, 1.0));

    float ang_a = acos(clamp(dot(u_ab, u_ac), -1.0, 1.0));
    float ang_b = acos(clamp(-dot(u_ab, u_bc), -1.0, 1.0));
    float ang_c = max(0.0, 3.14159265 - ang_a - ang_b);

    int w_ids[3] = int[3](coll_raw_to_weld[i0], coll_raw_to_weld[i1], coll_raw_to_weld[i2]);
    float angs[3] = float[3](ang_a, ang_b, ang_c);
    for (int k = 0; k < 3; ++k) {
        int base = w_ids[k] * 3;
        float s = angs[k] * GPUXPBD_FP_SCALE;
        atomicAdd(coll_weld_norm_accum[base + 0], int(roundEven(nf.x * s)));
        atomicAdd(coll_weld_norm_accum[base + 1], int(roundEven(nf.y * s)));
        atomicAdd(coll_weld_norm_accum[base + 2], int(roundEven(nf.z * s)));
    }

    vec3 pad = vec3(pc.aabb_pad);
    vec3 bmin = min(a, min(b, c)) - pad;
    vec3 bmax = max(a, max(b, c)) + pad;
    int leaf = tri_to_leaf_node[t] * 3;
    bvh_min[leaf + 0] = bmin.x; bvh_min[leaf + 1] = bmin.y; bvh_min[leaf + 2] = bmin.z;
    bvh_max[leaf + 0] = bmax.x; bvh_max[leaf + 1] = bmax.y; bvh_max[leaf + 2] = bmax.z;
}
#endif

// ===========================================================================
// 4. Normalize Collider Weld Normals
// ===========================================================================
#ifdef KERNEL_NORM_COLL
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_weld_coll_verts; } pc;
layout(std430, binding = 0) readonly buffer B0 { int coll_weld_norm_accum[]; };
layout(std430, binding = 1) buffer B1 { float coll_weld_normals[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_weld_coll_verts) return;
    int o = i * 3;
    vec3 n = vec3(
        float(coll_weld_norm_accum[o + 0]) * GPUXPBD_INV_FP_SCALE,
        float(coll_weld_norm_accum[o + 1]) * GPUXPBD_INV_FP_SCALE,
        float(coll_weld_norm_accum[o + 2]) * GPUXPBD_INV_FP_SCALE
    );
    vec3 u = v3_normalize_safe(n, vec3(0.0, 0.0, 1.0));
    coll_weld_normals[o + 0] = u.x;
    coll_weld_normals[o + 1] = u.y;
    coll_weld_normals[o + 2] = u.z;
}
#endif

// ===========================================================================
// 5. Deadlock-Free Level-by-Level BVH Internal Node Refit
// ===========================================================================
#ifdef KERNEL_REFIT_BVH_LEVEL
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int offset;
    int count;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int bvh_internal_nodes[]; };
layout(std430, binding = 1) readonly buffer B1 { int bvh_left[]; };
layout(std430, binding = 2) readonly buffer B2 { int bvh_right[]; };
layout(std430, binding = 3) buffer B3 { float bvh_min[]; };
layout(std430, binding = 4) buffer B4 { float bvh_max[]; };

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;
    int curr = bvh_internal_nodes[pc.offset + k];
    int lc = bvh_left[curr] * 3;
    int rc = bvh_right[curr] * 3;
    int co = curr * 3;
    bvh_min[co + 0] = min(bvh_min[lc + 0], bvh_min[rc + 0]);
    bvh_min[co + 1] = min(bvh_min[lc + 1], bvh_min[rc + 1]);
    bvh_min[co + 2] = min(bvh_min[lc + 2], bvh_min[rc + 2]);
    bvh_max[co + 0] = max(bvh_max[lc + 0], bvh_max[rc + 0]);
    bvh_max[co + 1] = max(bvh_max[lc + 1], bvh_max[rc + 1]);
    bvh_max[co + 2] = max(bvh_max[lc + 2], bvh_max[rc + 2]);
}
#endif

// ===========================================================================
// Shared BVH Surface Feature Helper (used by INIT_CLOTH_SIDE & DETECT_CONTACTS)
// ===========================================================================
#if defined(KERNEL_INIT_CLOTH_SIDE) || defined(KERNEL_DETECT_CONTACTS)
#ifdef KERNEL_INIT_CLOTH_SIDE
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float cloth_avg_edge;
} pc;
layout(std430, binding = 0) readonly buffer B0 { float pos[]; };
layout(std430, binding = 1) readonly buffer B_CT { int coll_tris[]; };
layout(std430, binding = 2) readonly buffer B_RW { int coll_raw_to_weld[]; };
layout(std430, binding = 3) readonly buffer B_TA { int coll_tri_adj[]; };
layout(std430, binding = 4) readonly buffer B_OM { int coll_tri_open_mask[]; };
layout(std430, binding = 5) readonly buffer B_CP { float coll_pos[]; };
layout(std430, binding = 6) readonly buffer B_TN { float coll_tri_normals[]; };
layout(std430, binding = 7) readonly buffer B_WN { float coll_weld_normals[]; };
layout(std430, binding = 8) readonly buffer B_MN { float bvh_min[]; };
layout(std430, binding = 9) readonly buffer B_MX { float bvh_max[]; };
layout(std430, binding = 10) readonly buffer B_BL { int bvh_left[]; };
layout(std430, binding = 11) readonly buffer B_BR { int bvh_right[]; };
layout(std430, binding = 12) readonly buffer B_BT { int bvh_tri[]; };
layout(std430, binding = 13) buffer B13 { int cloth_side[]; };
layout(std430, binding = 14) buffer B14 { float rest_clearance[]; };
#else
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    int has_collider_bvh;
    float dt;
    float cloth_avg_edge;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass_eff[]; };
layout(std430, binding = 3) readonly buffer B3 { float thick_mult[]; };
layout(std430, binding = 4) readonly buffer B4 { float pos[]; };
layout(std430, binding = 5) readonly buffer B5 { float prev_pos[]; };
layout(std430, binding = 6) readonly buffer B6 { int cloth_side[]; };
layout(std430, binding = 7) readonly buffer B7 { float rest_clearance[]; };
layout(std430, binding = 8) readonly buffer B_CT { int coll_tris[]; };
layout(std430, binding = 9) readonly buffer B_RW { int coll_raw_to_weld[]; };
layout(std430, binding = 10) readonly buffer B_TA { int coll_tri_adj[]; };
layout(std430, binding = 11) readonly buffer B_OM { int coll_tri_open_mask[]; };
layout(std430, binding = 12) readonly buffer B12 { float coll_pos_prev_sub[]; };
layout(std430, binding = 13) readonly buffer B_CP { float coll_pos[]; };
layout(std430, binding = 14) readonly buffer B14 { float coll_vel[]; };
layout(std430, binding = 15) readonly buffer B_TN { float coll_tri_normals[]; };
layout(std430, binding = 16) readonly buffer B_WN { float coll_weld_normals[]; };
layout(std430, binding = 17) readonly buffer B_MN { float bvh_min[]; };
layout(std430, binding = 18) readonly buffer B_MX { float bvh_max[]; };
layout(std430, binding = 19) readonly buffer B_BL { int bvh_left[]; };
layout(std430, binding = 20) readonly buffer B_BR { int bvh_right[]; };
layout(std430, binding = 21) readonly buffer B_BT { int bvh_tri[]; };
layout(std430, binding = 22) buffer B22 { int contact_active[]; };
layout(std430, binding = 23) buffer B23 { float contact_point[]; };
layout(std430, binding = 24) buffer B24 { float contact_normal[]; };
layout(std430, binding = 25) buffer B25 { float contact_vel[]; };
layout(std430, binding = 26) buffer B26 { float contact_pushed[]; };
#endif

vec3 load_coll_pos(int idx) { int o = idx * 3; return vec3(coll_pos[o], coll_pos[o + 1], coll_pos[o + 2]); }
vec3 load_bvh_min(int idx) { int o = idx * 3; return vec3(bvh_min[o], bvh_min[o + 1], bvh_min[o + 2]); }
vec3 load_bvh_max(int idx) { int o = idx * 3; return vec3(bvh_max[o], bvh_max[o + 1], bvh_max[o + 2]); }
vec3 load_tri_n(int idx) { int o = idx * 3; return vec3(coll_tri_normals[o], coll_tri_normals[o + 1], coll_tri_normals[o + 2]); }
vec3 load_weld_n(int idx) { int o = idx * 3; return vec3(coll_weld_normals[o], coll_weld_normals[o + 1], coll_weld_normals[o + 2]); }

void eval_surface_feature_normal(
    int tri, float u, float v, float w,
    out vec3 out_face_n, out vec3 out_pseudo_n, out vec3 out_smooth_n,
    out int out_adj_tri, out bool out_is_open
) {
    vec3 nf = load_tri_n(tri);
    out_face_n = nf;
    out_adj_tri = -1;

    int c0 = coll_tris[tri * 3 + 0];
    int c1 = coll_tris[tri * 3 + 1];
    int c2 = coll_tris[tri * 3 + 2];

    vec3 nw0 = load_weld_n(coll_raw_to_weld[c0]);
    vec3 nw1 = load_weld_n(coll_raw_to_weld[c1]);
    vec3 nw2 = load_weld_n(coll_raw_to_weld[c2]);

    vec3 ns = v3_normalize_safe(nw0 * u + nw1 * v + nw2 * w, nf);
    if (dot(ns, nf) < 0.0) ns = nf;
    out_smooth_n = ns;

    int open_mask = coll_tri_open_mask[tri];
    const float eps = 1e-4;

    if (u >= 1.0 - eps) {
        out_is_open = ((open_mask & 8) != 0);
        out_pseudo_n = nw0;
        out_adj_tri = -2;
        return;
    }
    if (v >= 1.0 - eps) {
        out_is_open = ((open_mask & 16) != 0);
        out_pseudo_n = nw1;
        out_adj_tri = -2;
        return;
    }
    if (w >= 1.0 - eps) {
        out_is_open = ((open_mask & 32) != 0);
        out_pseudo_n = nw2;
        out_adj_tri = -2;
        return;
    }
    if (w <= eps) {
        int adj = coll_tri_adj[tri * 3 + 0];
        out_is_open = ((open_mask & 1) != 0) || (adj < 0);
        out_adj_tri = adj;
        out_pseudo_n = (adj >= 0) ? v3_normalize_safe(nf + load_tri_n(adj), nf) : nf;
        return;
    }
    if (u <= eps) {
        int adj = coll_tri_adj[tri * 3 + 1];
        out_is_open = ((open_mask & 2) != 0) || (adj < 0);
        out_adj_tri = adj;
        out_pseudo_n = (adj >= 0) ? v3_normalize_safe(nf + load_tri_n(adj), nf) : nf;
        return;
    }
    if (v <= eps) {
        int adj = coll_tri_adj[tri * 3 + 2];
        out_is_open = ((open_mask & 4) != 0) || (adj < 0);
        out_adj_tri = adj;
        out_pseudo_n = (adj >= 0) ? v3_normalize_safe(nf + load_tri_n(adj), nf) : nf;
        return;
    }

    out_is_open = false;
    out_pseudo_n = nf;
}

int find_closest_collider_point_bvh(
    vec3 p, float max_search_dist,
    out vec3 out_q, out float out_u, out float out_v, out float out_w, out float out_dist_sq
) {
    float best_d2 = max_search_dist * max_search_dist;
    int best_tri = -1;
    vec3 best_q = p;
    float bu = 1.0, bv = 0.0, bw = 0.0;

    int stack[64];
    int sp = 0;
    if (point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0)) <= best_d2) {
        stack[sp++] = 0;
    }

    while (sp > 0) {
        int node = stack[--sp];
        if (point_aabb_dist_sq(p, load_bvh_min(node), load_bvh_max(node)) > best_d2) {
            continue;
        }
        int tri = bvh_tri[node];
        if (tri >= 0) {
            vec3 a = load_coll_pos(coll_tris[tri * 3 + 0]);
            vec3 b = load_coll_pos(coll_tris[tri * 3 + 1]);
            vec3 c = load_coll_pos(coll_tris[tri * 3 + 2]);
            float u, v, w;
            vec3 q = closest_point_on_triangle(p, a, b, c, u, v, w);
            vec3 dv = p - q;
            float d2 = dot(dv, dv);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_tri = tri;
                best_q = q;
                bu = u; bv = v; bw = w;
            }
        } else {
            int lc = bvh_left[node];
            int rc = bvh_right[node];
            float dl = point_aabb_dist_sq(p, load_bvh_min(lc), load_bvh_max(lc));
            float dr = point_aabb_dist_sq(p, load_bvh_min(rc), load_bvh_max(rc));
            if (dl < dr) {
                if (dr <= best_d2 && sp < 63) stack[sp++] = rc;
                if (dl <= best_d2 && sp < 63) stack[sp++] = lc;
            } else {
                if (dl <= best_d2 && sp < 63) stack[sp++] = lc;
                if (dr <= best_d2 && sp < 63) stack[sp++] = rc;
            }
        }
    }

    out_q = best_q;
    out_u = bu; out_v = bv; out_w = bw;
    out_dist_sq = best_d2;
    return best_tri;
}
#endif

// ===========================================================================
// 6. Initialize Cloth Side & Rest Clearance
// ===========================================================================
#ifdef KERNEL_INIT_CLOTH_SIDE
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    float avg_e = max(1e-5, pc.cloth_avg_edge);
    float init_search = avg_e * 17.0;
    float fall_rc = avg_e * 65.0;

    vec3 p = vec3(pos[i * 3 + 0], pos[i * 3 + 1], pos[i * 3 + 2]);
    vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(p, init_search, q, u, v, w, d2);
    if (tri < 0) {
        cloth_side[i] = 1;
        rest_clearance[i] = fall_rc;
        return;
    }

    vec3 face_n, pseudo_n, smooth_n;
    int adj_tri;
    bool is_open;
    eval_surface_feature_normal(tri, u, v, w, face_n, pseudo_n, smooth_n, adj_tri, is_open);

    float d0 = sqrt(d2);
    float min_rc = 0.13 * avg_e;
    float rc_pad = 0.033 * avg_e;
    bool is_thin_shell = ((coll_tri_open_mask[tri] & 128) != 0);
    if (is_open || is_thin_shell) {
        cloth_side[i] = 1;
        rest_clearance[i] = (d0 > 0.10 * avg_e) ? max(min_rc, d0 - rc_pad) : fall_rc;
        return;
    }

    float s = dot(p - q, pseudo_n);
    cloth_side[i] = (s >= -0.20 * avg_e) ? 1 : 0;
    rest_clearance[i] = (s > 0.065 * avg_e) ? max(min_rc, d0 - rc_pad) : fall_rc;
}
#endif

// ===========================================================================
// 7. Detect Body Contacts
// ===========================================================================
#ifdef KERNEL_DETECT_CONTACTS
void store_contact(int i, vec3 cp, vec3 cn, vec3 cv) {
    int o = i * 3;
    contact_active[i] = 1;
    contact_point[o + 0] = cp.x; contact_point[o + 1] = cp.y; contact_point[o + 2] = cp.z;
    contact_normal[o + 0] = cn.x; contact_normal[o + 1] = cn.y; contact_normal[o + 2] = cn.z;
    contact_vel[o + 0] = cv.x; contact_vel[o + 1] = cv.y; contact_vel[o + 2] = cv.z;
}

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    contact_pushed[i] = 0.0;
    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    if (pc.has_collider_bvh == 0 || gp.enable_body_collision == 0 || inv_mass_eff[i] <= 0.0) {
        contact_active[i] = 0;
        return;
    }

    int po = i * 3;
    vec3 p = vec3(pos[po + 0], pos[po + 1], pos[po + 2]);
    vec3 p_prev = vec3(prev_pos[po + 0], prev_pos[po + 1], prev_pos[po + 2]);
    float tm = thick_mult[i];
    float avg_e = max(1e-5, gp.avg_edge_length);
    float margin = max(1e-6, gp.collision_margin + gp.cloth_thickness * tm);
    float rc_allow = (tm > 1.001) ? (rest_clearance[i] + gp.cloth_thickness * (tm - 1.0)) : rest_clearance[i];
    float eff_margin = min(margin, rc_allow);
    float margin_shift = margin - eff_margin;
    float step_move = length(p - p_prev);
    float max_search = eff_margin + min(avg_e * 2.7, max(avg_e * 1.0, step_move * 2.0 + avg_e * 0.8));

    vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(p, max_search, q, u, v, w, d2);
    if (tri < 0) {
        contact_active[i] = 0;
        return;
    }

    vec3 face_n, pseudo_n, smooth_n;
    int adj_tri;
    bool is_open;
    eval_surface_feature_normal(tri, u, v, w, face_n, pseudo_n, smooth_n, adj_tri, is_open);

    vec3 dvec = p - q;
    float dist = sqrt(d2);

    int c0 = coll_tris[tri * 3 + 0];
    int c1 = coll_tris[tri * 3 + 1];
    int c2 = coll_tris[tri * 3 + 2];
    vec3 v_coll = vec3(coll_vel[c0 * 3 + 0], coll_vel[c0 * 3 + 1], coll_vel[c0 * 3 + 2]) * u +
                  vec3(coll_vel[c1 * 3 + 0], coll_vel[c1 * 3 + 1], coll_vel[c1 * 3 + 2]) * v +
                  vec3(coll_vel[c2 * 3 + 0], coll_vel[c2 * 3 + 1], coll_vel[c2 * 3 + 2]) * w;

    int open_mask = coll_tri_open_mask[tri];
    bool is_thin_shell = ((open_mask & 128) != 0);

    if (is_open || is_thin_shell) {
        float rim_margin = is_thin_shell ? min(eff_margin, max(0.26 * avg_e, eff_margin * 0.55)) : eff_margin;
        float rim_shift = margin - rim_margin;
        if (dist < rim_margin * 1.6) {
            vec3 a_prev = vec3(coll_pos_prev_sub[c0 * 3 + 0], coll_pos_prev_sub[c0 * 3 + 1], coll_pos_prev_sub[c0 * 3 + 2]);
            vec3 b_prev = vec3(coll_pos_prev_sub[c1 * 3 + 0], coll_pos_prev_sub[c1 * 3 + 1], coll_pos_prev_sub[c1 * 3 + 2]);
            vec3 c_prev = vec3(coll_pos_prev_sub[c2 * 3 + 0], coll_pos_prev_sub[c2 * 3 + 1], coll_pos_prev_sub[c2 * 3 + 2]);
            vec3 q_prev = a_prev * u + b_prev * v + c_prev * w;
            vec3 dvec_prev = p_prev - q_prev;
            float prev_len = length(dvec_prev);

            vec3 n_rim = (dist > 0.005 * avg_e) ? (dvec / dist) : smooth_n;
            if (prev_len > 0.005 * avg_e && dot(n_rim, dvec_prev) < 0.0) {
                n_rim = dvec_prev / prev_len;
            }
            store_contact(i, q - n_rim * rim_shift, n_rim, v_coll);
        } else {
            contact_active[i] = 0;
        }
        return;
    }

    float signed_dist = dot(dvec, pseudo_n);
    if (signed_dist >= 0.0) {
        if (dist < eff_margin * 1.8) {
            vec3 n_out = (dist > 1e-6) ? (dvec / dist) : smooth_n;
            if (dot(n_out, pseudo_n) < 0.1) n_out = smooth_n;
            store_contact(i, q - n_out * margin_shift, n_out, v_coll);
        } else {
            contact_active[i] = 0;
        }
    } else {
        if (cloth_side[i] <= 0 || (open_mask & 64) != 0) {
            contact_active[i] = 0;
            return;
        }
        vec3 a_prev = vec3(coll_pos_prev_sub[c0 * 3 + 0], coll_pos_prev_sub[c0 * 3 + 1], coll_pos_prev_sub[c0 * 3 + 2]);
        vec3 b_prev = vec3(coll_pos_prev_sub[c1 * 3 + 0], coll_pos_prev_sub[c1 * 3 + 1], coll_pos_prev_sub[c1 * 3 + 2]);
        vec3 c_prev = vec3(coll_pos_prev_sub[c2 * 3 + 0], coll_pos_prev_sub[c2 * 3 + 1], coll_pos_prev_sub[c2 * 3 + 2]);
        vec3 q_prev = a_prev * u + b_prev * v + c_prev * w;
        float s_prev = dot(p_prev - q_prev, pseudo_n);

        if (s_prev >= -0.40 * avg_e) {
            store_contact(i, q - smooth_n * margin_shift, smooth_n, v_coll);
        } else {
            vec3 p_safe = p_prev + v_coll * pc.dt;
            vec3 back_dir = p_safe - p;
            float b_len = length(back_dir);
            if (b_len > 1e-6) {
                vec3 n_retreat = back_dir / b_len;
                store_contact(i, p_safe - n_retreat * margin, n_retreat, v_coll);
            } else {
                contact_active[i] = 0;
            }
        }
    }
}
#endif

// ===========================================================================
// 8. Per-Garment Aerodynamics (Fixed-Point int32 Atomic Accumulation)
// ===========================================================================
#ifdef KERNEL_AERODYNAMICS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_tris; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { int garment_id[]; };
layout(std430, binding = 2) readonly buffer B2 { GarmentConfig garments[]; };
layout(std430, binding = 3) readonly buffer B3 { float pos[]; };
layout(std430, binding = 4) readonly buffer B4 { float vel[]; };
layout(std430, binding = 5) buffer B5 { int ext_force_fp[]; };

void add_force_fp(int vid, vec3 f) {
    int o = vid * 3;
    atomicAdd(ext_force_fp[o + 0], int(roundEven(f.x * GPUXPBD_FP_SCALE)));
    atomicAdd(ext_force_fp[o + 1], int(roundEven(f.y * GPUXPBD_FP_SCALE)));
    atomicAdd(ext_force_fp[o + 2], int(roundEven(f.z * GPUXPBD_FP_SCALE)));
}

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= pc.num_tris) return;

    int i0 = sim_tris[t * 3 + 0];
    int gid = garment_id[i0];
    GarmentConfig gp = garments[gid];
    if (gp.enable_wind == 0) return;

    int i1 = sim_tris[t * 3 + 1];
    int i2 = sim_tris[t * 3 + 2];

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 p2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);

    vec3 cross_e = cross(p1 - p0, p2 - p0);
    float double_area = length(cross_e);
    if (double_area < 1e-10) return;

    vec3 n = cross_e / double_area;
    float area = 0.5 * double_area;

    vec3 v0 = vec3(vel[i0 * 3 + 0], vel[i0 * 3 + 1], vel[i0 * 3 + 2]);
    vec3 v1 = vec3(vel[i1 * 3 + 0], vel[i1 * 3 + 1], vel[i1 * 3 + 2]);
    vec3 v2 = vec3(vel[i2 * 3 + 0], vel[i2 * 3 + 1], vel[i2 * 3 + 2]);
    vec3 v_tri = (v0 + v1 + v2) * (1.0 / 3.0);
    vec3 v_wind = vec3(gp.wind_vel_x, gp.wind_vel_y, gp.wind_vel_z);
    vec3 v_rel = v_wind - v_tri;
    float v_speed = length(v_rel);
    if (v_speed < 1e-5) return;

    float vn = dot(v_rel, n);
    vec3 f_normal = n * (gp.air_drag * area * v_speed * vn);
    vec3 v_tan = v_rel - n * vn;
    vec3 f_lift = v_tan * (gp.air_lift * area * v_speed * abs(vn));

    vec3 f_third = (f_normal + f_lift) * (1.0 / 3.0);
    add_force_fp(i0, f_third);
    add_force_fp(i1, f_third);
    add_force_fp(i2, f_third);
}
#endif

// ===========================================================================
// 9. Semi-Implicit Prediction
// ===========================================================================
#ifdef KERNEL_PREDICT
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float dt;
    float alpha;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass[]; };
layout(std430, binding = 3) readonly buffer B3 { float pin_weight[]; };
layout(std430, binding = 4) readonly buffer B4 { float pin_prev[]; };
layout(std430, binding = 5) readonly buffer B5 { float pin_curr[]; };
layout(std430, binding = 6) buffer B6 { int ext_force_fp[]; };
layout(std430, binding = 7) buffer B7 { float pos[]; };
layout(std430, binding = 8) buffer B8 { float prev_pos[]; };
layout(std430, binding = 9) buffer B9 { float vel[]; };
layout(std430, binding = 10) buffer B10 { float vel_pred[]; };
layout(std430, binding = 11) buffer B11 { float inv_mass_eff[]; };
layout(std430, binding = 12) buffer B12 { float sc_pushed[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    sc_pushed[i] = 0.0;
    int o = i * 3;
    vec3 x = vec3(pos[o + 0], pos[o + 1], pos[o + 2]);
    prev_pos[o + 0] = x.x; prev_pos[o + 1] = x.y; prev_pos[o + 2] = x.z;

    GarmentConfig gp = garments[garment_id[i]];
    float pw = pin_weight[i];
    float w = inv_mass[i];

    vec3 f_ext = vec3(
        float(ext_force_fp[o + 0]) * GPUXPBD_INV_FP_SCALE,
        float(ext_force_fp[o + 1]) * GPUXPBD_INV_FP_SCALE,
        float(ext_force_fp[o + 2]) * GPUXPBD_INV_FP_SCALE
    );
    ext_force_fp[o + 0] = 0; ext_force_fp[o + 1] = 0; ext_force_fp[o + 2] = 0;

    if (w <= 0.0 || (gp.hard_pin_mode != 0 && pw >= 0.999)) {
        vec3 pp = vec3(pin_prev[o + 0], pin_prev[o + 1], pin_prev[o + 2]);
        vec3 pq = vec3(pin_curr[o + 0], pin_curr[o + 1], pin_curr[o + 2]);
        vec3 target = mix(pp, pq, pc.alpha);
        pos[o + 0] = target.x; pos[o + 1] = target.y; pos[o + 2] = target.z;
        vec3 v_kin = (pc.dt > 1e-8) ? ((target - x) / pc.dt) : vec3(0.0);
        vel[o + 0] = v_kin.x; vel[o + 1] = v_kin.y; vel[o + 2] = v_kin.z;
        vel_pred[o + 0] = v_kin.x; vel_pred[o + 1] = v_kin.y; vel_pred[o + 2] = v_kin.z;
        inv_mass_eff[i] = 0.0;
        return;
    }

    inv_mass_eff[i] = w;
    vec3 v = vec3(vel[o + 0], vel[o + 1], vel[o + 2]);
    v *= max(0.0, 1.0 - gp.damping * pc.dt);
    vec3 g = vec3(gp.gravity_x, gp.gravity_y, gp.gravity_z);
    v += (g + f_ext * w) * pc.dt;

    float sp2 = dot(v, v);
    if (gp.max_speed > 0.0 && sp2 > gp.max_speed * gp.max_speed) {
        v *= gp.max_speed * inversesqrt(sp2);
    }

    vel[o + 0] = v.x; vel[o + 1] = v.y; vel[o + 2] = v.z;
    vel_pred[o + 0] = v.x; vel_pred[o + 1] = v.y; vel_pred[o + 2] = v.z;
    vec3 xn = x + v * pc.dt;
    pos[o + 0] = xn.x; pos[o + 1] = xn.y; pos[o + 2] = xn.z;
}
#endif

// ===========================================================================
// 10. Graph-Colored XPBD Distance Constraints (Stretch & Sewing)
// ===========================================================================
#ifdef KERNEL_SOLVE_DIST_GS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int offset;
    int count;
    int is_first_iter;
    int constraint_kind;
    float inv_dt2;
    float sew_scale_override;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int pairs[]; };
layout(std430, binding = 1) readonly buffer B1 { float rest_lengths[]; };
layout(std430, binding = 2) readonly buffer B2 { float comp_mult[]; };
layout(std430, binding = 3) readonly buffer B3 { int garment_id[]; };
layout(std430, binding = 4) readonly buffer B4 { GarmentConfig garments[]; };
layout(std430, binding = 5) readonly buffer B5 { float inv_mass_eff[]; };
layout(std430, binding = 6) buffer B6 { float lambdas[]; };
layout(std430, binding = 7) buffer B7 { float pos[]; };

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;

    int cid = pc.offset + k;
    int i0 = pairs[cid * 2 + 0];
    int i1 = pairs[cid * 2 + 1];

    float w0 = inv_mass_eff[i0];
    float w1 = inv_mass_eff[i1];
    float w_sum = w0 + w1;
    if (w_sum <= 0.0) return;

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 diff = p0 - p1;
    float len = length(diff);
    if (len < 1e-8) return;

    GarmentConfig gp = garments[garment_id[i0]];
    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
    float omega = (pc.constraint_kind == 0) ? gp.sor_omega : 1.0;

    float raw_l0 = rest_lengths[cid];
    bool is_diag_unilateral = (raw_l0 < 0.0);
    float C = len - abs(raw_l0) * rest_scale;
    if (pc.constraint_kind == 2 && C <= 0.0) return;

    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    if (is_diag_unilateral && C <= 0.0 && lam == 0.0) {
        if (pc.is_first_iter != 0) lambdas[cid] = 0.0;
        return;
    }

    float eff_comp = (base_comp * pc.inv_dt2) * comp_mult[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    if (is_diag_unilateral) {
        float new_lam = min(0.0, lam + dlam);
        dlam = new_lam - lam;
        lambdas[cid] = new_lam;
        if (abs(dlam) <= 1e-12) return;
    } else {
        lambdas[cid] = lam + dlam;
    }

    vec3 corr = diff * ((omega * dlam) / len);
    if (w0 > 0.0) {
        vec3 n0 = p0 + corr * w0;
        pos[i0 * 3 + 0] = n0.x; pos[i0 * 3 + 1] = n0.y; pos[i0 * 3 + 2] = n0.z;
    }
    if (w1 > 0.0) {
        vec3 n1 = p1 - corr * w1;
        pos[i1 * 3 + 0] = n1.x; pos[i1 * 3 + 1] = n1.y; pos[i1 * 3 + 2] = n1.z;
    }
}
#endif

// ===========================================================================
// 11. Overflow Distance Constraints (Fixed-Point Jacobi)
// ===========================================================================
#ifdef KERNEL_SOLVE_DIST_JACOBI
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int offset;
    int count;
    int is_first_iter;
    int constraint_kind;
    float inv_dt2;
    float sew_scale_override;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int pairs[]; };
layout(std430, binding = 1) readonly buffer B1 { float rest_lengths[]; };
layout(std430, binding = 2) readonly buffer B2 { float comp_mult[]; };
layout(std430, binding = 3) readonly buffer B3 { int garment_id[]; };
layout(std430, binding = 4) readonly buffer B4 { GarmentConfig garments[]; };
layout(std430, binding = 5) readonly buffer B5 { float inv_mass_eff[]; };
layout(std430, binding = 6) buffer B6 { float lambdas[]; };
layout(std430, binding = 7) readonly buffer B7 { float pos[]; };
layout(std430, binding = 8) buffer B8 { int jacobi_delta_fp[]; };
layout(std430, binding = 9) buffer B9 { int jacobi_counts[]; };

void accum_j(int vid, vec3 d) {
    int o = vid * 3;
    atomicAdd(jacobi_delta_fp[o + 0], int(roundEven(d.x * GPUXPBD_FP_SCALE)));
    atomicAdd(jacobi_delta_fp[o + 1], int(roundEven(d.y * GPUXPBD_FP_SCALE)));
    atomicAdd(jacobi_delta_fp[o + 2], int(roundEven(d.z * GPUXPBD_FP_SCALE)));
    atomicAdd(jacobi_counts[vid], 1);
}

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;

    int cid = pc.offset + k;
    int i0 = pairs[cid * 2 + 0];
    int i1 = pairs[cid * 2 + 1];

    float w0 = inv_mass_eff[i0];
    float w1 = inv_mass_eff[i1];
    float w_sum = w0 + w1;
    if (w_sum <= 0.0) return;

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 diff = p0 - p1;
    float len = length(diff);
    if (len < 1e-8) return;

    GarmentConfig gp = garments[garment_id[i0]];
    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;

    float raw_l0 = rest_lengths[cid];
    bool is_diag_unilateral = (raw_l0 < 0.0);
    float C = len - abs(raw_l0) * rest_scale;
    if (pc.constraint_kind == 2 && C <= 0.0) return;

    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    if (is_diag_unilateral && C <= 0.0 && lam == 0.0) {
        if (pc.is_first_iter != 0) lambdas[cid] = 0.0;
        return;
    }

    float eff_comp = (base_comp * pc.inv_dt2) * comp_mult[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    if (is_diag_unilateral) {
        float new_lam = min(0.0, lam + dlam);
        dlam = new_lam - lam;
        lambdas[cid] = new_lam;
        if (abs(dlam) <= 1e-12) return;
    } else {
        lambdas[cid] = lam + dlam;
    }

    vec3 corr = diff * (dlam / len);
    if (w0 > 0.0) accum_j(i0, corr * w0);
    if (w1 > 0.0) accum_j(i1, corr * (-w1));
}
#endif

// ===========================================================================
// 12. Apply Fixed-Point Jacobi Deltas (Shared by Distance & Dihedral Overflow)
// ===========================================================================
#ifdef KERNEL_APPLY_JACOBI
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float omega;
} pc;
layout(std430, binding = 0) buffer B0 { int accum_xyz[]; };
layout(std430, binding = 1) buffer B1 { int accum_cnt[]; };
layout(std430, binding = 2) buffer B2 { float pos[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;
    int c = accum_cnt[i];
    if (c > 0) {
        int o = i * 3;
        float scale = (pc.omega * GPUXPBD_INV_FP_SCALE) / float(c);
        pos[o + 0] += float(accum_xyz[o + 0]) * scale;
        pos[o + 1] += float(accum_xyz[o + 1]) * scale;
        pos[o + 2] += float(accum_xyz[o + 2]) * scale;
        accum_xyz[o + 0] = 0;
        accum_xyz[o + 1] = 0;
        accum_xyz[o + 2] = 0;
        accum_cnt[i] = 0;
    }
}
#endif

// ===========================================================================
// 13. Graph-Colored Dihedral Angle Bending (Damped GS)
// ===========================================================================
#ifdef KERNEL_SOLVE_BEND_GS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int offset;
    int count;
    int is_first_iter;
    float inv_dt2;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int quads[]; };
layout(std430, binding = 1) readonly buffer B1 { float rest_info[]; };
layout(std430, binding = 2) readonly buffer B2 { float comp_mult[]; };
layout(std430, binding = 3) readonly buffer B3 { int garment_id[]; };
layout(std430, binding = 4) readonly buffer B4 { GarmentConfig garments[]; };
layout(std430, binding = 5) readonly buffer B5 { float inv_mass_eff[]; };
layout(std430, binding = 6) buffer B6 { float pos[]; };
layout(std430, binding = 7) buffer B7 { float lambdas[]; };

void add_pos(int vid, vec3 d) {
    int o = vid * 3;
    pos[o + 0] += d.x; pos[o + 1] += d.y; pos[o + 2] += d.z;
}

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;

    int cid = pc.offset + k;
    int i0 = quads[cid * 4 + 0];
    int i1 = quads[cid * 4 + 1];
    int i2 = quads[cid * 4 + 2];
    int i3 = quads[cid * 4 + 3];

    float w0 = inv_mass_eff[i0];
    float w1 = inv_mass_eff[i1];
    float w2 = inv_mass_eff[i2];
    float w3 = inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0) return;

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 p2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);
    vec3 p3 = vec3(pos[i3 * 3 + 0], pos[i3 * 3 + 1], pos[i3 * 3 + 2]);

    float theta0 = rest_info[cid * 2 + 0];
    float h_hinge = rest_info[cid * 2 + 1];

    float C;
    vec3 g0, g1, g2, g3;
    if (!eval_dihedral_hinge(p0, p1, p2, p3, theta0, h_hinge, C, g0, g1, g2, g3)) return;

    float w_sum = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    if (w_sum <= 1e-12) return;

    float base_bend = garments[garment_id[i0]].bend_compliance * 64.0;
    float eff_comp = (base_bend * pc.inv_dt2) * comp_mult[cid];
    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    float step_lam = 0.30 * dlam;
    lambdas[cid] = lam + step_lam;

    if (w0 > 0.0) add_pos(i0, g0 * (w0 * step_lam));
    if (w1 > 0.0) add_pos(i1, g1 * (w1 * step_lam));
    if (w2 > 0.0) add_pos(i2, g2 * (w2 * step_lam));
    if (w3 > 0.0) add_pos(i3, g3 * (w3 * step_lam));
}
#endif

// ===========================================================================
// 14. Overflow Dihedral Angle Bending (Jacobi)
// ===========================================================================
#ifdef KERNEL_SOLVE_BEND_JACOBI
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int offset;
    int count;
    int is_first_iter;
    float inv_dt2;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int quads[]; };
layout(std430, binding = 1) readonly buffer B1 { float rest_info[]; };
layout(std430, binding = 2) readonly buffer B2 { float comp_mult[]; };
layout(std430, binding = 3) readonly buffer B3 { int garment_id[]; };
layout(std430, binding = 4) readonly buffer B4 { GarmentConfig garments[]; };
layout(std430, binding = 5) readonly buffer B5 { float inv_mass_eff[]; };
layout(std430, binding = 6) readonly buffer B6 { float pos[]; };
layout(std430, binding = 7) buffer B7 { float lambdas[]; };
layout(std430, binding = 8) buffer B8 { int bend_accum_xyz[]; };
layout(std430, binding = 9) buffer B9 { int bend_accum_cnt[]; };

void accum_b(int vid, vec3 d) {
    int o = vid * 3;
    atomicAdd(bend_accum_xyz[o + 0], int(roundEven(d.x * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_xyz[o + 1], int(roundEven(d.y * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_xyz[o + 2], int(roundEven(d.z * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_cnt[vid], 1);
}

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;

    int cid = pc.offset + k;
    int i0 = quads[cid * 4 + 0];
    int i1 = quads[cid * 4 + 1];
    int i2 = quads[cid * 4 + 2];
    int i3 = quads[cid * 4 + 3];

    float w0 = inv_mass_eff[i0];
    float w1 = inv_mass_eff[i1];
    float w2 = inv_mass_eff[i2];
    float w3 = inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0) return;

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 p2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);
    vec3 p3 = vec3(pos[i3 * 3 + 0], pos[i3 * 3 + 1], pos[i3 * 3 + 2]);

    float C;
    vec3 g0, g1, g2, g3;
    if (!eval_dihedral_hinge(p0, p1, p2, p3, rest_info[cid * 2], rest_info[cid * 2 + 1], C, g0, g1, g2, g3)) return;

    float w_sum = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    if (w_sum <= 1e-12) return;

    float base_bend = garments[garment_id[i0]].bend_compliance * 64.0;
    float eff_comp = (base_bend * pc.inv_dt2) * comp_mult[cid];
    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    float dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    lambdas[cid] = lam + 0.15 * dlam;

    if (w0 > 0.0) accum_b(i0, g0 * (w0 * dlam));
    if (w1 > 0.0) accum_b(i1, g1 * (w1 * dlam));
    if (w2 > 0.0) accum_b(i2, g2 * (w2 * dlam));
    if (w3 > 0.0) accum_b(i3, g3 * (w3 * dlam));
}
#endif

// ===========================================================================
// 15. Soft Skinned Pins & Geodesic LRA Tethers
// ===========================================================================
#ifdef KERNEL_PINS_TETHERS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    int is_first_iter;
    float alpha;
    float inv_dt2;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass[]; };
layout(std430, binding = 3) readonly buffer B3 { float inv_mass_eff[]; };
layout(std430, binding = 4) readonly buffer B4 { float stretch_vert_mult[]; };
layout(std430, binding = 5) readonly buffer B5 { float pin_weight[]; };
layout(std430, binding = 6) readonly buffer B6 { float pin_prev[]; };
layout(std430, binding = 7) readonly buffer B7 { float pin_curr[]; };
layout(std430, binding = 8) readonly buffer B8 { int tether_anchor[]; };
layout(std430, binding = 9) readonly buffer B9 { float tether_dist[]; };
layout(std430, binding = 10) buffer B10 { float pin_lambdas[]; };
layout(std430, binding = 11) buffer B11 { float pos[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    float w = inv_mass_eff[i];
    if (w <= 0.0) return;

    GarmentConfig gp = garments[garment_id[i]];
    int o = i * 3;
    vec3 p = vec3(pos[o + 0], pos[o + 1], pos[o + 2]);
    float pw = pin_weight[i];

    if (pw > 1e-4) {
        vec3 target = mix(
            vec3(pin_prev[o + 0], pin_prev[o + 1], pin_prev[o + 2]),
            vec3(pin_curr[o + 0], pin_curr[o + 1], pin_curr[o + 2]),
            pc.alpha
        );
        vec3 diff = p - target;
        float dist = length(diff);
        if (dist > 1e-8) {
            float pin_tilde = gp.pin_compliance * pc.inv_dt2;
            float eff_comp = pin_tilde * max(0.0, 1.0 - pw) / (pw * pw + 1e-5) + pin_tilde * 0.01;
            float lam = (pc.is_first_iter != 0) ? 0.0 : pin_lambdas[i];
            float dlam = (-dist - eff_comp * lam) / (w + eff_comp);
            pin_lambdas[i] = lam + dlam;
            p += diff * ((w * dlam) / dist);
        }
    }

    if (gp.enable_tether != 0) {
        int anchor = tether_anchor[i];
        if (anchor >= 0) {
            int ao = anchor * 3;
            vec3 anchor_pos = mix(
                vec3(pin_prev[ao + 0], pin_prev[ao + 1], pin_prev[ao + 2]),
                vec3(pin_curr[ao + 0], pin_curr[ao + 1], pin_curr[ao + 2]),
                pc.alpha
            );
            vec3 dvec = p - anchor_pos;
            float d = length(dvec);
            float d_geo = tether_dist[i];
            float eff_alpha = gp.stretch_compliance * stretch_vert_mult[i];
            float avg_e = max(1e-5, gp.avg_edge_length);
            float m_vert = 1.0 / max(inv_mass[i], 1e-7);
            float g_mag = length(vec3(gp.gravity_x, gp.gravity_y, gp.gravity_z));
            float elastic_allow = (eff_alpha > 5e-4)
                ? min(8.0, 2.5 * eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * (d_geo / avg_e))
                : 0.0;
            float max_d = d_geo * (max(1.0, gp.tether_max_scale) + elastic_allow);
            if (d > max_d && d > 1e-7) {
                float excess = d - max_d;
                float t_stiff = clamp(gp.tether_stiffness, 0.0, 1.0);
                p -= dvec * ((excess * t_stiff) / d);
            }
        }
    }

    pos[o + 0] = p.x; pos[o + 1] = p.y; pos[o + 2] = p.z;
}
#endif

// ===========================================================================
// 16-20. Spatial Hash Counting, Prefix Scan (local_size_x = 256) & Scatter
// ===========================================================================
#ifdef KERNEL_SH_COUNT
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_tris; int table_mask; float inv_cell_size; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { int garment_id[]; };
layout(std430, binding = 2) readonly buffer B2 { float pos[]; };
layout(std430, binding = 3) buffer B3 { int cell_counts[]; };
layout(std430, binding = 4) buffer B4 { uint cell_garment_mask[]; };

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= pc.num_tris) return;
    int v0 = sim_tris[t * 3 + 0];
    int i0 = v0 * 3;
    int i1 = sim_tris[t * 3 + 1] * 3;
    int i2 = sim_tris[t * 3 + 2] * 3;
    float mx = (pos[i0] + pos[i1] + pos[i2]) * (1.0 / 3.0);
    float my = (pos[i0 + 1] + pos[i1 + 1] + pos[i2 + 1]) * (1.0 / 3.0);
    float mz = (pos[i0 + 2] + pos[i1 + 2] + pos[i2 + 2]) * (1.0 / 3.0);
    int h = spatial_hash_coord(
        int(floor(mx * pc.inv_cell_size)),
        int(floor(my * pc.inv_cell_size)),
        int(floor(mz * pc.inv_cell_size)),
        pc.table_mask
    );
    atomicAdd(cell_counts[h], 1);
    int gid = garment_id[v0];
    uint gbit = (gid < 31) ? (1u << uint(gid)) : 0x80000000u;
    if ((cell_garment_mask[h] & gbit) == 0u) {
        atomicOr(cell_garment_mask[h], gbit);
    }
}
#endif

#ifdef KERNEL_SH_SCAN_BLOCKS
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer B0 { int cell_counts[]; };
layout(std430, binding = 1) buffer B1 { int cell_starts[]; };
layout(std430, binding = 2) buffer B2 { int block_sums[]; };

shared int temp[512];

void main() {
    int tid = int(gl_LocalInvocationID.x);
    int wid = int(gl_WorkGroupID.x);
    int base = wid * 512;

    int ai = tid;
    int bi = tid + 256;
    temp[ai] = cell_counts[base + ai];
    temp[bi] = cell_counts[base + bi];

    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        barrier();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            temp[i2] += temp[i1];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        block_sums[wid] = temp[511];
        temp[511] = 0;
    }

    for (int d = 1; d < 512; d <<= 1) {
        offset >>= 1;
        barrier();
        if (tid < d) {
            int i1 = offset * (2 * tid + 1) - 1;
            int i2 = offset * (2 * tid + 2) - 1;
            int t = temp[i1];
            temp[i1] = temp[i2];
            temp[i2] += t;
        }
    }
    barrier();

    cell_starts[base + ai] = temp[ai];
    cell_starts[base + bi] = temp[bi];
}
#endif

#ifdef KERNEL_SH_SCAN_TOP
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_blocks; } pc;
layout(std430, binding = 0) buffer B0 { int block_sums[]; };

shared int temp[2048];

void main() {
    int tid = int(gl_LocalInvocationID.x);
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 256;
        temp[idx] = (idx < pc.num_blocks) ? block_sums[idx] : 0;
    }

    int offset = 1;
    for (int d = 1024; d > 0; d >>= 1) {
        barrier();
        for (int w = tid; w < d; w += 256) {
            int i1 = offset * (2 * w + 1) - 1;
            int i2 = offset * (2 * w + 2) - 1;
            temp[i2] += temp[i1];
        }
        offset <<= 1;
    }
    if (tid == 0) temp[2047] = 0;

    for (int d = 1; d < 2048; d <<= 1) {
        offset >>= 1;
        barrier();
        for (int w = tid; w < d; w += 256) {
            int i1 = offset * (2 * w + 1) - 1;
            int i2 = offset * (2 * w + 2) - 1;
            int t = temp[i1];
            temp[i1] = temp[i2];
            temp[i2] += t;
        }
    }
    barrier();
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 256;
        if (idx < pc.num_blocks) {
            block_sums[idx] = temp[idx];
        }
    }
}
#endif

#ifdef KERNEL_SH_SCAN_ADD
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer B0 { int block_sums[]; };
layout(std430, binding = 1) buffer B1 { int cell_starts[]; };
layout(std430, binding = 2) buffer B2 { int cell_write_heads[]; };

void main() {
    int wid = int(gl_WorkGroupID.x);
    int base = wid * 512;
    int add_val = block_sums[wid];
    int i0 = base + int(gl_LocalInvocationID.x);
    int i1 = i0 + 256;
    int s0 = cell_starts[i0] + add_val;
    int s1 = cell_starts[i1] + add_val;
    cell_starts[i0] = s0;
    cell_starts[i1] = s1;
    cell_write_heads[i0] = s0;
    cell_write_heads[i1] = s1;
}
#endif

#ifdef KERNEL_SH_SCATTER
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_tris; int table_mask; float inv_cell_size; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { float pos[]; };
layout(std430, binding = 2) buffer B2 { int cell_write_heads[]; };
layout(std430, binding = 3) buffer B3 { int sorted_ids[]; };

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= pc.num_tris) return;
    int i0 = sim_tris[t * 3 + 0] * 3;
    int i1 = sim_tris[t * 3 + 1] * 3;
    int i2 = sim_tris[t * 3 + 2] * 3;
    float mx = (pos[i0] + pos[i1] + pos[i2]) * (1.0 / 3.0);
    float my = (pos[i0 + 1] + pos[i1 + 1] + pos[i2 + 1]) * (1.0 / 3.0);
    float mz = (pos[i0 + 2] + pos[i1 + 2] + pos[i2 + 2]) * (1.0 / 3.0);
    int h = spatial_hash_coord(
        int(floor(mx * pc.inv_cell_size)),
        int(floor(my * pc.inv_cell_size)),
        int(floor(mz * pc.inv_cell_size)),
        pc.table_mask
    );
    int dst = atomicAdd(cell_write_heads[h], 1);
    sorted_ids[dst] = t;
}
#endif

// ===========================================================================
// 21-22. Self & Inter-Garment Point-Triangle / Edge-Midpoint Collision
// ===========================================================================
#if defined(KERNEL_SH_SOLVE_SC) || defined(KERNEL_SH_SOLVE_EE)
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_items;
    int inter_only;
    int table_mask;
    float inter_min_diameter;
    float max_eff_diam;
    float inv_cell_size;
    float query_reach;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { int comp_id[]; };
layout(std430, binding = 2) readonly buffer B2 { GarmentConfig garments[]; };
layout(std430, binding = 3) readonly buffer B3 { int edge_pairs[]; };
layout(std430, binding = 4) readonly buffer B4 { int sim_tris[]; };
layout(std430, binding = 5) readonly buffer B5 { float pos[]; };
layout(std430, binding = 6) readonly buffer B6 { float prev_pos[]; };
layout(std430, binding = 7) readonly buffer B7 { int sc_nbr_offsets[]; };
layout(std430, binding = 8) readonly buffer B8 { int sc_nbr_ids[]; };
layout(std430, binding = 9) readonly buffer B9 { float inv_mass_eff[]; };
layout(std430, binding = 10) readonly buffer B10 { float thick_mult[]; };
layout(std430, binding = 11) readonly buffer B11 { float fric_mult[]; };
layout(std430, binding = 12) readonly buffer B12 { int cell_starts[]; };
layout(std430, binding = 13) readonly buffer B13 { int cell_counts[]; };
layout(std430, binding = 14) readonly buffer B14 { uint cell_garment_mask[]; };
layout(std430, binding = 15) readonly buffer B15 { int sorted_tri_ids[]; };
layout(std430, binding = 16) buffer B16 { int sc_accum_xyz[]; };
layout(std430, binding = 17) buffer B17 { int sc_accum_cnt[]; };

vec3 load_p(int vid) { int o = vid * 3; return vec3(pos[o], pos[o + 1], pos[o + 2]); }
vec3 load_pp(int vid) { int o = vid * 3; return vec3(prev_pos[o], prev_pos[o + 1], prev_pos[o + 2]); }

void sc_accum_fixed(int vid, vec3 d) {
    int o = vid * 3;
    atomicAdd(sc_accum_xyz[o + 0], int(roundEven(d.x * GPUXPBD_FP_SCALE)));
    atomicAdd(sc_accum_xyz[o + 1], int(roundEven(d.y * GPUXPBD_FP_SCALE)));
    atomicAdd(sc_accum_xyz[o + 2], int(roundEven(d.z * GPUXPBD_FP_SCALE)));
    atomicAdd(sc_accum_cnt[vid], 1);
}

bool sc_is_in_sorted_2ring(int v_query, int start, int end) {
    int lo = start;
    int hi = end - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int val = sc_nbr_ids[mid];
        if (val == v_query) return true;
        if (val < v_query) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}
#endif

#ifdef KERNEL_SH_SOLVE_SC
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_items) return;

    int gi = garment_id[i];
    GarmentConfig gpi = garments[gi];
    if (pc.inter_only != 0) {
        if (gpi.collide_other_garments == 0) return;
    } else {
        if (gpi.enable_self_collision == 0 && gpi.collide_other_garments == 0) return;
    }

    float wi = inv_mass_eff[i];
    int ci = comp_id[i];

    float ri = max(1e-4, gpi.cloth_thickness) * thick_mult[i];
    float f_i = gpi.self_friction * fric_mult[i];
    vec3 pi = load_p(i);
    vec3 pi_prev = load_pp(i);
    int nbr_start = sc_nbr_offsets[i];
    int nbr_end = sc_nbr_offsets[i + 1];

    uint excl_bit = (gi < 31) ? (1u << uint(gi)) : 0u;
    uint self_bit = (gi < 31) ? (1u << uint(gi)) : 0x80000000u;
    bool only_inter = (pc.inter_only != 0) || (gpi.enable_self_collision == 0);
    bool only_intra = (!only_inter) && (gpi.collide_other_garments == 0);

    int cx = int(floor(pi.x * pc.inv_cell_size));
    int cy = int(floor(pi.y * pc.inv_cell_size));
    int cz = int(floor(pi.z * pc.inv_cell_size));
    int x0 = max(cx - 1, int(floor((pi.x - pc.query_reach) * pc.inv_cell_size)));
    int x1 = min(cx + 1, int(floor((pi.x + pc.query_reach) * pc.inv_cell_size)));
    int y0 = max(cy - 1, int(floor((pi.y - pc.query_reach) * pc.inv_cell_size)));
    int y1 = min(cy + 1, int(floor((pi.y + pc.query_reach) * pc.inv_cell_size)));
    int z0 = max(cz - 1, int(floor((pi.z - pc.query_reach) * pc.inv_cell_size)));
    int z1 = min(cz + 1, int(floor((pi.z + pc.query_reach) * pc.inv_cell_size)));

    ivec3 self_acc = ivec3(0);
    int self_cnt = 0;
    vec3 v_coarse = vec3(pc.max_eff_diam);

    for (int iz = z0; iz <= z1; ++iz) {
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int h = spatial_hash_coord(ix, iy, iz, pc.table_mask);
                uint cmask = cell_garment_mask[h];
                if (cmask == 0u) continue;
                if (only_inter) {
                    if ((cmask & ~excl_bit) == 0u) continue;
                } else if (only_intra) {
                    if ((cmask & self_bit) == 0u) continue;
                }

                int start = cell_starts[h];
                int cnt = cell_counts[h];
                int end = start + min(cnt, GPUXPBD_SH_MAX_CELL_TRIS);

                for (int idx = start; idx < end; ++idx) {
                    int t = sorted_tri_ids[idx];
                    int a = sim_tris[t * 3 + 0];
                    int b = sim_tris[t * 3 + 1];
                    int c = sim_tris[t * 3 + 2];
                    if (i == a || i == b || i == c) continue;

                    int ga = garment_id[a];
                    bool diff_garment = (gi != ga);
                    if (only_inter && !diff_garment) continue;
                    if (diff_garment && (gpi.collide_other_garments == 0 || garments[ga].collide_other_garments == 0)) continue;

                    vec3 pa = load_p(a);
                    vec3 pb = load_p(b);
                    vec3 pcv = load_p(c);
                    vec3 tri_lo = min(pa, min(pb, pcv));
                    vec3 tri_hi = max(pa, max(pb, pcv));
                    if (any(lessThan(pi, tri_lo - v_coarse)) || any(greaterThan(pi, tri_hi + v_coarse))) continue;

                    float wa = inv_mass_eff[a];
                    float wb = inv_mass_eff[b];
                    float wc = inv_mass_eff[c];
                    if (wi <= 0.0 && wa <= 0.0 && wb <= 0.0 && wc <= 0.0) continue;

                    GarmentConfig gpa = garments[ga];
                    float base_ta = max(1e-4, gpa.cloth_thickness);
                    float tma = thick_mult[a], tmb = thick_mult[b], tmc = thick_mult[c];
                    float intra_cap = 0.78 * max(1e-5, gpi.avg_edge_length);
                    float eff_ri = diff_garment ? ri : min(ri, intra_cap);
                    float max_rt = base_ta * max(tma, max(tmb, tmc));
                    float aabb_d = eff_ri + (diff_garment ? max_rt : min(max_rt, intra_cap));
                    if (diff_garment && aabb_d < pc.inter_min_diameter) aabb_d = pc.inter_min_diameter;

                    vec3 vaabb = vec3(aabb_d);
                    if (any(lessThan(pi, tri_lo - vaabb)) || any(greaterThan(pi, tri_hi + vaabb))) continue;

                    float u, v, w;
                    vec3 q = closest_point_on_triangle(pi, pa, pb, pcv, u, v, w);
                    vec3 diff = pi - q;
                    float dist_sq = dot(diff, diff);
                    float tri_rt = base_ta * (u * tma + v * tmb + w * tmc);
                    float eff_d = eff_ri + (diff_garment ? tri_rt : min(tri_rt, intra_cap));
                    if (diff_garment && eff_d < pc.inter_min_diameter) eff_d = pc.inter_min_diameter;
                    if (dist_sq >= eff_d * eff_d) continue;

                    if (ci == comp_id[a]) {
                        if (sc_is_in_sorted_2ring(a, nbr_start, nbr_end) ||
                            sc_is_in_sorted_2ring(b, nbr_start, nbr_end) ||
                            sc_is_in_sorted_2ring(c, nbr_start, nbr_end)) {
                            continue;
                        }
                    }

                    float w_denom = wi + u * u * wa + v * v * wb + w * w * wc;
                    if (w_denom <= 1e-12) continue;

                    vec3 fn = cross(pb - pa, pcv - pa);
                    float fn_len = length(fn);
                    if (fn_len < 1e-10) continue;
                    fn /= fn_len;

                    vec3 pa_prev = load_pp(a);
                    vec3 pb_prev = load_pp(b);
                    vec3 pc_prev = load_pp(c);
                    vec3 q_prev = pa_prev * u + pb_prev * v + pc_prev * w;
                    vec3 fn_prev = v3_normalize_safe(cross(pb_prev - pa_prev, pc_prev - pa_prev), fn);
                    vec3 d_prev = pi_prev - q_prev;
                    float s_prev = dot(d_prev, fn_prev);

                    float dist = sqrt(dist_sq);
                    vec3 n;
                    float pen = 0.0;
                    float sign_eps = 0.05 * eff_d;
                    if ((u > 1e-3 && v > 1e-3 && w > 1e-3) || dist < 1e-5) {
                        float side = (abs(s_prev) > sign_eps && abs(s_prev) < eff_d * 3.0)
                            ? (s_prev >= 0.0 ? 1.0 : -1.0)
                            : (dot(diff, fn) >= 0.0 ? 1.0 : -1.0);
                        n = fn * side;
                        pen = eff_d - dot(diff, n);
                    } else {
                        n = diff / dist;
                        float lp = length(d_prev);
                        if (lp > sign_eps && lp < eff_d * 3.0 && dot(n, d_prev) < 0.0) {
                            n = d_prev / lp;
                        }
                        pen = eff_d - dot(diff, n);
                    }

                    if (pen <= 0.0) continue;
                    pen = min(pen, eff_d * 1.5);

                    float stiff = diff_garment ? 0.85 : 0.65;
                    vec3 imp = n * ((stiff * pen) / w_denom);

                    float f_tri = gpa.self_friction * (u * fric_mult[a] + v * fric_mult[b] + w * fric_mult[c]);
                    float pair_fric = 0.5 * (f_i + f_tri);
                    if (pair_fric > 0.0) {
                        vec3 v_rel = (pi - pi_prev) - (q - q_prev);
                        vec3 v_tan = v_rel - n * dot(v_rel, n);
                        float v_tan_len = length(v_tan);
                        if (v_tan_len > 1e-7) {
                            float f_scale = min(1.0, (pair_fric * stiff * pen) / v_tan_len) / w_denom;
                            imp -= v_tan * f_scale;
                        }
                    }

                    if (wi > 0.0) {
                        vec3 di = imp * (wi * GPUXPBD_FP_SCALE);
                        self_acc += ivec3(int(roundEven(di.x)), int(roundEven(di.y)), int(roundEven(di.z)));
                        self_cnt += 1;
                    }
                    if (wa > 0.0 && u > 1e-3) sc_accum_fixed(a, imp * (-u * wa));
                    if (wb > 0.0 && v > 1e-3) sc_accum_fixed(b, imp * (-v * wb));
                    if (wc > 0.0 && w > 1e-3) sc_accum_fixed(c, imp * (-w * wc));
                }
            }
        }
    }

    if (self_cnt > 0) {
        int io = i * 3;
        atomicAdd(sc_accum_xyz[io + 0], self_acc.x);
        atomicAdd(sc_accum_xyz[io + 1], self_acc.y);
        atomicAdd(sc_accum_xyz[io + 2], self_acc.z);
        atomicAdd(sc_accum_cnt[i], self_cnt);
    }
}
#endif

#ifdef KERNEL_SH_SOLVE_EE
void main() {
    int e = int(gl_GlobalInvocationID.x);
    if (e >= pc.num_items) return;

    int u = edge_pairs[e * 2 + 0];
    int v = edge_pairs[e * 2 + 1];
    int gu = garment_id[u];
    GarmentConfig gpu = garments[gu];
    if (gpu.collide_other_garments == 0) return;

    float wu = inv_mass_eff[u];
    float wv = inv_mass_eff[v];
    float r_edge = max(1e-4, gpu.cloth_thickness) * 0.5 * (thick_mult[u] + thick_mult[v]);
    float f_edge = gpu.self_friction * 0.5 * (fric_mult[u] + fric_mult[v]);

    vec3 me = 0.5 * (load_p(u) + load_p(v));
    vec3 me_prev = 0.5 * (load_pp(u) + load_pp(v));

    uint excl_bit = (gu < 31) ? (1u << uint(gu)) : 0u;

    int cx = int(floor(me.x * pc.inv_cell_size));
    int cy = int(floor(me.y * pc.inv_cell_size));
    int cz = int(floor(me.z * pc.inv_cell_size));
    int x0 = max(cx - 1, int(floor((me.x - pc.query_reach) * pc.inv_cell_size)));
    int x1 = min(cx + 1, int(floor((me.x + pc.query_reach) * pc.inv_cell_size)));
    int y0 = max(cy - 1, int(floor((me.y - pc.query_reach) * pc.inv_cell_size)));
    int y1 = min(cy + 1, int(floor((me.y + pc.query_reach) * pc.inv_cell_size)));
    int z0 = max(cz - 1, int(floor((me.z - pc.query_reach) * pc.inv_cell_size)));
    int z1 = min(cz + 1, int(floor((me.z + pc.query_reach) * pc.inv_cell_size)));

    ivec3 u_acc = ivec3(0);
    int u_cnt = 0;
    ivec3 v_acc = ivec3(0);
    int v_cnt = 0;
    vec3 v_coarse = vec3(pc.max_eff_diam);

    for (int iz = z0; iz <= z1; ++iz) {
        for (int iy = y0; iy <= y1; ++iy) {
            for (int ix = x0; ix <= x1; ++ix) {
                int h = spatial_hash_coord(ix, iy, iz, pc.table_mask);
                uint cmask = cell_garment_mask[h];
                if ((cmask & ~excl_bit) == 0u) continue;

                int start = cell_starts[h];
                int cnt = cell_counts[h];
                int end = start + min(cnt, GPUXPBD_SH_MAX_CELL_TRIS);

                for (int idx = start; idx < end; ++idx) {
                    int t = sorted_tri_ids[idx];
                    int a = sim_tris[t * 3 + 0];
                    int ga = garment_id[a];
                    if (gu == ga) continue;
                    GarmentConfig gpa = garments[ga];
                    if (gpa.collide_other_garments == 0) continue;

                    int b = sim_tris[t * 3 + 1];
                    int c = sim_tris[t * 3 + 2];
                    if (u == a || u == b || u == c || v == a || v == b || v == c) continue;

                    vec3 pa = load_p(a);
                    vec3 pb = load_p(b);
                    vec3 pcv = load_p(c);
                    vec3 tri_lo = min(pa, min(pb, pcv));
                    vec3 tri_hi = max(pa, max(pb, pcv));
                    if (any(lessThan(me, tri_lo - v_coarse)) || any(greaterThan(me, tri_hi + v_coarse))) continue;

                    float wa = inv_mass_eff[a];
                    float wb = inv_mass_eff[b];
                    float wc = inv_mass_eff[c];
                    if (wu <= 0.0 && wv <= 0.0 && wa <= 0.0 && wb <= 0.0 && wc <= 0.0) continue;

                    float base_ta = max(1e-4, gpa.cloth_thickness);
                    float tma = thick_mult[a], tmb = thick_mult[b], tmc = thick_mult[c];
                    float aabb_d = max(pc.inter_min_diameter, r_edge + base_ta * max(tma, max(tmb, tmc)));

                    vec3 vaabb = vec3(aabb_d);
                    if (any(lessThan(me, tri_lo - vaabb)) || any(greaterThan(me, tri_hi + vaabb))) continue;

                    float bu, bv, bw;
                    vec3 q = closest_point_on_triangle(me, pa, pb, pcv, bu, bv, bw);
                    vec3 diff = me - q;
                    float dist_sq = dot(diff, diff);
                    float eff_d = max(pc.inter_min_diameter, r_edge + base_ta * (bu * tma + bv * tmb + bw * tmc));
                    if (dist_sq >= eff_d * eff_d) continue;

                    float w_denom = 0.25 * (wu + wv) + bu * bu * wa + bv * bv * wb + bw * bw * wc;
                    if (w_denom <= 1e-12) continue;

                    vec3 fn = cross(pb - pa, pcv - pa);
                    float fn_len = length(fn);
                    if (fn_len < 1e-10) continue;
                    fn /= fn_len;

                    vec3 pa_prev = load_pp(a);
                    vec3 pb_prev = load_pp(b);
                    vec3 pc_prev = load_pp(c);
                    vec3 q_prev = pa_prev * bu + pb_prev * bv + pc_prev * bw;
                    vec3 fn_prev = v3_normalize_safe(cross(pb_prev - pa_prev, pc_prev - pa_prev), fn);
                    vec3 d_prev = me_prev - q_prev;
                    float s_prev = dot(d_prev, fn_prev);

                    float dist = sqrt(dist_sq);
                    vec3 n;
                    float pen = 0.0;
                    float sign_eps = 0.05 * eff_d;
                    if ((bu > 1e-3 && bv > 1e-3 && bw > 1e-3) || dist < 1e-5) {
                        float side = (abs(s_prev) > sign_eps && abs(s_prev) < eff_d * 3.0)
                            ? (s_prev >= 0.0 ? 1.0 : -1.0)
                            : (dot(diff, fn) >= 0.0 ? 1.0 : -1.0);
                        n = fn * side;
                        pen = eff_d - dot(diff, n);
                    } else {
                        n = diff / dist;
                        float lp = length(d_prev);
                        if (lp > sign_eps && lp < eff_d * 3.0 && dot(n, d_prev) < 0.0) {
                            n = d_prev / lp;
                        }
                        pen = eff_d - dot(diff, n);
                    }

                    if (pen <= 0.0) continue;
                    pen = min(pen, eff_d * 1.5);

                    float stiff = 0.85;
                    vec3 imp = n * ((stiff * pen) / w_denom);
                    float f_tri = gpa.self_friction * (bu * fric_mult[a] + bv * fric_mult[b] + bw * fric_mult[c]);
                    float pair_fric = 0.5 * (f_edge + f_tri);
                    if (pair_fric > 0.0) {
                        vec3 v_rel = (me - me_prev) - (q - q_prev);
                        vec3 v_tan = v_rel - n * dot(v_rel, n);
                        float vt_len = length(v_tan);
                        if (vt_len > 1e-7) {
                            float f_scale = min(1.0, (pair_fric * stiff * pen) / vt_len) / w_denom;
                            imp -= v_tan * f_scale;
                        }
                    }

                    if (wu > 0.0) {
                        vec3 du = imp * (0.5 * wu * GPUXPBD_FP_SCALE);
                        u_acc += ivec3(int(roundEven(du.x)), int(roundEven(du.y)), int(roundEven(du.z)));
                        u_cnt += 1;
                    }
                    if (wv > 0.0) {
                        vec3 dv = imp * (0.5 * wv * GPUXPBD_FP_SCALE);
                        v_acc += ivec3(int(roundEven(dv.x)), int(roundEven(dv.y)), int(roundEven(dv.z)));
                        v_cnt += 1;
                    }
                    if (wa > 0.0 && bu > 1e-3) sc_accum_fixed(a, imp * (-bu * wa));
                    if (wb > 0.0 && bv > 1e-3) sc_accum_fixed(b, imp * (-bv * wb));
                    if (wc > 0.0 && bw > 1e-3) sc_accum_fixed(c, imp * (-bw * wc));
                }
            }
        }
    }

    if (u_cnt > 0) {
        int uo = u * 3;
        atomicAdd(sc_accum_xyz[uo + 0], u_acc.x);
        atomicAdd(sc_accum_xyz[uo + 1], u_acc.y);
        atomicAdd(sc_accum_xyz[uo + 2], u_acc.z);
        atomicAdd(sc_accum_cnt[u], u_cnt);
    }
    if (v_cnt > 0) {
        int vo = v * 3;
        atomicAdd(sc_accum_xyz[vo + 0], v_acc.x);
        atomicAdd(sc_accum_xyz[vo + 1], v_acc.y);
        atomicAdd(sc_accum_xyz[vo + 2], v_acc.z);
        atomicAdd(sc_accum_cnt[v], v_cnt);
    }
}
#endif

// ===========================================================================
// 23. Apply Self-Collision Displacements
// ===========================================================================
#ifdef KERNEL_SH_APPLY_SC
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_verts; float max_diam; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sc_accum_xyz[]; };
layout(std430, binding = 1) readonly buffer B1 { int sc_accum_cnt[]; };
layout(std430, binding = 2) buffer B2 { float pos[]; };
layout(std430, binding = 3) buffer B3 { float sc_normal[]; };
layout(std430, binding = 4) buffer B4 { float sc_pushed[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;
    int cnt = sc_accum_cnt[i];
    if (cnt <= 0) return;

    int o = i * 3;
    float inv_c = GPUXPBD_INV_FP_SCALE / float(cnt);
    vec3 delta = vec3(
        float(sc_accum_xyz[o + 0]) * inv_c,
        float(sc_accum_xyz[o + 1]) * inv_c,
        float(sc_accum_xyz[o + 2]) * inv_c
    );
    float dlen = length(delta);
    float max_sc_push = 0.45 * pc.max_diam;
    if (dlen > max_sc_push) {
        delta *= max_sc_push / dlen;
        dlen = max_sc_push;
    }
    if (dlen > 1e-7) {
        pos[o + 0] += delta.x; pos[o + 1] += delta.y; pos[o + 2] += delta.z;
        vec3 u = delta / dlen;
        sc_normal[o + 0] = u.x; sc_normal[o + 1] = u.y; sc_normal[o + 2] = u.z;
        sc_pushed[i] += dlen;
    }
}
#endif

// ===========================================================================
// 24. Solve Body & Ground Contact Planes
// ===========================================================================
#ifdef KERNEL_SOLVE_CONTACTS
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float dt;
    float max_push_iter;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass_eff[]; };
layout(std430, binding = 3) readonly buffer B3 { float thick_mult[]; };
layout(std430, binding = 4) readonly buffer B4 { float fric_mult[]; };
layout(std430, binding = 5) readonly buffer B5 { float prev_pos[]; };
layout(std430, binding = 6) readonly buffer B6 { int contact_active[]; };
layout(std430, binding = 7) readonly buffer B7 { float contact_point[]; };
layout(std430, binding = 8) readonly buffer B8 { float contact_normal[]; };
layout(std430, binding = 9) readonly buffer B9 { float contact_vel[]; };
layout(std430, binding = 10) buffer B10 { float contact_pushed[]; };
layout(std430, binding = 11) buffer B11 { float pos[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;
    if (inv_mass_eff[i] <= 0.0) return;

    GarmentConfig gp = garments[garment_id[i]];
    int o = i * 3;
    vec3 p = vec3(pos[o + 0], pos[o + 1], pos[o + 2]);
    vec3 p_prev = vec3(prev_pos[o + 0], prev_pos[o + 1], prev_pos[o + 2]);
    float margin = max(1e-6, gp.collision_margin + gp.cloth_thickness * thick_mult[i]);
    float fm = fric_mult[i];

    if (gp.enable_body_collision != 0 && contact_active[i] != 0) {
        vec3 qc = vec3(contact_point[o + 0], contact_point[o + 1], contact_point[o + 2]);
        vec3 nc = vec3(contact_normal[o + 0], contact_normal[o + 1], contact_normal[o + 2]);
        float dist_n = dot(p - qc, nc);
        if (dist_n < margin) {
            float pen = min(pc.max_push_iter, margin - dist_n);
            p += nc * pen;
            contact_pushed[i] += pen;

            float v_bfric = gp.body_friction * fm;
            if (v_bfric > 0.0) {
                vec3 vc = vec3(contact_vel[o + 0], contact_vel[o + 1], contact_vel[o + 2]);
                vec3 dx_rel = (p - p_prev) - vc * pc.dt;
                vec3 dx_tan = dx_rel - nc * dot(dx_rel, nc);
                float tan_len = length(dx_tan);
                if (tan_len > 1e-8) {
                    p -= dx_tan * min(1.0, (v_bfric * pen) / tan_len);
                }
            }
        }
    }

    if (gp.enable_ground != 0) {
        float min_z = gp.ground_z + margin;
        if (p.z < min_z) {
            float pen = min(pc.max_push_iter, min_z - p.z);
            p.z += pen;
            contact_pushed[i] += pen;

            float v_gfric = gp.ground_friction * fm;
            if (v_gfric > 0.0) {
                float dx = p.x - p_prev.x;
                float dy = p.y - p_prev.y;
                float tlen = sqrt(dx * dx + dy * dy);
                if (tlen > 1e-8) {
                    float f_scale = min(1.0, (v_gfric * pen) / tlen);
                    p.x -= dx * f_scale;
                    p.y -= dy * f_scale;
                }
            }
        }
    }

    pos[o + 0] = p.x; pos[o + 1] = p.y; pos[o + 2] = p.z;
}
#endif

// ===========================================================================
// 25. Inelastic Velocity Update
// ===========================================================================
#ifdef KERNEL_UPDATE_VEL
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float dt;
    float inv_dt;
    float cloth_avg_edge;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float thick_mult[]; };
layout(std430, binding = 3) readonly buffer B3 { float fric_mult[]; };
layout(std430, binding = 4) readonly buffer B4 { float pos[]; };
layout(std430, binding = 5) readonly buffer B5 { float prev_pos[]; };
layout(std430, binding = 6) readonly buffer B6 { float vel_pred[]; };
layout(std430, binding = 7) readonly buffer B7 { int contact_active[]; };
layout(std430, binding = 8) readonly buffer B8 { float contact_point[]; };
layout(std430, binding = 9) readonly buffer B9 { float contact_normal[]; };
layout(std430, binding = 10) readonly buffer B10 { float contact_vel[]; };
layout(std430, binding = 11) readonly buffer B11 { float contact_pushed[]; };
layout(std430, binding = 12) readonly buffer B12 { float sc_normal[]; };
layout(std430, binding = 13) readonly buffer B13 { float sc_pushed[]; };
layout(std430, binding = 14) buffer B14 { float vel[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    GarmentConfig gp = garments[garment_id[i]];
    float g_mag = length(vec3(gp.gravity_x, gp.gravity_y, gp.gravity_z));
    float avg_e = max(1e-5, gp.avg_edge_length);

    int o = i * 3;
    vec3 x = vec3(pos[o + 0], pos[o + 1], pos[o + 2]);
    vec3 x_prev = vec3(prev_pos[o + 0], prev_pos[o + 1], prev_pos[o + 2]);
    vec3 v = (x - x_prev) * pc.inv_dt;

    float pushed = contact_pushed[i];
    float sc_p = sc_pushed[i];

    if (pushed > 0.0 || sc_p > 0.0) {
        vec3 vp = vec3(vel_pred[o + 0], vel_pred[o + 1], vel_pred[o + 2]);
        float margin = max(1e-6, gp.collision_margin + gp.cloth_thickness * thick_mult[i]);
        float fm = fric_mult[i];

        if (sc_p > 0.0) {
            vec3 n_sc = vec3(sc_normal[o + 0], sc_normal[o + 1], sc_normal[o + 2]);
            float vn = dot(v, n_sc);
            float vn_allowed = max(0.0, dot(vp, n_sc));
            if (vn > vn_allowed) {
                v -= n_sc * (vn - vn_allowed);
            }
            float eff_sc_fric = gp.self_friction * fm;
            if (eff_sc_fric > 1e-5 && vn_allowed <= 1e-4) {
                vec3 v_tan = v - n_sc * dot(v, n_sc);
                float v_tan_len = length(v_tan);
                float v_stick_sc = eff_sc_fric * g_mag * pc.dt * 2.0 + 0.25 * avg_e;
                if (v_tan_len < v_stick_sc) {
                    v -= v_tan * 0.5;
                }
            }
        }

        if (pushed > 0.0 && gp.enable_body_collision != 0 && contact_active[i] != 0) {
            vec3 nc = vec3(contact_normal[o + 0], contact_normal[o + 1], contact_normal[o + 2]);
            vec3 vc = vec3(contact_vel[o + 0], contact_vel[o + 1], contact_vel[o + 2]);
            vec3 v_rel = v - vc;
            vec3 vp_rel = vp - vc;

            float vn = dot(v_rel, nc);
            float vn_allowed = max(0.0, dot(vp_rel, nc));
            if (vn > vn_allowed) {
                v_rel -= nc * (vn - vn_allowed);
            } else if (vn < 0.0) {
                v_rel -= nc * vn;
            }

            float eff_bfric = gp.body_friction * fm;
            if (eff_bfric > 1e-5 && vn_allowed <= 1e-4) {
                vec3 v_tan = v_rel - nc * dot(v_rel, nc);
                float v_tan_len = length(v_tan);
                float v_stick = eff_bfric * g_mag * pc.dt * 3.0 + 0.40 * avg_e;
                if (v_tan_len < v_stick) {
                    v_rel -= v_tan;
                }
            }
            v = vc + v_rel;
        } else if (pushed > 0.0 && gp.enable_ground != 0 && x.z <= gp.ground_z + margin + 0.01 * avg_e) {
            float vn_allowed = max(0.0, vp.z);
            if (v.z > vn_allowed) v.z = vn_allowed;
            else if (v.z < 0.0) v.z = 0.0;
            float eff_gfric = gp.ground_friction * fm;
            if (eff_gfric > 1e-5 && vn_allowed <= 1e-4) {
                float v_tan_len = sqrt(v.x * v.x + v.y * v.y);
                float v_stick = eff_gfric * g_mag * pc.dt * 3.0 + 0.40 * avg_e;
                if (v_tan_len < v_stick) {
                    v.x = 0.0;
                    v.y = 0.0;
                }
            }
        }
    }

    float eff_sleep = min(gp.sleep_threshold, 0.35 * g_mag * pc.dt);
    if (eff_sleep > 0.0 && dot(v, v) < eff_sleep * eff_sleep) {
        v = vec3(0.0);
    }
    vel[o + 0] = v.x; vel[o + 1] = v.y; vel[o + 2] = v.z;
}
#endif

// ===========================================================================
// 26. Per-Garment Stretch Reduction & Render Scatter
// ===========================================================================
#ifdef KERNEL_REDUCE_STRETCH
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_edges; } pc;
layout(std430, binding = 0) readonly buffer B0 { int pairs[]; };
layout(std430, binding = 1) readonly buffer B1 { float rest_lengths[]; };
layout(std430, binding = 2) readonly buffer B2 { int garment_id[]; };
layout(std430, binding = 3) readonly buffer B3 { float pos[]; };
layout(std430, binding = 4) buffer B4 { int out_max_ratio_bits[]; };
layout(std430, binding = 5) buffer B5 { int out_vert_ratio_bits[]; };

void main() {
    int e = int(gl_GlobalInvocationID.x);
    if (e >= pc.num_edges) return;
    float l0 = abs(rest_lengths[e]);
    if (l0 <= 1e-6) return;
    int u0 = pairs[e * 2 + 0];
    int v0 = pairs[e * 2 + 1];
    int u = u0 * 3;
    int v = v0 * 3;
    vec3 du = vec3(pos[u] - pos[v], pos[u + 1] - pos[v + 1], pos[u + 2] - pos[v + 2]);
    float ratio = length(du) / l0;
    if (ratio > 0.0) {
        int rbits = floatBitsToInt(ratio);
        atomicMax(out_max_ratio_bits[garment_id[u0]], rbits);
        atomicMax(out_vert_ratio_bits[u0], rbits);
        atomicMax(out_vert_ratio_bits[v0], rbits);
    }
}
#endif

#ifdef KERNEL_SCATTER_RENDER
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_render_verts; } pc;
layout(std430, binding = 0) readonly buffer B0 { int render_to_sim[]; };
layout(std430, binding = 1) readonly buffer B1 { float sim_pos[]; };
layout(std430, binding = 2) buffer B2 { float out_render_pos[]; };
layout(std430, binding = 3) readonly buffer B3 { int sim_vert_ratio_bits[]; };
layout(std430, binding = 4) buffer B4 { float out_render_stretch[]; };

void main() {
    int r = int(gl_GlobalInvocationID.x);
    if (r >= pc.num_render_verts) return;
    int sv = render_to_sim[r];
    int s = sv * 3;
    int o = r * 3;
    out_render_pos[o + 0] = sim_pos[s + 0];
    out_render_pos[o + 1] = sim_pos[s + 1];
    out_render_pos[o + 2] = sim_pos[s + 2];
    int sb = sim_vert_ratio_bits[sv];
    float sr = (sb > 0) ? intBitsToFloat(sb) : 1.0;
    out_render_stretch[r] = max(1.0, sr);
}
#endif
