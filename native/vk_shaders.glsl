// SPDX-License-Identifier: GPL-2.0-or-later
// Universal Vulkan 1.1+ / MoltenVK / SPIRV-Cross Compute Shaders (GLSL 450)
// Mirrors native/kernels.cu physics 1-to-1 while respecting std430 scalar layout,
// 31-buffer Metal argument-table limits, <=256 workgroup size, and deadlock-free BVH refit.

const int GPUXPBD_SH_TABLE_SIZE = 262144;
const int GPUXPBD_SH_TABLE_MASK = 262143;
const float GPUXPBD_FP_SCALE = 1048576.0;
const float GPUXPBD_INV_FP_SCALE = 1.0 / 1048576.0;

// 40 scalar 4-byte fields (160 bytes) — 100% identical binary layout to C++ GpuXpbdGarmentConfig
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

    float constraint_damping;
    int enable_pressure;
    float pressure;
    float volume_scale;
    float volume_compliance;
    float rest_volume;
};

bool is_strand_garment(GarmentConfig gp) {
    return floatBitsToUint(gp.rest_volume) == 0xb3800000u;
}

bool use_strand_rest_contacts(GarmentConfig gp) {
    return is_strand_garment(gp) && gp.hard_pin_mode != 0;
}

// 16 scalar 4-byte fields (64 bytes) — 100% identical binary layout to C++ GpuXpbdForceEffector
struct ForceEffector {
    int kind;
    uint garment_mask;
    float strength;
    float flow;

    float pos_x;
    float pos_y;
    float pos_z;
    float size;

    float dir_x;
    float dir_y;
    float dir_z;
    float noise;

    float min_dist;
    float max_dist;
    float falloff_exp;
    float phase;
};

vec3 v3_normalize_safe(vec3 a, vec3 fallback) {
    float l2 = dot(a, a);
    return (l2 > 1e-18) ? (a * inversesqrt(l2)) : fallback;
}

bool transport_shortest_arc(vec3 before, vec3 after, inout vec3 q) {
    float a2 = dot(before, before), b2 = dot(after, after);
    if (min(a2, b2) <= 1e-16) return false;
    vec3 a = before * inversesqrt(a2), b = after * inversesqrt(b2);
    float c = dot(a, b);
    if (c < -0.999) return false;
    vec3 axis = cross(a, b), first = cross(axis, q);
    q += first + cross(axis, first) / (1.0 + c);
    return true;
}

int sc_hash_coord(ivec3 cell, int level, int table_mask) {
    uint h = (uint(cell.x) * 92837111u) ^ (uint(cell.y) * 689287499u) ^
             (uint(cell.z) * 283923481u) ^ (uint(level) * 0x9e3779b9u);
    return int(h & uint(table_mask));
}

float sc_grid_inv_cell(float base, int level) {
    return level == 31 ? 0.0 : base * intBitsToFloat((127 - level) << 23);
}

ivec3 sc_grid_cell(vec3 p, float inv_cell) {
    if (inv_cell == 0.0) return ivec3(0);
    return ivec3(floor(clamp(p * inv_cell, vec3(-8388608.0), vec3(8388607.0))));
}

bool sc_clip_axis(float p0, float dp, float lo, float hi, inout float t0, inout float t1) {
    if (abs(dp) <= 1e-20) return p0 >= lo && p0 <= hi;
    float a = (lo - p0) / dp;
    float b = (hi - p0) / dp;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    t0 = max(t0, a);
    t1 = min(t1, b);
    return t0 <= t1;
}

bool sc_tube_visits_cell(
    int cx, int cy, int cz, ivec3 query_from, ivec3 query_to,
    vec3 p0, vec3 edge, float pad, float inv
) {
    if (cx < query_from.x || cx > query_to.x ||
        cy < query_from.y || cy > query_to.y ||
        cz < query_from.z || cz > query_to.z) return false;
    float tz0 = 0.0, tz1 = 1.0;
    float zlo = float(cz) / inv - pad;
    float zhi = float(cz + 1) / inv + pad;
    if (!sc_clip_axis(p0.z, edge.z, zlo, zhi, tz0, tz1)) return false;
    float ya = p0.y + edge.y * tz0, yb = p0.y + edge.y * tz1;
    int iy_from = max(query_from.y, sc_grid_cell(vec3(min(ya, yb) - pad, 0.0, 0.0), inv).x);
    int iy_to = min(query_to.y, sc_grid_cell(vec3(max(ya, yb) + pad, 0.0, 0.0), inv).x);
    if (cy < iy_from || cy > iy_to) return false;
    float ty0 = tz0, ty1 = tz1;
    float ylo = float(cy) / inv - pad;
    float yhi = float(cy + 1) / inv + pad;
    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) return false;
    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
    int ix_from = max(query_from.x, sc_grid_cell(vec3(min(xa, xb) - pad, 0.0, 0.0), inv).x);
    int ix_to = min(query_to.x, sc_grid_cell(vec3(max(xa, xb) + pad, 0.0, 0.0), inv).x);
    return cx >= ix_from && cx <= ix_to;
}

bool sc_tube_has_earlier_cell(
    ivec3 current, ivec3 tri_first, ivec3 tri_extent,
    ivec3 query_from, ivec3 query_to, vec3 p0, vec3 edge, float pad, float inv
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

uint sc_ref_x(int ix, int level) { return (uint(ix) << 8) | (uint(level) << 3); }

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
    float theta0, float h_hinge, bool strand,
    out float out_C,
    out vec3 out_g0, out vec3 out_g1, out vec3 out_g2, out vec3 out_g3
) {
    out_C = 0.0;
    out_g0 = vec3(0.0); out_g1 = vec3(0.0); out_g2 = vec3(0.0); out_g3 = vec3(0.0);

    vec3 e = p1 - p0;
    float elen2 = dot(e, e);
    if (elen2 < (strand ? 1e-16 : 1e-14)) return false;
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
    float area_floor = strand ? 1e-18 : 1e-12;
    if (a1 < min_area || a2 < min_area || a1 < area_floor || a2 < area_floor) return false;

    vec3 n1 = raw_n1 / a1;
    vec3 n2 = raw_n2 / a2;

    float sin_t = dot(cross(n1, n2), ehat);
    float cos_t = clamp(dot(n1, n2), -1.0, 1.0);
    float theta = atan(sin_t, cos_t);

    float dtheta = theta - theta0;
    if (dtheta > 3.14159265) dtheta -= 6.28318530;
    else if (dtheta < -3.14159265 || (strand && dtheta == -3.14159265)) dtheta += 6.28318530;

    float abs_dt = abs(dtheta);
    float elen_taper = clamp((elen - 0.35 * h_hinge) / max(1e-6, 0.45 * h_hinge), 0.0, 1.0);
    float taper = strand ? 1.0 : clamp((3.10 - abs_dt) * 2.0, 0.0, 1.0) * elen_taper;
    if (taper <= 1e-5) return false;

    out_C = h_hinge * dtheta * taper;

    float inv_elen2 = inv_elen * inv_elen;
    float s2 = dot(d2, e) * inv_elen2, s3 = dot(d3, e) * inv_elen2;
    float k2 = (h_hinge * elen) / a1, k3 = (h_hinge * elen) / a2;
    if (!strand) {
        s2 = clamp(s2, -1.0, 2.0);
        s3 = clamp(s3, -1.0, 2.0);
        k2 = min(3.0, k2);
        k3 = min(3.0, k3);
    }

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
    int rc_slots;
    int pass;
    float max_coll_margin;
    int num_coll_comps;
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
layout(std430, binding = 13) buffer B13 { int components[]; };
layout(std430, binding = 14) buffer B14 { float rest_clearance[]; };
layout(std430, binding = 15) readonly buffer B15 { int garment_id[]; };
layout(std430, binding = 16) readonly buffer B16 { GarmentConfig garments[]; };
layout(std430, binding = 17) readonly buffer B17 { float thick_mult[]; };
layout(std430, binding = 18) readonly buffer B18 { float coll_tri_mat[]; };
#else
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    int has_collider_bvh;
    int rc_slots;
    float dt;
    float cloth_avg_edge;
    float max_coll_margin;
    int num_coll_comps;
    int num_solid_comps;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass_eff[]; };
layout(std430, binding = 3) readonly buffer B3 { float thick_mult[]; };
layout(std430, binding = 4) readonly buffer B4 { float pos[]; };
layout(std430, binding = 5) readonly buffer B5 { float prev_pos[]; };
layout(std430, binding = 6) buffer B6 { int components[]; };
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
layout(std430, binding = 27) readonly buffer B27 { float coll_tri_mat[]; };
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

const int BODY_LINING_VOTE = 1;
int decode_collider_source_id(int id) { return id < 0 ? ~id : id; }

int collider_source_id_offset(int num_solid_comps) {
    return (4 + num_solid_comps / 32) * pc.num_verts;
}

bool strand_has_body_host(int host_code, int cid, int i, int num_solid_comps) {
    if (cid < 0 || cid >= num_solid_comps) return false;
    // Unsigned negation also handles the overflow-only marker INT_MIN.
    if (cid < 31) return ((0u - uint(host_code)) & (1u << uint(cid))) != 0u;
    int bit = cid - 31;
    uint word = uint(components[(4 + bit / 32) * pc.num_verts + i]);
    return (word & (1u << uint(bit % 32))) != 0u;
}

// Internal bvh_tri payload layout is defined in collider_bvh.h.
const uint BVH_HOMOGENEOUS = 1u << 30;
const uint BVH_QUERY_ELIGIBLE = 1u << 29;
const uint BVH_ANY_NON_SOLID = 1u << 28;
const uint BVH_ANY_SOLID = 1u << 27;
const uint BVH_CID_MASK = (1u << 27) - 1u;

int find_closest_collider_point_bvh(
    vec3 p, float max_search_dist, int cid, bool solid_only, float probe_dist,
    out vec3 out_q, out float out_u, out float out_v, out float out_w, out float out_dist_sq
) {
    bool probing = probe_dist > 0.0 && probe_dist < max_search_dist;
    float max_d2 = max_search_dist * max_search_dist;
    float best_d2 = probing ? probe_dist * probe_dist : max_d2;
    int best_tri = -1;
    vec3 best_q = p;
    uint cid_bit = cid < 0 ? 0u : 1u << (cid % 30);
    float bu = 1.0, bv = 0.0, bw = 0.0;

    int stack[64];
    int sp = 0;
    int next_node = point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0)) <= best_d2 ? 0 : -1;

    while (next_node >= 0 || sp > 0) {
        int node;
        if (next_node >= 0) {
            node = next_node;
            next_node = -1;
        } else {
            node = stack[--sp];
            if (point_aabb_dist_sq(p, load_bvh_min(node), load_bvh_max(node)) > best_d2) continue;
        }
        int tri = bvh_tri[node];
        if (tri >= 0) {
            if (cid >= 0) {
                int mask = coll_tri_open_mask[tri];
                if ((mask >> 8) != cid || (solid_only && (mask & 192) != 0)) continue;
            }
            vec3 a = load_coll_pos(coll_tris[tri * 3 + 0]);
            vec3 b = load_coll_pos(coll_tris[tri * 3 + 1]);
            vec3 c = load_coll_pos(coll_tris[tri * 3 + 2]);
            float u, v, w;
            vec3 q = closest_point_on_triangle(p, a, b, c, u, v, w);
            vec3 dv = p - q;
            float d2 = dot(dv, dv);
            if (d2 < best_d2 || (d2 == best_d2 && tri < best_tri)) {
                best_d2 = d2;
                best_tri = tri;
                best_q = q;
                bu = u; bv = v; bw = w;
            }
        } else {
            if (cid_bit != 0u) {
                uint payload = uint(~tri);
                if ((payload & BVH_HOMOGENEOUS) != 0u) {
                    if ((payload & BVH_CID_MASK) != uint(cid) ||
                        (payload & BVH_QUERY_ELIGIBLE) == 0u || (solid_only && (payload & BVH_ANY_SOLID) == 0u)) continue;
                } else if ((payload & cid_bit) == 0u) continue;
            }
            int lc = bvh_left[node];
            int rc = bvh_right[node];
            float dl = point_aabb_dist_sq(p, load_bvh_min(lc), load_bvh_max(lc));
            float dr = point_aabb_dist_sq(p, load_bvh_min(rc), load_bvh_max(rc));
            bool left_first = dl < dr;
            // Admit the deferred child first as before, including at the stack cap.
            // The immediate child's bound cannot go stale before its visit.
            // Until the probe hits, keep the wide search's deferred stack pressure.
            // A wide-search hit outside the probe could only free more stack slots.
            float admit_d2 = probing && best_tri < 0 ? max_d2 : best_d2;
            if ((left_first ? dr : dl) <= admit_d2 && sp < 63) stack[sp++] = left_first ? rc : lc;
            if (probing && sp == 63) {
                best_tri = -1; // Retry without the probe if the stack cap could affect the result.
                break;
            }
            if ((left_first ? dl : dr) <= best_d2 && sp < 63) next_node = left_first ? lc : rc;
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
    uint pass_code = uint(pc.pass);
    int pass_op = int(pass_code & 3u);
    int num_solid_comps = int(pass_code >> 2);
    int overflow_words = num_solid_comps / 32;
    int overflow = 4 * pc.num_verts;
    int source_ids = collider_source_id_offset(num_solid_comps);
    int votes = source_ids + pc.num_coll_comps;
    if (pass_op == 0) {
        if (i < pc.rc_slots) {
            for (int cid = 0; cid < num_solid_comps; ++cid) components[votes + i * num_solid_comps + cid] = BODY_LINING_VOTE;
        }
        return;
    }
    if (i >= pc.num_verts) return;
    GarmentConfig gp = garments[garment_id[i]];
    bool strand = is_strand_garment(gp);
    if (pass_op == 2) {
        if (strand) return; // Strand hosts are classified per vertex in pass 1.
        int vote_base = votes + components[i] * num_solid_comps;
        uint lining_mask = 0u;
        bool has_lining_host = false;
        for (int cid = 0; cid < num_solid_comps; ++cid) {
            if ((components[vote_base + cid] & BODY_LINING_VOTE) != 0) {
                has_lining_host = true;
                if (cid < 31) lining_mask |= 1u << uint(cid);
            }
        }
        components[pc.num_verts + i] = has_lining_host ? 0 : 1;
        if (has_lining_host) {
            components[2 * pc.num_verts + i] = (num_solid_comps > 31)
                ? (-2147483647 - 1)
                : -int(lining_mask);
        }
        return;
    }

    float tm = thick_mult[i];
    float avg_e = max(1e-5, gp.avg_edge_length);
    float contact_scale = strand ? min(avg_e, max(1e-6, gp.cloth_thickness * tm)) : avg_e;
    float min_rc = strand ? 1e-6 : 0.13 * avg_e;
    float rc_pad = 0.033 * contact_scale;
    float max_base_m = max(gp.collision_margin, pc.max_coll_margin);
    float max_raw_m = max(1e-6, max_base_m + gp.cloth_thickness * tm);
    float init_search = max(avg_e * 17.0, max_raw_m + avg_e);

    vec3 p = vec3(pos[i * 3 + 0], pos[i * 3 + 1], pos[i * 3 + 2]);
    vec3 q;
    float u, v, w, d2;
    int tri = find_closest_collider_point_bvh(p, init_search, -1, false, 0.0, q, u, v, w, d2);
    float fall_rc = max(avg_e * 65.0, max_raw_m * 4.0);
    int n_rc = (pc.rc_slots > 1) ? pc.rc_slots : 1;
    for (int s = 0; s < n_rc; ++s) {
        rest_clearance[s * pc.num_verts + i] = fall_rc;
    }
    int best_inside_cid = -1;
    float best_inside_d2 = 1e30;
    uint lining_mask = 0u;
    bool has_overflow_host = false;
    float strand_depth = min(1e-3, max(2e-4, 0.10 * avg_e));
    if (strand) {
        for (int w = 0; w < overflow_words; ++w) components[overflow + w * pc.num_verts + i] = 0;
    }
    if (num_solid_comps > 0 && point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0)) == 0.0) {
        for (int cid = 0; cid < num_solid_comps; ++cid) {
            if (use_strand_rest_contacts(gp) && components[source_ids + cid] < 0) continue;
            vec3 sq;
            float su, sv, sw, sd2;
            // Closed-component embedding uses the actual nearest face, including crevices.
            bool can_host = strand && components[source_ids + cid] >= 0;
            int solid = find_closest_collider_point_bvh(p, 1e15, cid, !can_host, 0.0, sq, su, sv, sw, sd2);
            bool deep_inside = false;
            if (solid >= 0) {
                vec3 fn, pn, sn;
                int adj;
                bool is_open;
                eval_surface_feature_normal(solid, su, sv, sw, fn, pn, sn, adj, is_open);
                float signed_dist = dot(p - sq, pn);
                if (!is_open && signed_dist < 0.0) {
                    if (can_host && signed_dist < -strand_depth) {
                        if (cid < 31) {
                            lining_mask |= 1u << uint(cid);
                        } else {
                            int bit = cid - 31;
                            int idx = overflow + (bit / 32) * pc.num_verts + i;
                            components[idx] = int(uint(components[idx]) | (1u << uint(bit % 32)));
                            has_overflow_host = true;
                        }
                    } else if ((sd2 < best_inside_d2 || (sd2 == best_inside_d2 && best_inside_cid >= 0 &&
                               decode_collider_source_id(components[source_ids + cid]) <
                               decode_collider_source_id(components[source_ids + best_inside_cid]))) &&
                               (!can_host || (coll_tri_open_mask[solid] & 192) == 0)) {
                        best_inside_d2 = sd2;
                        best_inside_cid = cid;
                    }
                    deep_inside = signed_dist < -0.20 * avg_e;
                }
            }
            if (!strand && !deep_inside) atomicAnd(components[votes + components[i] * num_solid_comps + cid], ~BODY_LINING_VOTE);
        }
    } else if (!strand) {
        int vote_base = votes + components[i] * num_solid_comps;
        for (int cid = 0; cid < num_solid_comps; ++cid) atomicAnd(components[vote_base + cid], ~BODY_LINING_VOTE);
    }
    int recovery_hint = best_inside_cid + 1;
    bool strand_lining = lining_mask != 0u || has_overflow_host;
    if (strand) components[pc.num_verts + i] = strand_lining ? 0 : 1;
    int host_code = strand_lining
        ? (lining_mask != 0u ? -int(lining_mask) : (-2147483647 - 1))
        : recovery_hint;
    components[2 * pc.num_verts + i] = host_code;
    if (strand_lining) components[3 * pc.num_verts + i] = recovery_hint;
    if (tri < 0 || (strand_lining && pc.num_coll_comps == 1)) return;

    vec3 face_n, pseudo_n, smooth_n;
    int adj_tri;
    bool is_open;
    eval_surface_feature_normal(tri, u, v, w, face_n, pseudo_n, smooth_n, adj_tri, is_open);

    bool is_thin_shell = ((coll_tri_open_mask[tri] & 128) != 0);

    if (n_rc == 1 && pc.max_coll_margin <= 0.0 && !strand_lining) {
        float best_rc = fall_rc;
        float d0 = sqrt(d2);
        if (is_open || is_thin_shell) {
            if (strand || d0 > 0.10 * avg_e) {
                best_rc = max(min_rc, d0 - rc_pad);
            }
        } else {
            float s0 = dot(p - q, pseudo_n);
            if (strand ? s0 >= 0.0 : s0 > 0.065 * avg_e) {
                best_rc = max(min_rc, d0 - rc_pad);
            }
        }
        rest_clearance[i] = best_rc;
    } else {
        float r_check = max_raw_m + rc_pad;
        float r_check2 = r_check * r_check;
        int rc_cids[8] = int[8](-1, -1, -1, -1, -1, -1, -1, -1);
        int rc_mqs[8] = int[8](-2, -2, -2, -2, -2, -2, -2, -2);
        int rc_tris[8] = int[8](-1, -1, -1, -1, -1, -1, -1, -1);
        float rc_d2[8] = float[8](1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30);
        float rc_gaps[8] = float[8](1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30);
        vec3 rc_q[8];
        float rc_u[8];
        float rc_v[8];
        float rc_w[8];
        int rc_n = 0;

        int stack[64];
        int sp = 0;
        if (point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0)) <= r_check2) {
            stack[sp++] = 0;
        }
        while (sp > 0) {
            int node = stack[--sp];
            if (point_aabb_dist_sq(p, load_bvh_min(node), load_bvh_max(node)) > r_check2) {
                continue;
            }
            int ltri = bvh_tri[node];
            if (ltri >= 0) {
                int cid = coll_tri_open_mask[ltri] >> 8;
                if (strand_lining && strand_has_body_host(host_code, cid, i, num_solid_comps)) continue;
                float tri_m = coll_tri_mat[ltri * 2 + 0];
                float base_m = (tri_m >= 0.0) ? tri_m : gp.collision_margin;
                float raw_m = max(1e-6, base_m + gp.cloth_thickness * tm);
                float lim_d = raw_m + rc_pad;
                vec3 la = load_coll_pos(coll_tris[ltri * 3 + 0]);
                vec3 lb = load_coll_pos(coll_tris[ltri * 3 + 1]);
                vec3 lc_v = load_coll_pos(coll_tris[ltri * 3 + 2]);
                float lu, lv, lw;
                vec3 lq = closest_point_on_triangle(p, la, lb, lc_v, lu, lv, lw);
                vec3 ldv = p - lq;
                float ld2 = dot(ldv, ldv);
                if (ld2 >= lim_d * lim_d) continue;

                float lgap = sqrt(ld2) - raw_m;
                int mq = (tri_m >= 0.0) ? int(tri_m * 10000.0 + 0.5) : -1;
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
                if (point_aabb_dist_sq(p, load_bvh_min(lc), load_bvh_max(lc)) <= r_check2 && sp < 63) stack[sp++] = lc;
                if (point_aabb_dist_sq(p, load_bvh_min(rc), load_bvh_max(rc)) <= r_check2 && sp < 63) stack[sp++] = rc;
            }
        }

        for (int k = 0; k < rc_n; ++k) {
            int cid = rc_cids[k];
            int dst_slot = (n_rc > 1) ? decode_collider_source_id(components[source_ids + cid]) : 0;
            if (dst_slot < 0 || dst_slot >= n_rc) continue;

            int ltri = rc_tris[k];
            float ld0 = sqrt(rc_d2[k]);
            vec3 lq = rc_q[k];
            vec3 lfn, lpn, lsn;
            int ladj;
            bool lopen;
            eval_surface_feature_normal(ltri, rc_u[k], rc_v[k], rc_w[k], lfn, lpn, lsn, ladj, lopen);
            bool lthin = ((coll_tri_open_mask[ltri] & 128) != 0);
            float cand_rc = fall_rc;
            if (lopen || lthin) {
                if (strand || ld0 > 0.10 * avg_e) {
                    cand_rc = max(min_rc, ld0 - rc_pad);
                }
            } else {
                float ls = dot(p - lq, lpn);
                if (strand ? ls >= 0.0 : ls > 0.065 * avg_e) {
                    cand_rc = max(min_rc, ld0 - rc_pad);
                }
            }
            int rc_idx = dst_slot * pc.num_verts + i;
            if (cand_rc < rest_clearance[rc_idx]) {
                rest_clearance[rc_idx] = cand_rc;
            }
        }
    }
}
#endif

// ===========================================================================
// 7. Detect Body Contacts
// ===========================================================================
#ifdef KERNEL_DETECT_CONTACTS
bool body_candidate_beats(bool inside, float rank, int tri, bool best_inside, float best_rank, int best_tri) {
    if (inside != best_inside) return inside;
    return rank < best_rank - 1e-7 || (abs(rank - best_rank) <= 1e-7 && tri < best_tri);
}

void store_contact(int cidx, int act_code, vec3 cp, vec3 cn, vec3 cv) {
    int o = cidx * 3;
    contact_active[cidx] = act_code;
    contact_point[o + 0] = cp.x; contact_point[o + 1] = cp.y; contact_point[o + 2] = cp.z;
    contact_normal[o + 0] = cn.x; contact_normal[o + 1] = cn.y; contact_normal[o + 2] = cn.z;
    contact_vel[o + 0] = cv.x; contact_vel[o + 1] = cv.y; contact_vel[o + 2] = cv.z;
}

float load_comp_rc_allow(int cid, int vert_idx, float rc_extra) {
    float base_rc = 1e6;
    if (pc.rc_slots <= 1) {
        base_rc = rest_clearance[vert_idx];
    } else if (cid >= 0 && cid < pc.num_coll_comps) {
        int slot = decode_collider_source_id(components[collider_source_id_offset(pc.num_solid_comps) + cid]);
        if (slot < pc.rc_slots) base_rc = rest_clearance[slot * pc.num_verts + vert_idx];
    }
    return base_rc + rc_extra;
}

bool body_inside_lining_host(int vert_idx, int inside_hint, int collider_cid) {
    if (inside_hint >= 0 || collider_cid < 0 || collider_cid >= pc.num_solid_comps) return false;
    if (inside_hint == (-2147483647 - 1)) {
        int cloth_cid = components[vert_idx];
        int votes = collider_source_id_offset(pc.num_solid_comps) + pc.num_coll_comps;
        return (components[votes + cloth_cid * pc.num_solid_comps + collider_cid] & BODY_LINING_VOTE) != 0;
    }
    if (collider_cid >= 31) return false;
    uint host_mask = uint(-inside_hint);
    return (host_mask & (1u << uint(collider_cid))) != 0u;
}

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    contact_pushed[i] = 0.0;
    int i1 = pc.num_verts + i;
    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    bool strand = is_strand_garment(gp);
    int inside_hint = components[2 * pc.num_verts + i];
    bool strand_lining = strand && inside_hint < 0;
    if (pc.has_collider_bvh == 0 || gp.enable_body_collision == 0 || inv_mass_eff[i] <= 0.0 ||
        (strand_lining && pc.num_coll_comps == 1)) {
        contact_active[i] = 0;
        contact_active[i1] = 0;
        return;
    }

    int po = i * 3;
    vec3 p = vec3(pos[po + 0], pos[po + 1], pos[po + 2]);
    vec3 p_prev = vec3(prev_pos[po + 0], prev_pos[po + 1], prev_pos[po + 2]);
    float tm = thick_mult[i];
    float avg_e = max(1e-5, gp.avg_edge_length);
    float contact_scale = strand ? min(avg_e, max(1e-6, gp.cloth_thickness * tm)) : avg_e;
    float rc_extra = (!strand && tm > 1.001) ? gp.cloth_thickness * (tm - 1.0) : 0.0;
    float solver_margin = max(1e-6, gp.collision_margin + gp.cloth_thickness * tm);
    float step_move = length(p - p_prev);
    float lookahead = max(step_move, min(avg_e * 2.7, max(avg_e, step_move * 2.0 + avg_e * 0.8)));
    int recovery_idx = (strand_lining ? 3 : 2) * pc.num_verts + i;
    int recovery_hint = strand_lining ? components[recovery_idx] : inside_hint;
    int next_inside = strand_lining ? 0 : min(0, inside_hint);
    float inside_d2 = 1e30;

    int comp_ids[8] = int[8](-1, -1, -1, -1, -1, -1, -1, -1);
    int comp_mqs[8] = int[8](-2, -2, -2, -2, -2, -2, -2, -2);
    int comp_tris[8] = int[8](-1, -1, -1, -1, -1, -1, -1, -1);
    float comp_d2[8] = float[8](1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30);
    float comp_gaps[8] = float[8](1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30);
    vec3 comp_q[8];
    float comp_u[8];
    float comp_v[8];
    float comp_w[8];
    int num_comps = 0;

    // Only a tracked interior needs a nearest-solid query beyond the lookahead.
    int tracked_cid = -1;
    if (recovery_hint > 0 && recovery_hint <= pc.num_solid_comps &&
        point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0)) == 0.0) {
        int cid = recovery_hint - 1;
        float near_rad = max(solver_margin * 2.5 + lookahead, avg_e * 4.0);
        int tri = find_closest_collider_point_bvh(p, 1e15, cid, true, near_rad,
            comp_q[0], comp_u[0], comp_v[0], comp_w[0], comp_d2[0]);
        if (tri < 0 && near_rad < 1e15) {
            tri = find_closest_collider_point_bvh(p, 1e15, cid, true, 0.0,
                comp_q[0], comp_u[0], comp_v[0], comp_w[0], comp_d2[0]);
        }
        if (tri >= 0) {
            tracked_cid = cid;
            comp_tris[0] = tri;
            comp_gaps[0] = -1e30;
            num_comps = 1;
        }
    }
    if (pc.has_collider_bvh == 1 && num_comps == 0) {
        float rc_allow0 = load_comp_rc_allow(0, i, rc_extra);
        float tri0_m = coll_tri_mat[0];
        float base0_m = (tri0_m >= 0.0) ? tri0_m : gp.collision_margin;
        float raw0_m = max(1e-6, base0_m + gp.cloth_thickness * tm);
        float eff0_m = min(raw0_m, rc_allow0);
        float single_rad = (tri0_m >= 0.0) ? max(eff0_m * 1.8, eff0_m + lookahead) : (eff0_m + lookahead);
        vec3 q0;
        float u0, v0, w0, d2_0;
        int tri0 = find_closest_collider_point_bvh(p, single_rad, -1, false, 0.0, q0, u0, v0, w0, d2_0);
        if (tri0 >= 0) {
            comp_tris[0] = tri0;
            comp_d2[0] = d2_0;
            comp_q[0] = q0;
            comp_u[0] = u0; comp_v[0] = v0; comp_w[0] = w0;
            num_comps = 1;
        }
    } else if (pc.has_collider_bvh != 1) {
        float search_base_m = max(gp.collision_margin, pc.max_coll_margin);
        float max_raw_m = max(1e-6, search_base_m + gp.cloth_thickness * tm);
        float global_max_rad = max(max_raw_m * 1.8, max_raw_m + lookahead);
        float global_max_rad2 = global_max_rad * global_max_rad;
        // Mode 2 excludes a mix of default and custom margins, not all-custom input.
        bool tighten = pc.has_collider_bvh == 2 && coll_tri_mat[0] < 0.0;

        int stack[64];
        int sp = 0;
        float next_d2 = point_aabb_dist_sq(p, load_bvh_min(0), load_bvh_max(0));
        int next_node = next_d2 <= global_max_rad2 ? 0 : -1;

        while (next_node >= 0 || sp > 0) {
            bool deferred = next_node < 0;
            int node = deferred ? stack[--sp] : next_node;
            next_node = -1;

            int tri = bvh_tri[node];
            int mask = tri >= 0 ? coll_tri_open_mask[tri] : 0;
            uint payload = uint(~tri);
            int cid = tri >= 0 ? mask >> 8 :
                ((payload & BVH_HOMOGENEOUS) != 0u ? int(payload & BVH_CID_MASK) : -1);
            // Preserve stack admission; a deferred node's matching slot can change before its visit.
            if (cid >= 0 && (cid == tracked_cid ||
                (strand_lining && strand_has_body_host(inside_hint, cid, i, pc.num_solid_comps)))) continue;
            const uint surface_bits = BVH_ANY_SOLID | BVH_ANY_NON_SOLID;
            if (tighten && tri < 0 && cid >= 0 && (payload & surface_bits) != surface_bits) {
                int mq = (payload & BVH_ANY_SOLID) != 0u ? -2 : -1;
                int slot = -1;
                for (int s = 0; s < num_comps; ++s) {
                    if (comp_ids[s] == cid && comp_mqs[s] == mq) {
                        slot = s;
                        break;
                    }
                }
                if (slot >= 0) {
                    float node_d2 = deferred ? point_aabb_dist_sq(p, load_bvh_min(node), load_bvh_max(node)) : next_d2;
                    if (node_d2 > comp_d2[slot]) continue;
                }
            }
            if (tri >= 0) {
                bool solid = (mask & 192) == 0;
                float rc_allow_c = load_comp_rc_allow(cid, i, rc_extra);
                float tri_m = coll_tri_mat[tri * 2 + 0];
                float true_base_m = (tri_m >= 0.0) ? tri_m : gp.collision_margin;
                float raw_m = max(1e-6, true_base_m + gp.cloth_thickness * tm);
                float eff_margin = min(raw_m, rc_allow_c);
                float tri_rad = solid ? global_max_rad : max(eff_margin * 1.8, eff_margin + lookahead);

                int c0 = coll_tris[tri * 3 + 0];
                int c1 = coll_tris[tri * 3 + 1];
                int c2 = coll_tris[tri * 3 + 2];
                float u, v, w;
                vec3 q = closest_point_on_triangle(
                    p, load_coll_pos(c0), load_coll_pos(c1), load_coll_pos(c2), u, v, w
                );
                vec3 dvec_l = p - q;
                float d2 = dot(dvec_l, dvec_l);
                if (d2 >= tri_rad * tri_rad) continue;

                // Material regions cannot nominate a farther escape face on a solid.
                int mq = solid ? -2 : ((tri_m >= 0.0) ? int(tri_m * 10000.0 + 0.5) : -1);
                int slot = -1;
                for (int s = 0; s < num_comps; ++s) {
                    if (comp_ids[s] == cid && comp_mqs[s] == mq) {
                        slot = s;
                        break;
                    }
                }
                if (slot >= 0 && !(d2 < comp_d2[slot] || (d2 == comp_d2[slot] && tri < comp_tris[slot]))) continue;
                float eff_gap = sqrt(d2) - eff_margin;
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
                int lc = bvh_left[node];
                int rc = bvh_right[node];
                float dl = point_aabb_dist_sq(p, load_bvh_min(lc), load_bvh_max(lc));
                float dr = point_aabb_dist_sq(p, load_bvh_min(rc), load_bvh_max(rc));
                bool left_first = dl < dr;
                if ((left_first ? dr : dl) <= global_max_rad2 && sp < 63) stack[sp++] = left_first ? rc : lc;
                float near_d2 = left_first ? dl : dr;
                if (near_d2 <= global_max_rad2 && sp < 63) {
                    next_node = left_first ? lc : rc;
                    next_d2 = near_d2;
                }
            }
        }
    }

    int best0_act = 0, best0_tri = 2147483647;
    bool best0_inside = false;
    float best0_gap = 1e30;
    vec3 best0_pt = p, best0_n = vec3(0.0, 0.0, 1.0), best0_vel = vec3(0.0);

    int best1_act = 0, best1_tri = 2147483647;
    bool best1_inside = false;
    float best1_gap = 1e30;
    vec3 best1_pt = p, best1_n = vec3(0.0, 0.0, 1.0), best1_vel = vec3(0.0);

    for (int k = 0; k < num_comps; ++k) {
        int tri = comp_tris[k];
        int open_mask = coll_tri_open_mask[tri];
        int cid = open_mask >> 8;
        vec3 q = comp_q[k];
        float u = comp_u[k], v = comp_v[k], w = comp_w[k];
        float d2 = comp_d2[k];
        float dist = sqrt(d2);
        vec3 dvec = p - q;

        float rc_allow_k = load_comp_rc_allow(cid, i, rc_extra);
        float tri_m = coll_tri_mat[tri * 2 + 0];
        float true_base_m = (tri_m >= 0.0) ? tri_m : gp.collision_margin;
        float raw_m = max(1e-6, true_base_m + gp.cloth_thickness * tm);
        float eff_margin = min(raw_m, rc_allow_k);

        vec3 face_n, pseudo_n, smooth_n;
        int adj_tri;
        bool is_open;
        eval_surface_feature_normal(tri, u, v, w, face_n, pseudo_n, smooth_n, adj_tri, is_open);

        int c0 = coll_tris[tri * 3 + 0];
        int c1 = coll_tris[tri * 3 + 1];
        int c2 = coll_tris[tri * 3 + 2];
        vec3 v_coll = vec3(coll_vel[c0 * 3 + 0], coll_vel[c0 * 3 + 1], coll_vel[c0 * 3 + 2]) * u +
                      vec3(coll_vel[c1 * 3 + 0], coll_vel[c1 * 3 + 1], coll_vel[c1 * 3 + 2]) * v +
                      vec3(coll_vel[c2 * 3 + 0], coll_vel[c2 * 3 + 1], coll_vel[c2 * 3 + 2]) * w;

        bool is_thin_shell = ((open_mask & 128) != 0);

        bool cand_ok = false;
        bool cand_inside = false;
        float cand_gap = 1e30;
        vec3 cand_pt = q;
        vec3 cand_n = smooth_n;

        if (is_open || is_thin_shell) {
            float rim_margin = (is_thin_shell && tri_m < 0.0) ? min(eff_margin, max(0.26 * contact_scale, eff_margin * 0.55)) : eff_margin;
            if (dist < rim_margin * 1.6) {
                vec3 a_prev = vec3(coll_pos_prev_sub[c0 * 3 + 0], coll_pos_prev_sub[c0 * 3 + 1], coll_pos_prev_sub[c0 * 3 + 2]);
                vec3 b_prev = vec3(coll_pos_prev_sub[c1 * 3 + 0], coll_pos_prev_sub[c1 * 3 + 1], coll_pos_prev_sub[c1 * 3 + 2]);
                vec3 c_prev = vec3(coll_pos_prev_sub[c2 * 3 + 0], coll_pos_prev_sub[c2 * 3 + 1], coll_pos_prev_sub[c2 * 3 + 2]);
                vec3 q_prev = a_prev * u + b_prev * v + c_prev * w;
                vec3 dvec_prev = p_prev - q_prev;
                float prev_len = length(dvec_prev);

                vec3 n_rim = (dist > 0.005 * contact_scale) ? (dvec / dist) : smooth_n;
                if (prev_len > 0.005 * contact_scale && dot(n_rim, dvec_prev) < 0.0) {
                    n_rim = dvec_prev / prev_len;
                }
                float target_gap = rim_margin;
                if (use_strand_rest_contacts(gp)) {
                    target_gap = min(target_gap, dot(n_rim, dvec_prev));
                    if (dot(n_rim, dvec) >= target_gap) continue;
                }
                cand_ok = true;
                cand_gap = strand ? dot(n_rim, dvec) - target_gap : dist - rim_margin;
                cand_pt = q - n_rim * (solver_margin - target_gap);
                cand_n = n_rim;
            }
        } else {
            float signed_dist = dot(dvec, pseudo_n);
            float margin_shift = solver_margin - eff_margin;
            if (use_strand_rest_contacts(gp) && components[collider_source_id_offset(pc.num_solid_comps) + cid] < 0) {
                if (signed_dist >= eff_margin) continue;
                vec3 pa = vec3(coll_pos_prev_sub[c0 * 3 + 0], coll_pos_prev_sub[c0 * 3 + 1], coll_pos_prev_sub[c0 * 3 + 2]);
                vec3 pb = vec3(coll_pos_prev_sub[c1 * 3 + 0], coll_pos_prev_sub[c1 * 3 + 1], coll_pos_prev_sub[c1 * 3 + 2]);
                vec3 pcv = vec3(coll_pos_prev_sub[c2 * 3 + 0], coll_pos_prev_sub[c2 * 3 + 1], coll_pos_prev_sub[c2 * 3 + 2]);
                vec3 q_prev = pa * u + pb * v + pcv * w;
                vec3 old_n = v3_normalize_safe(cross(pb - pa, pcv - pa), face_n);
                vec3 prev_n = pseudo_n;
                transport_shortest_arc(face_n, old_n, prev_n);
                float target_gap = min(eff_margin, dot(p_prev - q_prev, prev_n));
                if (signed_dist >= target_gap) continue;
                cand_ok = true;
                cand_gap = signed_dist - target_gap;
                cand_n = pseudo_n;
                cand_pt = q - cand_n * (solver_margin - target_gap);
            } else if (signed_dist >= 0.0) {
                if (dist < eff_margin * 1.8) {
                    vec3 n_out = (dist > 1e-6) ? (dvec / dist) : smooth_n;
                    if (dot(n_out, pseudo_n) < 0.1) n_out = smooth_n;
                    cand_ok = true;
                    cand_gap = dist - eff_margin;
                    cand_pt = q - n_out * margin_shift;
                    cand_n = n_out;
                }
            } else if ((open_mask & 64) == 0 && (strand || components[pc.num_verts + i] > 0 ||
                       !body_inside_lining_host(i, inside_hint, cid))) {
                if ((strand || inside_hint >= 0) && d2 < inside_d2) {
                    next_inside = cid + 1;
                    inside_d2 = d2;
                }
                cand_ok = cand_inside = true;
                cand_gap = dist;
                cand_n = (dot(smooth_n, pseudo_n) > 0.0 && dot(dvec, smooth_n) < 0.5 * (eff_margin + signed_dist)) ? smooth_n : pseudo_n;
                cand_pt = q - cand_n * margin_shift;
                vec3 p_safe = p_prev + v_coll * pc.dt;
                vec3 back = p_safe - p;
                if (dot(back, pseudo_n) < -1e-5 * contact_scale && dot(back, back) > max(d2, 0.16 * contact_scale * contact_scale)) {
                    // Use the old point's nearest feature, not the current tangent plane.
                    vec3 sq;
                    float su, sv, sw, sd2;
                    float near_safe = length(p_safe - q) * 1.05 + solver_margin;
                    int st = find_closest_collider_point_bvh(p_safe, 1e15, cid, true, near_safe, sq, su, sv, sw, sd2);
                    if (st < 0 && near_safe < 1e15) {
                        st = find_closest_collider_point_bvh(p_safe, 1e15, cid, true, 0.0, sq, su, sv, sw, sd2);
                    }
                    if (st >= 0) {
                        vec3 sfn, spn, ssn;
                        int sadj;
                        bool sopen;
                        eval_surface_feature_normal(st, su, sv, sw, sfn, spn, ssn, sadj, sopen);
                        if (dot(p_safe - sq, spn) >= 0.0) {
                            cand_n = back / length(back);
                            cand_pt = p_safe - cand_n * solver_margin;
                        }
                    }
                }
            }
        }

        if (!cand_ok) continue;

        float tri_f = coll_tri_mat[tri * 2 + 1];
        float eff_base_fric = (tri_f < 0.0)
            ? gp.body_friction
            : ((gp.body_friction <= 0.0 || tri_f <= 0.0) ? 0.0 : sqrt(gp.body_friction * tri_f));
        int act_code = (tri_f < 0.0) ? 1 : (2 + int(roundEven(clamp(eff_base_fric, 0.0, 10.0) * 65536.0)));

        bool beats0 = best0_act == 0 || body_candidate_beats(cand_inside, cand_gap, tri, best0_inside, best0_gap, best0_tri);
        if (beats0) {
            if (best0_act > 0 && dot(cand_n, best0_n) < 0.70) {
                best1_act = best0_act; best1_tri = best0_tri; best1_gap = best0_gap;
                best1_inside = best0_inside;
                best1_pt = best0_pt; best1_n = best0_n; best1_vel = best0_vel;
            } else if (best1_act > 0 && dot(cand_n, best1_n) >= 0.70) {
                best1_act = 0; best1_tri = 2147483647; best1_gap = 1e30;
            }
            best0_act = act_code; best0_tri = tri; best0_gap = cand_gap;
            best0_inside = cand_inside;
            best0_pt = cand_pt; best0_n = cand_n; best0_vel = v_coll;
        } else if (dot(cand_n, best0_n) < 0.70) {
            bool beats1 = best1_act == 0 || body_candidate_beats(cand_inside, cand_gap, tri, best1_inside, best1_gap, best1_tri);
            if (beats1) {
                best1_act = act_code; best1_tri = tri; best1_gap = cand_gap;
                best1_inside = cand_inside;
                best1_pt = cand_pt; best1_n = cand_n; best1_vel = v_coll;
            }
        }
    }

    components[recovery_idx] = next_inside;
    if (best0_act > 0) {
        store_contact(i, best0_act, best0_pt, best0_n, best0_vel);
    } else {
        contact_active[i] = 0;
    }
    if (best1_act > 0) {
        store_contact(i1, best1_act, best1_pt, best1_n, best1_vel);
    } else {
        contact_active[i1] = 0;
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
    bool do_wind = (gp.enable_wind != 0);
    bool do_press = (gp.enable_pressure != 0 && abs(gp.pressure) > 1e-6);
    if (!do_wind && !do_press) return;

    int i1 = sim_tris[t * 3 + 1];
    int i2 = sim_tris[t * 3 + 2];

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    if (i1 == i2) {
        if (!do_wind) return;
        vec3 e = p1 - p0;
        float len = length(e);
        if (len < 1e-8) return;
        vec3 tangent = e / len;
        vec3 v0 = vec3(vel[i0 * 3 + 0], vel[i0 * 3 + 1], vel[i0 * 3 + 2]);
        vec3 v1 = vec3(vel[i1 * 3 + 0], vel[i1 * 3 + 1], vel[i1 * 3 + 2]);
        vec3 rel = vec3(gp.wind_vel_x, gp.wind_vel_y, gp.wind_vel_z) - 0.5 * (v0 + v1);
        vec3 along = tangent * dot(rel, tangent);
        vec3 across = rel - along;
        float area = max(2.0 * max(1e-4, gp.cloth_thickness), 0.002) * len;
        vec3 half_force = 0.5 * area * (across * (gp.air_drag * length(across)) + along * (gp.air_lift * length(rel)));
        // A guide point has at most two incident capsules.
        half_force = clamp(half_force, vec3(-1023.0), vec3(1023.0));
        add_force_fp(i0, half_force);
        add_force_fp(i1, half_force);
        return;
    }
    vec3 p2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);

    vec3 cross_e = cross(p1 - p0, p2 - p0);
    float double_area = length(cross_e);
    if (double_area < 1e-10) return;

    vec3 f_tot = do_press ? (cross_e * (0.5 * gp.pressure)) : vec3(0.0);

    if (do_wind) {
        vec3 n = cross_e / double_area;
        float area = 0.5 * double_area;
        vec3 v0 = vec3(vel[i0 * 3 + 0], vel[i0 * 3 + 1], vel[i0 * 3 + 2]);
        vec3 v1 = vec3(vel[i1 * 3 + 0], vel[i1 * 3 + 1], vel[i1 * 3 + 2]);
        vec3 v2 = vec3(vel[i2 * 3 + 0], vel[i2 * 3 + 1], vel[i2 * 3 + 2]);
        vec3 v_tri = (v0 + v1 + v2) * (1.0 / 3.0);
        vec3 v_wind = vec3(gp.wind_vel_x, gp.wind_vel_y, gp.wind_vel_z);
        vec3 v_rel = v_wind - v_tri;
        float v_speed = length(v_rel);
        if (v_speed >= 1e-5) {
            float vn = dot(v_rel, n);
            vec3 f_normal = n * (gp.air_drag * area * v_speed * vn);
            vec3 v_tan = v_rel - n * vn;
            vec3 f_lift = v_tan * (gp.air_lift * area * v_speed * abs(vn));
            f_tot += f_normal + f_lift;
        }
    }

    vec3 f_third = f_tot * (1.0 / 3.0);
    add_force_fp(i0, f_third);
    add_force_fp(i1, f_third);
    add_force_fp(i2, f_third);
}
#endif

// ===========================================================================
// 9. Semi-Implicit Prediction & Spatial Force Fields
// ===========================================================================
#ifdef KERNEL_PREDICT
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float dt;
    float alpha;
    int num_effectors;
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
layout(std430, binding = 13) readonly buffer B13 { ForceEffector effectors[]; };
layout(std430, binding = 14) readonly buffer B14 { uint garment_eff_mask[]; };

float hash3_f32(int ix, int iy, int iz, uint seed) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(iz) * 2147483647u + seed;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return float(h & 0x00FFFFFFu) * (2.0 / 16777215.0) - 1.0;
}

float smooth_value_noise3d(vec3 p, uint seed) {
    ivec3 ip = ivec3(floor(p));
    vec3 f = p - vec3(ip);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float c000 = hash3_f32(ip.x, ip.y, ip.z, seed);
    float c100 = hash3_f32(ip.x + 1, ip.y, ip.z, seed);
    float c010 = hash3_f32(ip.x, ip.y + 1, ip.z, seed);
    float c110 = hash3_f32(ip.x + 1, ip.y + 1, ip.z, seed);
    float c001 = hash3_f32(ip.x, ip.y, ip.z + 1, seed);
    float c101 = hash3_f32(ip.x + 1, ip.y, ip.z + 1, seed);
    float c011 = hash3_f32(ip.x, ip.y + 1, ip.z + 1, seed);
    float c111 = hash3_f32(ip.x + 1, ip.y + 1, ip.z + 1, seed);
    float x00 = mix(c000, c100, u.x);
    float x10 = mix(c010, c110, u.x);
    float x01 = mix(c001, c101, u.x);
    float x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

vec3 eval_turbulence_vec3(vec3 q) {
    vec3 q2 = q * 2.03;
    return vec3(
        smooth_value_noise3d(q, 0u) + 0.5 * smooth_value_noise3d(q2, 17u),
        smooth_value_noise3d(q, 1013904223u) + 0.5 * smooth_value_noise3d(q2, 1013904241u),
        smooth_value_noise3d(q, 2246822519u) + 0.5 * smooth_value_noise3d(q2, 2246822533u)
    );
}

vec3 eval_spatial_effectors_acc(vec3 x, vec3 v, int gid, uint g_eff_mask, int num_eff) {
    vec3 acc = vec3(0.0);
    bool use_explicit_mask = ((g_eff_mask & 0x80000000u) != 0u);
    if (use_explicit_mask && (g_eff_mask & 0x7FFFFFFFu) == 0u) {
        return acc;
    }
    uint legacy_g_bit = (gid < 31) ? (1u << uint(gid)) : 0x80000000u;

    for (int e = 0; e < num_eff; ++e) {
        ForceEffector ef = effectors[e];
        if (ef.kind <= 0) continue;
        if (use_explicit_mask) {
            if (e >= 31 || (g_eff_mask & (1u << uint(e))) == 0u) continue;
        } else if (ef.garment_mask != 0u && (ef.garment_mask & legacy_g_bit) == 0u) {
            continue;
        }
        vec3 epos = vec3(ef.pos_x, ef.pos_y, ef.pos_z);
        vec3 edir = vec3(ef.dir_x, ef.dir_y, ef.dir_z);
        vec3 r_vec = x - epos;
        float r_len = length(r_vec);
        if (ef.max_dist > 0.0 && r_len > ef.max_dist) continue;

        float atten = 1.0;
        if (ef.falloff_exp > 0.0) {
            float d_eff = max(0.0, r_len - max(0.0, ef.min_dist));
            atten = pow(1.0 + d_eff, -ef.falloff_exp);
        }
        if (atten <= 1e-6) continue;

        if (ef.kind == 1) {
            vec3 w_vel = edir * (ef.strength * atten);
            if (ef.noise > 0.0) {
                float inv_sz = 1.0 / max(0.05, ef.size);
                vec3 q = x * inv_sz + vec3(ef.phase * 1.3, ef.phase * 0.9, ef.phase * 1.7);
                w_vel += eval_turbulence_vec3(q) * (ef.noise * abs(ef.strength) * 0.35 * atten);
            }
            vec3 v_rel = w_vel - v;
            acc += v_rel * (0.45 * length(v_rel));
        } else if (ef.kind == 2) {
            vec3 r_hat = (r_len > 1e-4) ? (r_vec / r_len) : vec3(0.0, 0.0, 1.0);
            float core = r_len / (r_len + 0.02);
            acc += (r_hat * (ef.strength * core) - v * ef.flow) * atten;
        } else if (ef.kind == 3) {
            float ax_proj = dot(r_vec, edir);
            vec3 r_perp = r_vec - edir * ax_proj;
            float rp_len = length(r_perp);
            float r_core = max(0.04, ef.size * 0.20);
            vec3 swirl = cross(edir, r_perp) / max(rp_len, r_core);
            vec3 in_dir = (rp_len > 1e-4) ? (-r_perp / rp_len) : vec3(0.0);
            acc += (swirl * ef.strength + in_dir * (ef.flow * abs(ef.strength))) * atten;
        } else if (ef.kind == 4) {
            float inv_sz = 1.0 / max(0.02, ef.size);
            vec3 q = x * inv_sz + vec3(ef.phase * 1.7, ef.phase * 1.3, ef.phase * 2.1);
            vec3 turb = eval_turbulence_vec3(q);
            acc += (turb * ef.strength - v * ef.flow) * atten;
        } else if (ef.kind == 5) {
            acc += (-r_vec * ef.strength - v * ef.flow) * atten;
        }
    }
    return acc;
}

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    sc_pushed[i] = 0.0;
    int o = i * 3;
    vec3 x = vec3(pos[o + 0], pos[o + 1], pos[o + 2]);
    prev_pos[o + 0] = x.x; prev_pos[o + 1] = x.y; prev_pos[o + 2] = x.z;

    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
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
    vec3 acc = g + f_ext * w;
    if (pc.num_effectors > 0) {
        acc += eval_spatial_effectors_acc(x, v, gid, garment_eff_mask[gid], pc.num_effectors);
    }
    v += acc * pc.dt;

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
layout(std430, binding = 8) readonly buffer B8 { float prev_pos[]; };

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
    GarmentConfig gp = garments[garment_id[i0]];
    float raw_l0 = rest_lengths[cid];
    if (raw_l0 == 0.0 && pc.constraint_kind != 1 && is_strand_garment(gp)) {
        vec3 corr = diff / w_sum;
        if (w0 > 0.0) {
            vec3 n0 = p0 - corr * w0;
            pos[i0 * 3 + 0] = n0.x; pos[i0 * 3 + 1] = n0.y; pos[i0 * 3 + 2] = n0.z;
        }
        if (w1 > 0.0) {
            vec3 n1 = p1 + corr * w1;
            pos[i1 * 3 + 0] = n1.x; pos[i1 * 3 + 1] = n1.y; pos[i1 * 3 + 2] = n1.z;
        }
        return;
    }
    float len = length(diff);
    if (len < 1e-8) return;

    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
    float omega = (pc.constraint_kind == 0) ? gp.sor_omega : 1.0;

    bool is_diag_unilateral = (raw_l0 < 0.0);
    float C = len - abs(raw_l0) * rest_scale;
    if (pc.constraint_kind == 2 && C <= 0.0) return;

    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    if (is_diag_unilateral && C <= 0.0 && lam == 0.0) {
        if (pc.is_first_iter != 0) lambdas[cid] = 0.0;
        return;
    }

    float eff_comp = (base_comp * pc.inv_dt2) * comp_mult[cid];
    float gamma = (pc.constraint_kind == 2) ? 0.0 : max(0.0, gp.constraint_damping);
    float dlam;
    if (gamma > 0.0) {
        vec3 pp0 = vec3(prev_pos[i0 * 3 + 0], prev_pos[i0 * 3 + 1], prev_pos[i0 * 3 + 2]);
        vec3 pp1 = vec3(prev_pos[i1 * 3 + 0], prev_pos[i1 * 3 + 1], prev_pos[i1 * 3 + 2]);
        float damp_c = gamma * (dot(diff, (p0 - pp0) - (p1 - pp1)) / len);
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0 + gamma) * w_sum + eff_comp);
    } else {
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    }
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
layout(std430, binding = 10) readonly buffer B10 { float prev_pos[]; };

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
    GarmentConfig gp = garments[garment_id[i0]];
    float raw_l0 = rest_lengths[cid];
    if (raw_l0 == 0.0 && pc.constraint_kind != 1 && is_strand_garment(gp)) {
        vec3 corr = diff / w_sum;
        if (w0 > 0.0) accum_j(i0, corr * (-w0));
        if (w1 > 0.0) accum_j(i1, corr * w1);
        return;
    }
    float len = length(diff);
    if (len < 1e-8) return;

    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;

    bool is_diag_unilateral = (raw_l0 < 0.0);
    float C = len - abs(raw_l0) * rest_scale;
    if (pc.constraint_kind == 2 && C <= 0.0) return;

    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    if (is_diag_unilateral && C <= 0.0 && lam == 0.0) {
        if (pc.is_first_iter != 0) lambdas[cid] = 0.0;
        return;
    }

    float eff_comp = (base_comp * pc.inv_dt2) * comp_mult[cid];
    float gamma = (pc.constraint_kind == 2) ? 0.0 : max(0.0, gp.constraint_damping);
    float dlam;
    if (gamma > 0.0) {
        vec3 pp0 = vec3(prev_pos[i0 * 3 + 0], prev_pos[i0 * 3 + 1], prev_pos[i0 * 3 + 2]);
        vec3 pp1 = vec3(prev_pos[i1 * 3 + 0], prev_pos[i1 * 3 + 1], prev_pos[i1 * 3 + 2]);
        float damp_c = gamma * (dot(diff, (p0 - pp0) - (p1 - pp1)) / len);
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0 + gamma) * w_sum + eff_comp);
    } else {
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
    }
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
// 13-14. Damped Graph-Colored / Overflow XPBD Bending
// ===========================================================================
#if defined(KERNEL_SOLVE_BEND_GS) || defined(KERNEL_SOLVE_BEND_JACOBI)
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
#ifdef KERNEL_SOLVE_BEND_GS
layout(std430, binding = 6) buffer B6 { float pos[]; };
layout(std430, binding = 7) buffer B7 { float lambdas[]; };
layout(std430, binding = 8) readonly buffer B8 { float prev_pos[]; };

void add_pos(int vid, vec3 d) {
    int o = vid * 3;
    pos[o + 0] += d.x; pos[o + 1] += d.y; pos[o + 2] += d.z;
}
#else
layout(std430, binding = 6) readonly buffer B6 { float pos[]; };
layout(std430, binding = 7) buffer B7 { float lambdas[]; };
layout(std430, binding = 8) buffer B8 { int bend_accum_xyz[]; };
layout(std430, binding = 9) buffer B9 { int bend_accum_cnt[]; };
layout(std430, binding = 10) readonly buffer B10 { float prev_pos[]; };

void accum_b(int vid, vec3 d) {
    int o = vid * 3;
    atomicAdd(bend_accum_xyz[o + 0], int(roundEven(d.x * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_xyz[o + 1], int(roundEven(d.y * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_xyz[o + 2], int(roundEven(d.z * GPUXPBD_FP_SCALE)));
    atomicAdd(bend_accum_cnt[vid], 1);
}
#endif

vec3 bend_prev(int vid) {
    int o = vid * 3;
    return vec3(prev_pos[o + 0], prev_pos[o + 1], prev_pos[o + 2]);
}

void main() {
    int k = int(gl_GlobalInvocationID.x);
    if (k >= pc.count) return;

    int cid = pc.offset + k;
    int i0 = quads[cid * 4 + 0];
    int i1 = quads[cid * 4 + 1];
    int i2 = quads[cid * 4 + 2];
    int i3 = quads[cid * 4 + 3];
    bool rod = i2 == i3;
    GarmentConfig gp = garments[garment_id[i0]];
    bool strand = is_strand_garment(gp);

    float w0 = inv_mass_eff[i0];
    float w1 = inv_mass_eff[i1];
    float w2 = inv_mass_eff[i2];
    float w3 = rod ? 0.0 : inv_mass_eff[i3];
    if (w0 + w1 + w2 + w3 <= 0.0) return;

    vec3 p0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 p1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 p2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);
    float r0 = rest_info[cid * 2 + 0], r1 = rest_info[cid * 2 + 1];
    float gamma = max(0.0, gp.constraint_damping);
    float C, damp_c = 0.0;
    vec3 g0, g1, g2, g3;
    vec3 transverse = vec3(0.0);
    if (rod) {
        vec3 chord = p1 - p0;
        vec3 q = (p2 - p0) - r0 * chord;
        float qlen = length(q);
        if (gamma == 0.0 && r1 == 0.0 && qlen <= 1e-8) {
            lambdas[cid] = 0.0;
            return;
        }
        vec3 q_prev = q;
        bool transported = false;
        float prev_len = qlen;
        if (gamma > 0.0 || qlen <= 1e-8) {
            vec3 pp0 = bend_prev(i0);
            vec3 chord_prev = bend_prev(i1) - pp0;
            q_prev = (bend_prev(i2) - pp0) - r0 * chord_prev;
            prev_len = length(q_prev);
            if (pc.is_first_iter != 0 || qlen <= 1e-8) {
                transported = transport_shortest_arc(chord_prev, chord, q_prev);
            }
        }
        vec3 n;
        if (qlen > 1e-8) {
            n = q / qlen;
        } else {
            float chord2 = dot(chord, chord);
            vec3 past = chord2 > 1e-16 ? q_prev - chord * (dot(q_prev, chord) / chord2) : q_prev;
            float past2 = dot(past, past);
            if (past2 <= 1e-16) {
                lambdas[cid] = 0.0;
                return;
            }
            n = past * inversesqrt(past2);
        }
        C = qlen - r1 * gp.shrink_factor;
        g0 = (r0 - 1.0) * n;
        g1 = -r0 * n;
        g2 = n;
        g3 = vec3(0.0);
        damp_c = gamma * (qlen - prev_len);
        if (transported && pc.is_first_iter != 0 && gamma > 0.0) {
            vec3 dq = q - q_prev;
            vec3 tangent = chord * inversesqrt(dot(chord, chord));
            transverse = dq - tangent * dot(tangent, dq);
            vec3 azimuth = cross(tangent, q);
            float azimuth2 = dot(azimuth, azimuth);
            if (r1 > 0.0 && azimuth2 > 1e-16) transverse = azimuth * (dot(azimuth, transverse) / azimuth2);
        }
    } else {
        vec3 p3 = vec3(pos[i3 * 3 + 0], pos[i3 * 3 + 1], pos[i3 * 3 + 2]);
        if (!eval_dihedral_hinge(p0, p1, p2, p3, r0, r1, strand, C, g0, g1, g2, g3)) {
            if (strand) lambdas[cid] = 0.0;
            return;
        }
        if (gamma > 0.0) {
            damp_c = gamma * (dot(g0, p0 - bend_prev(i0)) + dot(g1, p1 - bend_prev(i1)) +
                              dot(g2, p2 - bend_prev(i2)) + dot(g3, p3 - bend_prev(i3)));
        }
    }
    float w_sum = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    if (w_sum <= 1e-12) return;

    float base_bend = gp.bend_compliance * (strand ? 32.0 : 64.0);
    float eff_comp = (base_bend * pc.inv_dt2) * comp_mult[cid];
    float lam = (pc.is_first_iter != 0) ? 0.0 : lambdas[cid];
    float dlam = !strand && gamma <= 0.0
        ? (-C - eff_comp * lam) / (w_sum + eff_comp)
        : (-C - eff_comp * lam - damp_c) / ((1.0 + gamma) * w_sum + eff_comp);
#ifdef KERNEL_SOLVE_BEND_GS
    float step_lam = (rod ? 0.85 : 0.30) * dlam;
#else
    float step_lam = 0.15 * dlam;
#endif
    if (rod && r1 == 0.0) step_lam = min(-lam, max(-C / w_sum, step_lam));
    lambdas[cid] = lam + step_lam;
    vec3 rate = transverse * (-gamma / ((1.0 + gamma) * w_sum));
    vec3 d0 = (r0 - 1.0) * rate, d1 = -r0 * rate;
#ifdef KERNEL_SOLVE_BEND_GS
    if (w0 > 0.0) add_pos(i0, g0 * (w0 * step_lam) + w0 * d0);
    if (w1 > 0.0) add_pos(i1, g1 * (w1 * step_lam) + w1 * d1);
    if (w2 > 0.0) add_pos(i2, g2 * (w2 * step_lam) + w2 * rate);
    if (w3 > 0.0) add_pos(i3, g3 * (w3 * step_lam));
#else
    float apply_lam = strand ? step_lam : dlam;
    if (w0 > 0.0) accum_b(i0, g0 * (w0 * apply_lam) + w0 * d0);
    if (w1 > 0.0) accum_b(i1, g1 * (w1 * apply_lam) + w1 * d1);
    if (w2 > 0.0) accum_b(i2, g2 * (w2 * apply_lam) + w2 * rate);
    if (w3 > 0.0) accum_b(i3, g3 * (w3 * apply_lam));
#endif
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
            float elastic_allow = is_strand_garment(gp)
                ? min(8.0, eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * d_geo)
                : (eff_alpha > 5e-4)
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
layout(push_constant) uniform PC { uint tri_count_flags; int table_size; float inv_base_cell; float inter_edge_cap; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { int garment_id[]; };
layout(std430, binding = 2) readonly buffer B2 { float pos[]; };
layout(std430, binding = 3) buffer B3 { int cell_counts[]; };
layout(std430, binding = 4) readonly buffer B4 { vec2 garment_padding[]; };

shared uint levels;

vec3 sh_pos(int i) { int o = i * 3; return vec3(pos[o], pos[o + 1], pos[o + 2]); }

void main() {
    if (gl_LocalInvocationID.x == 0u) levels = 0u;
    barrier();
    int t = int(gl_GlobalInvocationID.x);
    bool any_inter = (pc.tri_count_flags & 0x80000000u) != 0u;
    bool inter_only = (pc.tri_count_flags & 0x40000000u) != 0u;
    if (t == 0) {
        cell_counts[1] = int(pc.tri_count_flags);
        cell_counts[2] = floatBitsToInt(pc.inv_base_cell);
        cell_counts[3] = floatBitsToInt(pc.inter_edge_cap);
    }
    if (t < int(pc.tri_count_flags & 0x3fffffffu)) {
        int key = 4 + 2 * pc.table_size + 4 * t;
        int a = sim_tris[t * 3];
        int gid = garment_id[a];
        vec2 pads = garment_padding[gid];
        float pad = 1.000001 * max(inter_only ? 0.0 : pads.x, any_inter ? pads.y : 0.0);
        if (pad > 0.0) {
            vec3 pa = sh_pos(a), pb = sh_pos(sim_tris[t * 3 + 1]), pcv = sh_pos(sim_tris[t * 3 + 2]);
            vec3 lo = min(pa, min(pb, pcv)) - pad, hi = max(pa, max(pb, pcv)) + pad;
            vec3 span = hi - lo;
            float scaled = max(span.x, max(span.y, span.z)) * pc.inv_base_cell;
            int level = scaled > 1.0 ? min(31, int((floatBitsToUint(scaled) + 0x007fffffu) >> 23) - 127) : 0;
            ivec3 first, last;
            for (;;) {
                float inv = sc_grid_inv_cell(pc.inv_base_cell, level);
                first = sc_grid_cell(lo, inv); last = sc_grid_cell(hi, inv);
                if (all(lessThanEqual(last - first, ivec3(1)))) break;
                ++level;
            }
            cell_counts[key] = first.x;
            cell_counts[key + 1] = first.y;
            cell_counts[key + 2] = first.z;
            ivec3 extent = last - first;
            cell_counts[key + 3] = (level << 3) | extent.x | (extent.y << 1) | (extent.z << 2);
            atomicOr(levels, 1u << uint(level));
            uint gbit = 1u << uint(min(gid, 31));
            for (int z = first.z; z <= last.z; ++z) {
                for (int y = first.y; y <= last.y; ++y) {
                    for (int x = first.x; x <= last.x; ++x) {
                        int h = sc_hash_coord(ivec3(x, y, z), level, pc.table_size - 1);
                        atomicAdd(cell_counts[4 + h], 1);
                        if (any_inter) atomicOr(cell_counts[4 + pc.table_size + h], int(gbit));
                    }
                }
            }
        } else {
            cell_counts[key + 3] = -1;
        }
    }
    barrier();
    if (gl_LocalInvocationID.x == 0u) atomicOr(cell_counts[0], int(levels));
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
    temp[ai] = cell_counts[base + ai + 4];
    temp[bi] = cell_counts[base + bi + 4];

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
layout(push_constant) uniform PC { uint tri_count_flags; int table_size; float inv_base_cell; float inter_edge_cap; } pc;
// Binding 0 is unused; retain the existing four-slot pipeline layout.
layout(std430, binding = 1) readonly buffer B1 { int cell_counts[]; };
layout(std430, binding = 2) buffer B2 { int cell_write_heads[]; };
layout(std430, binding = 3) buffer B3 { uvec4 sorted_refs[]; };

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= int(pc.tri_count_flags & 0x3fffffffu)) return;
    int key = 4 + 2 * pc.table_size + 4 * t;
    int code = cell_counts[key + 3];
    if (code < 0) return;
    int level = code >> 3;
    ivec3 first = ivec3(cell_counts[key], cell_counts[key + 1], cell_counts[key + 2]);
    for (int z = 0; z <= ((code >> 2) & 1); ++z) {
        for (int y = 0; y <= ((code >> 1) & 1); ++y) {
            for (int x = 0; x <= (code & 1); ++x) {
                ivec3 cell = first + ivec3(x, y, z);
                int h = sc_hash_coord(cell, level, pc.table_size - 1);
                int dst = atomicAdd(cell_write_heads[h], 1);
                sorted_refs[dst] = uvec4(sc_ref_x(cell.x, level) | uint(x | (y << 1) | (z << 2)), uint(cell.y), uint(cell.z), uint(t));
            }
        }
    }
}
#endif

// ===========================================================================
// 21-22. Self & Inter-Garment Point-Triangle / Segment-Triangle Collision
// ===========================================================================
#if defined(KERNEL_SH_SOLVE_SC) || defined(KERNEL_SH_SOLVE_EE)
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_items;
    int inter_only;
    int table_mask;
    float intra_floor;
    float max_diameter;
    float inter_floor;
    float intra_cap;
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
layout(std430, binding = 14) readonly buffer B14 { uint cell_garment_masks[]; };
layout(std430, binding = 15) readonly buffer B15 { uvec4 sorted_refs[]; };
layout(std430, binding = 16) buffer B16 { int sc_accum_xyz[]; };
layout(std430, binding = 17) buffer B17 { int sc_accum_cnt[]; };

vec3 load_p(int vid) { int o = vid * 3; return vec3(pos[o], pos[o + 1], pos[o + 2]); }
vec3 load_pp(int vid) { int o = vid * 3; return vec3(prev_pos[o], prev_pos[o + 1], prev_pos[o + 2]); }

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

vec3 sc_cross(vec3 a, vec3 b) {
    precise vec3 n = a.yzx * b.zxy - a.zxy * b.yzx;
    return n;
}

void sc_closest_segments(vec3 p0, vec3 e, vec3 a, vec3 b, out float s, out float t) {
    vec3 f = b - a, r = p0 - a;
    float ee = dot(e, e), ff = dot(f, f);
    s = t = 0.0;
    if (ee <= 1e-20) {
        if (ff > 1e-20) t = clamp(dot(f, r) / ff, 0.0, 1.0);
        return;
    }
    float er = dot(e, r);
    if (ff <= 1e-20) {
        s = clamp(-er / ee, 0.0, 1.0);
        return;
    }
    vec3 n = sc_cross(e, f);
    float den = dot(n, n);
    if (den > 0.0) {
        s = clamp(dot(sc_cross(f, r), n) / den, 0.0, 1.0);
    } else {
        float s0 = -er / ee, s1 = (dot(e, f) - er) / ee;
        s = 0.5 * (clamp(min(s0, s1), 0.0, 1.0) + clamp(max(s0, s1), 0.0, 1.0));
    }
    t = (dot(e, f) * s + dot(f, r)) / ff;
    if (t < 0.0 || t > 1.0) {
        t = clamp(t, 0.0, 1.0);
        s = clamp((dot(e, f) * t - er) / ee, 0.0, 1.0);
    }
}

void sc_segment_candidate(float d2, float alpha, vec3 bary,
    inout float best, inout float first, inout float last, inout vec3 b_first, inout vec3 b_last) {
    float tol = max(1e-20, 1e-6 * min(best, d2));
    if (d2 < best - tol) {
        first = last = alpha; b_first = b_last = bary;
    } else if (d2 <= best + tol) {
        if (alpha < first) { first = alpha; b_first = bary; }
        if (alpha > last) { last = alpha; b_last = bary; }
    } else return;
    best = min(best, d2);
}

bool sc_clip_face(float a, float b, inout float lo, inout float hi) {
    if (a < 0.0 && b < 0.0) return false;
    if (a < 0.0) lo = max(lo, a / (a - b));
    if (b < 0.0) hi = min(hi, a / (a - b));
    return lo <= hi;
}

vec3 sc_projected_bary(vec3 p, vec3 ab, vec3 ac, vec3 fn, float inv_fn2) {
    float v = dot(sc_cross(p, ac), fn) * inv_fn2;
    float w = dot(sc_cross(ab, p), fn) * inv_fn2;
    return vec3(1.0 - (v + w), v, w);
}

void sc_closest_segment_triangle(vec3 p0, vec3 p1, vec3 b, vec3 c, vec3 fn, float fn2, float h0, float h1,
    out float s, out vec3 bary) {
    vec3 edge = p1 - p0;
    float first = 0.0, last = 0.0;
    vec3 b_first = vec3(1.0, 0.0, 0.0), b_last = b_first;
    float best = 1e30;
    if (fn2 > 1e-20) {
        // Clip the projected segment to the face, then minimize its linear signed height.
        float inv_fn2 = 1.0 / fn2;
        vec3 b0 = sc_projected_bary(p0, b, c, fn, inv_fn2), b1 = sc_projected_bary(p1, b, c, fn, inv_fn2);
        float lo = 0.0, hi = 1.0;
        if (sc_clip_face(b0.x, b1.x, lo, hi) && sc_clip_face(b0.y, b1.y, lo, hi) && sc_clip_face(b0.z, b1.z, lo, hi)) {
            float ideal = h0 == h1 ? 0.5 * (lo + hi) : clamp(h0 / (h0 - h1), 0.0, 1.0);
            float hit = clamp(ideal, lo, hi);
            vec3 bhit = max(b0 * (1.0 - hit) + b1 * hit, vec3(0.0));
            bhit *= 1.0 / (bhit.x + (bhit.y + bhit.z));
            if (hit == ideal) {
                s = hit; bary = bhit;
                return;
            }
            vec3 diff = (p0 + edge * hit) - (b * bhit.y + c * bhit.z);
            sc_segment_candidate(dot(diff, diff), hit, bhit, best, first, last, b_first, b_last);
        }
    }
    vec3 tri[3] = vec3[3](vec3(0.0), b, c);
    for (int k = 0; k < 3; ++k) {
        int j = (k + 1) % 3;
        float sk, tk;
        sc_closest_segments(p0, edge, tri[k], tri[j], sk, tk);
        vec3 r = ((p0 - tri[k]) + edge * sk) - (tri[j] - tri[k]) * tk;
        vec3 bk = k == 0 ? vec3(1.0 - tk, tk, 0.0)
                        : k == 1 ? vec3(0.0, 1.0 - tk, tk) : vec3(tk, 0.0, 1.0 - tk);
        sc_segment_candidate(dot(r, r), sk, bk, best, first, last, b_first, b_last);
    }
    s = 0.5 * (first + last);
    bary = 0.5 * (b_first + b_last);
}

bool sc_near_triangle(int start, int end, int a, int b, int c) {
    return sc_is_in_sorted_2ring(a, start, end) || sc_is_in_sorted_2ring(b, start, end) || sc_is_in_sorted_2ring(c, start, end);
}

float sc_radius(float base, float tm, float avg_e, bool inter) {
    return inter ? base * tm : min(max(base * tm, pc.intra_floor * avg_e), pc.intra_cap * avg_e);
}

float sc_inv_length(float d2) {
    precise float root = sqrt(d2);
    precise float inv = 1.0 / root;
    return inv;
}

uvec4 sc_contact_delta(float w, vec3 imp, float limit) {
    vec3 d = imp * w;
    float d2 = dot(d, d);
    if (d2 > limit * limit) d *= limit * sc_inv_length(d2);
    return uvec4(ivec3(roundEven(d * GPUXPBD_FP_SCALE)), 1u);
}

void sc_flush(int i, uvec4 sum) {
    if (sum.w == 0u) return;
    atomicAdd(sc_accum_xyz[i * 3], int(sum.x));
    atomicAdd(sc_accum_xyz[i * 3 + 1], int(sum.y));
    atomicAdd(sc_accum_xyz[i * 3 + 2], int(sum.z));
    atomicAdd(sc_accum_cnt[i], int(sum.w));
}

void main() {
    int item = int(gl_GlobalInvocationID.x);
    if (item >= pc.num_items) return;
#ifdef KERNEL_SH_SOLVE_EE
    const bool edge_query = true;
    int u = edge_pairs[item * 2 + 0], v = edge_pairs[item * 2 + 1];
#else
    const bool edge_query = false;
    int u = item, v = u;
#endif
    int gu = garment_id[u];
    GarmentConfig gp = garments[gu];
    bool strand = is_strand_garment(gp);
    uint flags = uint(cell_counts[1]);
    bool any_inter = (flags & 0x80000000u) != 0u;
    bool only_inter = pc.inter_only != 0 || gp.enable_self_collision == 0;
    bool only_intra = !any_inter || gp.collide_other_garments == 0;
    if (only_intra && (only_inter || (!edge_query && strand))) return;
    uint self_bit = gu < 31 ? (1u << uint(gu)) : 0x80000000u;
    uint excl_bit = gu < 31 ? self_bit : 0u;
    int comp = comp_id[u];
    if (comp == (-2147483647 - 1)) return;
    int u_start = sc_nbr_offsets[u], u_end = sc_nbr_offsets[u + 1];
    int v_start = edge_query ? sc_nbr_offsets[v] : u_start, v_end = edge_query ? sc_nbr_offsets[v + 1] : u_end;
    bool standalone_cloth_point = !edge_query && !strand && !only_intra &&
        u_start < u_end && sc_nbr_ids[u_start] == -1;

    vec3 p0 = load_p(u), p1 = load_p(v);
    vec3 p0_prev = load_pp(u), p1_prev = load_pp(v);
    vec3 pmin = min(p0, p1), pmax = max(p0, p1);
    vec3 edge = p1 - p0;
    vec3 edge0 = p1_prev - p0_prev;
    float wi = inv_mass_eff[u], wj = edge_query ? inv_mass_eff[v] : 0.0;
    float e0 = max(1e-5, gp.avg_edge_length);
    float base0 = max(1e-4, gp.cloth_thickness);
    float tm0 = thick_mult[u], tm1 = thick_mult[v];
    float fm0 = fric_mult[u], fm1 = fric_mult[v];
    float inter0 = base0 * tm0, inter1 = base0 * tm1;
    float intra0 = strand ? inter0 : sc_radius(base0, tm0, e0, false);
    float intra1 = !edge_query ? intra0 : (strand ? inter1 : sc_radius(base0, tm1, e0, false));
    uint levels = uint(cell_counts[0]);
    if (levels == 0u) return;
    float base_inv = intBitsToFloat(cell_counts[2]);
    float inter_cap = intBitsToFloat(cell_counts[3]);
    float intra_pad = max(intra0, intra1);
    float floor0 = strand ? 0.0 : pc.inter_floor * min(e0, inter_cap);
    float inter_pad = max(inter0, floor0);
    if (edge_query) inter_pad = max(inter_pad, max(inter1, floor0));
    uvec4 sum_u = uvec4(0), sum_v = uvec4(0);

    int table_size = pc.table_mask + 1;
    while (levels != 0u) {
        int level = findLSB(levels);
        levels &= levels - 1u;
        float inv = sc_grid_inv_cell(base_inv, level);
        if (only_intra && !strand && inv * intra_pad > 1.00001) continue;
        float pad = (strand && only_intra) ? intra_pad : ((only_inter || (!strand && inv * intra_pad > 1.00001))
            ? inter_pad : max(intra_pad, inter_pad));
        pad *= 1.000001;
        vec3 query_min = pmin - pad, query_max = pmax + pad;
        ivec3 query_from = inv == 0.0 ? ivec3(0) : sc_grid_cell(query_min, inv);
        ivec3 query_to = inv == 0.0 ? ivec3(0) : sc_grid_cell(query_max, inv);
        float box_cells = float(query_to.x - query_from.x + 1) *
                          float(query_to.y - query_from.y + 1) *
                          float(query_to.z - query_from.z + 1);
        bool clip_tube = edge_query && inv != 0.0 && box_cells > 64.0;
        for (int iz = query_from.z; iz <= query_to.z; ++iz) {
            int iy_from = query_from.y, iy_to = query_to.y;
            float tz0 = 0.0, tz1 = 1.0;
            if (clip_tube) {
                float zlo = float(iz) / inv - pad;
                float zhi = float(iz + 1) / inv + pad;
                if (!sc_clip_axis(p0.z, edge.z, zlo, zhi, tz0, tz1)) continue;
                float ya = p0.y + edge.y * tz0, yb = p0.y + edge.y * tz1;
                iy_from = max(query_from.y, sc_grid_cell(vec3(min(ya, yb) - pad, 0.0, 0.0), inv).x);
                iy_to = min(query_to.y, sc_grid_cell(vec3(max(ya, yb) + pad, 0.0, 0.0), inv).x);
            }
            for (int iy = iy_from; iy <= iy_to; ++iy) {
                int ix_from = query_from.x, ix_to = query_to.x;
                float ty0 = tz0, ty1 = tz1;
                if (clip_tube) {
                    float ylo = float(iy) / inv - pad;
                    float yhi = float(iy + 1) / inv + pad;
                    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) continue;
                    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
                    ix_from = max(query_from.x, sc_grid_cell(vec3(min(xa, xb) - pad, 0.0, 0.0), inv).x);
                    ix_to = min(query_to.x, sc_grid_cell(vec3(max(xa, xb) + pad, 0.0, 0.0), inv).x);
                }
                for (int ix = ix_from; ix <= ix_to; ++ix) {
                    int h = sc_hash_coord(ivec3(ix, iy, iz), level, pc.table_mask);
                    int count = cell_counts[h + 4];
                    if (count == 0) continue;
                    if (any_inter && (only_inter || only_intra)) {
                        uint mask = cell_garment_masks[4 + table_size + h];
                        if (only_inter ? (mask & ~excl_bit) == 0u : (mask & self_bit) == 0u) continue;
                    }
                    int start = cell_starts[h], end = start + count;
                    uint key_x = sc_ref_x(ix, level);
                    for (int k = start; k < end; ++k) {
                        uvec4 entry = sorted_refs[k];
                        if ((entry.x & ~7u) != key_x || entry.y != uint(iy) || entry.z != uint(iz)) continue;
                        int t = int(entry.w);
                        ivec3 tri_first = ivec3(
                            ix - int(entry.x & 1u),
                            iy - int((entry.x >> 1) & 1u),
                            iz - int((entry.x >> 2) & 1u)
                        );
                        if (!clip_tube) {
                            ivec3 canonical = max(query_from, tri_first);
                            if (any(notEqual(ivec3(ix, iy, iz), canonical))) continue;
                        } else {
                            int meta = 4 + 2 * table_size + 4 * t;
                            int code = cell_counts[meta + 3];
                            ivec3 tri_extent = ivec3(code & 1, (code >> 1) & 1, (code >> 2) & 1);
                            if (sc_tube_has_earlier_cell(
                                ivec3(ix, iy, iz), tri_first, tri_extent,
                                query_from, query_to, p0, edge, pad, inv)) continue;
                        }
                        int a = sim_tris[t * 3 + 0], b = sim_tris[t * 3 + 1], c = sim_tris[t * 3 + 2];
                        if (u == a || u == b || u == c || v == a || v == b || v == c) continue;
                        bool capsule = b == c;
                        if (capsule && (edge_query ? (!strand || u > a) : !standalone_cloth_point)) continue;
                        int ga = garment_id[a];
                        bool inter = ga != gu;
                        if (inter ? only_intra || garments[ga].collide_other_garments == 0 : only_inter) continue;

                        vec3 pa = load_p(a), pb = load_p(b), pcv = load_p(c);
                        vec3 lo = min(pa, min(pb, pcv)), hi = max(pa, max(pb, pcv));
                        GarmentConfig gt = inter ? garments[ga] : gp;
                        float e1 = inter ? max(1e-5, gt.avg_edge_length) : e0;
                        float base1 = inter ? max(1e-4, gt.cloth_thickness) : base0;
                        float r0 = inter ? inter0 : intra0, r1 = inter ? inter1 : intra1;
                        bool raw_target = capsule || inter;
                        vec3 rt = vec3(sc_radius(base1, thick_mult[a], e1, raw_target),
                                       sc_radius(base1, thick_mult[b], e1, raw_target),
                                       sc_radius(base1, thick_mult[c], e1, raw_target));
                        float floor1 = capsule ? 0.0 : pc.inter_floor * min(e1, inter_cap);
                        bool mixed = inter && (strand != capsule);
                        float inter_min = inter && !strand && !capsule
                            ? pc.inter_floor * (min(e0, inter_cap) + min(e1, inter_cap)) : 0.0;
                        float query_rmax = max(r0, r1), target_rmax = max(rt.x, max(rt.y, rt.z));
                        if (mixed) {
                            query_rmax = max(query_rmax, floor0);
                            target_rmax = max(target_rmax, floor1);
                        }
                        float d_bound = 1.000001 * max(inter_min, query_rmax + target_rmax);
                        // Most shared-cell references are outside the actual contact reach.
                        if (any(lessThan(pmax, lo - d_bound)) || any(greaterThan(pmin, hi + d_bound))) continue;

                        float wa = inv_mass_eff[a], wb = inv_mass_eff[b], wc = capsule ? 0.0 : inv_mass_eff[c];
                        if (wi + wj + wa + wb + wc <= 0.0) continue;
                        if (comp == comp_id[a] && (sc_near_triangle(u_start, u_end, a, b, c) ||
                            (edge_query && sc_near_triangle(v_start, v_end, a, b, c)))) continue;

                        vec3 ab = pb - pa, ac = pcv - pa;
                        vec3 x0 = p0 - pa, x1 = edge_query ? p1 - pa : x0;
                        vec3 fn = sc_cross(ab, ac);
                        float fn2 = dot(fn, fn);
                        float h0 = dot(x0, fn), h1 = edge_query ? dot(x1, fn) : h0;
                        float nearest_h = min(abs(h0), abs(h1));
                        bool same_side = (h0 > 0.0 && h1 > 0.0) || (h0 < 0.0 && h1 < 0.0);
                        if (same_side && nearest_h * nearest_h > d_bound * d_bound * fn2) continue;

                        vec3 bary;
                        float alpha = 0.0;
                        if (capsule) {
                            float t_seg;
                            sc_closest_segments(x0, edge, vec3(0.0), ab, alpha, t_seg);
                            bary = vec3(1.0 - t_seg, t_seg, 0.0);
                        } else if (edge_query || fn2 <= 1e-20) {
                            sc_closest_segment_triangle(x0, x1, ab, ac, fn, fn2, h0, h1, alpha, bary);
                        } else {
                            closest_point_on_triangle(x0, vec3(0.0), ab, ac, bary.x, bary.y, bary.z);
                        }
                        // The point-triangle pass owns exact segment endpoint contacts.
                        if (edge_query && !capsule && (alpha == 0.0 || alpha == 1.0)) continue;
                        float beta = 1.0 - alpha;
                        vec3 diff = (x0 + edge * alpha) - (ab * bary.y + ac * bary.z);
                        float d2 = dot(diff, diff);
                        float d = mixed ? max(beta * r0 + alpha * r1, floor0) + max(dot(bary, rt), floor1)
                                        : max(inter_min, beta * r0 + alpha * r1 + dot(bary, rt));
                        if (d2 >= d * d) continue;

                        float den = beta * beta * wi + alpha * alpha * wj +
                                    bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
                        if (den <= 1e-12) continue;

                        vec3 pa0 = load_pp(a), pb0 = load_pp(b), pc0 = load_pp(c);
                        vec3 ab0 = pb0 - pa0, ac0 = pc0 - pa0;
                        vec3 diff0 = ((p0_prev - pa0) + edge0 * alpha) - (ab0 * bary.y + ac0 * bary.z);
                        float eps = 0.05 * d;
                        float dir_eps = 1e-5 * d;
                        bool coincident = d2 <= dir_eps * dir_eps;
                        vec3 n;
                        if (fn2 > 1e-20 && (all(greaterThan(bary, vec3(1e-4))) || coincident)) {
                            float inv_fn = sc_inv_length(fn2);
                            fn *= inv_fn;
                            vec3 prev_fn = sc_cross(ab0, ac0);
                            float prev_fn2 = dot(prev_fn, prev_fn);
                            float sep = (beta * h0 + alpha * h1) * inv_fn;
                            float sep0 = prev_fn2 > 1e-20 ? dot(diff0, prev_fn) * sc_inv_length(prev_fn2) : 0.0;
                            float side = sep;
                            if (abs(sep) <= dir_eps ? abs(sep0) > dir_eps : abs(sep0) > eps && sep0 * sep < 0.0) side = sep0;
                            if (edge_query && abs(side) <= dir_eps) side = (0.5 * h0 + 0.5 * h1) * inv_fn;
                            if (abs(side) <= dir_eps) continue;
                            n = fn * (side < 0.0 ? -1.0 : 1.0);
                        } else if (!coincident) {
                            n = diff * sc_inv_length(d2);
                            float prev2 = dot(diff0, diff0);
                            if (prev2 > eps * eps && dot(diff, diff0) < 0.0) {
                                vec3 dr = diff - diff0;
                                float f = clamp(-dot(diff0, dr) / dot(dr, dr), 0.0, 1.0);
                                vec3 mid = diff0 + dr * f;
                                if (dot(mid, mid) < 0.0625 * d * d) n = diff0 * sc_inv_length(prev2);
                            }
                        } else if (dot(diff0, diff0) > eps * eps) {
                            n = diff0 * sc_inv_length(dot(diff0, diff0));
                        } else if (edge_query && capsule) {
                            vec3 cross_t = sc_cross(edge, ab);
                            float n2 = dot(cross_t, cross_t);
                            if (n2 <= max(1e-30, 1e-12 * dot(edge, edge) * dot(ab, ab))) continue;
                            n = cross_t * sc_inv_length(n2);
                        } else {
                            continue;
                        }

                        float pen = min(d - dot(diff, n), 1.5 * d);
                        if (pen <= 0.0) continue;
                        float push = (inter ? 0.85 : 0.65) * pen;
                        vec3 imp = n * (push / den);
                        float fric = 0.5 * (gp.self_friction * (beta * fm0 + alpha * fm1) +
                            gt.self_friction * dot(bary, vec3(fric_mult[a], fric_mult[b], fric_mult[c])));
                        vec3 dr = diff - diff0;
                        vec3 tangent = dr - n * dot(dr, n);
                        float tan_len = sqrt(dot(tangent, tangent));
                        if (tan_len > 1e-7 && fric > 0.0) imp -= tangent * (min(1.0, fric * push / tan_len) / den);

                        if (beta * wi != 0.0) sum_u += sc_contact_delta(beta * wi, imp, 0.45 * e0);
                        if (edge_query && alpha * wj != 0.0) sum_v += sc_contact_delta(alpha * wj, imp, 0.45 * e0);
                        if (bary.x * wa != 0.0) sc_flush(a, sc_contact_delta(-bary.x * wa, imp, 0.45 * e1));
                        if (bary.y * wb != 0.0) sc_flush(b, sc_contact_delta(-bary.y * wb, imp, 0.45 * e1));
                        if (bary.z * wc != 0.0) sc_flush(c, sc_contact_delta(-bary.z * wc, imp, 0.45 * e1));
                    }
                }
            }
        }
    }
    sc_flush(u, sum_u);
    if (edge_query) sc_flush(v, sum_v);
}
#endif


// ===========================================================================
// 23. Apply Self-Collision Displacements
// ===========================================================================
#ifdef KERNEL_SH_APPLY_SC
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_verts; int pad0; } pc;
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
    if (gp.enable_body_collision != 0) {
        bool rest_contacts = use_strand_rest_contacts(gp);
        for (int slot = 0; slot < 2; ++slot) {
            int cidx = i + slot * pc.num_verts;
            int act_code = contact_active[cidx];
            if (act_code <= 0) break;

            int co = cidx * 3;
            vec3 qc = vec3(contact_point[co + 0], contact_point[co + 1], contact_point[co + 2]);
            vec3 nc = vec3(contact_normal[co + 0], contact_normal[co + 1], contact_normal[co + 2]);
            float dist_n = dot(p - qc, nc);
            if (dist_n < margin) {
                float limit = rest_contacts ? max(0.0, 0.08 * gp.avg_edge_length - contact_pushed[i]) : pc.max_push_iter;
                float pen = min(limit, margin - dist_n);
                p += nc * pen;
                contact_pushed[i] += pen;

                float base_bfric = (act_code == 1) ? gp.body_friction : (float(act_code - 2) * (1.0 / 65536.0));
                float v_bfric = base_bfric * fm;
                if (v_bfric > 0.0) {
                    vec3 vc = vec3(contact_vel[co + 0], contact_vel[co + 1], contact_vel[co + 2]);
                    vec3 dx_rel = (p - p_prev) - vc * pc.dt;
                    vec3 dx_tan = dx_rel - nc * dot(dx_rel, nc);
                    float tan_len = length(dx_tan);
                    if (tan_len > 1e-8) {
                        p -= dx_tan * min(1.0, (v_bfric * pen) / tan_len);
                    }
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
// 24b. Closed-Garment Global Volume Preservation / Inflation XPBD Constraint
// ===========================================================================
#ifdef KERNEL_VOL_ACCUM
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_tris; } pc;
layout(std430, binding = 0) readonly buffer B0 { int sim_tris[]; };
layout(std430, binding = 1) readonly buffer B1 { int garment_id[]; };
layout(std430, binding = 2) readonly buffer B2 { GarmentConfig garments[]; };
layout(std430, binding = 3) readonly buffer B3 { int garment_ref_vert[]; };
layout(std430, binding = 4) readonly buffer B4 { float pos[]; };
layout(std430, binding = 5) buffer B5 { int vol_grad_fp[]; };
layout(std430, binding = 6) buffer B6 { int vol_accum_fp[]; };

void accum_vg(int vid, vec3 cvec, float g_scale) {
    int o = vid * 3;
    atomicAdd(vol_grad_fp[o + 0], int(roundEven(cvec.x * g_scale)));
    atomicAdd(vol_grad_fp[o + 1], int(roundEven(cvec.y * g_scale)));
    atomicAdd(vol_grad_fp[o + 2], int(roundEven(cvec.z * g_scale)));
}

void main() {
    int t = int(gl_GlobalInvocationID.x);
    if (t >= pc.num_tris) return;

    int i0 = sim_tris[t * 3 + 0];
    int gid = garment_id[i0];
    GarmentConfig gp = garments[gid];
    float abs_v0 = abs(gp.rest_volume);
    if (gp.enable_pressure == 0 || abs_v0 <= 1e-7 || gp.volume_compliance < 0.0) return;

    int i1 = sim_tris[t * 3 + 1];
    int i2 = sim_tris[t * 3 + 2];
    int ro = garment_ref_vert[gid] * 3;
    vec3 r = vec3(pos[ro + 0], pos[ro + 1], pos[ro + 2]);
    vec3 pa = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]) - r;
    vec3 pb = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]) - r;
    vec3 pc_v = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]) - r;

    vec3 bc = cross(pb, pc_v);
    vec3 ca = cross(pc_v, pa);
    vec3 ab = cross(pa, pb);

    float v_tri = dot(pa, bc) * (1.0 / 6.0);
    int v_fp = int(roundEven((v_tri / abs_v0) * GPUXPBD_FP_SCALE));
    if (v_fp != 0) {
        atomicAdd(vol_accum_fp[gid * 2 + 0], v_fp);
    }

    float area_ref = max(1e-8, gp.avg_edge_length * gp.avg_edge_length);
    float g_scale = (GPUXPBD_FP_SCALE / area_ref) * (1.0 / 6.0);
    accum_vg(i0, bc, g_scale);
    accum_vg(i1, ca, g_scale);
    accum_vg(i2, ab, g_scale);
}
#endif

#ifdef KERNEL_VOL_DENOM
layout(local_size_x = 256) in;
layout(push_constant) uniform PC { int num_verts; } pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass_eff[]; };
layout(std430, binding = 3) readonly buffer B3 { float garment_denom_ref[]; };
layout(std430, binding = 4) readonly buffer B4 { int vol_grad_fp[]; };
layout(std430, binding = 5) buffer B5 { int vol_accum_fp[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    if (gp.enable_pressure == 0 || abs(gp.rest_volume) <= 1e-7 || gp.volume_compliance < 0.0) return;

    float wi = inv_mass_eff[i];
    if (wi <= 0.0) return;

    float area_ref = max(1e-8, gp.avg_edge_length * gp.avg_edge_length);
    float fp_to_g = area_ref * GPUXPBD_INV_FP_SCALE;
    int o = i * 3;
    vec3 gi = vec3(
        float(vol_grad_fp[o + 0]) * fp_to_g,
        float(vol_grad_fp[o + 1]) * fp_to_g,
        float(vol_grad_fp[o + 2]) * fp_to_g
    );
    float term = wi * dot(gi, gi);
    float d_ref = max(1e-14, garment_denom_ref[gid]);
    int d_fp = int(roundEven((term / d_ref) * 65536.0));
    if (d_fp > 0) {
        atomicAdd(vol_accum_fp[gid * 2 + 1], d_fp);
    }
}
#endif

#ifdef KERNEL_VOL_APPLY
layout(local_size_x = 256) in;
layout(push_constant) uniform PC {
    int num_verts;
    float inv_dt2;
} pc;
layout(std430, binding = 0) readonly buffer B0 { int garment_id[]; };
layout(std430, binding = 1) readonly buffer B1 { GarmentConfig garments[]; };
layout(std430, binding = 2) readonly buffer B2 { float inv_mass_eff[]; };
layout(std430, binding = 3) readonly buffer B3 { float garment_denom_ref[]; };
layout(std430, binding = 4) readonly buffer B4 { int vol_accum_fp[]; };
layout(std430, binding = 5) buffer B5 { int vol_grad_fp[]; };
layout(std430, binding = 6) buffer B6 { float pos[]; };

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.num_verts) return;

    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    float abs_v0 = abs(gp.rest_volume);
    if (gp.enable_pressure == 0 || abs_v0 <= 1e-7 || gp.volume_compliance < 0.0) return;

    int o = i * 3;
    int gx = vol_grad_fp[o + 0];
    int gy = vol_grad_fp[o + 1];
    int gz = vol_grad_fp[o + 2];
    vol_grad_fp[o + 0] = 0;
    vol_grad_fp[o + 1] = 0;
    vol_grad_fp[o + 2] = 0;

    float wi = inv_mass_eff[i];
    if (wi <= 0.0) return;

    float area_ref = max(1e-8, gp.avg_edge_length * gp.avg_edge_length);
    float fp_to_g = area_ref * GPUXPBD_INV_FP_SCALE;
    vec3 gi = vec3(float(gx) * fp_to_g, float(gy) * fp_to_g, float(gz) * fp_to_g);

    float cur_vol = float(vol_accum_fp[gid * 2 + 0]) * GPUXPBD_INV_FP_SCALE * abs_v0;
    float target_vol = gp.rest_volume * max(0.05, gp.volume_scale);
    float C = cur_vol - target_vol;

    float w_sum = float(vol_accum_fp[gid * 2 + 1]) * (1.0 / 65536.0) * max(1e-14, garment_denom_ref[gid]);
    if (w_sum <= 1e-18) return;

    float vol_scale_m4 = pow(abs_v0, 1.33333333);
    float eff_comp = gp.volume_compliance * vol_scale_m4 * pc.inv_dt2;
    float dlam = -C / (w_sum + eff_comp);
    vec3 dp = gi * (wi * dlam);
    float dlen = length(dp);
    float max_step = 0.35 * max(1e-4, gp.avg_edge_length);
    if (dlen > max_step) {
        dp *= max_step / dlen;
    }
    pos[o + 0] += dp.x;
    pos[o + 1] += dp.y;
    pos[o + 2] += dp.z;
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

        int act0 = contact_active[i];
        if (pushed > 0.0 && gp.enable_body_collision != 0 && act0 > 0) {
            for (int slot = 0; slot < 2; ++slot) {
                int cidx = i + slot * pc.num_verts;
                int act_code = contact_active[cidx];
                if (act_code <= 0) break;

                int co = cidx * 3;
                vec3 nc = vec3(contact_normal[co + 0], contact_normal[co + 1], contact_normal[co + 2]);
                vec3 vc = vec3(contact_vel[co + 0], contact_vel[co + 1], contact_vel[co + 2]);
                vec3 v_rel = v - vc;
                vec3 vp_rel = vp - vc;

                float vn = dot(v_rel, nc);
                float vn_allowed = max(0.0, dot(vp_rel, nc));
                if (vn > vn_allowed) {
                    v_rel -= nc * (vn - vn_allowed);
                } else if (vn < 0.0) {
                    v_rel -= nc * vn;
                }

                float base_bfric = (act_code == 1) ? gp.body_friction : (float(act_code - 2) * (1.0 / 65536.0));
                float eff_bfric = base_bfric * fm;
                if (eff_bfric > 1e-5 && vn_allowed <= 1e-4) {
                    vec3 v_tan = v_rel - nc * dot(v_rel, nc);
                    float v_tan_len = length(v_tan);
                    float v_stick = eff_bfric * g_mag * pc.dt * 3.0 + 0.40 * avg_e;
                    if (v_tan_len < v_stick) {
                        v_rel -= v_tan;
                    }
                }
                v = vc + v_rel;
            }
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
