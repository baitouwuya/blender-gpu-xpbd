#pragma once
// SPDX-License-Identifier: GPL-2.0-or-later
// Apple Silicon M-Series Exclusive Native Metal Shading Language (MSL 2.4+) Kernels:
//   - Hardware 32-wide SIMD-group prefix scan (`simd_prefix_exclusive_sum` / `simd_sum`)
//     replacing 19-23 barrier shared-memory trees with 2-barrier register scans
//   - Hardware `simd_max` + threadgroup hierarchical stretch reduction (up to 256x fewer global atomics)
//   - 128-bit `uint4` burst buffer clear & copy kernels tuned for Apple UMA cache-line sectors
//   - Coalesced `packed_float3` pin gather & render scatter kernels
// Body-side initialization and contact detection use the MSL generated from
// vk_shaders.glsl, including the closed-component test and separate per-point
// strand host masks and recovery hints.

#if defined(__APPLE__) && defined(__OBJC__)

#include <algorithm>
#include <array>

// Assemble shared layouts and specialization prefixes at compile time, so
// each runtime pipeline still receives one complete, cacheable MSL source.
template <std::size_t... N>
constexpr auto apple_msl_source(const char (&...parts)[N]) {
    std::array<char, 1 + ((N - 1) + ...)> result{};
    auto* dst = result.data();
    ((dst = std::copy_n(parts, N - 1, dst)), ...);
    return result;
}

static constexpr char apple_msl_garment_layout[] = R"MSL(
struct GarmentConfig {
    float stretch_compliance, bend_compliance, sew_compliance, pin_compliance;
    float shrink_factor, sew_rest_scale, sor_omega;
    int hard_pin_mode;
    int enable_tether;
    float tether_max_scale, tether_stiffness, avg_edge_length;
    float gravity_x, gravity_y, gravity_z, damping, max_speed, sleep_threshold;
    int enable_wind;
    float wind_vel_x, wind_vel_y, wind_vel_z, air_drag, air_lift;
    int enable_self_collision, collide_other_garments;
    float cloth_thickness, self_friction;
    int enable_body_collision;
    float collision_margin, body_friction;
    int enable_ground;
    float ground_z, ground_friction;
    float constraint_damping;
    int enable_pressure;
    float pressure, volume_scale, volume_compliance, rest_volume;
};
)MSL";

// The scans cover fixed-size tiles, and their SIMD scratch (also used by the
// stretch reduction) assumes exactly eight 32-wide SIMD-groups.
inline constexpr unsigned apple_msl_simd_width = 32;
inline constexpr unsigned apple_msl_fixed_threads = 8 * apple_msl_simd_width;

// 1. Coalesced Pin Gather (`packed_float3` 12-byte vector load/store)
static const char g_apple_msl_gather_pins[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GatherPC { int num_sim_verts; };

kernel void main0(
    const device int* sim_to_render_rep [[buffer(0)]],
    const device packed_float3* render_pin_curr [[buffer(1)]],
    device packed_float3* sim_pin_curr [[buffer(2)]],
    constant GatherPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= pc.num_sim_verts) return;
    int r = sim_to_render_rep[gid];
    sim_pin_curr[gid] = float3(render_pin_curr[r]);
}
)MSL";

// 3. Apple GPU Hardware SIMD-Group Exclusive Prefix Scan (512 items / 256 threads / 2 barriers)
static const char g_apple_msl_sh_scan_blocks[] = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

kernel void main0(
    const device int2* cell_counts2 [[buffer(0)]],
    device int2* cell_starts2 [[buffer(1)]],
    device int* block_sums [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint wid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int sg_totals[8];
    threadgroup int sg_offsets[8];

    uint vec_idx = wid * 256u + tid;
    int2 c = cell_counts2[vec_idx + 2u]; // skip the four hash header words
    int pair_sum = c.x + c.y;

    int sg_excl = simd_prefix_exclusive_sum(pair_sum);
    int sg_sum_val = simd_sum(pair_sum);
    if (lane == 0u) {
        sg_totals[sg_id] = sg_sum_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        int v = (lane < 8u) ? sg_totals[lane] : 0;
        int ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) {
            sg_offsets[lane] = ex;
        }
        if (lane == 7u) {
            block_sums[wid] = ex + v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base_excl = sg_offsets[sg_id] + sg_excl;
    cell_starts2[vec_idx] = int2(base_excl, base_excl + c.x);
}
)MSL";

// 4. Apple GPU Hardware SIMD-Group Top-Level Block Prefix Scan (up to 2048 blocks / 2 barriers)
static const char g_apple_msl_sh_scan_top[] = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct ScanTopPC { int num_blocks; };

kernel void main0(
    device int* block_sums [[buffer(0)]],
    constant ScanTopPC& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int sg_totals[8];
    threadgroup int sg_offsets[8];

    // Contiguous 8-element slice per thread so thread order matches global index order
    int base = int(tid) * 8;
    int vals[8];
    int local_sum = 0;
    for (int k = 0; k < 8; ++k) {
        int idx = base + k;
        int v = (idx < pc.num_blocks) ? block_sums[idx] : 0;
        vals[k] = local_sum;
        local_sum += v;
    }

    int sg_excl = simd_prefix_exclusive_sum(local_sum);
    int sg_tot = simd_sum(local_sum);
    if (lane == 0u) {
        sg_totals[sg_id] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        int v = (lane < 8u) ? sg_totals[lane] : 0;
        int ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) {
            sg_offsets[lane] = ex;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int thread_prefix = sg_offsets[sg_id] + sg_excl;
    for (int k = 0; k < 8; ++k) {
        int idx = base + k;
        if (idx < pc.num_blocks) {
            block_sums[idx] = thread_prefix + vals[k];
        }
    }
}
)MSL";

// 5. Vectorized `int2` Prefix Offset Add
static const char g_apple_msl_sh_scan_add[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void main0(
    const device int* block_sums [[buffer(0)]],
    device int2* cell_starts2 [[buffer(1)]],
    device int2* cell_write_heads2 [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint wid [[threadgroup_position_in_grid]]
) {
    int add_val = block_sums[wid];
    uint vec_idx = wid * 256u + tid;
    int2 s = cell_starts2[vec_idx] + int2(add_val);
    cell_starts2[vec_idx] = s;
    cell_write_heads2[vec_idx] = s;
}
)MSL";

// 7. Apple GPU Hardware `simd_max` + Threadgroup Hierarchical Stretch Reduction
static const char g_apple_msl_reduce_stretch[] = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct ReduceStretchPC { int num_edges; int write_vert_ratios; };

kernel void main0(
    const device int2* pairs2 [[buffer(0)]],
    const device float* rest_lengths [[buffer(1)]],
    const device int* garment_id [[buffer(2)]],
    const device packed_float3* pos [[buffer(3)]],
    device atomic_int* out_max_ratio_bits [[buffer(4)]],
    device atomic_int* out_vert_ratio_bits [[buffer(5)]],
    constant ReduceStretchPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_max[8];
    threadgroup int tg_gid[8];

    float ratio = 0.0f;
    int g = -1;
    if (int(gid) < pc.num_edges) {
        float l0 = fabs(rest_lengths[gid]);
        if (l0 > 1e-6f) {
            int2 uv = pairs2[gid];
            float3 du = float3(pos[uv.x]) - float3(pos[uv.y]);
            ratio = length(du) / l0;
            if (pc.write_vert_ratios != 0 && ratio > 1.0f) {
                int rbits = as_type<int>(ratio);
                atomic_fetch_max_explicit(&out_vert_ratio_bits[uv.x], rbits, memory_order_relaxed);
                atomic_fetch_max_explicit(&out_vert_ratio_bits[uv.y], rbits, memory_order_relaxed);
            }
            if (pc.write_vert_ratios == 2) {
                return;
            }
            g = garment_id[uv.x];
        }
    }
    if (pc.write_vert_ratios == 2) {
        return;
    }

    // Fast path: when active lanes in this 32-wide SIMD-group belong to one garment, reduce in hardware registers!
    int first_g = simd_broadcast_first(g);
    bool uniform_sg = (first_g >= 0) && simd_all((g == first_g) || (g < 0));

    if (uniform_sg) {
        float smax = simd_max(ratio);
        if (lane == 0u) {
            tg_max[sg_id] = smax;
            tg_gid[sg_id] = first_g;
        }
    } else {
        if (lane == 0u) {
            tg_max[sg_id] = 0.0f;
            tg_gid[sg_id] = -2;
        }
        if (g >= 0 && ratio > 0.0f) {
            atomic_fetch_max_explicit(&out_max_ratio_bits[g], as_type<int>(ratio), memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Second-level reduction across the 8 SIMD-groups (1 global atomic per 256 edges on single-garment blocks!)
    if (sg_id == 0u) {
        float w_max = (lane < 8u) ? tg_max[lane] : 0.0f;
        int w_g = (lane < 8u) ? tg_gid[lane] : -1;
        int g0 = simd_broadcast_first(w_g);
        if (g0 >= 0 && simd_all((w_g == g0) || (w_g == -1))) {
            float block_max = simd_max(w_max);
            if (lane == 0u && block_max > 0.0f) {
                atomic_fetch_max_explicit(&out_max_ratio_bits[g0], as_type<int>(block_max), memory_order_relaxed);
            }
        } else if (lane < 8u && w_g >= 0 && w_max > 0.0f) {
            atomic_fetch_max_explicit(&out_max_ratio_bits[w_g], as_type<int>(w_max), memory_order_relaxed);
        }
    }
}
)MSL";

// 8. Coalesced Render Scatter (`packed_float3` 12-byte vector load/store + on-demand per-vertex stretch scatter)
static const char g_apple_msl_scatter_render[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ScatterPC { int num_render_verts; int mode; };

kernel void main0(
    const device int* render_to_sim [[buffer(0)]],
    const device packed_float3* sim_pos [[buffer(1)]],
    device packed_float3* out_render_pos [[buffer(2)]],
    const device int* sim_vert_ratio_bits [[buffer(3)]],
    device float* out_render_stretch [[buffer(4)]],
    constant ScatterPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= pc.num_render_verts) return;
    int s = render_to_sim[gid];
    if (pc.mode != 2) {
        out_render_pos[gid] = sim_pos[s];
    }
    if (pc.mode != 0) {
        int sb = sim_vert_ratio_bits[s];
        float sr = (sb > 0) ? as_type<float>(sb) : 1.0f;
        out_render_stretch[gid] = fmax(1.0f, sr);
    }
}
)MSL";

// 9. 128-bit `uint4` Vectorized Buffer Clear (4x fewer threads, full Apple UMA sector burst)
static const char g_apple_msl_clear_u32[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ClearPC { uint count; uint val; };

kernel void main0(
    device uint* dst [[buffer(0)]],
    constant ClearPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base + 4u <= pc.count) {
        *reinterpret_cast<device uint4*>(dst + base) = uint4(pc.val);
    } else {
        for (uint k = base; k < pc.count; ++k) {
            dst[k] = pc.val;
        }
    }
}
)MSL";

// 10. 128-bit `uint4` Vectorized Buffer Copy
static const char g_apple_msl_copy_u32[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct CopyPC { uint count; };

kernel void main0(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant CopyPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base + 4u <= pc.count) {
        *reinterpret_cast<device uint4*>(dst + base) = *reinterpret_cast<const device uint4*>(src + base);
    } else {
        for (uint k = base; k < pc.count; ++k) {
            dst[k] = src[k];
        }
    }
}
)MSL";

// Shared by hash placement, scatter, and the point/edge query variants.
static constexpr char apple_msl_sc_grid[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline int sc_hash_coord(int3 cell, int level, int table_mask) {
    uint h = (uint(cell.x) * 92837111u) ^ (uint(cell.y) * 689287499u) ^
             (uint(cell.z) * 283923481u) ^ (uint(level) * 0x9e3779b9u);
    return int(h & uint(table_mask));
}

inline float sc_grid_inv_cell(float base, int level) {
    return level == 31 ? 0.0 : base * as_type<float>((127 - level) << 23);
}

inline int3 sc_grid_cell(float3 p, float inv_cell) {
    if (inv_cell == 0.0) return int3(0);
    return int3(floor(clamp(p * inv_cell, float3(-8388608.0), float3(8388607.0))));
}

inline uint sc_ref_x(int ix, int level) { return (uint(ix) << 8) | (uint(level) << 3); }

inline int sc_meta_base(int table_size) { return 4 + 2 * table_size; }
)MSL";

// Point and edge queries use the same pair ownership and fixed-point contact
// math as KERNEL_SH_SOLVE_SC/EE in vk_shaders.glsl.
static constexpr char apple_msl_sh_solve_helpers[] = R"MSL(
struct SolvePC {
    int num_items, inter_only, table_mask;
    float intra_floor, max_diameter, inter_floor, intra_cap;
};

bool sc_clip_axis(float p0, float dp, float lo, float hi, thread float& t0, thread float& t1) {
    if (abs(dp) <= 1e-20) return p0 >= lo && p0 <= hi;
    float a = (lo - p0) / dp;
    float b = (hi - p0) / dp;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    t0 = max(t0, a);
    t1 = min(t1, b);
    return t0 <= t1;
}

bool sc_tube_visits_cell(
    int cx, int cy, int cz, int3 query_from, int3 query_to,
    float3 p0, float3 edge, float pad, float inv
) {
    if (cx < query_from.x || cx > query_to.x ||
        cy < query_from.y || cy > query_to.y ||
        cz < query_from.z || cz > query_to.z) return false;
    float tz0 = 0.0, tz1 = 1.0;
    float zlo = float(cz) / inv - pad;
    float zhi = float(cz + 1) / inv + pad;
    if (!sc_clip_axis(p0.z, edge.z, zlo, zhi, tz0, tz1)) return false;
    float ya = p0.y + edge.y * tz0, yb = p0.y + edge.y * tz1;
    int iy_from = max(query_from.y, sc_grid_cell(float3(min(ya, yb) - pad, 0.0, 0.0), inv).x);
    int iy_to = min(query_to.y, sc_grid_cell(float3(max(ya, yb) + pad, 0.0, 0.0), inv).x);
    if (cy < iy_from || cy > iy_to) return false;
    float ty0 = tz0, ty1 = tz1;
    float ylo = float(cy) / inv - pad;
    float yhi = float(cy + 1) / inv + pad;
    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) return false;
    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
    int ix_from = max(query_from.x, sc_grid_cell(float3(min(xa, xb) - pad, 0.0, 0.0), inv).x);
    int ix_to = min(query_to.x, sc_grid_cell(float3(max(xa, xb) + pad, 0.0, 0.0), inv).x);
    return cx >= ix_from && cx <= ix_to;
}

bool sc_tube_has_earlier_cell(
    int3 current, int3 tri_first, int3 tri_extent,
    int3 query_from, int3 query_to, float3 p0, float3 edge, float pad, float inv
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

bool sc_is_in_sorted_2ring(device const int* sc_nbr_ids, int v_query, int start, int end) {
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

float3 sc_cross(float3 a, float3 b) {
#pragma METAL fp math_mode(safe)
#pragma clang fp contract(off)
    // Do not contract: cross(a,b) must remain antisymmetric at coincident edges.
    return a.yzx * b.zxy - a.zxy * b.yzx;
}

void sc_closest_segments(float3 p0, float3 e, float3 a, float3 b, thread float& s, thread float& t) {
    float3 f = b - a, r = p0 - a;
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
    float3 n = sc_cross(e, f);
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

void sc_segment_candidate(float d2, float alpha, float3 bary,
    thread float& best, thread float& first, thread float& last, thread float3& b_first, thread float3& b_last) {
    float tol = max(1e-20, 1e-6 * min(best, d2));
    if (d2 < best - tol) {
        first = last = alpha; b_first = b_last = bary;
    } else if (d2 <= best + tol) {
        if (alpha < first) { first = alpha; b_first = bary; }
        if (alpha > last) { last = alpha; b_last = bary; }
    } else return;
    best = min(best, d2);
}

bool sc_clip_face(float a, float b, thread float& lo, thread float& hi) {
    if (a < 0.0 && b < 0.0) return false;
    if (a < 0.0) lo = max(lo, a / (a - b));
    if (b < 0.0) hi = min(hi, a / (a - b));
    return lo <= hi;
}

float3 sc_projected_bary(float3 p, float3 ab, float3 ac, float3 fn, float inv_fn2) {
    float v = dot(sc_cross(p, ac), fn) * inv_fn2;
    float w = dot(sc_cross(ab, p), fn) * inv_fn2;
    return float3(1.0 - (v + w), v, w);
}

void sc_closest_segment_triangle(float3 p0, float3 p1, float3 b, float3 c, float3 fn, float fn2, float h0, float h1,
    thread float& s, thread float3& bary) {
    float3 edge = p1 - p0;
    float first = 0.0, last = 0.0;
    float3 b_first = float3(1.0, 0.0, 0.0), b_last = b_first;
    float best = 1e30;
    if (fn2 > 1e-20) {
        // Clip the projected segment to the face, then minimize its linear signed height.
        float inv_fn2 = 1.0 / fn2;
        float3 b0 = sc_projected_bary(p0, b, c, fn, inv_fn2), b1 = sc_projected_bary(p1, b, c, fn, inv_fn2);
        float lo = 0.0, hi = 1.0;
        if (sc_clip_face(b0.x, b1.x, lo, hi) && sc_clip_face(b0.y, b1.y, lo, hi) && sc_clip_face(b0.z, b1.z, lo, hi)) {
            float ideal = h0 == h1 ? 0.5 * (lo + hi) : clamp(h0 / (h0 - h1), 0.0, 1.0);
            float hit = clamp(ideal, lo, hi);
            float3 bhit = max(b0 * (1.0 - hit) + b1 * hit, float3(0.0));
            bhit *= 1.0 / (bhit.x + (bhit.y + bhit.z));
            if (hit == ideal) {
                s = hit; bary = bhit;
                return;
            }
            float3 diff = (p0 + edge * hit) - (b * bhit.y + c * bhit.z);
            sc_segment_candidate(dot(diff, diff), hit, bhit, best, first, last, b_first, b_last);
        }
    }
    const float3 tri[3] = {float3(0.0), b, c};
    for (int k = 0; k < 3; ++k) {
        int j = (k + 1) % 3;
        float sk, tk;
        sc_closest_segments(p0, edge, tri[k], tri[j], sk, tk);
        float3 r = ((p0 - tri[k]) + edge * sk) - (tri[j] - tri[k]) * tk;
        float3 bk = k == 0 ? float3(1.0 - tk, tk, 0.0)
                        : k == 1 ? float3(0.0, 1.0 - tk, tk) : float3(tk, 0.0, 1.0 - tk);
        sc_segment_candidate(dot(r, r), sk, bk, best, first, last, b_first, b_last);
    }
    s = 0.5 * (first + last);
    bary = 0.5 * (b_first + b_last);
}

bool sc_near_triangle(device const int* sc_nbr_ids, int start, int end, int a, int b, int c) {
    return sc_is_in_sorted_2ring(sc_nbr_ids, a, start, end) || sc_is_in_sorted_2ring(sc_nbr_ids, b, start, end) || sc_is_in_sorted_2ring(sc_nbr_ids, c, start, end);
}

float sc_radius(float base, float tm, float avg_e, bool inter, constant SolvePC& pc) {
    return inter ? base * tm : min(max(base * tm, pc.intra_floor * avg_e), pc.intra_cap * avg_e);
}

float sc_inv_length(float d2) {
#pragma METAL fp math_mode(safe)
    return 1.0f / precise::sqrt(d2);
}

uint4 sc_contact_delta(float w, float3 imp, float limit) {
    float3 d = imp * w;
    float d2 = dot(d, d);
    if (d2 > limit * limit) d *= limit * sc_inv_length(d2);
    return uint4(as_type<uint3>(int3(rint(d * 1048576.0f))), 1u);
}

void sc_flush(device atomic_int* xyz, device atomic_int* cnt, int i, uint4 sum) {
    if (sum.w == 0u) return;
    atomic_fetch_add_explicit(&xyz[i * 3], as_type<int>(sum.x), memory_order_relaxed);
    atomic_fetch_add_explicit(&xyz[i * 3 + 1], as_type<int>(sum.y), memory_order_relaxed);
    atomic_fetch_add_explicit(&xyz[i * 3 + 2], as_type<int>(sum.z), memory_order_relaxed);
    atomic_fetch_add_explicit(&cnt[i], as_type<int>(sum.w), memory_order_relaxed);
}

float3 closest_point_on_triangle(float3 p, float3 a, float3 b, float3 c, thread float& out_u, thread float& out_v, thread float& out_w) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        out_u = 1.0; out_v = 0.0; out_w = 0.0;
        return a;
    }

    float3 bp = p - b;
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

    float3 cp = p - c;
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
)MSL";

static constexpr char apple_msl_sh_solve[] = R"MSL(
kernel void XPBD_SH_SOLVE_ENTRY(
    device const int* garment_id [[buffer(0)]],
    device const int* comp_id [[buffer(1)]],
    constant GarmentConfig* garments [[buffer(2)]],
#if XPBD_SH_EDGE_QUERY
    device const int2* edge_pairs [[buffer(3)]],
#endif
    device const packed_int3* sim_tris [[buffer(4)]],
    device const packed_float3* pos [[buffer(5)]],
    device const packed_float3* prev_pos [[buffer(6)]],
    device const int* sc_nbr_offsets [[buffer(7)]],
    device const int* sc_nbr_ids [[buffer(8)]],
    device const float* inv_mass_eff [[buffer(9)]],
    device const float* thick_mult [[buffer(10)]],
    device const float* fric_mult [[buffer(11)]],
    device const int* cell_starts [[buffer(12)]],
    device const int* cell_counts [[buffer(13)]],
    device const uint* cell_garment_masks [[buffer(14)]],
    device const uint4* sorted_refs [[buffer(15)]],
    device atomic_int* sc_accum_xyz [[buffer(16)]],
    device atomic_int* sc_accum_cnt [[buffer(17)]],
    constant SolvePC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    int item = int(gid);
    if (item >= pc.num_items) return;
    constexpr bool edge_query = XPBD_SH_EDGE_QUERY != 0;
#if XPBD_SH_EDGE_QUERY
    const int2 uv = edge_pairs[item];
    const int u = uv.x, v = uv.y;
#else
    const int u = item, v = u;
#endif
    int gu = garment_id[u];
    constant GarmentConfig& gp = garments[gu];
    bool strand = as_type<uint>(gp.rest_volume) == 0xb3800000u;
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

    float3 p0 = float3(pos[u]), p1 = float3(pos[v]);
    float3 p0_prev = float3(prev_pos[u]), p1_prev = float3(prev_pos[v]);
    float3 pmin = min(p0, p1), pmax = max(p0, p1);
    float3 edge = p1 - p0;
    float3 edge0 = p1_prev - p0_prev;
    float wi = inv_mass_eff[u], wj = edge_query ? inv_mass_eff[v] : 0.0;
    float e0 = max(1e-5, gp.avg_edge_length);
    float base0 = max(1e-4, gp.cloth_thickness);
    float tm0 = thick_mult[u], tm1 = thick_mult[v];
    float fm0 = fric_mult[u], fm1 = fric_mult[v];
    float inter0 = base0 * tm0, inter1 = base0 * tm1;
    float intra0 = strand ? inter0 : sc_radius(base0, tm0, e0, false, pc);
    float intra1 = !edge_query ? intra0 : (strand ? inter1 : sc_radius(base0, tm1, e0, false, pc));
    uint levels = uint(cell_counts[0]);
    if (levels == 0u) return;
    float base_inv = as_type<float>(cell_counts[2]);
    float inter_cap = as_type<float>(cell_counts[3]);
    float intra_pad = max(intra0, intra1);
    float floor0 = strand ? 0.0 : pc.inter_floor * min(e0, inter_cap);
    float inter_pad = max(inter0, floor0);
    if (edge_query) inter_pad = max(inter_pad, max(inter1, floor0));
    uint4 sum_u = uint4(0), sum_v = uint4(0);

    // The host bounds each garment by its largest live thickness multiplier.
    // Its max diameter bounds both the intra pair and the two largest distinct
    // inter participants. Widen beyond the per-pair 1.000001 pad to cover rounding
    // of the split host floors vs the device's combined inter floor.
    float max_reach = pc.max_diameter * 1.00001f;
    int table_size = pc.table_mask + 1;
    while (levels != 0u) {
        int level = ctz(levels);
        levels &= levels - 1u;
        float inv = sc_grid_inv_cell(base_inv, level);
        if (only_intra && !strand && inv * intra_pad > 1.00001) continue;
        float pad = (strand && only_intra) ? intra_pad : ((only_inter || (!strand && inv * intra_pad > 1.00001))
            ? inter_pad : max(intra_pad, inter_pad));
        pad *= 1.000001;
        float3 query_min = pmin - pad, query_max = pmax + pad;
        int3 query_from = inv == 0.0 ? int3(0) : sc_grid_cell(query_min, inv);
        int3 query_to = inv == 0.0 ? int3(0) : sc_grid_cell(query_max, inv);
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
                iy_from = max(query_from.y, sc_grid_cell(float3(min(ya, yb) - pad, 0.0, 0.0), inv).x);
                iy_to = min(query_to.y, sc_grid_cell(float3(max(ya, yb) + pad, 0.0, 0.0), inv).x);
            }
            for (int iy = iy_from; iy <= iy_to; ++iy) {
                int ix_from = query_from.x, ix_to = query_to.x;
                float ty0 = tz0, ty1 = tz1;
                if (clip_tube) {
                    float ylo = float(iy) / inv - pad;
                    float yhi = float(iy + 1) / inv + pad;
                    if (!sc_clip_axis(p0.y, edge.y, ylo, yhi, ty0, ty1)) continue;
                    float xa = p0.x + edge.x * ty0, xb = p0.x + edge.x * ty1;
                    ix_from = max(query_from.x, sc_grid_cell(float3(min(xa, xb) - pad, 0.0, 0.0), inv).x);
                    ix_to = min(query_to.x, sc_grid_cell(float3(max(xa, xb) + pad, 0.0, 0.0), inv).x);
                }
                for (int ix = ix_from; ix <= ix_to; ++ix) {
                    int h = sc_hash_coord(int3(ix, iy, iz), level, pc.table_mask);
                    int count = cell_counts[h + 4];
                    if (count == 0) continue;
                    if (any_inter && (only_inter || only_intra)) {
                        uint mask = cell_garment_masks[4 + table_size + h];
                        if (only_inter ? (mask & ~excl_bit) == 0u : (mask & self_bit) == 0u) continue;
                    }
                    int start = cell_starts[h], end = start + count;
                    uint key_x = sc_ref_x(ix, level);
                    // A box query owns max(query_from, tri_first). Reject any axis
                    // with a nonzero reference offset unless the cell is query_from.
                    uint reject = clip_tube ? 0u : uint(ix != query_from.x) | (uint(iy != query_from.y) << 1) |
                                  (uint(iz != query_from.z) << 2);
                    uint3 key = uint3(key_x, uint(iy), uint(iz));
                    uint3 key_mask = uint3(~7u | reject, ~0u, ~0u);
                    for (int k = start; k < end; ++k) {
                        uint4 entry = sorted_refs[k];
                        if (any(((entry.xyz ^ key) & key_mask) != uint3(0))) continue;
                        int t = int(entry.w);
                        if (clip_tube) {
                            int3 tri_first = int3(ix - int(entry.x & 1u), iy - int((entry.x >> 1) & 1u),
                                                   iz - int((entry.x >> 2) & 1u));
                            int meta = sc_meta_base(table_size) + 4 * t;
                            int code = cell_counts[meta + 3];
                            int3 tri_extent = int3(code & 1, (code >> 1) & 1, (code >> 2) & 1);
                            if (sc_tube_has_earlier_cell(
                                int3(ix, iy, iz), tri_first, tri_extent,
                                query_from, query_to, p0, edge, pad, inv)) continue;
                        }
                        int3 tv = int3(sim_tris[t]);
                        int a = tv.x, b = tv.y, c = tv.z;
                        if (u == a || u == b || u == c || v == a || v == b || v == c) continue;
                        bool capsule = b == c;
                        if (capsule && (edge_query ? (!strand || u > a) : !standalone_cloth_point)) continue;
                        int ga = garment_id[a];
                        bool inter = ga != gu;
                        if (inter ? only_intra || garments[ga].collide_other_garments == 0 : only_inter) continue;

                        float3 pa = float3(pos[a]), pb = float3(pos[b]), pcv = float3(pos[c]);
                        float3 lo = min(pa, min(pb, pcv)), hi = max(pa, max(pb, pcv));
                        if (any(pmax < lo - max_reach) || any(pmin > hi + max_reach)) continue;
                        constant GarmentConfig& gt = garments[ga];
                        float e1 = inter ? max(1e-5, gt.avg_edge_length) : e0;
                        float base1 = inter ? max(1e-4, gt.cloth_thickness) : base0;
                        float r0 = inter ? inter0 : intra0, r1 = inter ? inter1 : intra1;
                        bool raw_target = capsule || inter;
                        float3 rt = float3(sc_radius(base1, thick_mult[a], e1, raw_target, pc),
                                       sc_radius(base1, thick_mult[b], e1, raw_target, pc),
                                       sc_radius(base1, thick_mult[c], e1, raw_target, pc));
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
                        if (any(pmax < lo - d_bound) || any(pmin > hi + d_bound)) continue;

                        float wa = inv_mass_eff[a], wb = inv_mass_eff[b], wc = capsule ? 0.0 : inv_mass_eff[c];
                        if (wi + wj + wa + wb + wc <= 0.0) continue;
                        if (comp == comp_id[a] && (sc_near_triangle(sc_nbr_ids, u_start, u_end, a, b, c) ||
                            (edge_query && sc_near_triangle(sc_nbr_ids, v_start, v_end, a, b, c)))) continue;

                        float3 ab = pb - pa, ac = pcv - pa;
                        float3 x0 = p0 - pa, x1 = edge_query ? p1 - pa : x0;
                        float3 fn = sc_cross(ab, ac);
                        float fn2 = dot(fn, fn);
                        float h0 = dot(x0, fn), h1 = edge_query ? dot(x1, fn) : h0;
                        float nearest_h = min(abs(h0), abs(h1));
                        bool same_side = (h0 > 0.0 && h1 > 0.0) || (h0 < 0.0 && h1 < 0.0);
                        if (same_side && nearest_h * nearest_h > d_bound * d_bound * fn2) continue;

                        float3 bary;
                        float alpha = 0.0;
                        if (capsule) {
                            float t_seg;
                            sc_closest_segments(x0, edge, float3(0.0), ab, alpha, t_seg);
                            bary = float3(1.0 - t_seg, t_seg, 0.0);
                        } else if (edge_query || fn2 <= 1e-20) {
                            sc_closest_segment_triangle(x0, x1, ab, ac, fn, fn2, h0, h1, alpha, bary);
                        } else {
                            float bu, bv, bw;
                            closest_point_on_triangle(x0, float3(0.0), ab, ac, bu, bv, bw);
                            bary = float3(bu, bv, bw);
                        }
                        // The point-triangle pass owns exact segment endpoint contacts.
                        if (edge_query && !capsule && (alpha == 0.0 || alpha == 1.0)) continue;
                        float beta = 1.0 - alpha;
                        float3 diff = (x0 + edge * alpha) - (ab * bary.y + ac * bary.z);
                        float d2 = dot(diff, diff);
                        float d = mixed ? max(beta * r0 + alpha * r1, floor0) + max(dot(bary, rt), floor1)
                                        : max(inter_min, beta * r0 + alpha * r1 + dot(bary, rt));
                        if (d2 >= d * d) continue;

                        float den = beta * beta * wi + alpha * alpha * wj +
                                    bary.x * bary.x * wa + bary.y * bary.y * wb + bary.z * bary.z * wc;
                        if (den <= 1e-12) continue;

                        float3 pa0 = float3(prev_pos[a]), pb0 = float3(prev_pos[b]), pc0 = float3(prev_pos[c]);
                        float3 ab0 = pb0 - pa0, ac0 = pc0 - pa0;
                        float3 diff0 = ((p0_prev - pa0) + edge0 * alpha) - (ab0 * bary.y + ac0 * bary.z);
                        float eps = 0.05 * d;
                        float dir_eps = 1e-5 * d;
                        bool coincident = d2 <= dir_eps * dir_eps;
                        float3 n;
                        if (fn2 > 1e-20 && (all(bary > float3(1e-4)) || coincident)) {
                            float inv_fn = sc_inv_length(fn2);
                            fn *= inv_fn;
                            float3 prev_fn = sc_cross(ab0, ac0);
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
                                float3 dr = diff - diff0;
                                float f = clamp(-dot(diff0, dr) / dot(dr, dr), 0.0, 1.0);
                                float3 mid = diff0 + dr * f;
                                if (dot(mid, mid) < 0.0625 * d * d) n = diff0 * sc_inv_length(prev2);
                            }
                        } else if (dot(diff0, diff0) > eps * eps) {
                            n = diff0 * sc_inv_length(dot(diff0, diff0));
                        } else if (edge_query && capsule) {
                            float3 cross_t = sc_cross(edge, ab);
                            float n2 = dot(cross_t, cross_t);
                            if (n2 <= max(1e-30, 1e-12 * dot(edge, edge) * dot(ab, ab))) continue;
                            n = cross_t * sc_inv_length(n2);
                        } else {
                            continue;
                        }

                        float pen = min(d - dot(diff, n), 1.5 * d);
                        if (pen <= 0.0) continue;
                        float push = (inter ? 0.85 : 0.65) * pen;
                        float3 imp = n * (push / den);
                        float fric = 0.5 * (gp.self_friction * (beta * fm0 + alpha * fm1) +
                            gt.self_friction * dot(bary, float3(fric_mult[a], fric_mult[b], fric_mult[c])));
                        float3 dr = diff - diff0;
                        float3 tangent = dr - n * dot(dr, n);
                        float tan_len = sqrt(dot(tangent, tangent));
                        if (tan_len > 1e-7 && fric > 0.0) imp -= tangent * (min(1.0, fric * push / tan_len) / den);

                        if (beta * wi != 0.0) sum_u += sc_contact_delta(beta * wi, imp, 0.45 * e0);
                        if (edge_query && alpha * wj != 0.0) sum_v += sc_contact_delta(alpha * wj, imp, 0.45 * e0);
                        if (bary.x * wa != 0.0) sc_flush(sc_accum_xyz, sc_accum_cnt, a, sc_contact_delta(-bary.x * wa, imp, 0.45 * e1));
                        if (bary.y * wb != 0.0) sc_flush(sc_accum_xyz, sc_accum_cnt, b, sc_contact_delta(-bary.y * wb, imp, 0.45 * e1));
                        if (bary.z * wc != 0.0) sc_flush(sc_accum_xyz, sc_accum_cnt, c, sc_contact_delta(-bary.z * wc, imp, 0.45 * e1));
                    }
                }
            }
        }
    }
    sc_flush(sc_accum_xyz, sc_accum_cnt, u, sum_u);
    if (edge_query) sc_flush(sc_accum_xyz, sc_accum_cnt, v, sum_v);
}

#undef XPBD_SH_EDGE_QUERY
#undef XPBD_SH_SOLVE_ENTRY
)MSL";

static constexpr char apple_msl_sh_point_entry[] = "#define XPBD_SH_EDGE_QUERY 0\n#define XPBD_SH_SOLVE_ENTRY xpbd_sh_solve_sc\n";
static constexpr char apple_msl_sh_edge_entry[] = "#define XPBD_SH_EDGE_QUERY 1\n#define XPBD_SH_SOLVE_ENTRY xpbd_sh_solve_ee\n";
static constexpr auto g_apple_msl_sh_solve_sc = apple_msl_source(
    apple_msl_sc_grid, apple_msl_garment_layout, apple_msl_sh_solve_helpers, apple_msl_sh_point_entry, apple_msl_sh_solve);
static constexpr auto g_apple_msl_sh_solve_ee = apple_msl_source(
    apple_msl_sc_grid, apple_msl_garment_layout, apple_msl_sh_solve_helpers, apple_msl_sh_edge_entry, apple_msl_sh_solve);

#endif // defined(__APPLE__) && defined(__OBJC__)
