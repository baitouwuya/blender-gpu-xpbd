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

// 11. Apple Silicon Native Graph-Colored Distance XPBD (`constant` Uniform Broadcast + `int2` / `packed_float3`)
static const char g_apple_msl_solve_dist_gs[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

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

struct DistPC {
    int offset;
    int count;
    int is_first_iter;
    int constraint_kind;
    float inv_dt2;
    float sew_scale_override;
};

kernel void main0(
    const device int2* pairs [[buffer(0)]],
    const device float* rest_lengths [[buffer(1)]],
    const device float* comp_mult [[buffer(2)]],
    const device int* garment_id [[buffer(3)]],
    constant GarmentConfig* garments [[buffer(4)]],
    const device float* inv_mass_eff [[buffer(5)]],
    device float* lambdas [[buffer(6)]],
    device packed_float3* pos [[buffer(7)]],
    const device packed_float3* prev_pos [[buffer(8)]],
    constant DistPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= pc.count) return;
    int cid = pc.offset + int(gid);
    int2 uv = pairs[cid];
    float w0 = inv_mass_eff[uv.x];
    float w1 = inv_mass_eff[uv.y];
    float w_sum = w0 + w1;
    if (w_sum <= 0.0f) return;

    float3 p0 = float3(pos[uv.x]);
    float3 p1 = float3(pos[uv.y]);
    float3 diff = p0 - p1;
    constant GarmentConfig& gp = garments[garment_id[uv.x]];
    float raw_l0 = rest_lengths[cid];
    if (raw_l0 == 0.0f && pc.constraint_kind != 1 && as_type<uint>(gp.rest_volume) == 0xb3800000u) {
        float3 corr = diff / w_sum;
        if (w0 > 0.0f) pos[uv.x] = p0 - corr * w0;
        if (w1 > 0.0f) pos[uv.y] = p1 + corr * w1;
        return;
    }
    float len2 = length_squared(diff);
    if (len2 < 1e-16f) return;
    float inv_len = rsqrt(len2);
    float len = len2 * inv_len;

    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0f) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
    float omega = (pc.constraint_kind == 0) ? gp.sor_omega : 1.0f;

    bool is_diag_unilateral = (raw_l0 < 0.0f);
    float C = fma(-fabs(raw_l0), rest_scale, len);
    if (pc.constraint_kind == 2 && C <= 0.0f) return;

    float lam = (pc.is_first_iter != 0) ? 0.0f : lambdas[cid];
    if (is_diag_unilateral && C <= 0.0f && lam == 0.0f) {
        if (pc.is_first_iter != 0) lambdas[cid] = 0.0f;
        return;
    }

    float eff_comp = (base_comp * pc.inv_dt2) * comp_mult[cid];
    float gamma = (pc.constraint_kind == 2) ? 0.0f : fmax(0.0f, gp.constraint_damping);
    float dlam;
    if (gamma > 0.0f) {
        float3 dv = (p0 - float3(prev_pos[uv.x])) - (p1 - float3(prev_pos[uv.y]));
        float damp_c = gamma * (dot(diff, dv) * inv_len);
        dlam = (fma(-eff_comp, lam, -C) - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = fma(-eff_comp, lam, -C) / (w_sum + eff_comp);
    }
    if (is_diag_unilateral) {
        float new_lam = fmin(0.0f, lam + dlam);
        dlam = new_lam - lam;
        lambdas[cid] = new_lam;
        if (fabs(dlam) <= 1e-12f) return;
    } else {
        lambdas[cid] = lam + dlam;
    }

    float3 corr = diff * ((omega * dlam) * inv_len);
    if (w0 > 0.0f) pos[uv.x] = fma(corr, w0, p0);
    if (w1 > 0.0f) pos[uv.y] = fma(corr, -w1, p1);
}
)MSL";

// 12. Apple Silicon Native Graph-Colored Dihedral Bending XPBD (`constant` Uniform + `int4` / `float2` / `packed_float3`)
static const char g_apple_msl_solve_bend_gs[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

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

struct BendPC {
    int offset;
    int count;
    int is_first_iter;
    float inv_dt2;
};

inline bool is_strand_garment(constant GarmentConfig& gp) {
    return as_type<uint>(gp.rest_volume) == 0xb3800000u;
}

kernel void main0(
    const device int4* quads [[buffer(0)]],
    const device float2* rest_info [[buffer(1)]],
    const device float* comp_mult [[buffer(2)]],
    const device int* garment_id [[buffer(3)]],
    constant GarmentConfig* garments [[buffer(4)]],
    const device float* inv_mass_eff [[buffer(5)]],
    device packed_float3* pos [[buffer(6)]],
    device float* lambdas [[buffer(7)]],
    const device packed_float3* prev_pos [[buffer(8)]],
    constant BendPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= pc.count) return;
    int cid = pc.offset + int(gid);
    int4 q = quads[cid];
    constant GarmentConfig& gp = garments[garment_id[q.x]];
    bool strand = is_strand_garment(gp);
    bool rod = q.z == q.w;

    float w0 = inv_mass_eff[q.x];
    float w1 = inv_mass_eff[q.y];
    float w2 = inv_mass_eff[q.z];
    float w3 = rod ? 0.0f : inv_mass_eff[q.w];
    if (w0 + w1 + w2 + w3 <= 0.0f) return;

    float3 p0 = float3(pos[q.x]);
    float3 p1 = float3(pos[q.y]);
    float3 p2 = float3(pos[q.z]);
    float2 ri = rest_info[cid];
    float gamma = fmax(0.0f, gp.constraint_damping);
    float base_bend = gp.bend_compliance * (strand ? 32.0f : 64.0f);
    float eff_comp = (base_bend * pc.inv_dt2) * comp_mult[cid];
    float lam = (pc.is_first_iter != 0) ? 0.0f : lambdas[cid];
    if (rod) {
        float3 chord = p1 - p0;
        float3 deflection = (p2 - p0) - ri.x * chord;
        float qlen = length(deflection);
        if (gamma == 0.0f && ri.y == 0.0f && qlen <= 1e-8f) {
            lambdas[cid] = 0.0f;
            return;
        }
        float3 q_prev = deflection;
        bool transported = false;
        float prev_len = qlen;
        if (gamma > 0.0f || qlen <= 1e-8f) {
            float3 pp0 = float3(prev_pos[q.x]);
            float3 chord_prev = float3(prev_pos[q.y]) - pp0;
            q_prev = (float3(prev_pos[q.z]) - pp0) - ri.x * chord_prev;
            prev_len = length(q_prev);
            float a2 = dot(chord_prev, chord_prev), b2 = dot(chord, chord);
            if ((pc.is_first_iter != 0 || qlen <= 1e-8f) && fmin(a2, b2) > 1e-16f) {
                float3 a = chord_prev * rsqrt(a2), b = chord * rsqrt(b2);
                float c = dot(a, b);
                if (c >= -0.999f) {
                    float3 axis = cross(a, b), first = cross(axis, q_prev);
                    q_prev += first + cross(axis, first) / (1.0f + c);
                    transported = true;
                }
            }
        }
        float3 n;
        if (qlen > 1e-8f) {
            n = deflection / qlen;
        } else {
            float chord2 = dot(chord, chord);
            float3 past = chord2 > 1e-16f ? q_prev - chord * (dot(q_prev, chord) / chord2) : q_prev;
            float past2 = dot(past, past);
            if (past2 <= 1e-16f) {
                lambdas[cid] = 0.0f;
                return;
            }
            n = past * rsqrt(past2);
        }
        float C = qlen - ri.y * gp.shrink_factor;
        float c0 = ri.x - 1.0f, c1 = -ri.x;
        float w_sum = w0 * c0 * c0 + w1 * c1 * c1 + w2;
        if (w_sum <= 1e-12f) return;
        float damp_c = gamma * (qlen - prev_len);
        float step_lam = 0.85f * (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
        if (ri.y == 0.0f) step_lam = fmin(-lam, fmax(-C / w_sum, step_lam));
        lambdas[cid] = lam + step_lam;
        float3 rate(0.0f);
        if (transported && pc.is_first_iter != 0 && gamma > 0.0f) {
            float3 dq = deflection - q_prev;
            float3 tangent = chord * rsqrt(dot(chord, chord));
            float3 transverse = dq - tangent * dot(tangent, dq);
            float3 azimuth = cross(tangent, deflection);
            float azimuth2 = dot(azimuth, azimuth);
            if (ri.y > 0.0f && azimuth2 > 1e-16f) transverse = azimuth * (dot(azimuth, transverse) / azimuth2);
            rate = transverse * (-gamma / ((1.0f + gamma) * w_sum));
        }
        float3 delta = n * step_lam + rate;
        if (w0 > 0.0f) pos[q.x] = fma(delta, w0 * c0, p0);
        if (w1 > 0.0f) pos[q.y] = fma(delta, w1 * c1, p1);
        if (w2 > 0.0f) pos[q.z] = fma(delta, w2, p2);
        return;
    }
    float3 p3 = float3(pos[q.w]);

    float3 e = p1 - p0;
    float elen2 = length_squared(e);
    if (elen2 < (strand ? 1e-16f : 1e-14f)) {
        if (strand) lambdas[cid] = 0.0f;
        return;
    }
    float inv_elen = rsqrt(elen2);
    float elen = elen2 * inv_elen;
    float3 ehat = e * inv_elen;

    float theta0 = ri.x;
    float h_hinge = ri.y;

    float3 d2 = p2 - p0;
    float3 d3 = p3 - p0;
    float3 raw_n1 = cross(e, d2);
    float3 raw_n2 = cross(d3, e);
    float a1_sq = length_squared(raw_n1);
    float a2_sq = length_squared(raw_n2);
    float min_area = 0.05f * elen * h_hinge;
    float min_a2 = fmax(strand ? (1e-18f * 1e-18f) : 1e-24f, min_area * min_area);
    if (a1_sq < min_a2 || a2_sq < min_a2) {
        if (strand) lambdas[cid] = 0.0f;
        return;
    }

    float inv_a1 = rsqrt(a1_sq);
    float inv_a2 = rsqrt(a2_sq);
    float3 n1 = raw_n1 * inv_a1;
    float3 n2 = raw_n2 * inv_a2;

    float sin_t = dot(cross(n1, n2), ehat);
    float cos_t = clamp(dot(n1, n2), -1.0f, 1.0f);
    float theta = atan2(sin_t, cos_t);

    float dtheta = theta - theta0;
    if (dtheta > 3.14159265f) dtheta -= 6.28318530f;
    else if (dtheta < -3.14159265f || (strand && dtheta == -3.14159265f)) dtheta += 6.28318530f;

    float elen_taper = clamp((elen - 0.35f * h_hinge) / fmax(1e-6f, 0.45f * h_hinge), 0.0f, 1.0f);
    float taper = strand ? 1.0f : clamp((3.10f - fabs(dtheta)) * 2.0f, 0.0f, 1.0f) * elen_taper;
    if (taper <= 1e-5f) return;

    float C = h_hinge * dtheta * taper;

    float inv_elen2 = inv_elen * inv_elen;
    float s2 = dot(d2, e) * inv_elen2, s3 = dot(d3, e) * inv_elen2;
    float he = h_hinge * elen;
    float k2 = he * inv_a1, k3 = he * inv_a2;
    if (!strand) {
        s2 = clamp(s2, -1.0f, 2.0f);
        s3 = clamp(s3, -1.0f, 2.0f);
        k2 = fmin(3.0f, k2);
        k3 = fmin(3.0f, k3);
    }

    float3 g2 = n1 * (-k2);
    float3 g3 = n2 * (-k3);
    float3 g1 = fma(g2, -s2, -g3 * s3);
    float3 g0 = -g1 - (g2 + g3);

    float w_sum = w0 * length_squared(g0) + w1 * length_squared(g1) + w2 * length_squared(g2) + w3 * length_squared(g3);
    if (w_sum <= 1e-12f) return;

    float dlam;
    if (gamma > 0.0f) {
        float damp_c = gamma * (
            dot(g0, p0 - float3(prev_pos[q.x])) +
            dot(g1, p1 - float3(prev_pos[q.y])) +
            dot(g2, p2 - float3(prev_pos[q.z])) +
            dot(g3, p3 - float3(prev_pos[q.w]))
        );
        dlam = (fma(-eff_comp, lam, -C) - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = fma(-eff_comp, lam, -C) / (w_sum + eff_comp);
    }
    float step_lam = 0.30f * dlam;
    lambdas[cid] = lam + step_lam;

    if (w0 > 0.0f) pos[q.x] = fma(g0, w0 * step_lam, p0);
    if (w1 > 0.0f) pos[q.y] = fma(g1, w1 * step_lam, p1);
    if (w2 > 0.0f) pos[q.z] = fma(g2, w2 * step_lam, p2);
    if (w3 > 0.0f) pos[q.w] = fma(g3, w3 * step_lam, p3);
}
)MSL";

#endif // defined(__APPLE__) && defined(__OBJC__)
