// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "metal_apple_kernels.h"

#if defined(__APPLE__) && defined(__OBJC__)

static constexpr char apple_msl_constraints_prelude[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
)MSL";

static constexpr char apple_msl_constraint_strand[] = R"MSL(
inline bool constraint_is_strand(float rest_volume) {
    return as_type<uint>(rest_volume) == 0xb3800000u;
}
)MSL";

// Compile each output mode without changing the existing GS instruction
// expressions or feeding its relaxed math into fixed-point rounding.
static constexpr char apple_msl_jacobi_mode[] = R"MSL(
#define XPBD_CONSTRAINT_JACOBI

inline void constraint_accum(device atomic_int* xyz, device atomic_int* counts, int i, float3 delta) {
    int3 d = int3(rint(delta * 1048576.0f));
    atomic_fetch_add_explicit(xyz + i * 3 + 0, d.x, memory_order_relaxed);
    atomic_fetch_add_explicit(xyz + i * 3 + 1, d.y, memory_order_relaxed);
    atomic_fetch_add_explicit(xyz + i * 3 + 2, d.z, memory_order_relaxed);
    atomic_fetch_add_explicit(counts + i, 1, memory_order_relaxed);
}
)MSL";

static constexpr char apple_msl_constraint_dist[] = R"MSL(
struct DistPC {
    int offset;
    int count;
    int is_first_iter;
    int constraint_kind;
    float inv_dt2;
    float sew_scale_override;
};

#ifdef XPBD_CONSTRAINT_JACOBI
kernel void xpbd_solve_dist_jacobi(
#else
kernel void xpbd_solve_dist_gs(
#endif
    const device int2* pairs [[buffer(0)]],
    const device float* rest_lengths [[buffer(1)]],
    const device float* comp_mult [[buffer(2)]],
    const device int* garment_id [[buffer(3)]],
    constant GarmentConfig* garments [[buffer(4)]],
    const device float* inv_mass_eff [[buffer(5)]],
    device float* lambdas [[buffer(6)]],
#ifdef XPBD_CONSTRAINT_JACOBI
    const device packed_float3* pos [[buffer(7)]],
    device atomic_int* xyz [[buffer(8)]],
    device atomic_int* counts [[buffer(9)]],
    const device packed_float3* prev_pos [[buffer(10)]],
#else
    device packed_float3* pos [[buffer(7)]],
    const device packed_float3* prev_pos [[buffer(8)]],
#endif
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
#ifdef XPBD_CONSTRAINT_JACOBI
        if (w0 > 0.0f) constraint_accum(xyz, counts, uv.x, corr * (-w0));
        if (w1 > 0.0f) constraint_accum(xyz, counts, uv.y, corr * w1);
#else
        if (w0 > 0.0f) pos[uv.x] = p0 - corr * w0;
        if (w1 > 0.0f) pos[uv.y] = p1 + corr * w1;
#endif
        return;
    }
#ifdef XPBD_CONSTRAINT_JACOBI
    float len = length(diff);
    if (len < 1e-8f) return;
#else
    float len2 = length_squared(diff);
    if (len2 < 1e-16f) return;
    float inv_len = rsqrt(len2);
    float len = len2 * inv_len;
#endif

    bool is_sew = (pc.constraint_kind == 1);
    float base_comp = is_sew ? gp.sew_compliance : gp.stretch_compliance;
    float rest_scale = is_sew
        ? ((pc.sew_scale_override >= 0.0f) ? pc.sew_scale_override : gp.sew_rest_scale)
        : gp.shrink_factor;
#ifndef XPBD_CONSTRAINT_JACOBI
    float omega = (pc.constraint_kind == 0) ? gp.sor_omega : 1.0f;
#endif

    bool is_diag_unilateral = (raw_l0 < 0.0f);
#ifdef XPBD_CONSTRAINT_JACOBI
    float C = len - fabs(raw_l0) * rest_scale;
#else
    float C = fma(-fabs(raw_l0), rest_scale, len);
#endif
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
#ifdef XPBD_CONSTRAINT_JACOBI
        float damp_c = gamma * (dot(diff, dv) / len);
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
#else
        float damp_c = gamma * (dot(diff, dv) * inv_len);
        dlam = (fma(-eff_comp, lam, -C) - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
    } else {
        dlam = fma(-eff_comp, lam, -C) / (w_sum + eff_comp);
#endif
    }
    if (is_diag_unilateral) {
        float new_lam = fmin(0.0f, lam + dlam);
        dlam = new_lam - lam;
        lambdas[cid] = new_lam;
        if (fabs(dlam) <= 1e-12f) return;
    } else {
        lambdas[cid] = lam + dlam;
    }

#ifdef XPBD_CONSTRAINT_JACOBI
    float3 corr = diff * (dlam / len);
    if (w0 > 0.0f) constraint_accum(xyz, counts, uv.x, corr * w0);
    if (w1 > 0.0f) constraint_accum(xyz, counts, uv.y, corr * (-w1));
#else
    float3 corr = diff * ((omega * dlam) * inv_len);
    if (w0 > 0.0f) pos[uv.x] = fma(corr, w0, p0);
    if (w1 > 0.0f) pos[uv.y] = fma(corr, -w1, p1);
#endif
}
)MSL";

static constexpr auto g_apple_msl_solve_dist_gs = apple_msl_source(
    apple_msl_constraints_prelude, apple_msl_garment_layout, apple_msl_constraint_strand,
    apple_msl_constraint_dist);

static constexpr auto g_apple_msl_solve_dist_jacobi = apple_msl_source(
    apple_msl_constraints_prelude, apple_msl_garment_layout, apple_msl_constraint_strand,
    apple_msl_jacobi_mode, apple_msl_constraint_dist);

static constexpr char apple_msl_constraint_bend[] = R"MSL(
struct BendPC {
    int offset;
    int count;
    int is_first_iter;
    float inv_dt2;
};

#ifdef XPBD_CONSTRAINT_JACOBI
kernel void xpbd_solve_bend_jacobi(
#else
kernel void xpbd_solve_bend_gs(
#endif
    const device int4* quads [[buffer(0)]],
    const device float2* rest_info [[buffer(1)]],
    const device float* comp_mult [[buffer(2)]],
    const device int* garment_id [[buffer(3)]],
    constant GarmentConfig* garments [[buffer(4)]],
    const device float* inv_mass_eff [[buffer(5)]],
#ifdef XPBD_CONSTRAINT_JACOBI
    const device packed_float3* pos [[buffer(6)]],
    device float* lambdas [[buffer(7)]],
    device atomic_int* xyz [[buffer(8)]],
    device atomic_int* counts [[buffer(9)]],
    const device packed_float3* prev_pos [[buffer(10)]],
#else
    device packed_float3* pos [[buffer(6)]],
    device float* lambdas [[buffer(7)]],
    const device packed_float3* prev_pos [[buffer(8)]],
#endif
    constant BendPC& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= pc.count) return;
    int cid = pc.offset + int(gid);
    int4 q = quads[cid];
    constant GarmentConfig& gp = garments[garment_id[q.x]];
    bool strand = constraint_is_strand(gp.rest_volume);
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
#ifdef XPBD_CONSTRAINT_JACOBI
        float3 g0 = c0 * n, g1 = c1 * n;
        float w_sum = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(n, n);
#else
        float w_sum = w0 * c0 * c0 + w1 * c1 * c1 + w2;
#endif
        if (w_sum <= 1e-12f) return;
        float damp_c = gamma * (qlen - prev_len);
#ifdef XPBD_CONSTRAINT_JACOBI
        float dlam = !strand && gamma <= 0.0f
            ? (-C - eff_comp * lam) / (w_sum + eff_comp)
            : (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
        float step_lam = 0.15f * dlam;
#else
        float step_lam = 0.85f * (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
#endif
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
#ifdef XPBD_CONSTRAINT_JACOBI
        float apply_lam = strand ? step_lam : dlam;
        if (w0 > 0.0f) constraint_accum(xyz, counts, q.x, g0 * (w0 * apply_lam) + w0 * (c0 * rate));
        if (w1 > 0.0f) constraint_accum(xyz, counts, q.y, g1 * (w1 * apply_lam) + w1 * (c1 * rate));
        if (w2 > 0.0f) constraint_accum(xyz, counts, q.z, n * (w2 * apply_lam) + w2 * rate);
#else
        float3 delta = n * step_lam + rate;
        if (w0 > 0.0f) pos[q.x] = fma(delta, w0 * c0, p0);
        if (w1 > 0.0f) pos[q.y] = fma(delta, w1 * c1, p1);
        if (w2 > 0.0f) pos[q.z] = fma(delta, w2, p2);
#endif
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
#ifdef XPBD_CONSTRAINT_JACOBI
    float a1 = length(raw_n1), a2 = length(raw_n2);
    float min_area = 0.05f * elen * h_hinge;
    float area_floor = strand ? 1e-18f : 1e-12f;
    if (a1 < min_area || a2 < min_area || a1 < area_floor || a2 < area_floor) {
        if (strand) lambdas[cid] = 0.0f;
        return;
    }
    float3 n1 = raw_n1 / a1;
    float3 n2 = raw_n2 / a2;
#else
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
#endif

    float sin_t = dot(cross(n1, n2), ehat);
    float cos_t = clamp(dot(n1, n2), -1.0f, 1.0f);
#ifdef XPBD_CONSTRAINT_JACOBI
    // The translated shader uses the precise angle before fixed-point rounding.
    float theta = precise::atan2(sin_t, cos_t);
#else
    float theta = atan2(sin_t, cos_t);
#endif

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
#ifdef XPBD_CONSTRAINT_JACOBI
    float k2 = he / a1, k3 = he / a2;
#else
    float k2 = he * inv_a1, k3 = he * inv_a2;
#endif
    if (!strand) {
        s2 = clamp(s2, -1.0f, 2.0f);
        s3 = clamp(s3, -1.0f, 2.0f);
        k2 = fmin(3.0f, k2);
        k3 = fmin(3.0f, k3);
    }

    float3 g2 = n1 * (-k2);
    float3 g3 = n2 * (-k3);
#ifdef XPBD_CONSTRAINT_JACOBI
    float3 g1 = g2 * (-s2) - g3 * s3;
#else
    float3 g1 = fma(g2, -s2, -g3 * s3);
#endif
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
#ifdef XPBD_CONSTRAINT_JACOBI
        dlam = (-C - eff_comp * lam - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
#else
        dlam = (fma(-eff_comp, lam, -C) - damp_c) / ((1.0f + gamma) * w_sum + eff_comp);
#endif
    } else {
#ifdef XPBD_CONSTRAINT_JACOBI
        dlam = (-C - eff_comp * lam) / (w_sum + eff_comp);
#else
        dlam = fma(-eff_comp, lam, -C) / (w_sum + eff_comp);
#endif
    }
#ifdef XPBD_CONSTRAINT_JACOBI
    float step_lam = 0.15f * dlam;
#else
    float step_lam = 0.30f * dlam;
#endif
    lambdas[cid] = lam + step_lam;

#ifdef XPBD_CONSTRAINT_JACOBI
    float apply_lam = strand ? step_lam : dlam;
    if (w0 > 0.0f) constraint_accum(xyz, counts, q.x, g0 * (w0 * apply_lam));
    if (w1 > 0.0f) constraint_accum(xyz, counts, q.y, g1 * (w1 * apply_lam));
    if (w2 > 0.0f) constraint_accum(xyz, counts, q.z, g2 * (w2 * apply_lam));
    if (w3 > 0.0f) constraint_accum(xyz, counts, q.w, g3 * (w3 * apply_lam));
#else
    if (w0 > 0.0f) pos[q.x] = fma(g0, w0 * step_lam, p0);
    if (w1 > 0.0f) pos[q.y] = fma(g1, w1 * step_lam, p1);
    if (w2 > 0.0f) pos[q.z] = fma(g2, w2 * step_lam, p2);
    if (w3 > 0.0f) pos[q.w] = fma(g3, w3 * step_lam, p3);
#endif
}
)MSL";

static constexpr auto g_apple_msl_solve_bend_gs = apple_msl_source(
    apple_msl_constraints_prelude, apple_msl_garment_layout, apple_msl_constraint_strand,
    apple_msl_constraint_bend);

static constexpr auto g_apple_msl_solve_bend_jacobi = apple_msl_source(
    apple_msl_constraints_prelude, apple_msl_garment_layout, apple_msl_constraint_strand,
    apple_msl_jacobi_mode, apple_msl_constraint_bend);

static constexpr auto g_apple_msl_apply_jacobi = apple_msl_source(apple_msl_constraints_prelude, R"MSL(
struct ApplyJacobiPC { int num_verts; float omega; };

// The encoder orders this pass after the atomic producers. Each thread
// exclusively owns its vertex's three scalar sums and one count.
kernel void xpbd_apply_jacobi(
    device packed_int3* xyz [[buffer(0)]],
    device int* counts [[buffer(1)]],
    device packed_float3* pos [[buffer(2)]],
    constant ApplyJacobiPC& pc [[buffer(30)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) >= pc.num_verts) return;
    int c = counts[i];
    if (c <= 0) return;
    float scale = (pc.omega * (1.0f / 1048576.0f)) / float(c);
    pos[i] = float3(pos[i]) + float3(int3(xyz[i])) * scale;
    xyz[i] = int3(0);
    counts[i] = 0;
}
)MSL");

static constexpr auto g_apple_msl_pins_tethers = apple_msl_source(
    apple_msl_constraints_prelude, apple_msl_garment_layout, apple_msl_constraint_strand, R"MSL(
struct PinsTethersPC { int num_verts, is_first_iter; float alpha, inv_dt2; };

kernel void xpbd_pins_tethers(
    const device int* garment_id [[buffer(0)]],
    const device GarmentConfig* garments [[buffer(1)]],
    const device float* inv_mass [[buffer(2)]],
    const device float* inv_mass_eff [[buffer(3)]],
    const device float* stretch_vert_mult [[buffer(4)]],
    const device float* pin_weight [[buffer(5)]],
    const device packed_float3* pin_prev [[buffer(6)]],
    const device packed_float3* pin_curr [[buffer(7)]],
    const device int* tether_anchor [[buffer(8)]],
    const device float* tether_dist [[buffer(9)]],
    device float* pin_lambdas [[buffer(10)]],
    device packed_float3* pos [[buffer(11)]],
    constant PinsTethersPC& pc [[buffer(30)]],
    uint i [[thread_position_in_grid]]) {
    if (int(i) >= pc.num_verts) return;
    float w = inv_mass_eff[i];
    if (w <= 0.0f) return;

    // Preserve the reference device material load, which affects fast-math
    // code generation on moving soft pins and tethers.
    GarmentConfig gp = garments[garment_id[i]];
    float pw = pin_weight[i];
    bool soft_pin = pw > 1e-4f;
    int anchor = gp.enable_tether != 0 ? tether_anchor[i] : -1;
    if (!soft_pin && anchor < 0) return;

    float3 p = float3(pos[i]);
    if (soft_pin) {
        float3 target = mix(float3(pin_prev[i]), float3(pin_curr[i]), float3(pc.alpha));
        float3 diff = p - target;
        float dist = length(diff);
        if (dist > 1e-8f) {
            float pin_tilde = gp.pin_compliance * pc.inv_dt2;
            float eff_comp = pin_tilde * fast::max(0.0f, 1.0f - pw) / (pw * pw + 1e-5f) + pin_tilde * 0.01f;
            float lam = pc.is_first_iter != 0 ? 0.0f : pin_lambdas[i];
            float dlam = (-dist - eff_comp * lam) / (w + eff_comp);
            pin_lambdas[i] = lam + dlam;
            p += diff * ((w * dlam) / dist);
        }
    }

    if (anchor >= 0) {
        float3 anchor_pos = mix(float3(pin_prev[anchor]), float3(pin_curr[anchor]), float3(pc.alpha));
        float3 diff = p - anchor_pos;
        float d = length(diff);
        float d_geo = tether_dist[i];
        float eff_alpha = gp.stretch_compliance * stretch_vert_mult[i];
        float avg_e = fast::max(1e-5f, gp.avg_edge_length);
        float m_vert = 1.0f / fast::max(inv_mass[i], 1e-7f);
        float g_mag = length(float3(gp.gravity_x, gp.gravity_y, gp.gravity_z));
        float elastic_allow = constraint_is_strand(gp.rest_volume)
            ? fast::min(8.0f, eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * d_geo)
            : (eff_alpha > 5e-4f)
            ? fast::min(8.0f, 2.5f * eff_alpha * (m_vert / (avg_e * avg_e)) * g_mag * (d_geo / avg_e))
            : 0.0f;
        float max_d = d_geo * (fast::max(1.0f, gp.tether_max_scale) + elastic_allow);
        if (d > max_d && d > 1e-7f) {
            float excess = d - max_d;
            float stiffness = fast::clamp(gp.tether_stiffness, 0.0f, 1.0f);
            p -= diff * ((excess * stiffness) / d);
        }
    }
    pos[i] = p;
}
)MSL");

#endif // defined(__APPLE__) && defined(__OBJC__)
