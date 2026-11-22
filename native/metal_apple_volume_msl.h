// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

static constexpr char apple_msl_volume[] = R"MSL(
struct VolAccumPC { int num_tris; };

inline void accum_vg(device atomic_int* vol_grad_fp, int vid, float3 cvec, float g_scale) {
    int o = vid * 3;
    atomic_fetch_add_explicit(&vol_grad_fp[o + 0], int(rint(cvec.x * g_scale)), memory_order_relaxed);
    atomic_fetch_add_explicit(&vol_grad_fp[o + 1], int(rint(cvec.y * g_scale)), memory_order_relaxed);
    atomic_fetch_add_explicit(&vol_grad_fp[o + 2], int(rint(cvec.z * g_scale)), memory_order_relaxed);
}

kernel void xpbd_vol_accum(
    const device int* sim_tris [[buffer(0)]],
    const device int* garment_id [[buffer(1)]],
    const device GarmentConfig* garments [[buffer(2)]],
    const device int* garment_ref_vert [[buffer(3)]],
    const device float* pos [[buffer(4)]],
    device atomic_int* vol_grad_fp [[buffer(5)]],
    device atomic_int* vol_accum_fp [[buffer(6)]],
    constant VolAccumPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int t = int(tid);
    if (t >= pc.num_tris) return;

    int i0 = sim_tris[t * 3 + 0];
    int gid = garment_id[i0];
    GarmentConfig gp = garments[gid];
    float abs_v0 = abs(gp.rest_volume);
    if (gp.enable_pressure == 0 || abs_v0 <= 1e-7 || gp.volume_compliance < 0.0) return;

    int i1 = sim_tris[t * 3 + 1];
    int i2 = sim_tris[t * 3 + 2];
    int ro = garment_ref_vert[gid] * 3;
    float3 r = float3(pos[ro + 0], pos[ro + 1], pos[ro + 2]);
    float3 pa = float3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]) - r;
    float3 pb = float3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]) - r;
    float3 pc_v = float3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]) - r;

    float3 bc = cross(pb, pc_v);
    float3 ca = cross(pc_v, pa);
    float3 ab = cross(pa, pb);

    float v_tri = dot(pa, bc) * (1.0 / 6.0);
    int v_fp = int(rint((v_tri / abs_v0) * 1048576.0f));
    if (v_fp != 0) {
        atomic_fetch_add_explicit(&vol_accum_fp[gid * 2 + 0], v_fp, memory_order_relaxed);
    }

    float area_ref = max(1e-8, gp.avg_edge_length * gp.avg_edge_length);
    float g_scale = (1048576.0f / 6.0f) / area_ref;
    accum_vg(vol_grad_fp, i0, bc, g_scale);
    accum_vg(vol_grad_fp, i1, ca, g_scale);
    accum_vg(vol_grad_fp, i2, ab, g_scale);
}

struct VolDenomPC { int num_verts; };

kernel void xpbd_vol_denom(
    const device int* garment_id [[buffer(0)]],
    const device GarmentConfig* garments [[buffer(1)]],
    const device float* inv_mass_eff [[buffer(2)]],
    const device float* garment_denom_ref [[buffer(3)]],
    const device int* vol_grad_fp [[buffer(4)]],
    device atomic_int* vol_accum_fp [[buffer(5)]],
    constant VolDenomPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int i = int(tid);
    if (i >= pc.num_verts) return;

    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    if (gp.enable_pressure == 0 || abs(gp.rest_volume) <= 1e-7 || gp.volume_compliance < 0.0) return;

    float wi = inv_mass_eff[i];
    if (wi <= 0.0) return;

    float area_ref = max(1e-8, gp.avg_edge_length * gp.avg_edge_length);
    float fp_to_g = area_ref * (1.0f / 1048576.0f);
    int o = i * 3;
    float3 gi = float3(
        float(vol_grad_fp[o + 0]) * fp_to_g,
        float(vol_grad_fp[o + 1]) * fp_to_g,
        float(vol_grad_fp[o + 2]) * fp_to_g
    );
    float term = wi * dot(gi, gi);
    float d_ref = max(1e-14, garment_denom_ref[gid]);
    int d_fp = int(rint((term / d_ref) * 65536.0));
    if (d_fp > 0) {
        atomic_fetch_add_explicit(&vol_accum_fp[gid * 2 + 1], d_fp, memory_order_relaxed);
    }
}

struct VolApplyPC { int num_verts; float inv_dt2; };

kernel void xpbd_vol_apply(
    const device int* garment_id [[buffer(0)]],
    const device GarmentConfig* garments [[buffer(1)]],
    const device float* inv_mass_eff [[buffer(2)]],
    const device float* garment_denom_ref [[buffer(3)]],
    const device int* vol_accum_fp [[buffer(4)]],
    device int* vol_grad_fp [[buffer(5)]],
    device float* pos [[buffer(6)]],
    constant VolApplyPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int i = int(tid);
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
    float fp_to_g = area_ref * (1.0f / 1048576.0f);
    float3 gi = float3(float(gx) * fp_to_g, float(gy) * fp_to_g, float(gz) * fp_to_g);

    float cur_vol = float(vol_accum_fp[gid * 2 + 0]) * (1.0f / 1048576.0f) * abs_v0;
    float target_vol = gp.rest_volume * max(0.05, gp.volume_scale);
    float C = cur_vol - target_vol;

    float w_sum = float(vol_accum_fp[gid * 2 + 1]) * (1.0 / 65536.0) * max(1e-14, garment_denom_ref[gid]);
    if (w_sum <= 1e-18) return;

    float vol_scale_m4 = pow(abs_v0, 1.33333333);
    float eff_comp = gp.volume_compliance * vol_scale_m4 * pc.inv_dt2;
    float dlam = -C / (w_sum + eff_comp);
    float3 dp = gi * (wi * dlam);
    float dlen = length(dp);
    float max_step = 0.35 * max(1e-4, gp.avg_edge_length);
    if (dlen > max_step) {
        dp *= max_step / dlen;
    }
    pos[o + 0] += dp.x;
    pos[o + 1] += dp.y;
    pos[o + 2] += dp.z;
}
)MSL";
