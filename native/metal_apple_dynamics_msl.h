// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

static constexpr char apple_msl_dynamics[] = R"MSL(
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
static_assert(sizeof(ForceEffector) == 64, "ForceEffector ABI");

struct AerodynamicsPC { int num_tris; };

inline void add_force_fp(device atomic_int* ext_force_fp, int vid, float3 f) {
    int o = vid * 3;
    atomic_fetch_add_explicit(&ext_force_fp[o + 0], int(rint(f.x * 1048576.0f)), memory_order_relaxed);
    atomic_fetch_add_explicit(&ext_force_fp[o + 1], int(rint(f.y * 1048576.0f)), memory_order_relaxed);
    atomic_fetch_add_explicit(&ext_force_fp[o + 2], int(rint(f.z * 1048576.0f)), memory_order_relaxed);
}

kernel void xpbd_aerodynamics(
    const device int* sim_tris [[buffer(0)]],
    const device int* garment_id [[buffer(1)]],
    const device GarmentConfig* garments [[buffer(2)]],
    const device float* pos [[buffer(3)]],
    const device float* vel [[buffer(4)]],
    device atomic_int* ext_force_fp [[buffer(5)]],
    constant AerodynamicsPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int t = int(tid);
    if (t >= pc.num_tris) return;

    int i0 = sim_tris[t * 3 + 0];
    int gid = garment_id[i0];
    GarmentConfig gp = garments[gid];
    bool do_wind = (gp.enable_wind != 0);
    bool do_press = (gp.enable_pressure != 0 && abs(gp.pressure) > 1e-6);
    if (!do_wind && !do_press) return;

    int i1 = sim_tris[t * 3 + 1];
    int i2 = sim_tris[t * 3 + 2];

    float3 p0 = float3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    float3 p1 = float3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    if (i1 == i2) {
        if (!do_wind) return;
        float3 e = p1 - p0;
        float len = length(e);
        if (len < 1e-8) return;
        float3 tangent = e / len;
        float3 v0 = float3(vel[i0 * 3 + 0], vel[i0 * 3 + 1], vel[i0 * 3 + 2]);
        float3 v1 = float3(vel[i1 * 3 + 0], vel[i1 * 3 + 1], vel[i1 * 3 + 2]);
        float3 rel = float3(gp.wind_vel_x, gp.wind_vel_y, gp.wind_vel_z) - 0.5 * (v0 + v1);
        float3 along = tangent * dot(rel, tangent);
        float3 across = rel - along;
        float area = max(2.0 * max(1e-4, gp.cloth_thickness), 0.002) * len;
        float3 half_force = 0.5 * area * (across * (gp.air_drag * length(across)) + along * (gp.air_lift * length(rel)));
        // A guide point has at most two incident capsules.
        half_force = clamp(half_force, float3(-1023.0), float3(1023.0));
        add_force_fp(ext_force_fp, i0, half_force);
        add_force_fp(ext_force_fp, i1, half_force);
        return;
    }
    float3 p2 = float3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);

    float3 cross_e = cross(p1 - p0, p2 - p0);
    float double_area = length(cross_e);
    if (double_area < 1e-10) return;

    float3 f_tot = do_press ? (cross_e * (0.5 * gp.pressure)) : float3(0.0);

    if (do_wind) {
        float3 n = cross_e / double_area;
        float area = 0.5 * double_area;
        float3 v0 = float3(vel[i0 * 3 + 0], vel[i0 * 3 + 1], vel[i0 * 3 + 2]);
        float3 v1 = float3(vel[i1 * 3 + 0], vel[i1 * 3 + 1], vel[i1 * 3 + 2]);
        float3 v2 = float3(vel[i2 * 3 + 0], vel[i2 * 3 + 1], vel[i2 * 3 + 2]);
        float3 v_tri = (v0 + v1 + v2) * (1.0 / 3.0);
        float3 v_wind = float3(gp.wind_vel_x, gp.wind_vel_y, gp.wind_vel_z);
        float3 v_rel = v_wind - v_tri;
        float v_speed = length(v_rel);
        if (v_speed >= 1e-5) {
            float vn = dot(v_rel, n);
            float3 f_normal = n * (gp.air_drag * area * v_speed * vn);
            float3 v_tan = v_rel - n * vn;
            float3 f_lift = v_tan * (gp.air_lift * area * v_speed * abs(vn));
            f_tot += f_normal + f_lift;
        }
    }

    float3 f_third = f_tot * (1.0 / 3.0);
    add_force_fp(ext_force_fp, i0, f_third);
    add_force_fp(ext_force_fp, i1, f_third);
    add_force_fp(ext_force_fp, i2, f_third);
}

struct PredictPC { int num_verts; float dt; float alpha; int num_effectors; };

float hash3_f32(int ix, int iy, int iz, uint seed) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(iz) * 2147483647u + seed;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return float(h & 0x00FFFFFFu) * (2.0 / 16777215.0) - 1.0;
}

float smooth_value_noise3d(float3 p, uint seed) {
    int3 ip = int3(floor(p));
    float3 f = p - float3(ip);
    float3 u = f * f * (3.0 - 2.0 * f);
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

float3 turbulence(float3 q) {
    float3 q2 = q * 2.03;
    return float3(
        smooth_value_noise3d(q, 0u) + 0.5 * smooth_value_noise3d(q2, 17u),
        smooth_value_noise3d(q, 1013904223u) + 0.5 * smooth_value_noise3d(q2, 1013904241u),
        smooth_value_noise3d(q, 2246822519u) + 0.5 * smooth_value_noise3d(q2, 2246822533u)
    );
}

inline float3 eval_spatial_effectors_acc(const device ForceEffector* effectors, float3 x, float3 v, int gid, uint g_eff_mask, int num_eff) {
    float3 acc = float3(0.0);
    bool use_explicit_mask = ((g_eff_mask & 0x80000000u) != 0u);
    if (use_explicit_mask && (g_eff_mask & 0x7FFFFFFFu) == 0u) {
        return acc;
    }
    uint legacy_g_bit = (gid < 31) ? (1u << uint(gid)) : 0x80000000u;

    for (int e = 0; e < num_eff; ++e) {
        // A local struct copy changes contraction on the noisy-wind path.
        const device ForceEffector& ef = effectors[e];
        if (ef.kind <= 0) continue;
        if (use_explicit_mask) {
            if (e >= 31 || (g_eff_mask & (1u << uint(e))) == 0u) continue;
        } else if (ef.garment_mask != 0u && (ef.garment_mask & legacy_g_bit) == 0u) {
            continue;
        }
        float3 epos = float3(ef.pos_x, ef.pos_y, ef.pos_z);
        float3 edir = float3(ef.dir_x, ef.dir_y, ef.dir_z);
        float3 r_vec = x - epos;
        float r_len = length(r_vec);
        if (ef.max_dist > 0.0 && r_len > ef.max_dist) continue;

        float atten = 1.0;
        if (ef.falloff_exp > 0.0) {
            float d_eff = max(0.0, r_len - max(0.0, ef.min_dist));
            atten = pow(1.0 + d_eff, -ef.falloff_exp);
        }
        if (atten <= 1e-6) continue;

        if (ef.kind == 1) {
            float3 w_vel = edir * (ef.strength * atten);
            if (ef.noise > 0.0) {
                float inv_sz = 1.0 / max(0.05, ef.size);
                float3 q = x * inv_sz + float3(ef.phase * 1.3, ef.phase * 0.9, ef.phase * 1.7);
                w_vel += turbulence(q) * (ef.noise * abs(ef.strength) * 0.35 * atten);
            }
            float3 v_rel = w_vel - v;
            acc += v_rel * (0.45 * length(v_rel));
        } else if (ef.kind == 2) {
            float3 r_hat = (r_len > 1e-4) ? (r_vec / r_len) : float3(0.0, 0.0, 1.0);
            float core = r_len / (r_len + 0.02);
            acc += (r_hat * (ef.strength * core) - v * ef.flow) * atten;
        } else if (ef.kind == 3) {
            float ax_proj = dot(r_vec, edir);
            float3 r_perp = r_vec - edir * ax_proj;
            float rp_len = length(r_perp);
            float r_core = max(0.04, ef.size * 0.20);
            float3 swirl = cross(edir, r_perp) / max(rp_len, r_core);
            float3 in_dir = (rp_len > 1e-4) ? (-r_perp / rp_len) : float3(0.0);
            acc += (swirl * ef.strength + in_dir * (ef.flow * abs(ef.strength))) * atten;
        } else if (ef.kind == 4) {
            float inv_sz = 1.0 / max(0.02, ef.size);
            float3 q = x * inv_sz + float3(ef.phase * 1.7, ef.phase * 1.3, ef.phase * 2.1);
            float3 turb = turbulence(q);
            acc += (turb * ef.strength - v * ef.flow) * atten;
        } else if (ef.kind == 5) {
            acc += (-r_vec * ef.strength - v * ef.flow) * atten;
        }
    }
    return acc;
}

kernel void xpbd_predict(
    const device int* garment_id [[buffer(0)]],
    const device GarmentConfig* garments [[buffer(1)]],
    const device float* inv_mass [[buffer(2)]],
    const device float* pin_weight [[buffer(3)]],
    const device float* pin_prev [[buffer(4)]],
    const device float* pin_curr [[buffer(5)]],
    device int* ext_force_fp [[buffer(6)]],
    device float* pos [[buffer(7)]],
    device float* prev_pos [[buffer(8)]],
    device float* vel [[buffer(9)]],
    device float* vel_pred [[buffer(10)]],
    device float* inv_mass_eff [[buffer(11)]],
    device float* sc_pushed [[buffer(12)]],
    const device ForceEffector* effectors [[buffer(13)]],
    const device uint* garment_eff_mask [[buffer(14)]],
    constant PredictPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int i = int(tid);
    if (i >= pc.num_verts) return;

    sc_pushed[i] = 0.0;
    int o = i * 3;
    float3 x = float3(pos[o + 0], pos[o + 1], pos[o + 2]);
    prev_pos[o + 0] = x.x; prev_pos[o + 1] = x.y; prev_pos[o + 2] = x.z;

    int gid = garment_id[i];
    GarmentConfig gp = garments[gid];
    float pw = pin_weight[i];
    float w = inv_mass[i];

    float3 f_ext = float3(
        float(ext_force_fp[o + 0]) * (1.0f / 1048576.0f),
        float(ext_force_fp[o + 1]) * (1.0f / 1048576.0f),
        float(ext_force_fp[o + 2]) * (1.0f / 1048576.0f)
    );
    ext_force_fp[o + 0] = 0; ext_force_fp[o + 1] = 0; ext_force_fp[o + 2] = 0;

    if (w <= 0.0 || (gp.hard_pin_mode != 0 && pw >= 0.999)) {
        float3 pp = float3(pin_prev[o + 0], pin_prev[o + 1], pin_prev[o + 2]);
        float3 pq = float3(pin_curr[o + 0], pin_curr[o + 1], pin_curr[o + 2]);
        float3 target = mix(pp, pq, pc.alpha);
        pos[o + 0] = target.x; pos[o + 1] = target.y; pos[o + 2] = target.z;
        float3 v_kin = (pc.dt > 1e-8) ? ((target - x) / pc.dt) : float3(0.0);
        vel[o + 0] = v_kin.x; vel[o + 1] = v_kin.y; vel[o + 2] = v_kin.z;
        vel_pred[o + 0] = v_kin.x; vel_pred[o + 1] = v_kin.y; vel_pred[o + 2] = v_kin.z;
        inv_mass_eff[i] = 0.0;
        return;
    }

    inv_mass_eff[i] = w;
    float3 v = float3(vel[o + 0], vel[o + 1], vel[o + 2]);
    v *= max(0.0, 1.0 - gp.damping * pc.dt);
    float3 g = float3(gp.gravity_x, gp.gravity_y, gp.gravity_z);
    float3 acc = g + f_ext * w;
    if (pc.num_effectors > 0) {
        acc += eval_spatial_effectors_acc(effectors, x, v, gid, garment_eff_mask[gid], pc.num_effectors);
    }
    v += acc * pc.dt;

    float sp2 = dot(v, v);
    if (gp.max_speed > 0.0 && sp2 > gp.max_speed * gp.max_speed) {
        v *= gp.max_speed * rsqrt(sp2);
    }

    vel[o + 0] = v.x; vel[o + 1] = v.y; vel[o + 2] = v.z;
    vel_pred[o + 0] = v.x; vel_pred[o + 1] = v.y; vel_pred[o + 2] = v.z;
    float3 xn = x + v * pc.dt;
    pos[o + 0] = xn.x; pos[o + 1] = xn.y; pos[o + 2] = xn.z;
}

struct UpdateVelPC { int num_verts; float dt; float inv_dt; float cloth_avg_edge; };

kernel void xpbd_update_vel(
    const device int* garment_id [[buffer(0)]],
    const device GarmentConfig* garments [[buffer(1)]],
    const device float* thick_mult [[buffer(2)]],
    const device float* fric_mult [[buffer(3)]],
    const device float* pos [[buffer(4)]],
    const device float* prev_pos [[buffer(5)]],
    const device float* vel_pred [[buffer(6)]],
    const device int* contact_active [[buffer(7)]],
    const device float* contact_point [[buffer(8)]],
    const device float* contact_normal [[buffer(9)]],
    const device float* contact_vel [[buffer(10)]],
    const device float* contact_pushed [[buffer(11)]],
    const device float* sc_normal [[buffer(12)]],
    const device float* sc_pushed [[buffer(13)]],
    device float* vel [[buffer(14)]],
    constant UpdateVelPC& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]]) {
    int i = int(tid);
    if (i >= pc.num_verts) return;

    GarmentConfig gp = garments[garment_id[i]];
    float g_mag = length(float3(gp.gravity_x, gp.gravity_y, gp.gravity_z));
    float avg_e = max(1e-5, gp.avg_edge_length);

    int o = i * 3;
    float3 x = float3(pos[o + 0], pos[o + 1], pos[o + 2]);
    float3 x_prev = float3(prev_pos[o + 0], prev_pos[o + 1], prev_pos[o + 2]);
    float3 v = (x - x_prev) * pc.inv_dt;

    float pushed = contact_pushed[i];
    float sc_p = sc_pushed[i];

    if (pushed > 0.0 || sc_p > 0.0) {
        float3 vp = float3(vel_pred[o + 0], vel_pred[o + 1], vel_pred[o + 2]);
        float margin = max(1e-6, gp.collision_margin + gp.cloth_thickness * thick_mult[i]);
        float fm = fric_mult[i];

        if (sc_p > 0.0) {
            float3 n_sc = float3(sc_normal[o + 0], sc_normal[o + 1], sc_normal[o + 2]);
            float vn = dot(v, n_sc);
            float vn_allowed = max(0.0, dot(vp, n_sc));
            if (vn > vn_allowed) {
                v -= n_sc * (vn - vn_allowed);
            }
            float eff_sc_fric = gp.self_friction * fm;
            if (eff_sc_fric > 1e-5 && vn_allowed <= 1e-4) {
                float3 v_tan = v - n_sc * dot(v, n_sc);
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
                float3 nc = float3(contact_normal[co + 0], contact_normal[co + 1], contact_normal[co + 2]);
                float3 vc = float3(contact_vel[co + 0], contact_vel[co + 1], contact_vel[co + 2]);
                float3 v_rel = v - vc;
                float3 vp_rel = vp - vc;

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
                    float3 v_tan = v_rel - nc * dot(v_rel, nc);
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
        v = float3(0.0);
    }
    vel[o + 0] = v.x; vel[o + 1] = v.y; vel[o + 2] = v.z;
}
)MSL";
