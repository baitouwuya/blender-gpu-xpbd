// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace fluid_metal {

inline constexpr char bodies_msl[] = R"MSL(
inline void apply_rigid_point_constraint(device FluidBodyState& body, float3 r_world, float3 n, float pen) {
    if (pen <= 0.0f) return;
    const float4 rot = float4(body.pred_rot);
    const float3 rn = cross(r_world, n);
    const float3 Iinv_rn = world_inertia_mul(rot, body.inv_inertia_body, rn);
    const float w = body.inv_mass + fmax(0.0f, dot(rn, Iinv_rn));
    if (w <= 1e-12f) return;
    const float j = (0.85f * pen) / w;
    body.pred_com = packed_float3(float3(body.pred_com) + n * (j * body.inv_mass));
    float3 dtheta = Iinv_rn * j;
    const float dt2 = dot(dtheta, dtheta);
    if (dt2 > 0.25f * 0.25f) dtheta *= 0.25f * rsqrt(dt2);
    body.pred_rot = packed_float4(quat_integrate(rot, dtheta));
}

inline void project_single_body_environment(
    device FluidBodyState& body, FluidGrid grid, const device FluidBvhNode* nodes, int num_nodes,
    const device FluidTri* tris, device atomic_uint* status
) {
    if (!all(isfinite(float3(body.pred_com))) || !all(isfinite(float4(body.pred_rot)))) {
        flag_nonfinite(status);
        return;
    }
    const float3 size = float3(grid.size);
    if (body.shape_type == FLUID_BODY_SPHERE) {
        float3 p = box_project(float3(body.pred_com), size, status, body.radius);
        for (int gs = 0; gs < 3; ++gs) {
            float3 n;
            float depth;
            if (!bvh_deepest_contact(p, body.radius, nodes, num_nodes, tris, n, depth)) break;
            p = box_project(p + n * depth, size, status, body.radius);
        }
        body.pred_com = packed_float3(p);
        return;
    }

    constexpr float m = 0.05f;
    for (int pass = 0; pass < 3; ++pass) {
        for (int h = 0; h < body.hull_count; ++h) {
            const float3 local_pt = float3(body.hull_local[h]);
            const float3 r = quat_rotate(float4(body.pred_rot), local_pt);
            const float3 p = float3(body.pred_com) + r;
            if (p.x < m) apply_rigid_point_constraint(body, r, float3(1.0f, 0.0f, 0.0f), m - p.x);
            if (p.x > size.x - m) apply_rigid_point_constraint(body, r, float3(-1.0f, 0.0f, 0.0f), p.x - (size.x - m));
            if (p.y < m) apply_rigid_point_constraint(body, r, float3(0.0f, 1.0f, 0.0f), m - p.y);
            if (p.y > size.y - m) apply_rigid_point_constraint(body, r, float3(0.0f, -1.0f, 0.0f), p.y - (size.y - m));
            if (p.z < m) apply_rigid_point_constraint(body, r, float3(0.0f, 0.0f, 1.0f), m - p.z);
            if (p.z > size.z - m) apply_rigid_point_constraint(body, r, float3(0.0f, 0.0f, -1.0f), p.z - (size.z - m));

            if (num_nodes > 0) {
                const float3 r2 = quat_rotate(float4(body.pred_rot), local_pt);
                const float3 p2 = float3(body.pred_com) + r2;
                float3 n;
                float depth;
                if (bvh_deepest_contact(p2, 0.30f, nodes, num_nodes, tris, n, depth)) {
                    apply_rigid_point_constraint(body, r2, n, depth);
                }
            }
        }
    }
}

inline void resolve_body_pairs(device FluidBodyState* bodies, int num_bodies, const device float* sdf_pool) {
    for (int a = 0; a < num_bodies; ++a) {
        for (int b = a + 1; b < num_bodies; ++b) {
            device FluidBodyState& ba = bodies[a];
            device FluidBodyState& bb = bodies[b];
            const float3 dab = float3(bb.pred_com) - float3(ba.pred_com);
            const float d2 = dot(dab, dab);
            const float r_sum = ba.bound_radius + bb.bound_radius + 0.1f;
            if (d2 >= r_sum * r_sum) continue;

            if (ba.shape_type == FLUID_BODY_SPHERE && bb.shape_type == FLUID_BODY_SPHERE) {
                const float min_d = ba.radius + bb.radius;
                if (d2 < min_d * min_d) {
                    const float dist = d2 > 1e-10f ? sqrt(d2) : 0.0f;
                    const float3 n = dist > 1e-5f ? dab * (1.0f / dist) : float3(0.0f, 0.0f, 1.0f);
                    const float w_tot = ba.inv_mass + bb.inv_mass;
                    if (w_tot > 1e-12f) {
                        const float j = (min_d - dist) / w_tot;
                        ba.pred_com = packed_float3(float3(ba.pred_com) - n * (j * ba.inv_mass));
                        bb.pred_com = packed_float3(float3(bb.pred_com) + n * (j * bb.inv_mass));
                    }
                }
                continue;
            }

            // Sample hull points of A against B, then of B against A.
            for (int dir = 0; dir < 2; ++dir) {
                device FluidBodyState& src = bodies[dir == 0 ? a : b];
                device FluidBodyState& dst = bodies[dir == 0 ? b : a];
                const bool sphere = src.shape_type == FLUID_BODY_SPHERE;
                const int count = sphere ? 1 : src.hull_count;
                const float clearance = sphere ? src.radius : 0.08f;
                for (int h = 0; h < count; ++h) {
                    const float4 src_rot = float4(src.pred_rot), dst_rot = float4(dst.pred_rot);
                    const float3 src_com = float3(src.pred_com), dst_com = float3(dst.pred_com);
                    const float3 r_src = sphere ? float3(0.0f) : quat_rotate(src_rot, float3(src.hull_local[h]));
                    const float3 p = src_com + r_src;
                    float3 corr, n, surf;
                    if (!body_contact_at_pose(p, dst, dst_com, dst_rot, sdf_pool, clearance, h, corr, n, surf)) continue;
                    const float pen = length(corr);
                    if (pen <= 1e-5f) continue;
                    const float3 rn_s = cross(r_src, n), rn_d = cross(surf - dst_com, n);
                    const float3 I_rn_s = world_inertia_mul(src_rot, src.inv_inertia_body, rn_s);
                    const float3 I_rn_d = world_inertia_mul(dst_rot, dst.inv_inertia_body, rn_d);
                    const float w_s = src.inv_mass + fmax(0.0f, dot(rn_s, I_rn_s));
                    const float w_d = dst.inv_mass + fmax(0.0f, dot(rn_d, I_rn_d));
                    if (w_s + w_d <= 1e-12f) continue;
                    const float j = (0.7f * pen) / (w_s + w_d);
                    src.pred_com = packed_float3(src_com + n * (j * src.inv_mass));
                    dst.pred_com = packed_float3(dst_com - n * (j * dst.inv_mass));
                    src.pred_rot = packed_float4(quat_integrate(src_rot, I_rn_s * j));
                    dst.pred_rot = packed_float4(quat_integrate(dst_rot, I_rn_d * (-j)));
                }
            }
        }
    }
}

inline void clear_body_contact_accumulators(device FluidBodyState& body) {
    for (int r = 0; r < 6; ++r) atomic_store_explicit(&body.g_rhs[r], 0.0f, memory_order_relaxed);
    for (int k = 0; k < 21; ++k) atomic_store_explicit(&body.A_mat[k], 0.0f, memory_order_relaxed);
    atomic_store_explicit(&body.contacts, 0, memory_order_relaxed);
}

inline void clear_atomic_vec3(device FluidAtomicVec3& v) {
    atomic_store_explicit(&v.x, 0.0f, memory_order_relaxed);
    atomic_store_explicit(&v.y, 0.0f, memory_order_relaxed);
    atomic_store_explicit(&v.z, 0.0f, memory_order_relaxed);
}

inline void clear_body_drag_accumulators(device FluidBodyState& body) {
    clear_atomic_vec3(body.dv_linear_sum);
    clear_atomic_vec3(body.dv_angular_sum);
    atomic_store_explicit(&body.weight_sum, 0.0f, memory_order_relaxed);
}

// These serial passes keep the body and pair update order of CUDA's <<<1,1>>>.
kernel void fluid_body_predict(
    constant DispatchParams& k [[buffer(0)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], device FluidBodyState* bodies [[buffer(16)]],
    const device float* sdf_pool [[buffer(17)]], device atomic_uint* status [[buffer(18)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        body.pred_com = packed_float3(float3(body.com) + (float3(body.vel) + float3(k.gravity) * k.dt) * k.dt);
        // Torque-free midpoint integration preserves world angular momentum.
        const float4 rot = float4(body.rot);
        const float3 omega = float3(body.omega);
        const float3 L_world = world_inertia_mul(rot, body.inertia_body, omega);
        const float4 q_mid = quat_integrate(rot, omega * (0.5f * k.dt));
        const float3 omega_mid = world_inertia_mul(q_mid, body.inv_inertia_body, L_world);
        body.pred_rot = packed_float4(quat_integrate(rot, omega_mid * k.dt));
        project_single_body_environment(body, k.grid, nodes, k.num_bvh_nodes, tris, status);
        body.delta_lin = packed_float3(0.0f);
        body.delta_ang = packed_float3(0.0f);
        clear_body_drag_accumulators(body);
        body.contact_scale = 0.0f;
        clear_body_contact_accumulators(body);
    }
    if (k.num_bodies > 1) resolve_body_pairs(bodies, k.num_bodies, sdf_pool);
}

kernel void fluid_body_solve(
    constant DispatchParams& k [[buffer(0)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], device FluidBodyState* bodies [[buffer(16)]],
    const device float* sdf_pool [[buffer(17)]], device atomic_uint* status [[buffer(18)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        body.contact_com = body.pred_com;
        body.contact_rot = body.pred_rot;
        body.delta_lin = packed_float3(0.0f);
        body.delta_ang = packed_float3(0.0f);

        if (atomic_load_explicit(&body.contacts, memory_order_relaxed) > 0) {
            // (M_b + J^T J) dq_b = -J^T c, with the upper triangle packed by row.
            float S[6][6];
            for (int r = 0; r < 6; ++r) {
                for (int c = r; c < 6; ++c) {
                    const float a_rc = atomic_load_explicit(&body.A_mat[sym6_index(r, c)], memory_order_relaxed);
                    S[r][c] = a_rc;
                    S[c][r] = a_rc;
                }
            }
            const float mass = 1.0f / fmax(body.inv_mass, 1e-12f);
            S[0][0] += mass;
            S[1][1] += mass;
            S[2][2] += mass;

            const float4 rot = float4(body.contact_rot);
            const float3 c0 = world_inertia_mul(rot, body.inertia_body, float3(1.0f, 0.0f, 0.0f));
            const float3 c1 = world_inertia_mul(rot, body.inertia_body, float3(0.0f, 1.0f, 0.0f));
            const float3 c2 = world_inertia_mul(rot, body.inertia_body, float3(0.0f, 0.0f, 1.0f));
            const float Iw[3][3] = {{c0.x, c1.x, c2.x}, {c0.y, c1.y, c2.y}, {c0.z, c1.z, c2.z}};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) S[3 + r][3 + c] += 0.5f * (Iw[r][c] + Iw[c][r]);
            }

            float L[6][6];
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c <= r; ++c) {
                    float sum = S[r][c];
                    for (int j = 0; j < c; ++j) sum -= L[r][j] * L[c][j];
                    L[r][c] = r == c ? sqrt(fmax(sum, 1e-10f)) : sum / L[c][c];
                }
            }
            float y[6], dq[6];
            for (int r = 0; r < 6; ++r) {
                float sum = -atomic_load_explicit(&body.g_rhs[r], memory_order_relaxed);
                for (int j = 0; j < r; ++j) sum -= L[r][j] * y[j];
                y[r] = sum / L[r][r];
            }
            for (int r = 5; r >= 0; --r) {
                float sum = y[r];
                for (int j = r + 1; j < 6; ++j) sum -= L[j][r] * dq[j];
                dq[r] = sum / L[r][r];
            }

            float3 dlin(dq[0], dq[1], dq[2]), dang(dq[3], dq[4], dq[5]);
            const float ang2 = dot(dang, dang);
            if (ang2 > 0.35f * 0.35f) {
                const float scale = 0.35f * rsqrt(ang2);
                dlin *= scale;
                dang *= scale;
            }
            body.delta_lin = packed_float3(dlin);
            body.delta_ang = packed_float3(dang);
            body.pred_com = packed_float3(float3(body.contact_com) + dlin);
            body.pred_rot = packed_float4(quat_integrate(rot, dang));
        }
        project_single_body_environment(body, k.grid, nodes, k.num_bvh_nodes, tris, status);
        clear_body_contact_accumulators(body);
    }
    if (k.num_bodies > 1) {
        resolve_body_pairs(bodies, k.num_bodies, sdf_pool);
        for (int b = 0; b < k.num_bodies; ++b) {
            project_single_body_environment(bodies[b], k.grid, nodes, k.num_bvh_nodes, tris, status);
        }
    }
}

kernel void fluid_body_project(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    device packed_float3* corrected [[buffer(5)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], const device FluidBodyState* bodies [[buffer(16)]],
    const device float* sdf_pool [[buffer(17)]], device atomic_uint* status [[buffer(18)]],
    uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p_start = float3(corrected[i]);
    float3 dp_sum(0.0f);
    bool touched = false;

    // Evaluate matched impulses at the frozen pre-solve particle and body poses.
    for (int b = 0; b < k.num_bodies; ++b) {
        const device FluidBodyState& body = bodies[b];
        const float3 com = float3(body.contact_com);
        float3 corr, n, surf;
        if (body_contact_at_pose(p_start, body, com, float4(body.contact_rot), sdf_pool,
                                 SPHERE_CLEARANCE, i, corr, n, surf)) {
            const float j_dq = dot(n, float3(body.delta_lin)) + dot(cross(surf - com, n), float3(body.delta_ang));
            dp_sum += n * fmax(0.0f, length(corr) + j_dq);
            touched = true;
        }
    }

    // Enforce non-penetration against the final (potentially clamped) body poses.
    float3 p = p_start + dp_sum;
    for (int b = 0; b < k.num_bodies; ++b) {
        const device FluidBodyState& body = bodies[b];
        float3 corr, n, surf;
        if (body_contact_at_pose(p, body, float3(body.pred_com), float4(body.pred_rot), sdf_pool,
                                 SPHERE_CLEARANCE, i, corr, n, surf)) {
            p += corr;
            touched = true;
        }
    }
    if (touched) {
        corrected[i] = packed_float3(project_obstacles_and_box(p_start, p, float3(k.grid.size), k.obs_clearance,
                                                               nodes, k.num_bvh_nodes, tris, status));
    }
}

kernel void fluid_body_commit(
    constant DispatchParams& k [[buffer(0)]], device FluidBodyState* bodies [[buffer(16)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        const float3 p = float3(body.pred_com);
        float3 v = (p - float3(body.com)) * k.inv_dt;
        if (body.shape_type == FLUID_BODY_SPHERE) v = wall_velocity(v, p, float3(k.grid.size), body.radius);
        body.vel = packed_float3(v);
        float3 w = quat_angular_velocity(float4(body.pred_rot), float4(body.rot), k.inv_dt);
        const float w2 = dot(w, w);
        const float max_w = 0.8f * k.inv_dt;
        if (w2 > max_w * max_w) w *= max_w * rsqrt(w2);
        body.omega = packed_float3(w);
        body.com = body.pred_com;
        body.rot = body.pred_rot;
        clear_body_drag_accumulators(body);
        atomic_store_explicit(&body.contacts, 0, memory_order_relaxed);
    }
}

inline void add_atomic_vec3(device FluidAtomicVec3& accum, float3 v) {
    atomic_fetch_add_explicit(&accum.x, v.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&accum.y, v.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&accum.z, v.z, memory_order_relaxed);
}

inline float3 load_atomic_vec3(const device FluidAtomicVec3& accum) {
    return float3(atomic_load_explicit(&accum.x, memory_order_relaxed),
                  atomic_load_explicit(&accum.y, memory_order_relaxed),
                  atomic_load_explicit(&accum.z, memory_order_relaxed));
}

kernel void fluid_body_drag_gather(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pos [[buffer(2)]], const device packed_float3* vel [[buffer(3)]],
    device FluidBodyState* bodies [[buffer(16)]], const device float* sdf_pool [[buffer(17)]],
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const int i = int(tid);
    const bool live = i < k.capacity && active[i] != 0;
    const float3 p = live ? float3(pos[i]) : float3(0.0f);
    const float3 vp = live ? float3(vel[i]) : float3(0.0f);
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        float3 j_visc(0.0f), tau(0.0f);
        float w_bi = 0.0f;
        bool hit = false;
        if (live && body.friction > 0.0f) {
            const float3 com = float3(body.com);
            const float4 rot = float4(body.rot);
            float3 corr, n, surf;
            if (body_contact_at_pose(p, body, com, rot, sdf_pool, DRAG_BAND, i, corr, n, surf)) {
                // Use the particle-center lever arm on both sides of drag.
                const float3 r_b = p - com;
                const float3 v_tan = tangential_velocity(vp, float3(body.vel), float3(body.omega), r_b, n);
                const float vt2 = dot(v_tan, v_tan);
                if (!(vt2 <= 1e-12f)) {
                    const float3 t_hat = v_tan * rsqrt(vt2);
                    j_visc = v_tan * body.friction;
                    const float3 rt = cross(r_b, t_hat);
                    const float3 Iinv_rt = world_inertia_mul(rot, body.inv_inertia_body, rt);
                    w_bi = body.inv_mass + fmax(0.0f, dot(rt, Iinv_rt));
                    tau = cross(r_b, j_visc);
                    hit = true;
                }
            }
        }
        const int count = simd_sum(int(hit));
        if (count == 0) continue;
        const float3 impulse(simd_sum(j_visc.x), simd_sum(j_visc.y), simd_sum(j_visc.z));
        const float3 torque(simd_sum(tau.x), simd_sum(tau.y), simd_sum(tau.z));
        const float weight = simd_sum(w_bi);
        if (lane == 0) {
            add_atomic_vec3(body.dv_linear_sum, impulse);
            add_atomic_vec3(body.dv_angular_sum, torque);
            atomic_fetch_add_explicit(&body.weight_sum, weight, memory_order_relaxed);
            atomic_fetch_add_explicit(&body.contacts, count, memory_order_relaxed);
        }
    }
}

kernel void fluid_body_drag_apply_bodies(
    constant DispatchParams& k [[buffer(0)]], device FluidBodyState* bodies [[buffer(16)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        body.contact_com = body.vel;
        body.contact_rot = packed_float4(float4(float3(body.omega), 0.0f));
        const int contacts = atomic_load_explicit(&body.contacts, memory_order_relaxed);
        body.contact_scale = (contacts > 0) ? (1.0f / (1.0f + atomic_load_explicit(&body.weight_sum, memory_order_relaxed))) : 0.0f;
        if (contacts > 0 && body.friction > 0.0f) {
            const float3 lin = load_atomic_vec3(body.dv_linear_sum);
            const float3 ang = load_atomic_vec3(body.dv_angular_sum);
            body.vel = packed_float3(float3(body.vel) + lin * (body.contact_scale * body.inv_mass));
            const float3 dw = world_inertia_mul(float4(body.rot), body.inv_inertia_body, ang) * body.contact_scale;
            body.omega = packed_float3(float3(body.omega) + dw);
        }
    }
}

kernel void fluid_body_drag_apply_particles(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pos [[buffer(2)]], device packed_float3* vel [[buffer(3)]],
    const device FluidBodyState* bodies [[buffer(16)]], const device float* sdf_pool [[buffer(17)]],
    uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p = float3(pos[i]), vp0 = float3(vel[i]);
    float3 vp = vp0;
    bool changed = false;
    for (int b = 0; b < k.num_bodies; ++b) {
        const device FluidBodyState& body = bodies[b];
        if (body.friction <= 0.0f || atomic_load_explicit(&body.contacts, memory_order_relaxed) <= 0) continue;
        const float3 com = float3(body.com);
        float3 corr, n, surf;
        if (!body_contact_at_pose(p, body, com, float4(body.rot), sdf_pool, DRAG_BAND, i, corr, n, surf)) continue;
        const float3 v_tan = tangential_velocity(vp0, float3(body.contact_com), float4(body.contact_rot).xyz, p - com, n);
        if (dot(v_tan, v_tan) <= 1e-12f) continue;
        vp -= v_tan * (body.friction * body.contact_scale);
        changed = true;
    }
    if (changed) vel[i] = packed_float3(wall_velocity(vp, p, float3(k.grid.size)));
}
)MSL";

} // namespace fluid_metal
