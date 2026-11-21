// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace fluid_metal {

inline constexpr char particles_msl[] = R"MSL(
kernel void fluid_clear_heads(
    constant DispatchParams& k [[buffer(0)]], device int* heads [[buffer(8)]], uint tid [[thread_position_in_grid]]
) {
    const uint count = uint(k.grid.nx * k.grid.ny * k.grid.nz);
    const uint first = 4u * tid;
    // The buffer is bound at offset zero; leave a non-multiple-of-four tail in bounds.
    if (first + 3u < count) reinterpret_cast<device int4*>(heads)[tid] = int4(-1);
    else for (uint i = first; i < count; ++i) heads[i] = -1;
}

inline int pop_free_slot(device atomic_int* free_top, const device int* free_slots) {
    int top = atomic_load_explicit(free_top, memory_order_relaxed);
    while (top > 0) {
        if (atomic_compare_exchange_weak_explicit(free_top, &top, top - 1,
                                                   memory_order_relaxed, memory_order_relaxed)) {
            return free_slots[top - 1];
        }
    }
    return -1;
}

kernel void fluid_outflow(
    constant DispatchParams& k [[buffer(0)]], device int* active [[buffer(1)]],
    device packed_float3* pos [[buffer(2)]], device packed_float3* vel [[buffer(3)]],
    device int* free_slots [[buffer(10)]], device atomic_int* free_top [[buffer(11)]],
    const device GpuXpbdFluidOutflow* outflows [[buffer(12)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p = float3(pos[i]);
    for (int o = 0; o < k.num_outflows; ++o) {
        const device GpuXpbdFluidOutflow& box = outflows[o];
        if (k.frame_index < box.frame_start || k.frame_index > box.frame_end) continue;
        const float3 u = mat3_mul(box.inv_basis, p - float3(box.center));
        if (all(abs(u) <= 1.0f)) {
            active[i] = 0;
            pos[i] = packed_float3(0.0f, 0.0f, INACTIVE_Z);
            vel[i] = packed_float3(0.0f);
            const int slot = atomic_fetch_add_explicit(free_top, 1, memory_order_relaxed);
            free_slots[slot] = i;
            return;
        }
    }
}

kernel void fluid_bin(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* positions [[buffer(4)]],
    device atomic_int* heads [[buffer(8)]], device int* links [[buffer(9)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const int3 c = cell_coord(float3(positions[i]), k.grid);
    const int cell = c.x + k.grid.nx * (c.y + k.grid.ny * c.z);
    links[i] = atomic_exchange_explicit(heads + cell, i, memory_order_relaxed);
}

kernel void fluid_inflow(
    constant DispatchParams& k [[buffer(0)]], device int* active [[buffer(1)]],
    device packed_float3* pos [[buffer(2)]], device packed_float3* vel [[buffer(3)]],
    const device atomic_int* heads [[buffer(8)]], const device int* links [[buffer(9)]],
    const device int* free_slots [[buffer(10)]], device atomic_int* free_top [[buffer(11)]],
    const device GpuXpbdFluidEmitterSample* samples [[buffer(13)]],
    const device FluidBvhNode* nodes [[buffer(14)]], const device FluidTri* tris [[buffer(15)]],
    const device FluidBodyState* bodies [[buffer(16)]], const device float* sdf_pool [[buffer(17)]],
    uint tid [[thread_position_in_grid]]
) {
    const int s = int(tid);
    if (s >= k.num_samples) return;
    const device GpuXpbdFluidEmitterSample& sample = samples[s];
    if (k.frame_index < sample.frame_start || k.frame_index > sample.frame_end) return;

    const float3 p = float3(sample.pos);
    if (any(p < WALL_CLEARANCE) || any(p > float3(k.grid.size) - WALL_CLEARANCE)) return;
    float3 n;
    float depth;
    if (bvh_deepest_contact(p, k.obs_clearance, nodes, k.num_bvh_nodes, tris, n, depth)) return;
    for (int b = 0; b < k.num_bodies; ++b) {
        const device FluidBodyState& body = bodies[b];
        float3 corr, n_out, p_surf;
        if (body_contact_at_pose(p, body, float3(body.com), float4(body.rot), sdf_pool,
                                 SPHERE_CLEARANCE, s, corr, n_out, p_surf)) return;
    }

    const float min_sep2 = 0.90f * 0.90f;
    Neighbors adjacent = neighbors(p, k.grid);
    for (int j; (j = take_neighbor(adjacent, heads, links)) >= 0;) {
        const float3 r = p - float3(pos[j]);
        if (dot(r, r) < min_sep2) return;
    }

    const int slot = pop_free_slot(free_top, free_slots);
    if (slot < 0) return;
    pos[slot] = packed_float3(p);
    vel[slot] = sample.vel;
    active[slot] = 1;
}

kernel void fluid_predict(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pos [[buffer(2)]], const device packed_float3* vel [[buffer(3)]],
    device packed_float3* pred [[buffer(4)]], device float* lambda [[buffer(6)]],
    const device FluidBvhNode* nodes [[buffer(14)]], const device FluidTri* tris [[buffer(15)]],
    device atomic_uint* status [[buffer(18)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity) return;
    lambda[i] = 0.0f;
    if (!active[i]) return;
    const float3 p0 = float3(pos[i]);
    const float3 target = p0 + (float3(vel[i]) + float3(k.gravity) * k.dt) * k.dt;
    pred[i] = packed_float3(project_obstacles_and_box(p0, target, float3(k.grid.size), k.obs_clearance,
                                                      nodes, k.num_bvh_nodes, tris, status));
}

kernel void fluid_density(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pred [[buffer(4)]], device float* lambda [[buffer(6)]],
    device float* delta [[buffer(7)]], const device atomic_int* heads [[buffer(8)]],
    const device int* links [[buffer(9)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p = float3(pred[i]);
    const float previous = lambda[i];
    float rho = 1.0f;
    float denom = 0.0f;
    float3 grad_i(0.0f);
    Neighbors adjacent = neighbors(p, k.grid);
    for (int j; (j = take_neighbor(adjacent, heads, links)) >= 0;) {
        if (i == j) continue;
        const float3 r = p - float3(pred[j]);
        const float r2 = dot(r, r);
        const float w = poly6_base(r2);
        if (w <= 0.0f) continue;
        rho += w * w * w;
        const float3 g = spiky_gradient(r, r2, i, j);
        grad_i += g;
        denom += dot(g, g);
    }
    const float c = rho * INV_REST_SUM - 1.0f;
    const float dl = (-c - k.alpha * previous) / (denom + dot(grad_i, grad_i) + k.alpha + 1e-6f);
    const float current = fmin(0.0f, previous + 0.8f * dl);
    lambda[i] = current;
    delta[i] = current - previous;
}

kernel void fluid_correct(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pred [[buffer(4)]], device packed_float3* corrected [[buffer(5)]],
    const device float* delta [[buffer(7)]], const device atomic_int* heads [[buffer(8)]],
    const device int* links [[buffer(9)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], device FluidBodyState* bodies [[buffer(16)]],
    const device float* sdf_pool [[buffer(17)]], device atomic_uint* status [[buffer(18)]],
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const int i = int(tid);
    const bool live = i < k.capacity && active[i] != 0;
    float3 q(0.0f);
    if (live) {
        const float3 p = float3(pred[i]);
        const float delta_i = delta[i];
        float3 dx(0.0f);
        Neighbors adjacent = neighbors(p, k.grid);
        for (int j; (j = take_neighbor(adjacent, heads, links)) >= 0;) {
            if (i == j) continue;
            const float3 r = p - float3(pred[j]);
            const float r2 = dot(r, r);
            if (r2 >= SUPPORT_R2) continue;

            const float dl = delta_i + delta[j];
            if (dl != 0.0f) dx += spiky_gradient(r, r2, i, j) * dl;
            if (k.pair_sep > 0.0f && r2 < PAIR_SEP_CUTOFF * PAIR_SEP_CUTOFF) {
                if (r2 > 1e-10f) {
                    const float inv_r = rsqrt(r2);
                    const float dist = r2 * inv_r;
                    dx += r * (0.5f * k.pair_sep * (PAIR_SEP_CUTOFF - dist) * inv_r);
                } else {
                    const float3 g0 = spiky_gradient(r, r2, i, j);
                    dx -= g0 * (0.5f * k.pair_sep * PAIR_SEP_CUTOFF / SPIKY_GRAD_SCALE);
                }
            }
        }

        constexpr float limit = 0.35f;
        const float len2 = dot(dx, dx);
        if (len2 > limit * limit) dx *= limit * rsqrt(len2);
        q = project_obstacles_and_box(p, p + dx, float3(k.grid.size), k.obs_clearance,
                                      nodes, k.num_bvh_nodes, tris, status);
        corrected[i] = packed_float3(q);
    }

    // Each body is already a uniform key. Padded/inactive/miss lanes never load
    // particle data here, but participate with explicit zeroes in every sum.
    for (int b = 0; b < k.num_bodies; ++b) {
        device FluidBodyState& body = bodies[b];
        float penetration = 0.0f;
        float J[6] = {};
        bool hit = false;
        if (live) {
            float3 contact, n, surf;
            const float3 com = float3(body.pred_com);
            hit = body_contact_at_pose(q, body, com, float4(body.pred_rot), sdf_pool,
                                       SPHERE_CLEARANCE, i, contact, n, surf);
            if (hit) {
                penetration = length(contact);
                const float3 rn = cross(surf - com, n);
                J[0] = n.x; J[1] = n.y; J[2] = n.z;
                J[3] = rn.x; J[4] = rn.y; J[5] = rn.z;
            }
        }
        const int count = simd_sum(int(hit));
        if (count == 0) continue;
        for (int r = 0; r < 6; ++r) {
            // Accumulate +J^T c here. The serial Cholesky solve negates it.
            const float rhs = simd_sum(penetration * J[r]);
            if (lane == 0) atomic_fetch_add_explicit(&body.g_rhs[r], rhs, memory_order_relaxed);
            for (int c = r; c < 6; ++c) {
                const float a_rc = simd_sum(J[r] * J[c]);
                if (lane == 0) {
                    atomic_fetch_add_explicit(&body.A_mat[sym6_index(r, c)], a_rc, memory_order_relaxed);
                }
            }
        }
        if (lane == 0) atomic_fetch_add_explicit(&body.contacts, count, memory_order_relaxed);
    }
}

kernel void fluid_commit(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    device packed_float3* pos [[buffer(2)]], device packed_float3* vel [[buffer(3)]],
    const device packed_float3* final_pos [[buffer(4)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p = float3(final_pos[i]);
    float3 v = wall_velocity((p - float3(pos[i])) * k.inv_dt, p, float3(k.grid.size));
    float3 n_obs;
    float depth;
    if (bvh_deepest_contact(p, k.obs_clearance + 0.03f, nodes, k.num_bvh_nodes, tris, n_obs, depth)) {
        const float vn = dot(v, n_obs);
        if (vn < 0.0f) v -= n_obs * vn;
        if (k.obs_friction > 0.0f) {
            const float3 vn_vec = n_obs * dot(v, n_obs);
            const float3 vt = v - vn_vec;
            v = vn_vec + vt * fmax(0.0f, 1.0f - k.obs_friction);
        }
    }
    vel[i] = packed_float3(v);
    pos[i] = packed_float3(p);
}

kernel void fluid_vorticity(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pos [[buffer(2)]], const device packed_float3* vel [[buffer(3)]],
    const device atomic_int* heads [[buffer(8)]], const device int* links [[buffer(9)]],
    device packed_float3* omega [[buffer(19)]], uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity) return;
    if (!active[i]) {
        omega[i] = packed_float3(0.0f);
        return;
    }
    const float3 p = float3(pos[i]), v = float3(vel[i]);
    float3 curl(0.0f);
    Neighbors adjacent = neighbors(p, k.grid);
    for (int j; (j = take_neighbor(adjacent, heads, links)) >= 0;) {
        if (i == j) continue;
        const float3 r = p - float3(pos[j]);
        const float r2 = dot(r, r);
        if (r2 >= SUPPORT_R2) continue;
        const float3 g = spiky_gradient(r, r2, i, j);
        curl += cross(g, float3(vel[j]) - v);
    }
    omega[i] = packed_float3(curl);
}

kernel void fluid_velocity_post(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* pos [[buffer(2)]], const device packed_float3* vel [[buffer(3)]],
    const device atomic_int* heads [[buffer(8)]], const device int* links [[buffer(9)]],
    const device FluidBvhNode* nodes [[buffer(14)]], const device FluidTri* tris [[buffer(15)]],
    const device packed_float3* omega [[buffer(19)]], device packed_float3* out_vel [[buffer(20)]],
    uint tid [[thread_position_in_grid]]
) {
    const int i = int(tid);
    if (i >= k.capacity || !active[i]) return;
    const float3 p = float3(pos[i]), v = float3(vel[i]);
    const bool use_vorticity = k.vort_eps_dt > 0.0f;
    const float3 omega_i = use_vorticity ? float3(omega[i]) : float3(0.0f);
    const float w_self = length(omega_i);
    float3 xsph_sum(0.0f), eta(0.0f);
    float xsph_total = 1.0f;
    int nb_count = 0;
    float max_nb_speed2 = dot(v, v);

    Neighbors adjacent = neighbors(p, k.grid);
    for (int j; (j = take_neighbor(adjacent, heads, links)) >= 0;) {
        if (i == j) continue;
        const float3 r = p - float3(pos[j]);
        const float r2 = dot(r, r);
        const float base = poly6_base(r2);
        if (base <= 0.0f) continue;
        ++nb_count;
        const float3 vj = float3(vel[j]);
        max_nb_speed2 = fmax(max_nb_speed2, dot(vj, vj));
        if (k.xsph_blend > 0.0f) {
            const float w = base * base * base;
            xsph_total += w;
            xsph_sum += (vj - v) * w;
        }
        if (use_vorticity) {
            const float dw = length(float3(omega[j])) - w_self;
            eta += spiky_gradient(r, r2, i, j) * dw;
        }
    }

    float3 v_next = v;
    if (k.xsph_blend > 0.0f) v_next += xsph_sum * (k.xsph_blend / xsph_total);
    if (use_vorticity && nb_count >= 8) {
        const float eta_len2 = dot(eta, eta);
        if (eta_len2 > 1e-8f) {
            const float3 N = eta * rsqrt(eta_len2);
            float3 dv_vort = cross(N, omega_i) * k.vort_eps_dt;
            const float cap = 0.25f * sqrt(max_nb_speed2);
            const float dv2 = dot(dv_vort, dv_vort);
            if (dv2 > cap * cap && dv2 > 1e-12f) dv_vort *= cap * rsqrt(dv2);
            v_next += dv_vort;
        }
    }

    v_next = wall_velocity(v_next, p, float3(k.grid.size));
    float3 n_obs;
    float depth;
    if (bvh_deepest_contact(p, k.obs_clearance + 0.03f, nodes, k.num_bvh_nodes, tris, n_obs, depth)) {
        const float vn = dot(v_next, n_obs);
        if (vn < 0.0f) v_next -= n_obs * vn;
    }
    out_vel[i] = packed_float3(v_next);
}
)MSL";

} // namespace fluid_metal
