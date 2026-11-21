// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace fluid_metal {

inline constexpr char particles_msl[] = R"MSL(
constant uint SCAN_THREADS = 256u;
constant uint SCAN_TILE = 4u * SCAN_THREADS;

kernel void fluid_clear_counts(
    constant DispatchParams& k [[buffer(0)]], device uint* counts [[buffer(8)]], uint tid [[thread_position_in_grid]]
) {
    const uint count = grid_cells(k.grid);
    const uint first = 4u * tid;
    if (first + 3u < count) reinterpret_cast<device uint4*>(counts)[tid] = uint4(0);
    else for (uint i = first; i < count; ++i) counts[i] = 0;
}

inline uint4 load_counts(const device uint* counts, uint count, uint tid) {
    const uint first = 4u * tid;
    if (first + 3u < count) return reinterpret_cast<const device uint4*>(counts)[tid];
    uint4 tail(0);
    for (uint i = first; i < count; ++i) tail[i - first] = counts[i];
    return tail;
}

inline uint scan_exclusive(uint v, uint sg, uint lane, threadgroup uint* sums) {
    const uint prefix = simd_prefix_exclusive_sum(v);
    const uint total = simd_sum(v);
    if (lane == 0) sums[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint t = lane < 8u ? sums[lane] : 0u;
        const uint base = simd_prefix_exclusive_sum(t);
        if (lane < 8u) sums[lane] = base;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sums[sg] + prefix;
}

kernel void fluid_scan_block_totals(
    constant DispatchParams& k [[buffer(0)]], const device uint* counts [[buffer(8)]],
    device uint* offsets [[buffer(25)]], uint tid [[thread_position_in_grid]],
    uint block [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sums[8];
    const uint4 v = load_counts(counts, grid_cells(k.grid), tid);
    const uint total = simd_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) sums[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint sum = simd_sum(lane < 8u ? sums[lane] : 0u);
        if (lane == 0) offsets[block] = sum;
    }
}

// At the 4,194,304-cell limit this level has 4096 totals: 16 per lane.
kernel void fluid_scan_block_offsets(
    constant DispatchParams& k [[buffer(0)]], device uint* starts [[buffer(21)]],
    device uint* offsets [[buffer(25)]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sums[8];
    const uint count = grid_cells(k.grid);
    const uint blocks = (count + SCAN_TILE - 1u) / SCAN_TILE;
    const uint span = (blocks + SCAN_THREADS - 1u) / SCAN_THREADS;
    const uint first = tid * span, end = min(first + span, blocks);
    uint total = 0;
    for (uint i = first; i < end; ++i) total += offsets[i];
    uint base = scan_exclusive(total, sg, lane, sums);
    if (tid == SCAN_THREADS - 1u) starts[count] = base + total;
    for (uint i = first; i < end; ++i) {
        const uint v = offsets[i];
        offsets[i] = base;
        base += v;
    }
}

kernel void fluid_scan_cells(
    constant DispatchParams& k [[buffer(0)]], const device uint* counts [[buffer(8)]],
    device uint* starts [[buffer(21)]], const device uint* offsets [[buffer(25)]],
    uint tid [[thread_position_in_grid]], uint block [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sums[8];
    const uint count = grid_cells(k.grid);
    const uint4 v = load_counts(counts, count, tid);
    const uint total = v.x + v.y + v.z + v.w;
    uint base = scan_exclusive(total, sg, lane, sums);
    if (count > SCAN_TILE) base += offsets[block];
    else if (tid == SCAN_THREADS - 1u) starts[count] = base + total;
    const uint4 prefix = base + uint4(0, v.x, v.x + v.y, total - v.w);
    const uint first = 4u * tid;
    if (first + 3u < count) reinterpret_cast<device uint4*>(starts)[tid] = prefix;
    else for (uint i = first; i < count; ++i) starts[i] = prefix[i - first];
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
    device atomic_uint* counts [[buffer(8)]], device uint2* slot_bin [[buffer(9)]], uint tid [[thread_position_in_grid]]
) {
    if (tid >= uint(k.capacity) || !active[tid]) return;
    const int3 c = cell_coord(float3(positions[tid]), k.grid);
    const uint cell = uint(c.x + k.grid.nx * (c.y + k.grid.ny * c.z));
    const uint rank = atomic_fetch_add_explicit(counts + cell, 1u, memory_order_relaxed);
    slot_bin[tid] = uint2(cell, rank);
}

kernel void fluid_scatter_sorted(
    constant DispatchParams& k [[buffer(0)]], const device int* active [[buffer(1)]],
    const device packed_float3* positions [[buffer(4)]], const device uint2* slot_bin [[buffer(9)]],
    const device uint* starts [[buffer(21)]], device uint* slots [[buffer(22)]],
    device float4* sorted_pos [[buffer(23)]], uint tid [[thread_position_in_grid]]
) {
    if (tid >= uint(k.capacity) || !active[tid]) return;
    const uint2 bin = slot_bin[tid];
    // Reverse insertion ranks reproduce head-insertion order for a given
    // atomic ordering, without capping how many particles get a sorted slot.
    const uint dst = starts[bin.x + 1u] - 1u - bin.y;
    slots[dst] = tid;
    sorted_pos[dst] = float4(float3(positions[tid]), 0.0f);
}

kernel void fluid_gather_sorted_vel(
    constant DispatchParams& k [[buffer(0)]], const device packed_float3* vel [[buffer(3)]],
    const device uint* starts [[buffer(21)]], const device uint* slots [[buffer(22)]],
    device float4* sorted_vel [[buffer(24)]], uint tid [[thread_position_in_grid]]
) {
    if (tid < starts[grid_cells(k.grid)]) sorted_vel[tid] = float4(float3(vel[slots[tid]]), 0.0f);
}

kernel void fluid_inflow(
    constant DispatchParams& k [[buffer(0)]], device int* active [[buffer(1)]],
    device packed_float3* pos [[buffer(2)]], device packed_float3* vel [[buffer(3)]],
    const device int* free_slots [[buffer(10)]], device atomic_int* free_top [[buffer(11)]],
    const device GpuXpbdFluidEmitterSample* samples [[buffer(13)]],
    const device FluidBvhNode* nodes [[buffer(14)]], const device FluidTri* tris [[buffer(15)]],
    const device FluidBodyState* bodies [[buffer(16)]], const device float* sdf_pool [[buffer(17)]],
    const device uint* starts [[buffer(21)]], const device float4* sorted_pos [[buffer(23)]],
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
    // The sorted snapshot contains only slots active before this inflow.
    for (NeighborRanges n = neighbors(p, k.grid); n.z <= n.z1;) {
        const uint2 range = take_range(n, starts);
        for (uint j = range.x; j < range.y; ++j) {
            const float3 r = p - sorted_pos[j].xyz;
            if (dot(r, r) < min_sep2) return;
        }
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
    constant DispatchParams& k [[buffer(0)]], device float* lambda [[buffer(6)]],
    device float4* pos_delta [[buffer(7)]], const device uint* starts [[buffer(21)]],
    const device uint* slots [[buffer(22)]], const device float4* sorted_pos [[buffer(23)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= starts[grid_cells(k.grid)]) return;
    const int i = int(slots[tid]);
    const float3 p = sorted_pos[tid].xyz;
    const float previous = lambda[i];
    float rho = 1.0f;
    float denom = 0.0f;
    float3 grad_i(0.0f);
    for (NeighborRanges n = neighbors(p, k.grid); n.z <= n.z1;) {
        const uint2 range = take_range(n, starts);
        for (uint j = range.x; j < range.y; ++j) {
            if (tid == j) continue;
            const float3 r = p - sorted_pos[j].xyz;
            const float r2 = dot(r, r);
            const float w = poly6_base(r2);
            if (w <= 0.0f) continue;
            rho += w * w * w;
            const float3 g = spiky_gradient(r, r2, i, j, slots);
            grad_i += g;
            denom += dot(g, g);
        }
    }
    const float c = rho * INV_REST_SUM - 1.0f;
    const float dl = (-c - k.alpha * previous) / (denom + dot(grad_i, grad_i) + k.alpha + 1e-6f);
    const float current = fmin(0.0f, previous + 0.8f * dl);
    lambda[i] = current;
    // Do not write the same float4 array that neighbors are reading.
    pos_delta[tid] = float4(p, current - previous);
}

kernel void fluid_correct(
    constant DispatchParams& k [[buffer(0)]], device packed_float3* corrected [[buffer(5)]],
    const device float4* pos_delta [[buffer(7)]], const device FluidBvhNode* nodes [[buffer(14)]],
    const device FluidTri* tris [[buffer(15)]], device FluidBodyState* bodies [[buffer(16)]],
    const device float* sdf_pool [[buffer(17)]], device atomic_uint* status [[buffer(18)]],
    const device uint* starts [[buffer(21)]], const device uint* slots [[buffer(22)]],
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const bool live = tid < starts[grid_cells(k.grid)];
    const int i = live ? int(slots[tid]) : -1;
    float3 q(0.0f);
    if (live) {
        const float4 own = pos_delta[tid];
        const float3 p = own.xyz;
        float3 dx(0.0f);
        for (NeighborRanges n = neighbors(p, k.grid); n.z <= n.z1;) {
            const uint2 range = take_range(n, starts);
            for (uint j = range.x; j < range.y; ++j) {
                if (tid == j) continue;
                const float4 other = pos_delta[j];
                const float3 r = p - other.xyz;
                const float r2 = dot(r, r);
                if (r2 >= SUPPORT_R2) continue;

                const float dl = own.w + other.w;
                if (dl != 0.0f) dx += spiky_gradient(r, r2, i, j, slots) * dl;
                if (k.pair_sep > 0.0f && r2 < PAIR_SEP_CUTOFF * PAIR_SEP_CUTOFF) {
                    if (r2 > 1e-10f) {
                        const float inv_r = rsqrt(r2);
                        const float dist = r2 * inv_r;
                        dx += r * (0.5f * k.pair_sep * (PAIR_SEP_CUTOFF - dist) * inv_r);
                    } else {
                        const float3 g0 = spiky_gradient(r, r2, i, j, slots);
                        dx -= g0 * (0.5f * k.pair_sep * PAIR_SEP_CUTOFF / SPIKY_GRAD_SCALE);
                    }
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
    constant DispatchParams& k [[buffer(0)]], device float4* omega [[buffer(19)]],
    const device uint* starts [[buffer(21)]], const device uint* slots [[buffer(22)]],
    const device float4* sorted_pos [[buffer(23)]], const device float4* sorted_vel [[buffer(24)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= starts[grid_cells(k.grid)]) return;
    const int i = int(slots[tid]);
    const float3 p = sorted_pos[tid].xyz, v = sorted_vel[tid].xyz;
    float3 curl(0.0f);
    for (NeighborRanges n = neighbors(p, k.grid); n.z <= n.z1;) {
        const uint2 range = take_range(n, starts);
        for (uint j = range.x; j < range.y; ++j) {
            if (tid == j) continue;
            const float3 r = p - sorted_pos[j].xyz;
            const float r2 = dot(r, r);
            if (r2 >= SUPPORT_R2) continue;
            const float3 g = spiky_gradient(r, r2, i, j, slots);
            curl += cross(g, sorted_vel[j].xyz - v);
        }
    }
    omega[tid] = float4(curl, length(curl));
}

kernel void fluid_velocity_post(
    constant DispatchParams& k [[buffer(0)]],
    const device FluidBvhNode* nodes [[buffer(14)]], const device FluidTri* tris [[buffer(15)]],
    const device float4* omega [[buffer(19)]], device packed_float3* out_vel [[buffer(20)]],
    const device uint* starts [[buffer(21)]], const device uint* slots [[buffer(22)]],
    const device float4* sorted_pos [[buffer(23)]], const device float4* sorted_vel [[buffer(24)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= starts[grid_cells(k.grid)]) return;
    const int i = int(slots[tid]);
    const float3 p = sorted_pos[tid].xyz, v = sorted_vel[tid].xyz;
    const bool use_vorticity = k.vort_eps_dt > 0.0f;
    const float4 omega_i = use_vorticity ? omega[tid] : float4(0.0f);
    float3 xsph_sum(0.0f), eta(0.0f);
    float xsph_total = 1.0f;
    int nb_count = 0;
    float max_nb_speed2 = dot(v, v);

    for (NeighborRanges n = neighbors(p, k.grid); n.z <= n.z1;) {
        const uint2 range = take_range(n, starts);
        for (uint j = range.x; j < range.y; ++j) {
            if (tid == j) continue;
            const float3 r = p - sorted_pos[j].xyz;
            const float r2 = dot(r, r);
            const float base = poly6_base(r2);
            if (base <= 0.0f) continue;
            ++nb_count;
            const float3 vj = sorted_vel[j].xyz;
            max_nb_speed2 = fmax(max_nb_speed2, dot(vj, vj));
            if (k.xsph_blend > 0.0f) {
                const float w = base * base * base;
                xsph_total += w;
                xsph_sum += (vj - v) * w;
            }
            if (use_vorticity) {
                const float dw = omega[j].w - omega_i.w;
                eta += spiky_gradient(r, r2, i, j, slots) * dw;
            }
        }
    }

    float3 v_next = v;
    if (k.xsph_blend > 0.0f) v_next += xsph_sum * (k.xsph_blend / xsph_total);
    if (use_vorticity && nb_count >= 8) {
        const float eta_len2 = dot(eta, eta);
        if (eta_len2 > 1e-8f) {
            const float3 N = eta * rsqrt(eta_len2);
            float3 dv_vort = cross(N, omega_i.xyz) * k.vort_eps_dt;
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
