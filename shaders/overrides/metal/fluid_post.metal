#include <metal_stdlib>
using namespace metal;

struct FluidPostParamsOverride {
    uint particle_offset, particle_count, active_capacity, table_size;
    uint frame_index, rigid_count, bvh_node_count, field_count;
    float dt, inv_dt, rest_density, particle_radius;
    float support_radius, compliance, pair_separation, relaxation;
    float xsph_blend, vorticity, gravity_x, gravity_y;
    float gravity_z, domain_min_x, domain_min_y, domain_min_z;
    float domain_max_x, domain_max_y, domain_max_z;
    uint fluid_entity_id, emitter_count, outflow_count, grid_ny;
    uint grid_nz;
};

struct FluidPostGridOverride {
    uint nx, ny, nz;
    float3 cell_size;
};

inline FluidPostGridOverride fluid_post_grid(constant FluidPostParamsOverride& k) {
    FluidPostGridOverride grid;
    grid.ny = max(1u, k.grid_ny);
    grid.nz = max(1u, k.grid_nz);
    grid.nx = max(1u, k.table_size / (grid.ny * grid.nz));
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    const float3 upper(k.domain_max_x, k.domain_max_y, k.domain_max_z);
    grid.cell_size = max(upper - lower, float3(max(k.support_radius, 1e-4f))) /
        float3(grid.nx, grid.ny, grid.nz);
    return grid;
}

inline int3 fluid_post_cell(float3 p, constant FluidPostParamsOverride& k, FluidPostGridOverride grid) {
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    return clamp(int3(floor((p - lower) / max(grid.cell_size, float3(1e-6f)))),
                 int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

inline float fluid_post_poly6(float distance_sq, float h) {
    return max(0.0f, 1.0f - distance_sq / max(h * h, 1e-12f));
}

inline float3 fluid_post_spiky(float3 delta, float distance_sq, float h) {
    if (distance_sq <= 1e-10f) return float3(0.0f);
    const float inv_distance = rsqrt(distance_sq);
    const float distance = distance_sq * inv_distance;
    if (distance >= h) return float3(0.0f);
    const float q = max(0.0f, 1.0f - distance / h);
    return -delta * (q * q * inv_distance / max(h * h, 1e-12f));
}

kernel void fluid_vorticity_override(
    constant FluidPostParamsOverride& k [[buffer(0)]],
    const device uint* active [[buffer(1)]],
    device float4* particle_velocities [[buffer(2)]],
    const device float4* particle_predicted [[buffer(3)]],
    const device float4* sorted_positions [[buffer(4)]],
    const device float4* sorted_velocities [[buffer(5)]],
    const device uint* sorted_slots [[buffer(6)]],
    const device uint* cell_offsets [[buffer(7)]],
    const device uint4* particle_meta [[buffer(8)]],
    device float4* particle_positions [[buffer(9)]],
    device float4* particle_previous [[buffer(10)]],
    device float4* vorticity_buffer [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
    const uint live_count = cell_offsets[k.table_size];
    if (tid >= live_count) return;
    const float3 p = sorted_positions[tid].xyz;
    const float3 v = sorted_velocities[tid].xyz;
    const float h = max(k.support_radius, 1e-4f);
    const FluidPostGridOverride grid = fluid_post_grid(k);
    const int3 center = fluid_post_cell(p, k, grid);
    const int3 lo = max(center - 1, int3(0));
    const int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    const uint width = uint(hi.x - lo.x + 1);
    float3 curl(0.0f);
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            const uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            const uint begin = cell_offsets[row];
            const uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                const float3 delta = p - sorted_positions[n].xyz;
                const float distance_sq = dot(delta, delta);
                const float w = fluid_post_poly6(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                curl += cross(fluid_post_spiky(delta, distance_sq, h), sorted_velocities[n].xyz - v);
            }
        }
    }
    vorticity_buffer[tid] = float4(curl, length(curl));
}

kernel void fluid_velocity_post_override(
    constant FluidPostParamsOverride& k [[buffer(0)]],
    const device uint* active [[buffer(1)]],
    device float4* particle_velocities [[buffer(2)]],
    const device float4* particle_predicted [[buffer(3)]],
    const device float4* sorted_positions [[buffer(4)]],
    const device float4* sorted_velocities [[buffer(5)]],
    const device uint* sorted_slots [[buffer(6)]],
    const device uint* cell_offsets [[buffer(7)]],
    const device uint4* particle_meta [[buffer(8)]],
    device float4* particle_positions [[buffer(9)]],
    device float4* particle_previous [[buffer(10)]],
    const device float4* vorticity_buffer [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
    const uint live_count = cell_offsets[k.table_size];
    if (tid >= live_count) return;
    const uint slot = sorted_slots[tid];
    const float3 p = sorted_positions[tid].xyz;
    const float3 v = sorted_velocities[tid].xyz;
    const float h = max(k.support_radius, 1e-4f);
    const FluidPostGridOverride grid = fluid_post_grid(k);
    const int3 center = fluid_post_cell(p, k, grid);
    const int3 lo = max(center - 1, int3(0));
    const int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    const uint width = uint(hi.x - lo.x + 1);
    const bool use_vorticity = k.vorticity > 0.0f;
    const float4 omega_i = use_vorticity ? vorticity_buffer[tid] : float4(0.0f);
    float3 xsph_sum(0.0f), eta(0.0f);
    float xsph_total = 1.0f;
    uint neighbor_count = 0u;
    float max_neighbor_speed_sq = dot(v, v);

    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            const uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            const uint begin = cell_offsets[row];
            const uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                const float3 delta = p - sorted_positions[n].xyz;
                const float distance_sq = dot(delta, delta);
                const float base = fluid_post_poly6(distance_sq, h);
                if (base <= 0.0f || n == tid) continue;
                ++neighbor_count;
                const float3 neighbor_v = sorted_velocities[n].xyz;
                max_neighbor_speed_sq = max(max_neighbor_speed_sq, dot(neighbor_v, neighbor_v));
                if (k.xsph_blend > 0.0f) {
                    const float weight = base * base * base;
                    xsph_total += weight;
                    xsph_sum += (neighbor_v - v) * weight;
                }
                if (use_vorticity) {
                    eta += fluid_post_spiky(delta, distance_sq, h) * (vorticity_buffer[n].w - omega_i.w);
                }
            }
        }
    }

    float3 next_v = v;
    if (k.xsph_blend > 0.0f) next_v += xsph_sum * (k.xsph_blend / xsph_total);
    if (use_vorticity && neighbor_count >= 8u) {
        const float eta_sq = dot(eta, eta);
        if (eta_sq > 1e-8f) {
            const float3 normal = eta * rsqrt(eta_sq);
            float3 dv = cross(normal, omega_i.xyz) * (k.vorticity * k.dt);
            const float cap = 0.25f * sqrt(max_neighbor_speed_sq);
            const float dv_sq = dot(dv, dv);
            if (dv_sq > cap * cap && dv_sq > 1e-12f) dv *= cap * rsqrt(dv_sq);
            next_v += dv;
        }
    }
    if (all(isfinite(next_v))) particle_velocities[slot].xyz = next_v;
}
