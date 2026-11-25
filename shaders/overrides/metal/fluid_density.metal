#include <metal_stdlib>
using namespace metal;

struct FluidParamsOverride {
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

struct FluidGridOverride {
    uint nx, ny, nz;
    float3 cell_size;
};

inline FluidGridOverride fluid_grid_override(constant FluidParamsOverride& k) {
    FluidGridOverride grid;
    grid.ny = max(1u, k.grid_ny);
    grid.nz = max(1u, k.grid_nz);
    grid.nx = max(1u, k.table_size / (grid.ny * grid.nz));
    float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    float3 upper(k.domain_max_x, k.domain_max_y, k.domain_max_z);
    float3 extent = max(upper - lower, float3(max(k.support_radius, 1e-4f)));
    grid.cell_size = extent / float3(grid.nx, grid.ny, grid.nz);
    return grid;
}

inline int3 fluid_cell_override(float3 p, constant FluidParamsOverride& k, FluidGridOverride grid) {
    float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    int3 cell = int3(floor((p - lower) / max(grid.cell_size, float3(1e-6f))));
    return clamp(cell, int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

inline float fluid_poly6_override(float distance_sq, float h) {
    return max(0.0f, 1.0f - distance_sq / max(h * h, 1e-12f));
}

inline float3 fluid_spiky_override(float3 delta, float distance_sq, float h) {
    if (distance_sq <= 1e-10f) return float3(0.0f);
    const float inv_distance = rsqrt(distance_sq);
    const float distance = distance_sq * inv_distance;
    if (distance >= h) return float3(0.0f);
    const float q = max(0.0f, 1.0f - distance / h);
    return -delta * (q * q / max(h * h, 1e-12f));
}

kernel void fluid_density_override(
    constant FluidParamsOverride& k [[buffer(0)]],
    device float* lambdas [[buffer(1)]],
    device float4* pos_delta [[buffer(2)]],
    const device float4* sorted_positions [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device uint* cell_offsets [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    const uint live_count = cell_offsets[k.table_size];
    if (tid >= live_count) return;

    const uint slot = sorted_slots[tid];
    const float3 p = sorted_positions[tid].xyz;
    const float h = max(k.support_radius, 1e-4f);
    const FluidGridOverride grid = fluid_grid_override(k);
    const int3 center = fluid_cell_override(p, k, grid);
    const int3 lo = max(center - 1, int3(0));
    const int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    const uint width = uint(hi.x - lo.x + 1);

    float density = 1.0f;
    float3 grad_sum(0.0f);
    float grad_sq_sum = 0.0f;
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            const uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            const uint begin = cell_offsets[row];
            const uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                const float3 delta = p - sorted_positions[n].xyz;
                const float distance_sq = dot(delta, delta);
                const float w = fluid_poly6_override(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                density += w * w * w;
                const float3 grad = fluid_spiky_override(delta, distance_sq, h);
                grad_sum += grad;
                grad_sq_sum += dot(grad, grad);
            }
        }
    }

    const float target_density = k.rest_density > 10.0f ? 1.0f : max(k.rest_density, 1e-3f);
    const float constraint = density / target_density - 1.0f;
    const float alpha = k.compliance / max(k.dt * k.dt, 1e-12f);
    const float previous = lambdas[slot];
    const float delta_lambda = (-constraint - alpha * previous) /
        (grad_sq_sum + dot(grad_sum, grad_sum) + alpha + 1e-6f);
    float current = min(0.0f, previous + k.relaxation * delta_lambda);
    if (!isfinite(current)) current = 0.0f;
    lambdas[slot] = current;
    pos_delta[tid] = float4(p, current - previous);
}
