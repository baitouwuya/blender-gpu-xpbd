#include "fluid_contract.slang"
#include "../common/bvh.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(1, 0)]] StructuredBuffer<float4> pos_delta;
[[vk::binding(2, 0)]] StructuredBuffer<uint> sorted_slots;
[[vk::binding(3, 0)]] StructuredBuffer<uint> cell_offsets;
[[vk::binding(4, 0)]] StructuredBuffer<float4> bvh_bounds;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> bvh_topology;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> bvh_triangles;
[[vk::binding(7, 0)]] StructuredBuffer<float4> bvh_vertices;
[[vk::binding(8, 0)]] StructuredBuffer<float4> bvh_previous_vertices;
[[vk::binding(9, 0)]] StructuredBuffer<float4> bvh_surface_velocity;
[[vk::binding(10, 0)]] StructuredBuffer<float4> bvh_collider_props;
[[vk::binding(11, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(12, 0)]] StructuredBuffer<float4> bvh_pseudo_normals;
[[vk::binding(13, 0)]] StructuredBuffer<uint> bvh_component_masks;

float3 fluid_correct_spiky_gradient(float3 delta, float distance_sq, float h, uint i, uint j) {
    if (distance_sq <= 1e-10) {
        uint a = min(i, j);
        uint b = max(i, j);
        uint hash = a * 1664525u + b * 1013904223u;
        float s = ((i < j) != ((hash & 0x80u) != 0u)) ? -1.0 : 1.0;
        uint axis = (hash >> 14u) % 3u;
        return float3(axis == 0u ? s : 0.0, axis == 1u ? s : 0.0, axis == 2u ? s : 0.0) * (1024.0 / 1155.0);
    }
    float inv_distance = rsqrt(distance_sq);
    float distance = distance_sq * inv_distance;
    if (distance >= h) return float3(0.0, 0.0, 0.0);
    float q = max(0.0, 1.0 - distance / h);
    return -delta * (q * q * inv_distance / max(h * h, 1e-12));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_correct(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    uint slot = sorted_slots[tid];
    float4 own = pos_delta[tid];
    float3 p = own.xyz;
    float h = max(fluid_params.support_radius, 1e-4);
    FluidGridInfo grid = fluid_grid_info();
    int3 center = fluid_cell(p, grid);
    int3 lo = max(center - 1, int3(0));
    int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    uint width = uint(hi.x - lo.x + 1);

    float3 correction = float3(0.0, 0.0, 0.0);
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            uint begin = cell_offsets[row];
            uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                if (n == tid) continue;
                float4 other = pos_delta[n];
                float3 delta = p - other.xyz;
                float distance_sq = dot(delta, delta);
                if (distance_sq >= h * h) continue;
                float dl = own.w + other.w;
                if (dl != 0.0) correction += fluid_correct_spiky_gradient(delta, distance_sq, h, slot, sorted_slots[n]) * dl;

                if (fluid_params.pair_separation > 0.0) {
                    float pair_sq = fluid_params.pair_separation * fluid_params.pair_separation;
                    if (distance_sq < pair_sq) {
                        if (distance_sq > 1e-10) {
                            float inv_distance = rsqrt(distance_sq);
                            float distance = distance_sq * inv_distance;
                            correction += delta * (0.5 * (fluid_params.pair_separation - distance) * inv_distance);
                        } else {
                            correction -= fluid_correct_spiky_gradient(delta, distance_sq, h, slot, sorted_slots[n]) *
                                (0.5 * fluid_params.pair_separation / (1024.0 / 1155.0));
                        }
                    }
                }
            }
        }
    }

    float max_correction = 0.35 * h;
    float correction_sq = dot(correction, correction);
    if (correction_sq > max_correction * max_correction) correction *= max_correction * rsqrt(correction_sq);
    float3 next = p + correction;
    if (fluid_params.bvh_node_count > 0u) {
        XpbdBvhHit hit;
        if (xpbd_bvh_closest(
                next, max(fluid_params.particle_radius + 0.02, 0.02),
                bvh_bounds, bvh_topology, bvh_triangles, bvh_vertices, bvh_previous_vertices,
                bvh_surface_velocity, bvh_collider_props, bvh_open_masks, bvh_pseudo_normals,
                bvh_component_masks, fluid_params.bvh_node_count, hit)) {
            float clearance = fluid_params.particle_radius + hit.margin;
            if (hit.distance < clearance) next += hit.normal * (clearance - hit.distance);
        }
    }
    next = clamp(next, fluid_domain_min() + fluid_params.particle_radius, fluid_domain_max() - fluid_params.particle_radius);
    if (!all(isfinite(next))) next = p;
    particle_predicted[slot] = float4(next, particle_predicted[slot].w);
}
