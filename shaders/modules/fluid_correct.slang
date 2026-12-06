#include "fluid_contract.slang"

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
[[vk::binding(9, 0)]] StructuredBuffer<float4> bvh_collider_props;
[[vk::binding(10, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(11, 0)]] StructuredBuffer<uint> bvh_component_masks;
[[vk::binding(12, 0)]] RWStructuredBuffer<float4> grid_positions_and_contacts;

#include "fluid_contact.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_correct(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    uint slot = sorted_slots[tid];
    FluidObstacleContact last_hit;
    float3 projection_delta;
    fluid_load_obstacle_contact(grid_positions_and_contacts, slot, last_hit, projection_delta);
    if (fluid_params.stage == FLUID_FINAL_CONTACT_PASS) {
        float4 current = particle_predicted[slot];
        float pose = fluid_params.collider_pose;
        float3 p = fluid_project_obstacles(current.xyz, current.xyz, pose, pose, projection_delta, last_hit);
        particle_predicted[slot] = float4(p, current.w);
        FluidObstacleContact nearby;
        if (fluid_obstacle_contact(p, p, pose, pose, 0.03 * fluid_spacing(), nearby)) last_hit = nearby;
        fluid_store_obstacle_contact(grid_positions_and_contacts, slot, last_hit, projection_delta);
        return;
    }
    float4 own = pos_delta[tid];
    float3 p = own.xyz;
    float spacing = fluid_spacing();
    float h = fluid_support_radius();
    float legacy_separation = 0.88 * spacing;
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
                // The authored hard pair distance can be up to the kernel support.
                if (distance_sq >= h * h) continue;
                float dl = own.w + other.w;
                if (dl != 0.0) {
                    correction += fluid_spiky_gradient(delta, distance_sq, h, slot, sorted_slots[n]) * (spacing * dl);
                }

                float distance = sqrt(distance_sq);
                float hard_gap = fluid_params.pair_separation - distance;
                float soft_gap = fluid_params.surface_separation * (legacy_separation - distance);
                float overlap = max(hard_gap, soft_gap);
                if (overlap > 0.0) {
                    float3 direction = fluid_pair_direction(delta, distance_sq, h, slot, sorted_slots[n]);
                    correction += direction * (0.5 * overlap);
                }
            }
        }
    }

    float max_correction = 0.35 * spacing;
    float correction_sq = dot(correction, correction);
    if (correction_sq > max_correction * max_correction) correction *= max_correction * rsqrt(correction_sq);
    float pose = fluid_params.collider_pose;
    float3 next = fluid_project_obstacles(p, p + correction, pose, pose, projection_delta, last_hit);
    particle_predicted[slot] = float4(next, particle_predicted[slot].w);
    fluid_store_obstacle_contact(grid_positions_and_contacts, slot, last_hit, projection_delta);
}
