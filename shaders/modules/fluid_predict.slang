#include "fluid_contract.slang"
#include "../common/force_fields.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] StructuredBuffer<float4> particle_positions;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> lambda_density;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(3, 0)]] StructuredBuffer<float4> particle_velocities;
[[vk::binding(4, 0)]] StructuredBuffer<float4> particle_external_force;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(6, 0)]] StructuredBuffer<uint> active;
[[vk::binding(7, 0)]] StructuredBuffer<float4> force_field_data;
[[vk::binding(8, 0)]] StructuredBuffer<uint4> force_field_meta;
[[vk::binding(9, 0)]] StructuredBuffer<float4> bvh_bounds;
[[vk::binding(10, 0)]] StructuredBuffer<uint4> bvh_topology;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> bvh_triangles;
[[vk::binding(12, 0)]] StructuredBuffer<float4> bvh_vertices;
[[vk::binding(13, 0)]] StructuredBuffer<float4> bvh_previous_vertices;
[[vk::binding(14, 0)]] StructuredBuffer<float4> bvh_collider_props;
[[vk::binding(15, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(16, 0)]] StructuredBuffer<uint> bvh_component_masks;
[[vk::binding(17, 0)]] RWStructuredBuffer<float4> grid_positions_and_contacts;

#include "fluid_contact.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u) return;
    if ((particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;

    float4 p0 = particle_positions[i];
    float3 p = p0.xyz;
    float3 v = particle_velocities[i].xyz;
    float3 force = float3(fluid_params.gravity_x, fluid_params.gravity_y, fluid_params.gravity_z) + particle_external_force[i].xyz;
    for (uint f = 0u; f < fluid_params.field_count; ++f) {
        uint base = f * 4u;
        XpbdForceFieldGpu field;
        field.position = force_field_data[base + 0u];
        field.direction = force_field_data[base + 1u];
        field.params = force_field_data[base + 2u];
        field.mask = force_field_meta[f];
        force += xpbd_eval_force(field, p, v, XPBD_PHASE_FLUID, float(fluid_params.frame_index) / fluid_params.inv_frame_dt);
    }
    v += force * fluid_params.dt;
    FluidObstacleContact last_hit = (FluidObstacleContact)0;
    float3 projection_delta = float3(0.0);
    float3 next = fluid_project_obstacles(p, p + v * fluid_params.dt,
                                          fluid_collider_start_pose(), fluid_params.collider_pose,
                                          projection_delta, last_hit);
    fluid_store_obstacle_contact(grid_positions_and_contacts, i, last_hit, projection_delta);
    particle_predicted[i] = float4(next, p0.w);
    lambda_density[i] = 0.0;
}
