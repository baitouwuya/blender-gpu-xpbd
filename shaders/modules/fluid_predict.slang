#include "fluid_contract.slang"
#include "../common/force_fields.slang"
#include "../common/bvh.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] StructuredBuffer<float4> particle_positions;
[[vk::binding(1, 0)]] StructuredBuffer<float4> particle_previous;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_velocities;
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
[[vk::binding(14, 0)]] StructuredBuffer<float4> bvh_surface_velocity;
[[vk::binding(15, 0)]] StructuredBuffer<float4> bvh_collider_props;
[[vk::binding(16, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(17, 0)]] StructuredBuffer<float4> bvh_pseudo_normals;
[[vk::binding(18, 0)]] StructuredBuffer<uint> bvh_component_masks;

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u) return;
    if ((particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;

    float4 p0 = particle_positions[i];
    float4 v4 = particle_velocities[i];
    float3 p = p0.xyz;
    float3 v = v4.xyz;
    float3 force = float3(fluid_params.gravity_x, fluid_params.gravity_y, fluid_params.gravity_z) + particle_external_force[i].xyz;
    for (uint f = 0u; f < fluid_params.field_count; ++f) {
        uint base = f * 4u;
        XpbdForceFieldGpu field;
        field.position = force_field_data[base + 0u];
        field.direction = force_field_data[base + 1u];
        field.params = force_field_data[base + 2u];
        field.mask = force_field_meta[f];
        force += xpbd_eval_force(field, p, v, XPBD_PHASE_FLUID, float(fluid_params.frame_index) * fluid_params.dt);
    }
    v += force * fluid_params.dt;
    if (!all(isfinite(v))) v = float3(0.0, 0.0, 0.0);
    float speed = length(v);
    if (speed > 1000.0) v *= 1000.0 / speed;
    float3 next = p + v * fluid_params.dt;

    if (fluid_params.bvh_node_count > 0u) {
        XpbdBvhHit hit;
        if (xpbd_bvh_closest(
                next, max(fluid_params.particle_radius + 0.02, 0.02),
                bvh_bounds, bvh_topology, bvh_triangles, bvh_vertices, bvh_previous_vertices,
                bvh_surface_velocity, bvh_collider_props, bvh_open_masks, bvh_pseudo_normals,
                bvh_component_masks, fluid_params.bvh_node_count, hit)) {
            float clearance = fluid_params.particle_radius + hit.margin;
            if (hit.distance < clearance) {
                float3 observed = hit.surface_velocity / max(fluid_params.dt, 1e-6);
                float3 relative = v - observed;
                next += hit.normal * (clearance - hit.distance);
                float normal_speed = dot(relative, hit.normal);
                float3 tangent = relative - hit.normal * normal_speed;
                v = observed + tangent * max(0.0, 1.0 - hit.friction) + hit.normal * max(0.0, normal_speed);
            }
        }
    }

    if (!all(isfinite(next))) next = p;
    next = clamp(next, fluid_domain_min() + fluid_params.particle_radius, fluid_domain_max() - fluid_params.particle_radius);
    particle_velocities[i] = float4(v, v4.w);
    particle_predicted[i] = float4(next, p0.w);
}
