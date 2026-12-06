#include "../common/platform.slang"
#include "../common/bvh.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(1, 0)]] StructuredBuffer<float4> particle_positions;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(3, 0)]] StructuredBuffer<float4> particle_velocities;
[[vk::binding(4, 0)]] StructuredBuffer<float4> bvh_bounds;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> bvh_topology;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> bvh_triangles;
[[vk::binding(7, 0)]] StructuredBuffer<float4> bvh_vertices;
[[vk::binding(8, 0)]] StructuredBuffer<float4> bvh_previous_vertices;
[[vk::binding(9, 0)]] StructuredBuffer<float4> bvh_surface_velocity;
[[vk::binding(10, 0)]] StructuredBuffer<float4> bvh_props;
[[vk::binding(11, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(12, 0)]] StructuredBuffer<float4> bvh_pseudo_normals;
[[vk::binding(13, 0)]] StructuredBuffer<uint> bvh_component_masks;
[[vk::binding(14, 0)]] StructuredBuffer<float4> bvh_previous_normals;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_collision(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float4 p = particle_predicted[i];
    if (p.w <= 0.0) return;
    if ((cloth_hair_params.flags & 4u) != 0u && p.z < cloth_hair_params.ground_z + cloth_hair_params.thickness) {
        p.z = cloth_hair_params.ground_z + cloth_hair_params.thickness;
    }
    if ((cloth_hair_params.flags & 2u) != 0u && cloth_hair_params.bvh_node_count > 0u) {
        XpbdBvhHit hit;
        float reach = max(1e-6, cloth_hair_params.thickness + 0.001);
        // Sample the swept collider at the current substep. Closed solids
        // always push toward their exterior, including after penetration.
        if (xpbd_bvh_closest_at_pose(p.xyz, max(0.25, reach * 8.0), bvh_bounds, bvh_topology,
                bvh_triangles, bvh_vertices, bvh_previous_vertices, bvh_surface_velocity, bvh_props,
                bvh_open_masks, bvh_pseudo_normals, bvh_component_masks, cloth_hair_params.bvh_node_count,
                bvh_previous_normals, cloth_hair_params.pin_target_fraction,
                cloth_hair_params.pin_target_inv_frame_dt, true, hit)) {
            float margin = max(reach, hit.margin + cloth_hair_params.thickness);
            float signed_distance = dot(p.xyz - hit.point, hit.normal);
            if (signed_distance < margin) {
                float correction = min(margin - signed_distance, max(0.05, cloth_hair_params.thickness * 8.0));
                p.xyz += hit.normal * correction;
                // Friction acts only at contact. Use the remaining displacement
                // after earlier iterations and bound it by the normal correction.
                float3 relative = p.xyz - particle_positions[i].xyz - hit.surface_velocity * cloth_hair_params.dt;
                float3 tangent = relative - hit.normal * dot(relative, hit.normal);
                float tangent_length = length(tangent);
                if (tangent_length > 1e-8) {
                    p.xyz -= tangent * min(1.0, hit.friction * correction / tangent_length);
                }
            }
        }
    }
    particle_predicted[i] = p;
}
