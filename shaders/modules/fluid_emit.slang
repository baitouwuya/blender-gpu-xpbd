#include "fluid_contract.slang"
#include "fluid_rigid_geometry.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> active;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_external_force;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint4> particle_meta;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> free_slots;
[[vk::binding(6, 0)]] RWStructuredBuffer<int> free_top;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> source_data;
[[vk::binding(8, 0)]] StructuredBuffer<float4> sorted_positions;
[[vk::binding(9, 0)]] StructuredBuffer<uint> cell_offsets;
[[vk::binding(10, 0)]] StructuredBuffer<float4> bvh_bounds;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> bvh_topology;
[[vk::binding(12, 0)]] StructuredBuffer<uint4> bvh_triangles;
[[vk::binding(13, 0)]] StructuredBuffer<float4> bvh_vertices;
[[vk::binding(14, 0)]] StructuredBuffer<float4> bvh_previous_vertices;
[[vk::binding(15, 0)]] StructuredBuffer<float4> bvh_collider_props;
[[vk::binding(16, 0)]] StructuredBuffer<uint> bvh_open_masks;
[[vk::binding(17, 0)]] StructuredBuffer<uint> bvh_component_masks;
[[vk::binding(18, 0)]] StructuredBuffer<XpbdRigidBodyState> bodies;
[[vk::binding(19, 0)]] StructuredBuffer<float> sdf_pool;

#include "fluid_contact.slang"

bool fluid_source_active(uint4 frame) {
    return fluid_params.frame_index >= frame.x && fluid_params.frame_index <= frame.y;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_outflow(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float3 p = particle_positions[i].xyz;
    for (uint o = 0u; o < fluid_params.outflow_count; ++o) {
        uint base = fluid_params.emitter_count * 3u + o * 5u;
        uint4 frame = source_data[base + 4u];
        if (!fluid_source_active(frame)) continue;
        float3 d = p - asfloat(source_data[base]).xyz;
        float3 local = float3(dot(asfloat(source_data[base + 1u]).xyz, d),
                              dot(asfloat(source_data[base + 2u]).xyz, d),
                              dot(asfloat(source_data[base + 3u]).xyz, d));
        // Unified World supplies inverse basis of the half extents.
        if (!all(abs(local) <= float3(1.0))) continue;
        int old_top;
        InterlockedAdd(free_top[0], 1, old_top);
        free_slots[old_top] = i;
        active[i] = 0u;
        particle_meta[i].w = 0u;
        float3 parked = fluid_domain_min() - float3(0.0, 0.0, 16.0 * fluid_spacing());
        particle_positions[i] = float4(parked, 0.0);
        particle_velocities[i] = float4(0.0);
        return;
    }
}

bool fluid_inflow_occupied(float3 p) {
    float min_sep = 0.90 * fluid_spacing();
    FluidGridInfo grid = fluid_grid_info();
    int3 center = fluid_cell(p, grid);
    int3 lo = max(center - 1, int3(0));
    int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    uint width = uint(hi.x - lo.x + 1);
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            uint row = fluid_cell_index(int3(lo.x, y, z), grid);
            uint begin = cell_offsets[row];
            uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                float3 delta = p - sorted_positions[n].xyz;
                if (dot(delta, delta) < min_sep * min_sep) return true;
            }
        }
    }
    return false;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_inflow(uint3 dispatch_id : SV_DispatchThreadID) {
    uint sample = dispatch_id.x;
    if (sample >= fluid_params.emitter_count) return;
    uint base = sample * 3u;
    uint4 frame = source_data[base + 2u];
    if (!fluid_source_active(frame)) return;
    float4 p = asfloat(source_data[base]);
    if (any(p.xyz != fluid_box_project(p.xyz)) || fluid_inflow_occupied(p.xyz)) return;

    float pose = fluid_collider_start_pose();
    FluidObstacleContact hit;
    if (fluid_obstacle_contact(p.xyz, p.xyz, pose, pose, 0.0, hit)) return;
    for (uint b = 0u; b < fluid_params.rigid_count; ++b) {
        XpbdRigidBodyState body = bodies[b];
        if (fluid_rigid_signed_distance(body, body.com_inv_mass.xyz, body.rot_xyzw, p.xyz, sdf_pool) < p.w) return;
    }

    // The nozzle opens once its previous particle has actually cleared it.
    // An atomic bounded pop keeps the freelist valid even at full capacity.
    int top;
    InterlockedAdd(free_top[0], 0, top);
    while (top > 0) {
        int found;
        InterlockedCompareExchange(free_top[0], top, top - 1, found);
        if (found == top) {
            uint slot = free_slots[top - 1];
            particle_positions[slot] = p;
            particle_velocities[slot] = asfloat(source_data[base + 1u]);
            particle_external_force[slot] = float4(0.0);
            particle_meta[slot] = uint4(frame.z, frame.w, XPBD_PHASE_FLUID, 1u << 8u);
            active[slot] = 1u;
            return;
        }
        top = found;
    }
}
