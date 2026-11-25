#include "fluid_contract.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> active;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_previous;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> particle_external_force;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint4> particle_meta;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> lambda_density;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> free_slots;
[[vk::binding(9, 0)]] RWStructuredBuffer<int> free_top;
[[vk::binding(10, 0)]] StructuredBuffer<float4> emitter_data;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> emitter_meta;
[[vk::binding(12, 0)]] StructuredBuffer<float4> outflow_data;
[[vk::binding(13, 0)]] StructuredBuffer<uint4> outflow_meta;

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_outflow(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float3 p = particle_positions[i].xyz;
    bool drain = false;
    for (uint o = 0u; o < fluid_params.outflow_count; ++o) {
        uint base = o * 4u;
        uint4 frame = outflow_meta[o];
        if (fluid_params.frame_index < frame.x || fluid_params.frame_index > frame.y) continue;
        float3 d = p - outflow_data[base + 0u].xyz;
        float3 local = float3(
            dot(outflow_data[base + 1u].xyz, d),
            dot(outflow_data[base + 2u].xyz, d),
            dot(outflow_data[base + 3u].xyz, d));
        if (all(abs(local) <= float3(0.5, 0.5, 0.5))) { drain = true; break; }
    }
    if (!drain) return;
    int old_top = 0;
    InterlockedAdd(free_top[0], 1, old_top);
    if (old_top < int(fluid_params.active_capacity)) free_slots[old_top] = i;
    active[i] = 0u;
    particle_meta[i].w = 0u;
    particle_velocities[i] = float4(0.0, 0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_inflow(uint3 dispatch_id : SV_DispatchThreadID) {
    uint sample = dispatch_id.x;
    if (sample >= fluid_params.emitter_count) return;
    uint4 frame = emitter_meta[sample];
    if (fluid_params.frame_index < frame.x || fluid_params.frame_index > frame.y) return;
    int previous_top = 0;
    InterlockedAdd(free_top[0], -1, previous_top);
    if (previous_top <= 0) {
        InterlockedAdd(free_top[0], 1);
        return;
    }
    uint slot = free_slots[previous_top - 1];
    float4 p = emitter_data[sample * 2u + 0u];
    float4 v = emitter_data[sample * 2u + 1u];
    active[slot] = 1u;
    particle_positions[slot] = p;
    particle_previous[slot] = p;
    particle_predicted[slot] = p;
    particle_velocities[slot] = v;
    particle_external_force[slot] = float4(0.0, 0.0, 0.0, 0.0);
    particle_meta[slot] = uint4(fluid_params.fluid_entity_id, 0u, XPBD_PHASE_FLUID, 1u << 8u);
    lambda_density[slot] = 0.0;
}
