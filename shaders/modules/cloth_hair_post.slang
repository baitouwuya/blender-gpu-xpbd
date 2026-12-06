#include "../common/platform.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_previous;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(4, 0)]] StructuredBuffer<uint> render_to_sim;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> render_positions;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> render_residual_or_flags;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> constraint_indices;
[[vk::binding(8, 0)]] StructuredBuffer<float4> constraint_rest;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> residual_sim;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_commit(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float4 old_p = particle_positions[i];
    float4 next_p = particle_predicted[i];
    particle_previous[i] = old_p;
    // Keep the base inverse mass when a kinematic pin temporarily has
    // zero inverse mass in the constraint and collision solve.
    particle_positions[i] = float4(next_p.xyz, old_p.w);
    float4 v = particle_velocities[i];
    if (cloth_hair_params.dt > 0.0) v.xyz = (next_p.xyz - old_p.xyz) * cloth_hair_params.inv_dt;
    v.xyz *= max(0.0, 1.0 - cloth_hair_params.velocity_damping * cloth_hair_params.dt);
    particle_velocities[i] = v;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_scatter_residual(uint3 dispatch_id : SV_DispatchThreadID) {
    uint render_index = dispatch_id.x;
    if (render_index >= cloth_hair_params.render_count) return;
    uint r = cloth_hair_params.render_offset + render_index;
    uint s = render_to_sim[r];
    render_positions[r] = particle_positions[s];
    render_residual_or_flags[r] = asuint(max(0.0, asfloat(residual_sim[s]) - 1.0));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_residual(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.constraint_count) return;
    uint c = cloth_hair_params.constraint_offset + local_index;
    if ((render_residual_or_flags[c] & 5u) != 1u) return;
    uint4 ids = constraint_indices[c];
    float rest = abs(constraint_rest[c].x);
    if (rest <= 1e-7) return;
    float4 a = particle_positions[ids.x];
    float4 b = particle_positions[ids.y];
    float ratio = max(1.0, length(a.xyz - b.xyz) / rest);
    uint encoded = asuint(ratio);
    InterlockedMax(residual_sim[ids.x], encoded);
    InterlockedMax(residual_sim[ids.y], encoded);
}
