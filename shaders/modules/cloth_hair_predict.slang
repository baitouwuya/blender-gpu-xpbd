#include "../common/platform.slang"
#include "../common/force_fields.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(3, 0)]] RWStructuredBuffer<XpbdAtomicScalar> particle_external_force;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(5, 0)]] StructuredBuffer<float4> pin_targets;
[[vk::binding(6, 0)]] StructuredBuffer<float4> force_field_data;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> force_field_meta;
[[vk::binding(8, 0)]] StructuredBuffer<float4> vertex_maps;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float4 p = particle_positions[i];
    float4 v = particle_velocities[i];
    float inv_mass = max(0.0, p.w);
    float3 next = p.xyz;
    if (inv_mass > 0.0) {
        float3 force = float3(cloth_hair_params.gravity_x, cloth_hair_params.gravity_y, cloth_hair_params.gravity_z) / max(inv_mass, 1e-20);
        force += float3(
            decode_atomic_float(particle_external_force, i * 4u + 0u),
            decode_atomic_float(particle_external_force, i * 4u + 1u),
            decode_atomic_float(particle_external_force, i * 4u + 2u)
        );
        uint phase = particle_meta[i].z;
        for (uint f = 0u; f < cloth_hair_params.field_count; ++f) {
            uint base = f * 4u;
            XpbdForceFieldGpu field;
            field.position = force_field_data[base + 0u];
            field.direction = force_field_data[base + 1u];
            field.params = force_field_data[base + 2u];
            field.mask = force_field_meta[f];
            force += xpbd_eval_force(field, p.xyz, v.xyz, phase, cloth_hair_params.time);
        }
        v.xyz += force * inv_mass * cloth_hair_params.dt;
        float speed = length(v.xyz);
        if (speed > 1000.0) v.xyz *= 1000.0 / speed;
        next += v.xyz * cloth_hair_params.dt;
    } else {
        v.xyz = float3(0.0, 0.0, 0.0);
    }
    particle_velocities[i] = v;
    particle_predicted[i] = float4(next, p.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_clear_force(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    particle_external_force[i * 4u + 0u] = 0;
    particle_external_force[i * 4u + 1u] = 0;
    particle_external_force[i * 4u + 2u] = 0;
}
