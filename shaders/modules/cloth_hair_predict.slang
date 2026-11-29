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
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> previous_hair_pins;
[[vk::binding(9, 0)]] RWStructuredBuffer<float4> substep_hair_pins;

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
    bool hard_hair_pin = false;
    float4 substep_target = float4(0.0);
    float3 target_velocity = float3(0.0);
    if (cloth_hair_params.phase_mask == 2u) {
        float4 target = pin_targets[i];
        float fraction = cloth_hair_params.pin_target_fraction;
        float3 previous_target = previous_hair_pins[i].xyz;
        target_velocity = (target.xyz - previous_target) * cloth_hair_params.pin_target_inv_frame_dt;
        if (fraction >= 1.0) previous_hair_pins[i] = target;
        target.xyz = lerp(previous_target, target.xyz, fraction);
        substep_target = target;
        substep_hair_pins[i] = target;
        hard_hair_pin = target.w >= 0.999 ||
            ((cloth_hair_params.flags & 32u) != 0u && target.w > 0.0);
        if (hard_hair_pin) next = target.xyz;
    }
    if (inv_mass > 0.0 && !hard_hair_pin) {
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
        float h = cloth_hair_params.dt;
        if (cloth_hair_params.phase_mask == 2u &&
            (cloth_hair_params.flags & XPBD_HAIR_COMPLIANT_PIN) != 0u && substep_target.w > 0.0) {
            // Sculpted grooms are authored in upright gravity equilibrium: compensate 85% of
            // static rest gravity on style-retained strands so curls/twintails/bobs never droop at rest.
            float rest_support = saturate(substep_target.w * 160.0) * 0.85;
            force -= float3(cloth_hair_params.gravity_x, cloth_hair_params.gravity_y, cloth_hair_params.gravity_z)
                     * (rest_support / max(inv_mass, 1e-20));
        }
        v.xyz += force * inv_mass * h;
        if (cloth_hair_params.phase_mask == 2u &&
            (cloth_hair_params.flags & XPBD_HAIR_COMPLIANT_PIN) != 0u && substep_target.w > 0.0) {
            float omega2 = 13500.0 * substep_target.w;
            float dashpot = 1.6 * sqrt(omega2);
            // A parallel damper against the moving style frame and the air.
            v.xyz = (v.xyz + h * (omega2 * (substep_target.xyz - p.xyz) + dashpot * (0.70 * target_velocity))) /
                    (1.0 + h * (dashpot + h * omega2));
        }
        float speed = length(v.xyz);
        if (speed > 1000.0) v.xyz *= 1000.0 / speed;
        next += v.xyz * cloth_hair_params.dt;
    } else {
        v.xyz = float3(0.0, 0.0, 0.0);
    }
    particle_velocities[i] = v;
    particle_predicted[i] = float4(next, hard_hair_pin ? 0.0 : p.w);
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
