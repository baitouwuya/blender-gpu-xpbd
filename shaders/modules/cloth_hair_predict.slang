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
        bool compliant = cloth_hair_params.phase_mask == 2u &&
            (cloth_hair_params.flags & XPBD_HAIR_COMPLIANT_PIN) != 0u && substep_target.w > 0.0;
        bool authored_rest = (cloth_hair_params.flags & XPBD_HAIR_AUTHORED_REST) != 0u;
        float3 g_world = float3(cloth_hair_params.gravity_x, cloth_hair_params.gravity_y, cloth_hair_params.gravity_z);
        float upright_cosine = 1.0;
        if (compliant) {
            if (authored_rest) {
                // Co-rotating rest-equilibrium preload: R_pins(t) * (-g_world).
                // At upright rest (R_pins == I), preload + g_world == 0 identically (zero opening sag, no pre-roll distortion).
                // When bowed forward/sideways, R_pins tilts preload away from -g_world and preload_keep tapers slightly,
                // releasing natural downward gravity drape across locks and twin-tails.
                float3 g_preload = float3(
                    cloth_hair_params.volume_compliance,
                    cloth_hair_params.volume_scale,
                    cloth_hair_params.pressure
                );
                float g_len = length(g_world);
                float p_len = length(g_preload);
                upright_cosine = (g_len > 1e-4 && p_len > 1e-4) ? dot(g_preload / p_len, -g_world / g_len) : 1.0;
                float near_upright = saturate((upright_cosine - 0.25) / 0.75);
                float tip_relax = saturate(substep_target.w * 260.0);
                float preload_keep = lerp(lerp(0.28, 0.72, tip_relax), 1.0, near_upright * near_upright);
                force += (g_preload * preload_keep) / max(inv_mass, 1e-20);
            } else {
                float rest_support = saturate(substep_target.w * 160.0) * 0.85;
                force -= g_world * (rest_support / max(inv_mass, 1e-20));
            }
        }
        v.xyz += force * inv_mass * h;
        if (compliant) {
            float3 deflection = substep_target.xyz - p.xyz;
            float omega2 = 13500.0 * substep_target.w;
            float dashpot = 1.60 * sqrt(omega2);
            float3 frame_velocity = 0.70 * target_velocity;
            if (authored_rest) {
                // Supple elastic shape memory (~7..28 s^-2) during active head motion so locks whip
                // 45-70 deg on spin, trail on follow-through, and hang freely downward on a 42-deg bow;
                // when the head stops moving, critically damped return settles smoothly back to bind pose.
                float def_len = length(deflection);
                float tgt_spd = length(target_velocity);
                float head_still = saturate(1.0 - tgt_spd / 0.05);
                // Smooth conditioned-silk anti-explosion damping while upright; fades completely to 0 on 42-deg bow!
                float upright_keep = saturate((upright_cosine - 0.84) / 0.14);
                float w_eff = substep_target.w + lerp(0.00075 * upright_keep, 0.0009, head_still);
                omega2 = lerp(7200.0, 24000.0, head_still) * w_eff;
                dashpot = lerp(1.65, 2.10, head_still) * sqrt(max(omega2, 1e-4));
                frame_velocity = lerp(0.42 * upright_keep, 0.92, head_still * saturate(1.0 - def_len / 0.04)) * target_velocity;
                if ((cloth_hair_params.flags & XPBD_HAIR_REST_CHORDS) != 0u) {
                    // The supported groom has a small-strain elastic regime.
                    // Fade it under large deflection or loss of upright support;
                    // the free spine then keeps its intrinsic curvature and full travel.
                    float support = smoothstep(0.94, 0.995, upright_cosine);
                    float recovery_speed = def_len * sqrt(omega2);
                    float small_strain = 1.0 - smoothstep(0.40, 2.40, recovery_speed);
                    float slow_base = 1.0 - smoothstep(0.02, 0.22, tgt_spd);
                    float supported = support * slow_base * small_strain;
                    omega2 *= 1.0 + 5.0 * supported;
                    dashpot = lerp(lerp(1.12, 2.05, head_still), 1.70, supported) * sqrt(max(omega2, 1e-4));
                }
            }
            v.xyz = (v.xyz + h * (omega2 * deflection + dashpot * frame_velocity)) /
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
