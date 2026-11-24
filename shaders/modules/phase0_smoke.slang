// Unified XPBD Multi-Physics Engine (v1.0) — Phase 0 Cross-Backend Smoke Kernels
#define XPBD_DECLARE_PHASE0_PARAMS 1
#include "../common/platform.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(2, 0)]] RWStructuredBuffer<XpbdAtomicScalar> rigid_accumulator;

[shader("compute")]
[numthreads(256, 1, 1)]
void phase0_predict(uint3 dispatch_id : SV_DispatchThreadID) {
    uint index = dispatch_id.x;
    if (index >= phase0_params.particle_count) return;

    float4 position = particle_positions[index];
    float4 velocity = particle_velocities[index];
    float3 gravity = float3(phase0_params.gravity_x, phase0_params.gravity_y, phase0_params.gravity_z);
    if (position.w > 0.0) {
        velocity.xyz += gravity * phase0_params.dt;
        position.xyz += velocity.xyz * phase0_params.dt;
    }
    particle_velocities[index] = velocity;
    particle_positions[index] = position;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void phase0_accumulate(uint3 dispatch_id : SV_DispatchThreadID) {
    uint index = dispatch_id.x;
    if (index >= phase0_params.particle_count) return;

    float4 position = particle_positions[index];
    float4 velocity = particle_velocities[index];
    float3 gravity = float3(phase0_params.gravity_x, phase0_params.gravity_y, phase0_params.gravity_z);
    float3 force = gravity * (position.w * phase0_params.accum_scale);
    float3 torque = cross(position.xyz, force);
    float terms[6] = {
        force.x,
        force.y,
        force.z,
        torque.x,
        torque.y,
        torque.z,
    };
    for (uint component = 0; component < 6; ++component) {
        float reduced = wave_sum_float(terms[component]);
        if (wave_is_leader()) {
            atomic_add_float(rigid_accumulator, component, reduced);
        }
    }
    // Keep velocity binding live in the smoke kernel so both SoA buffers are validated.
    if (velocity.w < -3.4e38) {
        particle_positions[index] = velocity;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void phase0_hot_kernel(uint3 dispatch_id : SV_DispatchThreadID) {
    if (dispatch_id.x == 0) {
        float delta = (phase0_params.override_mode == 1u) ? 0.25 : 1.0;
        atomic_add_float(rigid_accumulator, 0, delta);
    }
}
