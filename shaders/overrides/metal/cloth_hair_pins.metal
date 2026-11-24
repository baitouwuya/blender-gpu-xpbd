#include <metal_stdlib>
using namespace metal;

struct ClothHairPinsOverrideParams {
    uint particle_count;
    uint particle_offset;
    uint field_count;
    uint triangle_count;
    uint triangle_offset;
    uint constraint_offset;
    uint constraint_count;
    uint render_count;
    uint render_offset;
    uint flags;
    uint phase_mask;
    uint reserved0;
    float dt;
    float inv_dt;
    float time;
    float compliance;
    float damping;
    float friction;
    float thickness;
    float ground_z;
    float ground_friction;
    float tether_max_scale;
    float tether_stiffness;
    float volume_compliance;
    float volume_scale;
    float pressure;
    float air_drag;
    float air_lift;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    uint bvh_node_count;
};

kernel void cloth_hair_solve_pins_lra_override(
    constant ClothHairPinsOverrideParams* params [[buffer(0)]],
    device float4* predicted [[buffer(1)]],
    device const uint4* indices [[buffer(2)]],
    device const float4* rest [[buffer(3)]],
    device const float4* props [[buffer(4)]],
    device const uint* flags [[buffer(5)]],
    device float* lambdas [[buffer(6)]],
    device const float4* pin_targets [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= params->particle_count) return;
    uint i = params->particle_offset + tid;
    float4 target = pin_targets[i];
    float weight = saturate(target.w);
    if (weight <= 0.0f) return;
    float4 p = predicted[i];
    if ((params->flags & 32u) != 0u || weight >= 0.999f) {
        p.xyz = target.xyz;
    } else {
        float blend = weight / (1.0f + max(0.0f, params->compliance) * params->inv_dt * params->inv_dt);
        p.xyz = mix(p.xyz, target.xyz, blend);
    }
    predicted[i] = p;
}
