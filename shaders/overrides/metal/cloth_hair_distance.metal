#include <metal_stdlib>
using namespace metal;

struct ClothHairDistanceOverrideParams {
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
    float velocity_damping;
    float dt;
    float inv_dt;
    float time;
    float compliance;
    float constraint_damping;
    float pin_target_inv_frame_dt;
    float thickness;
    float ground_z;
    float pin_target_fraction;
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

kernel void cloth_hair_solve_distance_override(
    constant ClothHairDistanceOverrideParams* params [[buffer(0)]],
    device float4* predicted [[buffer(1)]],
    device const uint4* indices [[buffer(2)]],
    device const float4* rest [[buffer(3)]],
    device const float4* props [[buffer(4)]],
    device const uint* flags [[buffer(5)]],
    device float* lambdas [[buffer(6)]],
    device const float4* pin_targets [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= params->constraint_count) return;
    uint c = params->constraint_offset + tid;
    uint f = flags[c];
    if ((f & 1u) == 0u || (f & 4u) != 0u) return;
    uint4 ids = indices[c];
    float4 p0 = predicted[ids.x];
    float4 p1 = predicted[ids.y];
    float3 delta = p0.xyz - p1.xyz;
    float length_delta = length(delta);
    if (length_delta < 1e-8f) return;
    float C = length_delta - abs(rest[c].x);
    if ((f & 2u) != 0u && C < 0.0f) return;
    float w0 = max(0.0f, p0.w);
    float w1 = max(0.0f, p1.w);
    float alpha = max(0.0f, props[c].x) * params->inv_dt * params->inv_dt;
    float denom = w0 + w1 + alpha;
    if (denom <= 1e-12f) return;
    float lambda = lambdas[c];
    float damping = max(0.0f, props[c].y + params->constraint_damping);
    float d_lambda = (-C - alpha * lambda) / (denom + damping * params->inv_dt);
    // Upper-bound XPBD uses a non-positive multiplier and releases it in slack.
    if ((f & 16u) != 0u) d_lambda = min(0.0f, lambda + d_lambda) - lambda;
    lambdas[c] = lambda + d_lambda;
    float3 correction = delta / length_delta * d_lambda;
    float max_correction = max(0.05f, params->thickness * 8.0f);
    correction = clamp(correction, float3(-max_correction), float3(max_correction));
    predicted[ids.x] = float4(p0.xyz + correction * w0, p0.w);
    predicted[ids.y] = float4(p1.xyz - correction * w1, p1.w);
}

