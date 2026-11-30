#include <metal_stdlib>
using namespace metal;

struct ClothHairBendOverrideParams {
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

kernel void cloth_hair_solve_bend_override(
    constant ClothHairBendOverrideParams* params [[buffer(0)]],
    device float4* predicted [[buffer(1)]],
    device const uint4* indices [[buffer(2)]],
    device const float4* rest [[buffer(3)]],
    device const float4* props [[buffer(4)]],
    device const uint* flags [[buffer(5)]],
    device float* lambdas [[buffer(6)]],
    device const float4* start_positions [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= params->constraint_count) return;
    uint c = params->constraint_offset + tid;
    uint f = flags[c];
    if ((f & 1u) == 0u || (f & 4u) != 0u) return;

    uint4 ids = indices[c];
    float4 p0 = predicted[ids.x];
    float4 p1 = predicted[ids.y];
    float4 p2 = predicted[ids.z];
    float w0 = max(0.0f, p0.w);
    float w1 = max(0.0f, p1.w);
    float w2 = max(0.0f, p2.w);
    if (ids.z == ids.w) {
        if (w0 + w1 + w2 <= 0.0f) return;
        float3 edge0 = p2.xyz - p0.xyz, edge1 = p1.xyz - p2.xyz;
        float l0 = length(edge0), l1 = length(edge1);
        if (min(l0, l1) < 1e-7f) return;
        float3 t0 = edge0 / l0, t1 = edge1 / l1;
        float3 turn = t0 - t1;
        float magnitude = sqrt(dot(turn, turn) + 1e-8f);
        float3 n = turn / magnitude;
        float scale = rest[c].y;
        float C = scale * (magnitude - rest[c].x);
        float3 g0 = -(n - t0 * dot(t0, n)) * (scale / l0);
        float3 g1 = -(n - t1 * dot(t1, n)) * (scale / l1);
        float3 g2 = -g0 - g1;
        float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2);
        if (denom <= 1e-12f) return;
        float alpha = max(0.0f, props[c].x) * params->inv_dt * params->inv_dt;
        if (denom + alpha <= 1e-12f) return;
        float lambda = lambdas[c];
        float gamma = 1.4f * sqrt(alpha / denom);
        float rate_step = dot(g0, p0.xyz - start_positions[ids.x].xyz)
                        + dot(g1, p1.xyz - start_positions[ids.y].xyz)
                        + dot(g2, p2.xyz - start_positions[ids.z].xyz);
        float d_lambda = (-C - alpha * lambda - gamma * rate_step) / ((1.0f + gamma) * denom + alpha);
        lambdas[c] = lambda + d_lambda;
        if (w0 > 0.0f) predicted[ids.x] = float4(p0.xyz + g0 * (w0 * d_lambda), p0.w);
        if (w1 > 0.0f) predicted[ids.y] = float4(p1.xyz + g1 * (w1 * d_lambda), p1.w);
        if (w2 > 0.0f) predicted[ids.z] = float4(p2.xyz + g2 * (w2 * d_lambda), p2.w);
        return;
    }
    float4 p3 = predicted[ids.w];
    float w3 = max(0.0f, p3.w);
    if (w0 + w1 + w2 + w3 <= 0.0f) return;
    float3 edge = p1.xyz - p0.xyz;
    float edge_len_sq = dot(edge, edge);
    if (edge_len_sq < 1e-14f) return;
    float inv_edge_len = rsqrt(edge_len_sq);
    float edge_len = edge_len_sq * inv_edge_len;
    float3 edge_dir = edge * inv_edge_len;
    float3 d2 = p2.xyz - p0.xyz;
    float3 d3 = p3.xyz - p0.xyz;
    float3 raw_n0 = cross(edge, d2);
    float3 raw_n1 = cross(d3, edge);
    float area0_sq = dot(raw_n0, raw_n0);
    float area1_sq = dot(raw_n1, raw_n1);
    float hinge_height = max(1e-6f, abs(rest[c].y));
    float min_area = 0.05f * edge_len * hinge_height;
    if (area0_sq < min_area * min_area || area1_sq < min_area * min_area) return;

    float inv_area0 = rsqrt(area0_sq);
    float inv_area1 = rsqrt(area1_sq);
    float3 n0 = raw_n0 * inv_area0;
    float3 n1 = raw_n1 * inv_area1;
    float sin_angle = dot(cross(n0, n1), edge_dir);
    float cos_angle = clamp(dot(n0, n1), -1.0f, 1.0f);
    float angle = atan2(sin_angle, cos_angle);
    float delta_angle = angle - rest[c].x;
    if (delta_angle > 3.14159265f) delta_angle -= 6.28318530f;
    if (delta_angle < -3.14159265f) delta_angle += 6.28318530f;
    float taper = min(1.0f, max(0.0f, (3.10f - abs(delta_angle)) * 2.0f));
    if (taper <= 1e-5f) return;

    float C = hinge_height * delta_angle * taper;
    float inv_edge_sq = inv_edge_len * inv_edge_len;
    float s2 = clamp(dot(d2, edge) * inv_edge_sq, -1.0f, 2.0f);
    float s3 = clamp(dot(d3, edge) * inv_edge_sq, -1.0f, 2.0f);
    float k2 = min(3.0f, (hinge_height * edge_len) * inv_area0);
    float k3 = min(3.0f, (hinge_height * edge_len) * inv_area1);
    float3 g2 = -n0 * k2;
    float3 g3 = -n1 * k3;
    float3 g1 = -g2 * s2 - g3 * s3;
    float3 g0 = -g1 - g2 - g3;
    float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    float alpha = max(0.0f, props[c].x) * params->inv_dt * params->inv_dt;
    if (denom + alpha <= 1e-12f) return;
    float lambda = lambdas[c];
    float d_lambda = (-C - alpha * lambda) / (denom + alpha);
    lambdas[c] = lambda + d_lambda;
    if (w0 > 0.0f) predicted[ids.x] = float4(p0.xyz + g0 * (w0 * d_lambda), p0.w);
    if (w1 > 0.0f) predicted[ids.y] = float4(p1.xyz + g1 * (w1 * d_lambda), p1.w);
    if (w2 > 0.0f) predicted[ids.z] = float4(p2.xyz + g2 * (w2 * d_lambda), p2.w);
    if (w3 > 0.0f) predicted[ids.w] = float4(p3.xyz + g3 * (w3 * d_lambda), p3.w);
}
