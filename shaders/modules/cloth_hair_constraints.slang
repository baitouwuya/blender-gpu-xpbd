#include "../common/platform.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> constraint_indices;
[[vk::binding(2, 0)]] StructuredBuffer<float4> constraint_rest;
[[vk::binding(3, 0)]] StructuredBuffer<float4> constraint_props;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> constraint_flags;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> constraint_lambdas;
[[vk::binding(6, 0)]] StructuredBuffer<float4> particle_reference;

bool cloth_hair_constraint_active(uint flags) {
    return (flags & 1u) != 0u && (flags & 4u) == 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_distance(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.constraint_count) return;
    uint c = cloth_hair_params.constraint_offset + local_index;
    uint flags = constraint_flags[c];
    if (!cloth_hair_constraint_active(flags)) return;
    uint4 ids = constraint_indices[c];
    float4 p0 = particle_predicted[ids.x];
    float4 p1 = particle_predicted[ids.y];
    float3 delta = p0.xyz - p1.xyz;
    float length_delta = length(delta);
    if (length_delta < 1e-8) return;
    float rest = abs(constraint_rest[c].x);
    float C = length_delta - rest;
    if ((flags & 2u) != 0u && C < 0.0) return;
    float w0 = max(0.0, p0.w);
    float w1 = max(0.0, p1.w);
    float alpha = max(0.0, constraint_props[c].x) * cloth_hair_params.inv_dt * cloth_hair_params.inv_dt;
    float denom = w0 + w1 + alpha;
    if (denom <= 1e-12) return;
    float lambda = constraint_lambdas[c];
    float damping = max(0.0, constraint_props[c].y + cloth_hair_params.constraint_damping);
    float d_lambda = (-C - alpha * lambda) / (denom + damping * cloth_hair_params.inv_dt);
    // Upper-bound XPBD uses a non-positive multiplier and releases it in slack.
    if ((flags & 16u) != 0u) d_lambda = min(0.0, lambda + d_lambda) - lambda;
    constraint_lambdas[c] = lambda + d_lambda;
    float3 correction = delta / length_delta * d_lambda;
    float max_correction = max(0.05, cloth_hair_params.thickness * 8.0);
    if (max_correction > 0.0) correction = clamp(correction, -max_correction, max_correction);
    particle_predicted[ids.x] = float4(p0.xyz + correction * w0, p0.w);
    particle_predicted[ids.y] = float4(p1.xyz - correction * w1, p1.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_bend(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.constraint_count) return;
    uint c = cloth_hair_params.constraint_offset + local_index;
    uint flags = constraint_flags[c];
    if (!cloth_hair_constraint_active(flags)) return;
    uint4 ids = constraint_indices[c];
    float4 p0 = particle_predicted[ids.x];
    float4 p1 = particle_predicted[ids.y];
    float4 p2 = particle_predicted[ids.z];
    float w0 = max(0.0, p0.w), w1 = max(0.0, p1.w), w2 = max(0.0, p2.w);
    if (ids.z == ids.w) {
        if (w0 + w1 + w2 <= 0.0) return;
        float3 edge0 = p2.xyz - p0.xyz, edge1 = p1.xyz - p2.xyz;
        float l0 = length(edge0), l1 = length(edge1);
        if (min(l0, l1) < 1e-7) return;
        float3 t0 = edge0 / l0, t1 = edge1 / l1;
        float3 turn = t0 - t1;
        float magnitude = sqrt(dot(turn, turn) + 1e-8);
        float3 n = turn / magnitude;
        float scale = constraint_rest[c].y;
        float C = scale * (magnitude - constraint_rest[c].x);
        // Project the derivative into each unit tangent's normal plane.
        float3 g0 = -(n - t0 * dot(t0, n)) * (scale / l0);
        float3 g1 = -(n - t1 * dot(t1, n)) * (scale / l1);
        float3 g2 = -g0 - g1;
        float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2);
        if (denom <= 1e-12) return;
        float alpha = max(0.0, constraint_props[c].x) * cloth_hair_params.inv_dt * cloth_hair_params.inv_dt;
        if (denom + alpha <= 1e-12) return;
        float lambda = constraint_lambdas[c];
        // Damp the bend rate measured from the immutable start of this substep.
        // gamma = 2*zeta*sqrt(alpha / effective_inverse_mass), with zeta = 0.7.
        float gamma = 1.4 * sqrt(alpha / denom);
        float rate_step = dot(g0, p0.xyz - particle_reference[ids.x].xyz)
                        + dot(g1, p1.xyz - particle_reference[ids.y].xyz)
                        + dot(g2, p2.xyz - particle_reference[ids.z].xyz);
        float d_lambda = (-C - alpha * lambda - gamma * rate_step) / ((1.0 + gamma) * denom + alpha);
        constraint_lambdas[c] = lambda + d_lambda;
        if (w0 > 0.0) particle_predicted[ids.x] = float4(p0.xyz + g0 * (w0 * d_lambda), p0.w);
        if (w1 > 0.0) particle_predicted[ids.y] = float4(p1.xyz + g1 * (w1 * d_lambda), p1.w);
        if (w2 > 0.0) particle_predicted[ids.z] = float4(p2.xyz + g2 * (w2 * d_lambda), p2.w);
        return;
    }
    float4 p3 = particle_predicted[ids.w];
    float w3 = max(0.0, p3.w);
    if (w0 + w1 + w2 + w3 <= 0.0) return;
    float3 edge = p1.xyz - p0.xyz;
    float edge_len_sq = dot(edge, edge);
    if (edge_len_sq < 1e-14) return;
    float edge_len = sqrt(edge_len_sq);
    float3 edge_dir = edge / edge_len;
    float3 d2 = p2.xyz - p0.xyz;
    float3 d3 = p3.xyz - p0.xyz;
    float3 raw_n0 = cross(edge, d2);
    float3 raw_n1 = cross(d3, edge);
    float area0 = length(raw_n0);
    float area1 = length(raw_n1);
    float hinge_height = max(1e-6, abs(constraint_rest[c].y));
    if (area0 < 0.05 * edge_len * hinge_height || area1 < 0.05 * edge_len * hinge_height) return;
    float3 n0 = raw_n0 / area0;
    float3 n1 = raw_n1 / area1;
    float sin_angle = dot(cross(n0, n1), edge_dir);
    float cos_angle = clamp(dot(n0, n1), -1.0, 1.0);
    float angle = atan2(sin_angle, cos_angle);
    float delta_angle = angle - constraint_rest[c].x;
    if (delta_angle > 3.14159265) delta_angle -= 6.28318530;
    if (delta_angle < -3.14159265) delta_angle += 6.28318530;
    float taper = min(1.0, max(0.0, (3.10 - abs(delta_angle)) * 2.0));
    if (taper <= 1e-5) return;
    float C = hinge_height * delta_angle * taper;
    float inv_edge_sq = 1.0 / edge_len_sq;
    float s2 = clamp(dot(d2, edge) * inv_edge_sq, -1.0, 2.0);
    float s3 = clamp(dot(d3, edge) * inv_edge_sq, -1.0, 2.0);
    float k2 = min(3.0, (hinge_height * edge_len) / area0);
    float k3 = min(3.0, (hinge_height * edge_len) / area1);
    float3 g2 = -n0 * k2;
    float3 g3 = -n1 * k3;
    float3 g1 = -g2 * s2 - g3 * s3;
    float3 g0 = -g1 - g2 - g3;
    float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + w3 * dot(g3, g3);
    float alpha = max(0.0, constraint_props[c].x) * cloth_hair_params.inv_dt * cloth_hair_params.inv_dt;
    if (denom + alpha <= 1e-12) return;
    float lambda = constraint_lambdas[c];
    float d_lambda = (-C - alpha * lambda) / (denom + alpha);
    constraint_lambdas[c] = lambda + d_lambda;
    particle_predicted[ids.x] = float4(p0.xyz + g0 * (w0 * d_lambda), p0.w);
    particle_predicted[ids.y] = float4(p1.xyz + g1 * (w1 * d_lambda), p1.w);
    particle_predicted[ids.z] = float4(p2.xyz + g2 * (w2 * d_lambda), p2.w);
    particle_predicted[ids.w] = float4(p3.xyz + g3 * (w3 * d_lambda), p3.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_pins_lra(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float4 target = particle_reference[i];
    float weight = saturate(target.w);
    if (cloth_hair_params.phase_mask == 2u &&
        (cloth_hair_params.flags & XPBD_HAIR_COMPLIANT_PIN) != 0u && weight < 0.999f) return;
    if (weight <= 0.0) return;
    float4 p = particle_predicted[i];
    if ((cloth_hair_params.flags & 32u) != 0u || weight >= 0.999) {
        p.xyz = target.xyz;
    } else {
        float blend = weight / (1.0 + max(0.0, cloth_hair_params.compliance) * cloth_hair_params.inv_dt * cloth_hair_params.inv_dt);
        p.xyz = lerp(p.xyz, target.xyz, blend);
    }
    particle_predicted[i] = p;
}
