#include "../common/platform.slang"
#include "../common/cloth_hair_contract.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> particle_predicted;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> triangle_indices;
[[vk::binding(2, 0)]] StructuredBuffer<float4> constraint_rest;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> constraint_lambdas;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> constraint_flags;
[[vk::binding(5, 0)]] RWStructuredBuffer<XpbdExactAtomicFloat> volume_accum;
[[vk::binding(6, 0)]] RWStructuredBuffer<XpbdExactAtomicFloat> volume_gradient;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> volume_lambda_snapshot;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_volume_clear(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    xpbd_atomic_zero_exact_float(volume_gradient, i * 3u + 0u);
    xpbd_atomic_zero_exact_float(volume_gradient, i * 3u + 1u);
    xpbd_atomic_zero_exact_float(volume_gradient, i * 3u + 2u);
    if (local_index == 0u) {
        xpbd_atomic_zero_exact_float(volume_accum, 0);
        xpbd_atomic_zero_exact_float(volume_accum, 1);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_volume(uint3 dispatch_id : SV_DispatchThreadID) {
    uint t = dispatch_id.x;
    if (t >= cloth_hair_params.triangle_count || cloth_hair_params.constraint_count == 0u) return;
    uint c = cloth_hair_params.constraint_offset;
    if ((constraint_flags[c] & 1u) == 0u || (constraint_flags[c] & 4u) != 0u) return;
    float rest_volume = constraint_rest[c].x;
    if (abs(rest_volume) <= 1e-7 || cloth_hair_params.volume_compliance < 0.0) return;

    if (t == 0u) volume_lambda_snapshot[0] = constraint_lambdas[c];
    uint4 tri = triangle_indices[cloth_hair_params.triangle_offset + t];
    float3 a = particle_predicted[tri.x].xyz;
    float3 b = particle_predicted[tri.y].xyz;
    float3 cpos = particle_predicted[tri.z].xyz;
    float3 ga = cross(b, cpos) / 6.0;
    float3 gb = cross(cpos, a) / 6.0;
    float3 gc = cross(a, b) / 6.0;
    float volume = dot(a, cross(b, cpos)) / 6.0;
    xpbd_atomic_add_exact_float(volume_accum, 0u, volume);
    xpbd_atomic_add_exact_float(volume_gradient, tri.x * 3u + 0u, ga.x);
    xpbd_atomic_add_exact_float(volume_gradient, tri.x * 3u + 1u, ga.y);
    xpbd_atomic_add_exact_float(volume_gradient, tri.x * 3u + 2u, ga.z);
    xpbd_atomic_add_exact_float(volume_gradient, tri.y * 3u + 0u, gb.x);
    xpbd_atomic_add_exact_float(volume_gradient, tri.y * 3u + 1u, gb.y);
    xpbd_atomic_add_exact_float(volume_gradient, tri.y * 3u + 2u, gb.z);
    xpbd_atomic_add_exact_float(volume_gradient, tri.z * 3u + 0u, gc.x);
    xpbd_atomic_add_exact_float(volume_gradient, tri.z * 3u + 1u, gc.y);
    xpbd_atomic_add_exact_float(volume_gradient, tri.z * 3u + 2u, gc.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_volume_denom(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count || cloth_hair_params.constraint_count == 0u) return;
    uint c = cloth_hair_params.constraint_offset;
    if ((constraint_flags[c] & 1u) == 0u || (constraint_flags[c] & 4u) != 0u) return;
    float rest_volume = constraint_rest[c].x;
    if (abs(rest_volume) <= 1e-7 || cloth_hair_params.volume_compliance < 0.0) return;
    uint i = cloth_hair_params.particle_offset + local_index;
    float weight = max(0.0, particle_predicted[i].w);
    if (weight <= 0.0) return;
    float3 gradient = float3(
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 0u),
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 1u),
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 2u));
    float denom = weight * dot(gradient, gradient);
    if (denom > 0.0) xpbd_atomic_add_exact_float(volume_accum, 1u, denom);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_volume_apply(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= cloth_hair_params.particle_count || cloth_hair_params.constraint_count == 0u) return;
    uint c = cloth_hair_params.constraint_offset;
    if ((constraint_flags[c] & 1u) == 0u || (constraint_flags[c] & 4u) != 0u) return;
    float rest_volume = constraint_rest[c].x;
    if (abs(rest_volume) <= 1e-7 || cloth_hair_params.volume_compliance < 0.0) return;

    float volume = xpbd_atomic_decode_exact_float(volume_accum, 0u);
    float denom = xpbd_atomic_decode_exact_float(volume_accum, 1u);
    float target = rest_volume * max(0.05, cloth_hair_params.volume_scale);
    float C = volume - target;
    float alpha = cloth_hair_params.volume_compliance * cloth_hair_params.inv_dt * cloth_hair_params.inv_dt;
    float lambda = volume_lambda_snapshot[0];
    float d_lambda = (-C - alpha * lambda) / max(1e-12, denom + alpha);
    if (local_index == 0u) constraint_lambdas[c] = lambda + d_lambda;

    uint i = cloth_hair_params.particle_offset + local_index;
    float weight = max(0.0, particle_predicted[i].w);
    if (weight <= 0.0 || denom <= 1e-18) return;
    float3 gradient = float3(
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 0u),
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 1u),
        xpbd_atomic_decode_exact_float(volume_gradient, i * 3u + 2u));
    float4 p = particle_predicted[i];
    p.xyz += gradient * (weight * d_lambda);
    particle_predicted[i] = p;
}
