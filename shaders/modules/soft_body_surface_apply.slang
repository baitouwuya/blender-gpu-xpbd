// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"

[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> pred;
[[vk::binding(1,0)]] RWStructuredBuffer<XpbdAtomicScalar> accum;
[[vk::binding(2,0)]] StructuredBuffer<uint4> meta;

[shader("compute")] [numthreads(256,1,1)]
void soft_body_surface_apply(uint3 tid:SV_DispatchThreadID) {
    if (tid.x >= sb.particle_count) return;

    uint i = sb.particle_offset + tid.x;
    float weight = max(decode_atomic_float(accum, i * 8u + 7u), 1.0);
    float3 dp = float3(
        decode_atomic_float(accum, i * 8u + 0u),
        decode_atomic_float(accum, i * 8u + 1u),
        decode_atomic_float(accum, i * 8u + 2u)) / weight;

    float max_step = max(0.01, 0.5 * max(sb.surface_cell_size, 0.02));
    float dp_length = length(dp);
    if (dp_length > max_step) dp *= max_step / dp_length;

    if ((meta[i].w & 256u) != 0u && all(isfinite(dp))) {
        float4 p = pred[i];
        p.xyz += dp;
        pred[i] = p;
    }

    for (uint lane = 0u; lane < 8u; ++lane)
        accum[i * 8u + lane] = 0;
}
