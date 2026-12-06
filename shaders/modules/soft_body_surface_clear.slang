// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"

[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> surface_hash_heads;

[shader("compute")] [numthreads(256,1,1)]
void soft_body_surface_hash_clear(uint3 tid:SV_DispatchThreadID) {
    if (tid.x >= sb.surface_hash_size) return;
    surface_hash_heads[tid.x] = 0xffffffffu;
}
