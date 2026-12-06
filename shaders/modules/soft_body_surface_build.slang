// SPDX-License-Identifier: GPL-2.0-or-later
#include "../common/phase3_contract.slang"

[[vk::push_constant]] ConstantBuffer<XpbdSoftBodyParams> sb;
[[vk::binding(0,0)]] StructuredBuffer<float4> pred;
[[vk::binding(1,0)]] StructuredBuffer<uint4> surface_triangles;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> surface_hash_heads;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> surface_hash_next;

uint soft_body_surface_hash_cell(int3 cell) {
    uint h = uint(cell.x) * 73856093u;
    h ^= uint(cell.y) * 19349663u;
    h ^= uint(cell.z) * 83492791u;
    return h & max(sb.surface_hash_size > 1u ? sb.surface_hash_size - 1u : 0u, 0u);
}

[shader("compute")] [numthreads(256,1,1)]
void soft_body_surface_hash_build(uint3 tid:SV_DispatchThreadID) {
    if (tid.x >= sb.surface_count || sb.surface_hash_size == 0u) return;

    uint tri_index = sb.surface_offset + tid.x;
    uint4 tri = surface_triangles[tri_index];
    float3 a = pred[tri.x].xyz;
    float3 b = pred[tri.y].xyz;
    float3 c = pred[tri.z].xyz;
    float3 centroid = (a + b + c) / 3.0;
    int3 cell = int3(floor(centroid / max(sb.surface_cell_size, 1e-6)));
    uint slot = soft_body_surface_hash_cell(cell);

    uint old_head = 0xffffffffu;
    InterlockedExchange(surface_hash_heads[slot], tri_index, old_head);
    surface_hash_next[tri_index] = old_head;
}
