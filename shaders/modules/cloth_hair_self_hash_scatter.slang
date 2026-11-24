#include "../common/platform.slang"
#include "../common/cloth_hair_self_hash_contract.slang"

[[vk::push_constant]] ConstantBuffer<ClothHairSelfHashParams> self_hash_params;
[[vk::binding(0, 0)]] StructuredBuffer<uint> self_hash_scatter_keys;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> self_hash_scatter_heads;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> self_hash_scatter_indices;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> self_hash_scatter_meta;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_scatter(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= self_hash_params.particle_count) return;
    uint phase = self_hash_scatter_meta[i].z;
    if ((phase & (XPBD_PHASE_CLOTH | XPBD_PHASE_HAIR)) == 0u) return;
    uint key = self_hash_scatter_keys[i];
    uint dst = 0u;
    InterlockedAdd(self_hash_scatter_heads[key], 1u, dst);
    self_hash_scatter_indices[dst] = i;
}

