#include "../common/platform.slang"
#include "../common/spatial_hash.slang"
#include "../common/cloth_hair_self_hash_contract.slang"

[[vk::push_constant]] ConstantBuffer<ClothHairSelfHashParams> self_hash_params;
[[vk::binding(0, 0)]] StructuredBuffer<float4> self_hash_positions;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> self_hash_meta;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> self_hash_particle_keys;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> self_hash_particle_counts;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_count(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= self_hash_params.particle_count) return;
    uint phase = self_hash_meta[i].z;
    if ((phase & (XPBD_PHASE_CLOTH | XPBD_PHASE_HAIR)) == 0u) return;
    int3 cell = xpbd_hash_coord(self_hash_positions[i].xyz, self_hash_params.inv_cell_size);
    uint key = xpbd_hash_cell(cell, 0u, self_hash_params.table_mask);
    self_hash_particle_keys[i] = key;
    InterlockedAdd(self_hash_particle_counts[key], 1u);
}

