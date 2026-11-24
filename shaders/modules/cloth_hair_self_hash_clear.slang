#include "../common/platform.slang"
#include "../common/cloth_hair_self_hash_contract.slang"

[[vk::push_constant]] ConstantBuffer<ClothHairSelfHashParams> self_hash_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> self_hash_counts;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> self_hash_offsets;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> self_hash_heads;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> self_hash_keys;

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_clear(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    uint table_size = self_hash_params.table_mask + 1u;
    if (i < table_size) {
        self_hash_counts[i] = 0u;
        self_hash_offsets[i] = 0u;
        self_hash_heads[i] = 0u;
    }
    if (i < self_hash_params.particle_count) self_hash_keys[i] = 0u;
}

