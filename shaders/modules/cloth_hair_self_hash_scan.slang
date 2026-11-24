#include "../common/platform.slang"
#include "../common/cloth_hair_self_hash_contract.slang"

[[vk::push_constant]] ConstantBuffer<ClothHairSelfHashParams> self_hash_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> self_hash_scan_primary;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> self_hash_scan_offsets;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> self_hash_scan_secondary;

groupshared uint self_hash_scan_temp_512[512];
groupshared uint self_hash_scan_temp_2048[2048];

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_scan_blocks(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID
) {
    uint tid = group_thread_id.x;
    uint base = group_id.x * 512u;
    uint ai = tid;
    uint bi = tid + 256u;
    uint table_size = self_hash_params.table_mask + 1u;

    self_hash_scan_temp_512[ai] = (base + ai < table_size) ? self_hash_scan_primary[base + ai] : 0u;
    self_hash_scan_temp_512[bi] = (base + bi < table_size) ? self_hash_scan_primary[base + bi] : 0u;

    uint offset = 1u;
    for (uint d = 256u; d > 0u; d >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (tid < d) {
            uint i1 = offset * (2u * tid + 1u) - 1u;
            uint i2 = offset * (2u * tid + 2u) - 1u;
            self_hash_scan_temp_512[i2] += self_hash_scan_temp_512[i1];
        }
        offset <<= 1u;
    }

    if (tid == 0u) {
        self_hash_scan_secondary[group_id.x] = self_hash_scan_temp_512[511];
        self_hash_scan_temp_512[511] = 0u;
    }

    for (uint d = 1u; d < 512u; d <<= 1u) {
        offset >>= 1u;
        GroupMemoryBarrierWithGroupSync();
        if (tid < d) {
            uint i1 = offset * (2u * tid + 1u) - 1u;
            uint i2 = offset * (2u * tid + 2u) - 1u;
            uint value = self_hash_scan_temp_512[i1];
            self_hash_scan_temp_512[i1] = self_hash_scan_temp_512[i2];
            self_hash_scan_temp_512[i2] += value;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (base + ai < table_size) self_hash_scan_offsets[base + ai] = self_hash_scan_temp_512[ai];
    if (base + bi < table_size) self_hash_scan_offsets[base + bi] = self_hash_scan_temp_512[bi];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_scan_top(uint3 group_thread_id : SV_GroupThreadID) {
    uint tid = group_thread_id.x;
    uint table_size = self_hash_params.table_mask + 1u;
    uint block_count = (table_size + 511u) / 512u;

    for (uint k = 0u; k < 8u; ++k) {
        uint index = tid + k * 256u;
        self_hash_scan_temp_2048[index] = (index < block_count) ? self_hash_scan_primary[index] : 0u;
    }

    uint offset = 1u;
    for (uint d = 1024u; d > 0u; d >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        for (uint w = tid; w < d; w += 256u) {
            uint i1 = offset * (2u * w + 1u) - 1u;
            uint i2 = offset * (2u * w + 2u) - 1u;
            self_hash_scan_temp_2048[i2] += self_hash_scan_temp_2048[i1];
        }
        offset <<= 1u;
    }

    if (tid == 0u) self_hash_scan_temp_2048[2047] = 0u;

    for (uint d = 1u; d < 2048u; d <<= 1u) {
        offset >>= 1u;
        GroupMemoryBarrierWithGroupSync();
        for (uint w = tid; w < d; w += 256u) {
            uint i1 = offset * (2u * w + 1u) - 1u;
            uint i2 = offset * (2u * w + 2u) - 1u;
            uint value = self_hash_scan_temp_2048[i1];
            self_hash_scan_temp_2048[i1] = self_hash_scan_temp_2048[i2];
            self_hash_scan_temp_2048[i2] += value;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 0u; k < 8u; ++k) {
        uint index = tid + k * 256u;
        if (index < block_count) {
            // Keep an inclusive block prefix so the final pass can write the
            // total count to offsets[table_size] without another reduction.
            self_hash_scan_primary[index] = self_hash_scan_temp_2048[index] + self_hash_scan_primary[index];
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_self_hash_scan_add(
    uint3 group_id : SV_GroupID,
    uint3 group_thread_id : SV_GroupThreadID
) {
    uint tid = group_thread_id.x;
    uint block = group_id.x;
    uint base = block * 512u;
    uint add_value = block == 0u ? 0u : self_hash_scan_primary[block - 1u];
    uint table_size = self_hash_params.table_mask + 1u;
    uint ai = base + tid;
    uint bi = ai + 256u;

    if (ai < table_size) {
        uint value = self_hash_scan_offsets[ai] + add_value;
        self_hash_scan_offsets[ai] = value;
        self_hash_scan_secondary[ai] = value;
    }
    if (bi < table_size) {
        uint value = self_hash_scan_offsets[bi] + add_value;
        self_hash_scan_offsets[bi] = value;
        self_hash_scan_secondary[bi] = value;
    }
    if (block == 0u && tid == 0u) {
        self_hash_scan_offsets[table_size] = self_hash_scan_primary[(table_size + 511u) / 512u - 1u];
    }
}

