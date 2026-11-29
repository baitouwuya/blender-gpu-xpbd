#include "../common/platform.slang"
#include "../common/spatial_hash.slang"
#include "../common/cloth_hair_self_hash_contract.slang"

struct ClothHairSelfCollisionParams {
    uint particle_offset;
    uint particle_count;
    uint table_mask;
    uint phase_mask;
    float inv_cell_size;
    float thickness;
    float dt;
    float reserved;
};

[[vk::push_constant]] ConstantBuffer<ClothHairSelfCollisionParams> self_collision_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<float4> self_collision_positions;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> self_collision_meta;
[[vk::binding(2, 0)]] StructuredBuffer<uint> self_collision_indices;
[[vk::binding(3, 0)]] StructuredBuffer<uint> self_collision_offsets;
[[vk::binding(4, 0)]] StructuredBuffer<uint> self_1ring_offsets;
[[vk::binding(5, 0)]] StructuredBuffer<uint> self_1ring_ids;
[[vk::binding(6, 0)]] StructuredBuffer<float4> self_collision_snapshot;

bool is_direct_neighbor(uint begin, uint end, uint candidate) {
    while (begin < end) {
        uint mid = begin + (end - begin) / 2u;
        uint id = self_1ring_ids[mid];
        if (id == candidate) return true;
        if (id < candidate) begin = mid + 1u;
        else end = mid;
    }
    return false;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_hair_solve_self_collision(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= self_collision_params.particle_count) return;
    uint i = self_collision_params.particle_offset + local_index;
    float4 pi = self_collision_snapshot[i];
    if (pi.w <= 0.0) return;
    uint phase_i = self_collision_meta[i].z;
    if ((phase_i & self_collision_params.phase_mask) == 0u) return;
    int3 cell = xpbd_hash_coord(pi.xyz, self_collision_params.inv_cell_size);
    float min_distance = max(1e-5, self_collision_params.thickness * 2.0);
    float3 correction = float3(0.0, 0.0, 0.0);
    uint contacts = 0u;
    uint row_begin = self_1ring_offsets[i];
    uint row_end = self_1ring_offsets[i + 1u];
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int3 neighbor_cell = cell + int3(dx, dy, dz);
                uint key = xpbd_hash_cell(neighbor_cell, 0u, self_collision_params.table_mask);
                uint begin = self_collision_offsets[key];
                uint end = self_collision_offsets[key + 1u];
                for (uint cursor = begin; cursor < end; ++cursor) {
                    uint j = self_collision_indices[cursor];
                    if (j == i) continue;
                    uint4 mj = self_collision_meta[j];
                    if ((mj.z & self_collision_params.phase_mask) == 0u) continue;
                    float4 pj = self_collision_snapshot[j];
                    float3 delta = pi.xyz - pj.xyz;
                    float distance_sq = dot(delta, delta);
                    if (distance_sq >= min_distance * min_distance || distance_sq <= 1e-12) continue;
                    // Distinct stencil cells can share a bucket. Count a contact in its own cell only.
                    if (any(xpbd_hash_coord(pj.xyz, self_collision_params.inv_cell_size) != neighbor_cell)) continue;
                    if (is_direct_neighbor(row_begin, row_end, j)) continue;
                    float distance = sqrt(distance_sq);
                    float3 normal = delta / distance;
                    float wj = max(0.0, pj.w);
                    float share = pi.w / max(1e-8, pi.w + wj);
                    correction += normal * ((min_distance - distance) * share);
                    contacts += 1u;
                }
            }
        }
    }
    if (contacts > 0u) {
        float max_correction = max(min_distance, self_collision_params.thickness * 4.0);
        correction = clamp(correction / float(contacts), -max_correction, max_correction);
        self_collision_positions[i] = float4(pi.xyz + correction, pi.w);
    }
}

