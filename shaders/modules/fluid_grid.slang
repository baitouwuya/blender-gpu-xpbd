#include "fluid_contract.slang"
#include "../common/counting_sort.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] StructuredBuffer<float4> input_positions;
[[vk::binding(1, 0)]] StructuredBuffer<float4> input_velocities;
[[vk::binding(2, 0)]] StructuredBuffer<uint> active;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> keys;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> counts;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> offsets;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> ranks;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> block_sums;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> block_offsets;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4> sorted_positions;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4> sorted_velocities;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> sorted_slots;

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_clear(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i < fluid_params.table_size) counts[i] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_count(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    FluidGridInfo grid = fluid_grid_info();
    uint cell = fluid_cell_index(fluid_cell(input_positions[i].xyz, grid), grid);
    keys[i] = cell;
    uint rank = 0u;
    InterlockedAdd(counts[cell], 1u, rank);
    ranks[i] = rank;
}

groupshared uint fluid_scan_block[1024];

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_scan_blocks(uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID) {
    uint lane = group_thread_id.x;
    uint block = group_id.x;
    uint base = block * 1024u;
    uint first = base + lane * 4u;
    fluid_scan_block[lane * 4u + 0u] = first + 0u < fluid_params.table_size ? counts[first + 0u] : 0u;
    fluid_scan_block[lane * 4u + 1u] = first + 1u < fluid_params.table_size ? counts[first + 1u] : 0u;
    fluid_scan_block[lane * 4u + 2u] = first + 2u < fluid_params.table_size ? counts[first + 2u] : 0u;
    fluid_scan_block[lane * 4u + 3u] = first + 3u < fluid_params.table_size ? counts[first + 3u] : 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 1u; stride < 1024u; stride <<= 1u) {
        const uint active = 1024u / (stride * 2u);
        for (uint i = lane; i < active; i += 256u) {
            uint index = (i + 1u) * stride * 2u - 1u;
            fluid_scan_block[index] += fluid_scan_block[index - stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        block_sums[block] = fluid_scan_block[1023u];
        fluid_scan_block[1023u] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 512u; stride > 0u; stride >>= 1u) {
        const uint active = 1024u / (stride * 2u);
        for (uint i = lane; i < active; i += 256u) {
            uint index = (i + 1u) * stride * 2u - 1u;
            uint value = fluid_scan_block[index - stride];
            fluid_scan_block[index - stride] = fluid_scan_block[index];
            fluid_scan_block[index] += value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (first + 0u < fluid_params.table_size) offsets[first + 0u] = fluid_scan_block[lane * 4u + 0u];
    if (first + 1u < fluid_params.table_size) offsets[first + 1u] = fluid_scan_block[lane * 4u + 1u];
    if (first + 2u < fluid_params.table_size) offsets[first + 2u] = fluid_scan_block[lane * 4u + 2u];
    if (first + 3u < fluid_params.table_size) offsets[first + 3u] = fluid_scan_block[lane * 4u + 3u];
}

groupshared uint fluid_scan_top[4096];

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_scan_top(uint3 group_thread_id : SV_GroupThreadID) {
    uint lane = group_thread_id.x;
    uint block_count = (fluid_params.table_size + 1023u) / 1024u;
    uint first = lane * 16u;
    for (uint j = 0u; j < 16u; ++j) {
        uint i = first + j;
        fluid_scan_top[i] = i < block_count ? block_sums[i] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 1u; stride < 4096u; stride <<= 1u) {
        const uint active = 4096u / (stride * 2u);
        for (uint i = lane; i < active; i += 256u) {
            uint index = (i + 1u) * stride * 2u - 1u;
            fluid_scan_top[index] += fluid_scan_top[index - stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) fluid_scan_top[4095u] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 2048u; stride > 0u; stride >>= 1u) {
        const uint active = 4096u / (stride * 2u);
        for (uint i = lane; i < active; i += 256u) {
            uint index = (i + 1u) * stride * 2u - 1u;
            uint value = fluid_scan_top[index - stride];
            fluid_scan_top[index - stride] = fluid_scan_top[index];
            fluid_scan_top[index] += value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint j = 0u; j < 16u; ++j) {
        uint i = first + j;
        if (i < block_count) block_offsets[i] = fluid_scan_top[i];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_scan_add(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i < fluid_params.table_size) {
        uint value = offsets[i] + block_offsets[i / 1024u];
        offsets[i] = value;
    }
    if (i == 0u) {
        uint block_count = (fluid_params.table_size + 1023u) / 1024u;
        uint total = block_count > 0u ? block_offsets[block_count - 1u] + block_sums[block_count - 1u] : 0u;
        offsets[fluid_params.table_size] = total;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_scatter(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    uint cell = keys[i];
    uint dst = offsets[cell + 1u] - 1u - ranks[i];
    if (dst >= fluid_params.active_capacity) return;
    sorted_positions[dst] = input_positions[i];
    sorted_velocities[dst] = input_velocities[i];
    sorted_slots[dst] = i;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_grid_refresh(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = offsets[fluid_params.table_size];
    if (tid >= live_count) return;
    uint slot = sorted_slots[tid];
    sorted_positions[tid] = input_positions[slot];
    sorted_velocities[tid] = input_velocities[slot];
}
