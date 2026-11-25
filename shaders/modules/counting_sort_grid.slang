#include "../common/platform.slang"
#include "../common/counting_sort.slang"

struct CountingSortParams {
    uint count;
    uint table_size;
    float inv_cell_size;
    uint reserved;
};

[[vk::push_constant]] ConstantBuffer<CountingSortParams> counting_sort_params;
[[vk::binding(0, 0)]] StructuredBuffer<float4> input_positions;
[[vk::binding(1, 0)]] StructuredBuffer<float4> input_velocities;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> keys;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> counts;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> offsets;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> sorted_positions;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> sorted_velocities;

[shader("compute")]
[numthreads(256, 1, 1)]
void counting_sort_clear(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i < counting_sort_params.table_size) counts[i] = 0u;
    if (i < counting_sort_params.count) keys[i] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void counting_sort_count(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= counting_sort_params.count) return;
    uint key = xpbd_grid_key(input_positions[i], counting_sort_params.inv_cell_size, counting_sort_params.table_size - 1u);
    keys[i] = key;
    InterlockedAdd(counts[key], 1u);
}

groupshared uint counting_sort_scan_shared[512];

[shader("compute")]
[numthreads(256, 1, 1)]
void counting_sort_scan(uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID) {
    uint lane = group_thread_id.x;
    uint base = group_id.x * 512u;
    counting_sort_scan_shared[lane] = base + lane < counting_sort_params.table_size ? counts[base + lane] : 0u;
    counting_sort_scan_shared[lane + 256u] = base + lane + 256u < counting_sort_params.table_size ? counts[base + lane + 256u] : 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 1u; stride < 512u; stride <<= 1u) {
        uint index = (lane + 1u) * stride * 2u - 1u;
        if (index < 512u) counting_sort_scan_shared[index] += counting_sort_scan_shared[index - stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) counting_sort_scan_shared[511u] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 256u; stride > 0u; stride >>= 1u) {
        uint index = (lane + 1u) * stride * 2u - 1u;
        if (index < 512u) {
            uint value = counting_sort_scan_shared[index - stride];
            counting_sort_scan_shared[index - stride] = counting_sort_scan_shared[index];
            counting_sort_scan_shared[index] += value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (base + lane < counting_sort_params.table_size) offsets[base + lane] = counting_sort_scan_shared[lane];
    if (base + lane + 256u < counting_sort_params.table_size) offsets[base + lane + 256u] = counting_sort_scan_shared[lane + 256u];
    if (base + lane == 0u) offsets[counting_sort_params.table_size] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void counting_sort_scatter(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= counting_sort_params.count) return;
    uint dst = 0u;
    InterlockedAdd(offsets[keys[i]], 1u, dst);
    sorted_positions[dst] = input_positions[i];
    sorted_velocities[dst] = input_velocities[i];
}
