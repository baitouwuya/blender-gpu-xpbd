#include "../common/platform.slang"
#include "../common/bvh.slang"

struct SharedBvhRefitParams {
    uint level_offset;
    uint level_count;
    uint vertex_count;
    uint reserved;
};

[[vk::push_constant]] ConstantBuffer<SharedBvhRefitParams> shared_bvh_refit_params;
[[vk::binding(0, 0)]] StructuredBuffer<uint> level_nodes;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> topology;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> bounds;

[shader("compute")]
[numthreads(256, 1, 1)]
void shared_bvh_refit_level(uint3 dispatch_id : SV_DispatchThreadID) {
    uint local_index = dispatch_id.x;
    if (local_index >= shared_bvh_refit_params.level_count) return;
    uint node = level_nodes[shared_bvh_refit_params.level_offset + local_index];
    uint4 top = topology[node];
    float3 lmn = bounds[top.x * 2u + 0u].xyz;
    float3 rmn = bounds[top.y * 2u + 0u].xyz;
    float3 lmx = bounds[top.x * 2u + 1u].xyz;
    float3 rmx = bounds[top.y * 2u + 1u].xyz;
    bounds[node * 2u + 0u] = float4(min(lmn, rmn), 0.0);
    bounds[node * 2u + 1u] = float4(max(lmx, rmx), 0.0);
}
