#include "fluid_contract.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<float> lambda_density;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_delta;
[[vk::binding(2, 0)]] StructuredBuffer<float4> sorted_positions;
[[vk::binding(3, 0)]] StructuredBuffer<uint> sorted_slots;
[[vk::binding(4, 0)]] StructuredBuffer<uint> cell_offsets;

float fluid_poly6_base(float distance_sq, float h) {
    return max(0.0, 1.0 - distance_sq / max(h * h, 1e-12));
}

float3 fluid_spiky_gradient(float3 delta, float distance_sq, float h) {
    if (distance_sq <= 1e-10) return float3(0.0, 0.0, 0.0);
    float inv_distance = rsqrt(distance_sq);
    float distance = distance_sq * inv_distance;
    if (distance >= h) return float3(0.0, 0.0, 0.0);
    float q = max(0.0, 1.0 - distance / h);
    return -delta * (q * q / max(h * h, 1e-12));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_density(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    uint slot = sorted_slots[tid];
    float3 p = sorted_positions[tid].xyz;
    float h = max(fluid_params.support_radius, 1e-4);
    FluidGridInfo grid = fluid_grid_info();
    int3 center = fluid_cell(p, grid);
    int3 lo = max(center - 1, int3(0));
    int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    uint width = uint(hi.x - lo.x + 1);

    float density = 1.0;
    float3 grad_sum = float3(0.0, 0.0, 0.0);
    float grad_sq_sum = 0.0;
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            uint begin = cell_offsets[row];
            uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                float3 delta = p - sorted_positions[n].xyz;
                float distance_sq = dot(delta, delta);
                float w = fluid_poly6_base(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                density += w * w * w;
                float3 grad = fluid_spiky_gradient(delta, distance_sq, h);
                grad_sum += grad;
                grad_sq_sum += dot(grad, grad);
            }
        }
    }

    float target_density = fluid_params.rest_density > 10.0 ? 1.0 : max(fluid_params.rest_density, 1e-3);
    float constraint = density / target_density - 1.0;
    float alpha = fluid_params.compliance / max(fluid_params.dt * fluid_params.dt, 1e-12);
    float previous = lambda_density[slot];
    float delta_lambda = (-constraint - alpha * previous) /
        (grad_sq_sum + dot(grad_sum, grad_sum) + alpha + 1e-6);
    float current = min(0.0, previous + fluid_params.relaxation * delta_lambda);
    if (!isfinite(current)) current = 0.0;
    lambda_density[slot] = current;
    pos_delta[tid] = float4(p, current - previous);
}
