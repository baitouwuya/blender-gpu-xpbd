#include "fluid_contract.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] RWStructuredBuffer<float> lambda_density;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_delta;
[[vk::binding(2, 0)]] StructuredBuffer<float4> sorted_positions;
[[vk::binding(3, 0)]] StructuredBuffer<uint> sorted_slots;
[[vk::binding(4, 0)]] StructuredBuffer<uint> cell_offsets;

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_density(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    uint slot = sorted_slots[tid];
    float3 p = sorted_positions[tid].xyz;
    float h = fluid_support_radius();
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
                float3 grad = fluid_spiky_gradient(delta, distance_sq, h, slot, sorted_slots[n]);
                grad_sum += grad;
                grad_sq_sum += dot(grad, grad);
            }
        }
    }

    // rho/rho0 for equal-mass particles calibrated on the rest lattice. The
    // physical rho0 sets particle mass in the rigid/coupling passes, and cancels here.
    float constraint = density / FLUID_REST_POLY6_SUM - 1.0;
    float alpha = fluid_params.density_alpha;
    float previous = lambda_density[slot];
    float delta_lambda = (-constraint - alpha * previous) /
        (grad_sq_sum + dot(grad_sum, grad_sum) + alpha + 1e-6);
    float current = min(0.0, previous + FLUID_DENSITY_RELAXATION * delta_lambda);
    lambda_density[slot] = current;
    pos_delta[tid] = float4(p, current - previous);
}
