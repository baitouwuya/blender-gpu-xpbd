#include "fluid_contract.slang"

[[vk::push_constant]] ConstantBuffer<FluidParams> fluid_params;
[[vk::binding(0, 0)]] StructuredBuffer<uint> active;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> particle_velocities;
[[vk::binding(2, 0)]] StructuredBuffer<float4> particle_predicted;
[[vk::binding(3, 0)]] StructuredBuffer<float4> sorted_positions;
[[vk::binding(4, 0)]] StructuredBuffer<float4> sorted_velocities;
[[vk::binding(5, 0)]] StructuredBuffer<uint> sorted_slots;
[[vk::binding(6, 0)]] StructuredBuffer<uint> cell_offsets;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> particle_meta;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> particle_positions;
[[vk::binding(9, 0)]] RWStructuredBuffer<float4> particle_previous;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4> vorticity_buffer;

float fluid_post_poly6_base(float distance_sq, float h) {
    return max(0.0, 1.0 - distance_sq / max(h * h, 1e-12));
}

float3 fluid_post_spiky_gradient(float3 delta, float distance_sq, float h) {
    if (distance_sq <= 1e-10) return float3(0.0, 0.0, 0.0);
    float inv_distance = rsqrt(distance_sq);
    float distance = distance_sq * inv_distance;
    if (distance >= h) return float3(0.0, 0.0, 0.0);
    float q = max(0.0, 1.0 - distance / h);
    return -delta * (q * q * inv_distance / max(h * h, 1e-12));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_commit(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= fluid_params.active_capacity || active[i] == 0u || (particle_meta[i].z & XPBD_PHASE_FLUID) == 0u) return;
    float4 old_p = particle_positions[i];
    float4 next_p = particle_predicted[i];
    particle_previous[i] = old_p;
    particle_positions[i] = next_p;
    particle_velocities[i].xyz = (next_p.xyz - old_p.xyz) * fluid_params.inv_dt;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_vorticity(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    float3 p = sorted_positions[tid].xyz;
    float3 v = sorted_velocities[tid].xyz;
    float h = max(fluid_params.support_radius, 1e-4);
    FluidGridInfo grid = fluid_grid_info();
    int3 center = fluid_cell(p, grid);
    int3 lo = max(center - 1, int3(0));
    int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    uint width = uint(hi.x - lo.x + 1);
    float3 curl = float3(0.0, 0.0, 0.0);
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            uint begin = cell_offsets[row];
            uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                float3 delta = p - sorted_positions[n].xyz;
                float distance_sq = dot(delta, delta);
                float w = fluid_post_poly6_base(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                curl += cross(fluid_post_spiky_gradient(delta, distance_sq, h), sorted_velocities[n].xyz - v);
            }
        }
    }
    vorticity_buffer[tid] = float4(curl, length(curl));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluid_velocity_post(uint3 dispatch_id : SV_DispatchThreadID) {
    uint tid = dispatch_id.x;
    uint live_count = cell_offsets[fluid_params.table_size];
    if (tid >= live_count) return;

    uint slot = sorted_slots[tid];
    float3 p = sorted_positions[tid].xyz;
    float3 v = sorted_velocities[tid].xyz;
    float h = max(fluid_params.support_radius, 1e-4);
    FluidGridInfo grid = fluid_grid_info();
    int3 center = fluid_cell(p, grid);
    int3 lo = max(center - 1, int3(0));
    int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    uint width = uint(hi.x - lo.x + 1);
    bool use_vorticity = fluid_params.vorticity > 0.0;
    float4 omega_i = use_vorticity ? vorticity_buffer[tid] : float4(0.0, 0.0, 0.0, 0.0);
    float3 xsph_sum = float3(0.0, 0.0, 0.0);
    float3 eta = float3(0.0, 0.0, 0.0);
    float xsph_total = 1.0;
    uint neighbor_count = 0u;
    float max_neighbor_speed_sq = dot(v, v);

    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            uint begin = cell_offsets[row];
            uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                float3 delta = p - sorted_positions[n].xyz;
                float distance_sq = dot(delta, delta);
                float base = fluid_post_poly6_base(distance_sq, h);
                if (base <= 0.0f || n == tid) continue;
                ++neighbor_count;
                float3 neighbor_v = sorted_velocities[n].xyz;
                max_neighbor_speed_sq = max(max_neighbor_speed_sq, dot(neighbor_v, neighbor_v));
                if (fluid_params.xsph_blend > 0.0) {
                    float weight = base * base * base;
                    xsph_total += weight;
                    xsph_sum += (neighbor_v - v) * weight;
                }
                if (use_vorticity) {
                    float dw = vorticity_buffer[n].w - omega_i.w;
                    eta += fluid_post_spiky_gradient(delta, distance_sq, h) * dw;
                }
            }
        }
    }

    float3 next_v = v;
    if (fluid_params.xsph_blend > 0.0) next_v += xsph_sum * (fluid_params.xsph_blend / xsph_total);
    if (use_vorticity && neighbor_count >= 8u) {
        float eta_sq = dot(eta, eta);
        if (eta_sq > 1e-8) {
            float3 normal = eta * rsqrt(eta_sq);
            float3 dv = cross(normal, omega_i.xyz) * (fluid_params.vorticity * fluid_params.dt);
            float cap = 0.25 * sqrt(max_neighbor_speed_sq);
            float dv_sq = dot(dv, dv);
            if (dv_sq > cap * cap && dv_sq > 1e-12) dv *= cap * rsqrt(dv_sq);
            next_v += dv;
        }
    }
    if (all(isfinite(next_v))) particle_velocities[slot].xyz = next_v;
}
