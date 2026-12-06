#include <metal_stdlib>
using namespace metal;

struct FluidGridParamsOverride {
    float obstacle_margin, obstacle_friction;
    uint active_capacity, table_size;
    uint frame_index, rigid_count, bvh_node_count, field_count;
    float dt;
    uint stage;
    float rest_density, particle_radius;
    float inv_frame_dt, density_alpha, pair_separation, surface_separation;
    float xsph_blend, vorticity, gravity_x, gravity_y;
    float gravity_z, domain_min_x, domain_min_y, domain_min_z;
    float domain_max_x, domain_max_y, domain_max_z;
    float collider_pose;
    uint emitter_count, outflow_count, grid_ny;
    uint grid_nz;
};
static_assert(sizeof(FluidGridParamsOverride) == 128, "FluidParamsHost ABI width mismatch");

struct FluidGridBuildOverride {
    uint nx, ny, nz;
    float3 cell_size;
};

inline FluidGridBuildOverride fluid_grid_override(constant FluidGridParamsOverride& k) {
    FluidGridBuildOverride grid;
    grid.ny = max(1u, k.grid_ny);
    grid.nz = max(1u, k.grid_nz);
    grid.nx = max(1u, k.table_size / (grid.ny * grid.nz));
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    const float3 upper(k.domain_max_x, k.domain_max_y, k.domain_max_z);
    const float3 minimum(4.0f * k.particle_radius);
    grid.cell_size = max(max(upper - lower, minimum) / float3(grid.nx, grid.ny, grid.nz), minimum);
    return grid;
}

inline uint fluid_grid_cell(float3 p, constant FluidGridParamsOverride& k, FluidGridBuildOverride grid) {
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    const int3 cell = clamp(int3(floor((p - lower) / grid.cell_size)),
                            int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
    return uint(cell.x) + grid.nx * (uint(cell.y) + grid.ny * uint(cell.z));
}

kernel void fluid_grid_clear_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    device uint* counts [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < k.table_size) counts[tid] = 0u;
}

kernel void fluid_grid_count_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device float4* input_positions [[buffer(1)]],
    const device uint* active [[buffer(3)]],
    const device uint4* particle_meta [[buffer(4)]],
    device uint* keys [[buffer(5)]],
    device atomic_uint* counts [[buffer(6)]],
    device uint* ranks [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= k.active_capacity || active[tid] == 0u || (particle_meta[tid].z & (1u << 2u)) == 0u) return;
    const FluidGridBuildOverride grid = fluid_grid_override(k);
    const uint cell = fluid_grid_cell(input_positions[tid].xyz, k, grid);
    keys[tid] = cell;
    ranks[tid] = atomic_fetch_add_explicit(&counts[cell], 1u, memory_order_relaxed);
}

kernel void fluid_grid_scan_blocks_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device uint* counts [[buffer(6)]],
    device uint* offsets [[buffer(7)]],
    device uint* block_sums [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint block [[threadgroup_position_in_grid]]) {
    threadgroup uint scan[1024];
    const uint base = block * 1024u + tid * 4u;
    scan[tid * 4u + 0u] = base + 0u < k.table_size ? counts[base + 0u] : 0u;
    scan[tid * 4u + 1u] = base + 1u < k.table_size ? counts[base + 1u] : 0u;
    scan[tid * 4u + 2u] = base + 2u < k.table_size ? counts[base + 2u] : 0u;
    scan[tid * 4u + 3u] = base + 3u < k.table_size ? counts[base + 3u] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 1024u; stride <<= 1u) {
        const uint active = 1024u / (stride * 2u);
        for (uint i = tid; i < active; i += 256u) {
            const uint index = (i + 1u) * stride * 2u - 1u;
            scan[index] += scan[index - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        block_sums[block] = scan[1023u];
        scan[1023u] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512u; stride > 0u; stride >>= 1u) {
        const uint active = 1024u / (stride * 2u);
        for (uint i = tid; i < active; i += 256u) {
            const uint index = (i + 1u) * stride * 2u - 1u;
            const uint value = scan[index - stride];
            scan[index - stride] = scan[index];
            scan[index] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (base + 0u < k.table_size) offsets[base + 0u] = scan[tid * 4u + 0u];
    if (base + 1u < k.table_size) offsets[base + 1u] = scan[tid * 4u + 1u];
    if (base + 2u < k.table_size) offsets[base + 2u] = scan[tid * 4u + 2u];
    if (base + 3u < k.table_size) offsets[base + 3u] = scan[tid * 4u + 3u];
}

kernel void fluid_grid_scan_top_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device uint* block_sums [[buffer(9)]],
    device uint* block_offsets [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint scan[4096];
    const uint block_count = (k.table_size + 1023u) / 1024u;
    const uint first = tid * 16u;
    for (uint j = 0u; j < 16u; ++j) {
        const uint i = first + j;
        scan[i] = i < block_count ? block_sums[i] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 4096u; stride <<= 1u) {
        const uint active = 4096u / (stride * 2u);
        for (uint i = tid; i < active; i += 256u) {
            const uint index = (i + 1u) * stride * 2u - 1u;
            scan[index] += scan[index - stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) scan[4095u] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 2048u; stride > 0u; stride >>= 1u) {
        const uint active = 4096u / (stride * 2u);
        for (uint i = tid; i < active; i += 256u) {
            const uint index = (i + 1u) * stride * 2u - 1u;
            const uint value = scan[index - stride];
            scan[index - stride] = scan[index];
            scan[index] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0u; j < 16u; ++j) {
        const uint i = first + j;
        if (i < block_count) block_offsets[i] = scan[i];
    }
}

kernel void fluid_grid_scan_add_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    device uint* offsets [[buffer(7)]],
    const device uint* block_sums [[buffer(9)]],
    const device uint* block_offsets [[buffer(10)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < k.table_size) offsets[tid] += block_offsets[tid / 1024u];
    if (tid == 0u) {
        const uint blocks = (k.table_size + 1023u) / 1024u;
        offsets[k.table_size] = blocks > 0u ? block_offsets[blocks - 1u] + block_sums[blocks - 1u] : 0u;
    }
}

kernel void fluid_grid_scatter_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device float4* input_positions [[buffer(1)]],
    const device float4* input_velocities [[buffer(2)]],
    const device uint* active [[buffer(3)]],
    const device uint4* particle_meta [[buffer(4)]],
    const device uint* keys [[buffer(5)]],
    const device uint* offsets [[buffer(7)]],
    const device uint* ranks [[buffer(8)]],
    device float4* sorted_positions [[buffer(11)]],
    device float4* sorted_velocities [[buffer(12)]],
    device uint* sorted_slots [[buffer(13)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= k.active_capacity || active[tid] == 0u || (particle_meta[tid].z & (1u << 2u)) == 0u) return;
    const uint cell = keys[tid];
    const uint dst = offsets[cell + 1u] - 1u - ranks[tid];
    if (dst >= k.active_capacity) return;
    sorted_positions[dst] = input_positions[tid];
    sorted_velocities[dst] = input_velocities[tid];
    sorted_slots[dst] = tid;
}

kernel void fluid_grid_refresh_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device float4* input_positions [[buffer(1)]],
    const device float4* input_velocities [[buffer(2)]],
    const device uint* offsets [[buffer(7)]],
    device float4* sorted_positions [[buffer(11)]],
    device float4* sorted_velocities [[buffer(12)]],
    const device uint* sorted_slots [[buffer(13)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= offsets[k.table_size]) return;
    const uint slot = sorted_slots[tid];
    sorted_positions[tid] = input_positions[slot];
    sorted_velocities[tid] = input_velocities[slot];
}
