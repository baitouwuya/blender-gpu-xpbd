#include <metal_stdlib>
using namespace metal;

struct FluidGridParamsOverride {
    uint particle_offset, particle_count, active_capacity, table_size;
    uint frame_index, rigid_count, bvh_node_count, field_count;
    float dt, inv_dt, rest_density, particle_radius;
    float support_radius, compliance, pair_separation, relaxation;
    float xsph_blend, vorticity, gravity_x, gravity_y;
    float gravity_z, domain_min_x, domain_min_y, domain_min_z;
    float domain_max_x, domain_max_y, domain_max_z;
    uint fluid_entity_id, emitter_count, outflow_count, grid_ny;
    uint grid_nz;
};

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
    grid.cell_size = max(upper - lower, float3(max(k.support_radius, 1e-4f))) /
        float3(grid.nx, grid.ny, grid.nz);
    return grid;
}

inline uint fluid_grid_cell(float3 p, constant FluidGridParamsOverride& k, FluidGridBuildOverride grid) {
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    const int3 cell = clamp(int3(floor((p - lower) / max(grid.cell_size, float3(1e-6f)))),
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

// The host dispatches 256 threads for both scans. Apple Silicon uses 32 lanes per SIMD group.
constant uint fluid_grid_scan_threads = 256u;
constant uint fluid_grid_scan_simd_width = 32u;
constant uint fluid_grid_scan_simd_count = fluid_grid_scan_threads / fluid_grid_scan_simd_width;

inline uint fluid_grid_exclusive_group_prefix(uint value, uint lane, uint simd_group,
                                              threadgroup uint* simd_offsets) {
    const uint lane_offset = simd_prefix_exclusive_sum(value);
    if (lane == fluid_grid_scan_simd_width - 1u) simd_offsets[simd_group] = lane_offset + value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
        const uint total = lane < fluid_grid_scan_simd_count ? simd_offsets[lane] : 0u;
        const uint offset = simd_prefix_exclusive_sum(total);
        if (lane < fluid_grid_scan_simd_count) simd_offsets[lane] = offset;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_offsets[simd_group] + lane_offset;
}

inline uint4 fluid_grid_scan_load(const device uint* input, uint base, uint count) {
    if (base + 4u <= count) return *reinterpret_cast<const device uint4*>(input + base);
    return uint4(base < count ? input[base] : 0u,
                 base + 1u < count ? input[base + 1u] : 0u,
                 base + 2u < count ? input[base + 2u] : 0u, 0u);
}

inline void fluid_grid_scan_store(device uint* output, uint base, uint count, uint4 values) {
    if (base + 4u <= count) {
        *reinterpret_cast<device uint4*>(output + base) = values;
    } else {
        if (base < count) output[base] = values.x;
        if (base + 1u < count) output[base + 1u] = values.y;
        if (base + 2u < count) output[base + 2u] = values.z;
    }
}

template <uint vectors_per_thread>
inline uint fluid_grid_scan_tile(const device uint* input, device uint* output, uint base, uint count,
                                 uint lane, uint simd_group, threadgroup uint* simd_offsets) {
    uint4 prefixes[vectors_per_thread];
    uint total = 0u;
    for (uint v = 0u; v < vectors_per_thread; ++v) {
        const uint4 row = fluid_grid_scan_load(input, base + 4u * v, count);
        const uint xy = row.x + row.y;
        prefixes[v] = total + uint4(0u, row.x, xy, xy + row.z);
        total += xy + row.z + row.w;
    }
    const uint offset = fluid_grid_exclusive_group_prefix(total, lane, simd_group, simd_offsets);
    for (uint v = 0u; v < vectors_per_thread; ++v) {
        fluid_grid_scan_store(output, base + 4u * v, count, offset + prefixes[v]);
    }
    return offset + total;
}

kernel void fluid_grid_scan_blocks_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device uint* counts [[buffer(6)]],
    device uint* offsets [[buffer(7)]],
    device uint* block_sums [[buffer(9)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint simd_offsets[fluid_grid_scan_simd_count];
    const uint tid = simd_group * fluid_grid_scan_simd_width + lane;
    const uint base = block * 1024u + tid * 4u;
    const uint end = fluid_grid_scan_tile<1u>(counts, offsets, base, k.table_size, lane, simd_group, simd_offsets);
    if (tid == fluid_grid_scan_threads - 1u) block_sums[block] = end;
}

kernel void fluid_grid_scan_top_override(
    constant FluidGridParamsOverride& k [[buffer(0)]],
    const device uint* block_sums [[buffer(9)]],
    device uint* block_offsets [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint simd_offsets[fluid_grid_scan_simd_count];
    const uint tid = simd_group * fluid_grid_scan_simd_width + lane;
    const uint block_count = (k.table_size + 1023u) / 1024u;
    fluid_grid_scan_tile<4u>(block_sums, block_offsets, tid * 16u, block_count, lane, simd_group, simd_offsets);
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
