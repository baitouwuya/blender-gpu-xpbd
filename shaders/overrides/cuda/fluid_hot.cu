#include "slang-cuda-prelude.h"

struct XpbdCudaFluidParams {
    float obstacle_margin;
    float obstacle_friction;
    unsigned int active_capacity;
    unsigned int table_size;
    unsigned int frame_index;
    unsigned int rigid_count;
    unsigned int bvh_node_count;
    unsigned int field_count;
    float dt;
    unsigned int stage;
    float rest_density;
    float particle_radius;
    float inv_frame_dt;
    float density_alpha;
    float pair_separation;
    float surface_separation;
    float xsph_blend;
    float vorticity;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float domain_min_x;
    float domain_min_y;
    float domain_min_z;
    float domain_max_x;
    float domain_max_y;
    float domain_max_z;
    float collider_pose;
    unsigned int emitter_count;
    unsigned int outflow_count;
    unsigned int grid_ny;
    unsigned int grid_nz;
};

static_assert(sizeof(XpbdCudaFluidParams) == 128, "FluidParamsHost ABI width mismatch");

struct XpbdCudaFluidGrid {
    unsigned int nx;
    unsigned int ny;
    unsigned int nz;
    float3 cell_size;
};

__device__ inline float3 xpbd_fluid_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ inline float3 xpbd_fluid_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ inline float3 xpbd_fluid_mul(float3 a, float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

__device__ inline float xpbd_fluid_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float3 xpbd_fluid_cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ inline float3 xpbd_fluid_lower(const XpbdCudaFluidParams& p) {
    return make_float3(p.domain_min_x, p.domain_min_y, p.domain_min_z);
}

__device__ inline XpbdCudaFluidGrid xpbd_fluid_grid(const XpbdCudaFluidParams& p) {
    XpbdCudaFluidGrid grid{};
    grid.ny = p.grid_ny > 0u ? p.grid_ny : 1u;
    grid.nz = p.grid_nz > 0u ? p.grid_nz : 1u;
    const unsigned int quotient = p.table_size / (grid.ny * grid.nz);
    grid.nx = quotient > 0u ? quotient : 1u;
    const float3 lower = xpbd_fluid_lower(p);
    const float3 upper = make_float3(p.domain_max_x, p.domain_max_y, p.domain_max_z);
    const float minimum = 4.0f * p.particle_radius;
    const float3 extent = make_float3(
        fmaxf(upper.x - lower.x, minimum),
        fmaxf(upper.y - lower.y, minimum),
        fmaxf(upper.z - lower.z, minimum)
    );
    grid.cell_size = make_float3(
        fmaxf(extent.x / static_cast<float>(grid.nx), minimum),
        fmaxf(extent.y / static_cast<float>(grid.ny), minimum),
        fmaxf(extent.z / static_cast<float>(grid.nz), minimum)
    );
    return grid;
}

__device__ inline int xpbd_fluid_clamp_cell(int value, unsigned int extent) {
    const int hi = static_cast<int>(extent) - 1;
    return value < 0 ? 0 : (value > hi ? hi : value);
}

__device__ inline unsigned int xpbd_fluid_cell_index(float3 position, const XpbdCudaFluidParams& p, XpbdCudaFluidGrid grid) {
    const float3 lower = xpbd_fluid_lower(p);
    const float3 q = xpbd_fluid_sub(position, lower);
    const int x = xpbd_fluid_clamp_cell(static_cast<int>(floorf(q.x / grid.cell_size.x)), grid.nx);
    const int y = xpbd_fluid_clamp_cell(static_cast<int>(floorf(q.y / grid.cell_size.y)), grid.ny);
    const int z = xpbd_fluid_clamp_cell(static_cast<int>(floorf(q.z / grid.cell_size.z)), grid.nz);
    return static_cast<unsigned int>(x) + grid.nx * (static_cast<unsigned int>(y) + grid.ny * static_cast<unsigned int>(z));
}

extern "C" __global__ void fluid_grid_clear_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    unsigned int* keys,
    unsigned int* counts,
    unsigned int* offsets,
    unsigned int* ranks,
    unsigned int* block_sums,
    unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < params.table_size) counts[tid] = 0u;
}

extern "C" __global__ void fluid_grid_count_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    unsigned int* keys,
    unsigned int* counts,
    unsigned int* offsets,
    unsigned int* ranks,
    unsigned int* block_sums,
    unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.active_capacity || active[tid] == 0u || (particle_meta[tid].z & (1u << 2u)) == 0u) return;
    const XpbdCudaFluidGrid grid = xpbd_fluid_grid(params);
    const unsigned int cell = xpbd_fluid_cell_index(make_float3(input_positions[tid].x, input_positions[tid].y, input_positions[tid].z), params, grid);
    keys[tid] = cell;
    ranks[tid] = atomicAdd(counts + cell, 1u);
}

extern "C" __global__ void fluid_grid_scan_blocks_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    unsigned int* keys,
    const unsigned int* counts,
    unsigned int* offsets,
    unsigned int* ranks,
    unsigned int* block_sums,
    unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    __shared__ unsigned int scan[1024];
    const unsigned int tid = threadIdx.x;
    const unsigned int block = blockIdx.x;
    const unsigned int base = block * 1024u + tid * 4u;
    scan[tid * 4u + 0u] = base + 0u < params.table_size ? counts[base + 0u] : 0u;
    scan[tid * 4u + 1u] = base + 1u < params.table_size ? counts[base + 1u] : 0u;
    scan[tid * 4u + 2u] = base + 2u < params.table_size ? counts[base + 2u] : 0u;
    scan[tid * 4u + 3u] = base + 3u < params.table_size ? counts[base + 3u] : 0u;
    __syncthreads();
    for (unsigned int stride = 1u; stride < 1024u; stride <<= 1u) {
        const unsigned int active_lanes = 1024u / (stride * 2u);
        for (unsigned int i = tid; i < active_lanes; i += 256u) {
            const unsigned int index = (i + 1u) * stride * 2u - 1u;
            scan[index] += scan[index - stride];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        block_sums[block] = scan[1023u];
        scan[1023u] = 0u;
    }
    __syncthreads();
    for (unsigned int stride = 512u; stride > 0u; stride >>= 1u) {
        const unsigned int active_lanes = 1024u / (stride * 2u);
        for (unsigned int i = tid; i < active_lanes; i += 256u) {
            const unsigned int index = (i + 1u) * stride * 2u - 1u;
            const unsigned int value = scan[index - stride];
            scan[index - stride] = scan[index];
            scan[index] += value;
        }
        __syncthreads();
    }
    if (base + 0u < params.table_size) offsets[base + 0u] = scan[tid * 4u + 0u];
    if (base + 1u < params.table_size) offsets[base + 1u] = scan[tid * 4u + 1u];
    if (base + 2u < params.table_size) offsets[base + 2u] = scan[tid * 4u + 2u];
    if (base + 3u < params.table_size) offsets[base + 3u] = scan[tid * 4u + 3u];
}

extern "C" __global__ void fluid_grid_scan_top_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    unsigned int* keys,
    const unsigned int* counts,
    unsigned int* offsets,
    unsigned int* ranks,
    const unsigned int* block_sums,
    unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    __shared__ unsigned int scan[4096];
    const unsigned int tid = threadIdx.x;
    const unsigned int block_count = (params.table_size + 1023u) / 1024u;
    const unsigned int first = tid * 16u;
    for (unsigned int j = 0u; j < 16u; ++j) {
        const unsigned int i = first + j;
        scan[i] = i < block_count ? block_sums[i] : 0u;
    }
    __syncthreads();
    for (unsigned int stride = 1u; stride < 4096u; stride <<= 1u) {
        const unsigned int active_lanes = 4096u / (stride * 2u);
        for (unsigned int i = tid; i < active_lanes; i += 256u) {
            const unsigned int index = (i + 1u) * stride * 2u - 1u;
            scan[index] += scan[index - stride];
        }
        __syncthreads();
    }
    if (tid == 0u) scan[4095u] = 0u;
    __syncthreads();
    for (unsigned int stride = 2048u; stride > 0u; stride >>= 1u) {
        const unsigned int active_lanes = 4096u / (stride * 2u);
        for (unsigned int i = tid; i < active_lanes; i += 256u) {
            const unsigned int index = (i + 1u) * stride * 2u - 1u;
            const unsigned int value = scan[index - stride];
            scan[index - stride] = scan[index];
            scan[index] += value;
        }
        __syncthreads();
    }
    for (unsigned int j = 0u; j < 16u; ++j) {
        const unsigned int i = first + j;
        if (i < block_count) block_offsets[i] = scan[i];
    }
}

extern "C" __global__ void fluid_grid_scan_add_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    const unsigned int* keys,
    const unsigned int* counts,
    unsigned int* offsets,
    const unsigned int* ranks,
    const unsigned int* block_sums,
    const unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < params.table_size) offsets[tid] += block_offsets[tid / 1024u];
    if (tid == 0u) {
        const unsigned int blocks = (params.table_size + 1023u) / 1024u;
        offsets[params.table_size] = blocks > 0u ? block_offsets[blocks - 1u] + block_sums[blocks - 1u] : 0u;
    }
}

extern "C" __global__ void fluid_grid_scatter_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    const unsigned int* keys,
    const unsigned int* counts,
    const unsigned int* offsets,
    const unsigned int* ranks,
    const unsigned int* block_sums,
    const unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    unsigned int* sorted_slots
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.active_capacity || active[tid] == 0u || (particle_meta[tid].z & (1u << 2u)) == 0u) return;
    const unsigned int cell = keys[tid];
    const unsigned int dst = offsets[cell + 1u] - 1u - ranks[tid];
    if (dst >= params.active_capacity) return;
    sorted_positions[dst] = input_positions[tid];
    sorted_velocities[dst] = input_velocities[tid];
    sorted_slots[dst] = tid;
}

extern "C" __global__ void fluid_grid_refresh_cuda(
    XpbdCudaFluidParams params,
    const float4* input_positions,
    const float4* input_velocities,
    const unsigned int* active,
    const uint4* particle_meta,
    const unsigned int* keys,
    const unsigned int* counts,
    const unsigned int* offsets,
    const unsigned int* ranks,
    const unsigned int* block_sums,
    const unsigned int* block_offsets,
    float4* sorted_positions,
    float4* sorted_velocities,
    const unsigned int* sorted_slots
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= offsets[params.table_size]) return;
    const unsigned int slot = sorted_slots[tid];
    sorted_positions[tid] = input_positions[slot];
    sorted_velocities[tid] = input_velocities[slot];
}

// Keep the spacing-coordinate pressure and post kernels in sync with fluid_contract.slang.
__device__ inline float xpbd_fluid_poly6(float distance_sq, float h) {
    return fmaxf(0.0f, 1.0f - distance_sq / (h * h));
}

__device__ inline float3 xpbd_fluid_spiky(float3 delta, float distance_sq, float h, unsigned int i, unsigned int j) {
    const float q = fmaxf(0.0f, 1.0f - sqrtf(distance_sq) / h);
    const float scale = -(1024.0f / 1155.0f) * q * q;
    if (distance_sq > 2.5e-11f * h * h) return xpbd_fluid_mul(xpbd_fluid_mul(delta, rsqrtf(distance_sq)), scale);
    const unsigned int lo = i < j ? i : j;
    const unsigned int hi = i < j ? j : i;
    const unsigned int hash = lo * 1664525u + hi * 1013904223u;
    const float s = ((i < j) != ((hash & 0x80u) != 0u)) ? scale : -scale;
    const unsigned int axis = (hash >> 14u) % 3u;
    return make_float3(axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f);
}

extern "C" __global__ void fluid_density_cuda(
    XpbdCudaFluidParams params,
    float* lambdas,
    float4* pos_delta,
    const float4* sorted_positions,
    const unsigned int* sorted_slots,
    const unsigned int* cell_offsets
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int live_count = cell_offsets[params.table_size];
    if (tid >= live_count) return;
    const unsigned int slot = sorted_slots[tid];
    const float3 p = make_float3(sorted_positions[tid].x, sorted_positions[tid].y, sorted_positions[tid].z);
    const float h = 4.0f * params.particle_radius;
    const XpbdCudaFluidGrid grid = xpbd_fluid_grid(params);
    const unsigned int cell = xpbd_fluid_cell_index(p, params, grid);
    const int center_x = static_cast<int>(cell % grid.nx);
    const unsigned int yz = cell / grid.nx;
    const int center_y = static_cast<int>(yz % grid.ny);
    const int center_z = static_cast<int>(yz / grid.ny);
    const int lo_x = center_x > 0 ? center_x - 1 : 0;
    const int lo_y = center_y > 0 ? center_y - 1 : 0;
    const int lo_z = center_z > 0 ? center_z - 1 : 0;
    const int hi_x = center_x + 1 < static_cast<int>(grid.nx) ? center_x + 1 : static_cast<int>(grid.nx) - 1;
    const int hi_y = center_y + 1 < static_cast<int>(grid.ny) ? center_y + 1 : static_cast<int>(grid.ny) - 1;
    const int hi_z = center_z + 1 < static_cast<int>(grid.nz) ? center_z + 1 : static_cast<int>(grid.nz) - 1;
    const unsigned int width = static_cast<unsigned int>(hi_x - lo_x + 1);

    float density = 1.0f;
    float3 grad_sum = make_float3(0.0f, 0.0f, 0.0f);
    float grad_sq_sum = 0.0f;
    for (int z = lo_z; z <= hi_z; ++z) {
        for (int y = lo_y; y <= hi_y; ++y) {
            const unsigned int row = static_cast<unsigned int>(lo_x) + grid.nx *
                (static_cast<unsigned int>(y) + grid.ny * static_cast<unsigned int>(z));
            const unsigned int begin = cell_offsets[row];
            const unsigned int end = cell_offsets[row + width];
            for (unsigned int n = begin; n < end; ++n) {
                const float3 delta = xpbd_fluid_sub(p, make_float3(sorted_positions[n].x, sorted_positions[n].y, sorted_positions[n].z));
                const float distance_sq = xpbd_fluid_dot(delta, delta);
                const float w = xpbd_fluid_poly6(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                density += w * w * w;
                const float3 grad = xpbd_fluid_spiky(delta, distance_sq, h, slot, sorted_slots[n]);
                grad_sum = xpbd_fluid_add(grad_sum, grad);
                grad_sq_sum += xpbd_fluid_dot(grad, grad);
            }
        }
    }

    const float constraint = density / (165.0f / 32.0f) - 1.0f;
    const float alpha = params.density_alpha;
    const float previous = lambdas[slot];
    const float delta_lambda = (-constraint - alpha * previous) /
        (grad_sq_sum + xpbd_fluid_dot(grad_sum, grad_sum) + alpha + 1e-6f);
    const float current = fminf(0.0f, previous + 0.8f * delta_lambda);
    lambdas[slot] = current;
    pos_delta[tid] = make_float4(p.x, p.y, p.z, current - previous);
}

__device__ inline float3 xpbd_fluid_contact_velocity(
    const XpbdCudaFluidParams& k, const float4* grid_positions_and_contacts,
    unsigned int slot, float3 p, float3 v, bool apply_friction
) {
    if (k.bvh_node_count > 0u) {
        const unsigned int index = k.active_capacity + 3u * slot;
        const float4 contact = grid_positions_and_contacts[index];
        const float4 velocity = grid_positions_and_contacts[index + 1u];
        const float3 normal = make_float3(contact.x, contact.y, contact.z);
        const float3 surface = make_float3(velocity.x, velocity.y, velocity.z);
        float3 relative = xpbd_fluid_sub(v, surface);
        const float vn = xpbd_fluid_dot(relative, normal);
        relative = xpbd_fluid_sub(relative, xpbd_fluid_mul(normal, fminf(0.0f, vn)));
        if (apply_friction) {
            const float3 tangent = xpbd_fluid_sub(relative, xpbd_fluid_mul(normal, fmaxf(0.0f, vn)));
            relative = xpbd_fluid_sub(relative, xpbd_fluid_mul(tangent, contact.w));
        }
        v = xpbd_fluid_add(surface, relative);
    }
    const float radius = k.particle_radius;
    const float slop = 1e-4f * (2.0f * radius);
    if ((p.x <= k.domain_min_x + radius + slop && v.x < 0.0f) ||
        (p.x >= k.domain_max_x - radius - slop && v.x > 0.0f)) v.x = 0.0f;
    if ((p.y <= k.domain_min_y + radius + slop && v.y < 0.0f) ||
        (p.y >= k.domain_max_y - radius - slop && v.y > 0.0f)) v.y = 0.0f;
    if ((p.z <= k.domain_min_z + radius + slop && v.z < 0.0f) ||
        (p.z >= k.domain_max_z - radius - slop && v.z > 0.0f)) v.z = 0.0f;
    return v;
}

extern "C" __global__ void fluid_commit_cuda(
    XpbdCudaFluidParams params,
    const unsigned int* active,
    float4* particle_velocities,
    const float4* particle_predicted,
    const float4* grid_positions_and_contacts,
    const float4* sorted_velocities,
    const unsigned int* sorted_slots,
    const unsigned int* cell_offsets,
    const uint4* particle_meta,
    float4* particle_positions,
    float4* particle_previous
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= params.active_capacity || active[i] == 0u || (particle_meta[i].z & (1u << 2u)) == 0u) return;
    const float4 old_p = particle_positions[i];
    const float4 next_p = particle_predicted[i];
    particle_previous[i] = old_p;
    particle_positions[i] = next_p;
    const float3 p = make_float3(next_p.x, next_p.y, next_p.z);
    float3 displacement = xpbd_fluid_sub(p, make_float3(old_p.x, old_p.y, old_p.z));
    if (params.bvh_node_count != 0u) {
        const float4 projection = grid_positions_and_contacts[params.active_capacity + 3u * i + 2u];
        displacement = xpbd_fluid_sub(displacement, make_float3(projection.x, projection.y, projection.z));
    }
    const float3 v = xpbd_fluid_mul(displacement, 1.0f / params.dt);
    const float3 filtered = xpbd_fluid_contact_velocity(params, grid_positions_and_contacts, i, p, v, true);
    particle_velocities[i].x = filtered.x;
    particle_velocities[i].y = filtered.y;
    particle_velocities[i].z = filtered.z;
}

extern "C" __global__ void fluid_vorticity_cuda(
    XpbdCudaFluidParams params,
    const unsigned int* active,
    float4* particle_velocities,
    const float4* particle_predicted,
    const float4* grid_positions_and_contacts,
    const float4* sorted_velocities,
    const unsigned int* sorted_slots,
    const unsigned int* cell_offsets,
    const uint4* particle_meta,
    float4* particle_positions,
    float4* particle_previous,
    float4* vorticity_buffer
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int live_count = cell_offsets[params.table_size];
    if (tid >= live_count) return;
    const float3 p = make_float3(grid_positions_and_contacts[tid].x, grid_positions_and_contacts[tid].y, grid_positions_and_contacts[tid].z);
    const float3 v = make_float3(sorted_velocities[tid].x, sorted_velocities[tid].y, sorted_velocities[tid].z);
    const float h = 4.0f * params.particle_radius;
    const XpbdCudaFluidGrid grid = xpbd_fluid_grid(params);
    const unsigned int cell = xpbd_fluid_cell_index(p, params, grid);
    const int center_x = static_cast<int>(cell % grid.nx);
    const unsigned int yz = cell / grid.nx;
    const int center_y = static_cast<int>(yz % grid.ny);
    const int center_z = static_cast<int>(yz / grid.ny);
    const int lo_x = center_x > 0 ? center_x - 1 : 0;
    const int lo_y = center_y > 0 ? center_y - 1 : 0;
    const int lo_z = center_z > 0 ? center_z - 1 : 0;
    const int hi_x = center_x + 1 < static_cast<int>(grid.nx) ? center_x + 1 : static_cast<int>(grid.nx) - 1;
    const int hi_y = center_y + 1 < static_cast<int>(grid.ny) ? center_y + 1 : static_cast<int>(grid.ny) - 1;
    const int hi_z = center_z + 1 < static_cast<int>(grid.nz) ? center_z + 1 : static_cast<int>(grid.nz) - 1;
    const unsigned int width = static_cast<unsigned int>(hi_x - lo_x + 1);
    const unsigned int slot = sorted_slots[tid];
    float3 curl = make_float3(0.0f, 0.0f, 0.0f);
    for (int z = lo_z; z <= hi_z; ++z) {
        for (int y = lo_y; y <= hi_y; ++y) {
            const unsigned int row = static_cast<unsigned int>(lo_x) + grid.nx *
                (static_cast<unsigned int>(y) + grid.ny * static_cast<unsigned int>(z));
            const unsigned int begin = cell_offsets[row];
            const unsigned int end = cell_offsets[row + width];
            for (unsigned int n = begin; n < end; ++n) {
                const float3 delta = xpbd_fluid_sub(p, make_float3(grid_positions_and_contacts[n].x, grid_positions_and_contacts[n].y, grid_positions_and_contacts[n].z));
                const float distance_sq = xpbd_fluid_dot(delta, delta);
                const float w = xpbd_fluid_poly6(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                const float3 neighbor_v = make_float3(sorted_velocities[n].x, sorted_velocities[n].y, sorted_velocities[n].z);
                curl = xpbd_fluid_add(curl, xpbd_fluid_cross(xpbd_fluid_spiky(delta, distance_sq, h, slot, sorted_slots[n]), xpbd_fluid_sub(neighbor_v, v)));
            }
        }
    }
    vorticity_buffer[tid] = make_float4(curl.x, curl.y, curl.z, sqrtf(xpbd_fluid_dot(curl, curl)));
}

extern "C" __global__ void fluid_velocity_post_cuda(
    XpbdCudaFluidParams params,
    const unsigned int* active,
    float4* particle_velocities,
    const float4* particle_predicted,
    const float4* grid_positions_and_contacts,
    const float4* sorted_velocities,
    const unsigned int* sorted_slots,
    const unsigned int* cell_offsets,
    const uint4* particle_meta,
    float4* particle_positions,
    float4* particle_previous,
    const float4* vorticity_buffer
) {
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int live_count = cell_offsets[params.table_size];
    if (tid >= live_count) return;
    const unsigned int slot = sorted_slots[tid];
    const float3 p = make_float3(grid_positions_and_contacts[tid].x, grid_positions_and_contacts[tid].y, grid_positions_and_contacts[tid].z);
    const float3 v = make_float3(sorted_velocities[tid].x, sorted_velocities[tid].y, sorted_velocities[tid].z);
    const float h = 4.0f * params.particle_radius;
    const XpbdCudaFluidGrid grid = xpbd_fluid_grid(params);
    const unsigned int cell = xpbd_fluid_cell_index(p, params, grid);
    const int center_x = static_cast<int>(cell % grid.nx);
    const unsigned int yz = cell / grid.nx;
    const int center_y = static_cast<int>(yz % grid.ny);
    const int center_z = static_cast<int>(yz / grid.ny);
    const int lo_x = center_x > 0 ? center_x - 1 : 0;
    const int lo_y = center_y > 0 ? center_y - 1 : 0;
    const int lo_z = center_z > 0 ? center_z - 1 : 0;
    const int hi_x = center_x + 1 < static_cast<int>(grid.nx) ? center_x + 1 : static_cast<int>(grid.nx) - 1;
    const int hi_y = center_y + 1 < static_cast<int>(grid.ny) ? center_y + 1 : static_cast<int>(grid.ny) - 1;
    const int hi_z = center_z + 1 < static_cast<int>(grid.nz) ? center_z + 1 : static_cast<int>(grid.nz) - 1;
    const unsigned int width = static_cast<unsigned int>(hi_x - lo_x + 1);
    const bool use_vorticity = params.vorticity > 0.0f;
    const float4 omega_i = use_vorticity ? vorticity_buffer[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float3 xsph_sum = make_float3(0.0f, 0.0f, 0.0f);
    float3 eta = make_float3(0.0f, 0.0f, 0.0f);
    float xsph_total = 1.0f;
    unsigned int neighbor_count = 0u;
    float max_neighbor_speed_sq = xpbd_fluid_dot(v, v);
    for (int z = lo_z; z <= hi_z; ++z) {
        for (int y = lo_y; y <= hi_y; ++y) {
            const unsigned int row = static_cast<unsigned int>(lo_x) + grid.nx *
                (static_cast<unsigned int>(y) + grid.ny * static_cast<unsigned int>(z));
            const unsigned int begin = cell_offsets[row];
            const unsigned int end = cell_offsets[row + width];
            for (unsigned int n = begin; n < end; ++n) {
                const float3 delta = xpbd_fluid_sub(p, make_float3(grid_positions_and_contacts[n].x, grid_positions_and_contacts[n].y, grid_positions_and_contacts[n].z));
                const float distance_sq = xpbd_fluid_dot(delta, delta);
                const float base = xpbd_fluid_poly6(distance_sq, h);
                if (base <= 0.0f || n == tid) continue;
                ++neighbor_count;
                const float3 neighbor_v = make_float3(sorted_velocities[n].x, sorted_velocities[n].y, sorted_velocities[n].z);
                max_neighbor_speed_sq = fmaxf(max_neighbor_speed_sq, xpbd_fluid_dot(neighbor_v, neighbor_v));
                if (params.xsph_blend > 0.0f) {
                    const float weight = base * base * base;
                    xsph_total += weight;
                    xsph_sum = xpbd_fluid_add(xsph_sum, xpbd_fluid_mul(xpbd_fluid_sub(neighbor_v, v), weight));
                }
                if (use_vorticity) {
                    eta = xpbd_fluid_add(eta, xpbd_fluid_mul(
                        xpbd_fluid_spiky(delta, distance_sq, h, slot, sorted_slots[n]), vorticity_buffer[n].w - omega_i.w));
                }
            }
        }
    }

    float3 next_v = v;
    if (params.xsph_blend > 0.0f) next_v = xpbd_fluid_add(next_v, xpbd_fluid_mul(xsph_sum, params.xsph_blend / xsph_total));
    if (use_vorticity && neighbor_count >= 8u) {
        const float eta_sq = xpbd_fluid_dot(eta, eta);
        const float spacing = 2.0f * params.particle_radius;
        const float spacing_sq = spacing * spacing;
        if (eta_sq > 1e-8f * spacing_sq) {
            const float3 normal = xpbd_fluid_mul(eta, rsqrtf(eta_sq));
            float3 dv = xpbd_fluid_mul(xpbd_fluid_cross(normal, make_float3(omega_i.x, omega_i.y, omega_i.z)), params.vorticity * params.dt);
            const float cap = 0.25f * sqrtf(max_neighbor_speed_sq);
            const float dv_sq = xpbd_fluid_dot(dv, dv);
            if (dv_sq > cap * cap && dv_sq > 1e-12f * spacing_sq) dv = xpbd_fluid_mul(dv, cap * rsqrtf(dv_sq));
            next_v = xpbd_fluid_add(next_v, dv);
        }
    }
    const float3 filtered = xpbd_fluid_contact_velocity(params, grid_positions_and_contacts, slot, p, next_v, false);
    particle_velocities[slot].x = filtered.x;
    particle_velocities[slot].y = filtered.y;
    particle_velocities[slot].z = filtered.z;
}
