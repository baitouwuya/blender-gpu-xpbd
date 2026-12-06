#include <metal_stdlib>
using namespace metal;

struct FluidPostParamsOverride {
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
static_assert(sizeof(FluidPostParamsOverride) == 128, "FluidParamsHost ABI width mismatch");

struct FluidPostGridOverride {
    uint nx, ny, nz;
    float3 cell_size;
};

inline FluidPostGridOverride fluid_post_grid(constant FluidPostParamsOverride& k) {
    FluidPostGridOverride grid;
    grid.ny = max(1u, k.grid_ny);
    grid.nz = max(1u, k.grid_nz);
    grid.nx = max(1u, k.table_size / (grid.ny * grid.nz));
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    const float3 upper(k.domain_max_x, k.domain_max_y, k.domain_max_z);
    const float3 minimum(4.0f * k.particle_radius);
    grid.cell_size = max(max(upper - lower, minimum) / float3(grid.nx, grid.ny, grid.nz), minimum);
    return grid;
}

inline int3 fluid_post_cell(float3 p, constant FluidPostParamsOverride& k, FluidPostGridOverride grid) {
    const float3 lower(k.domain_min_x, k.domain_min_y, k.domain_min_z);
    return clamp(int3(floor((p - lower) / grid.cell_size)),
                 int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

inline float fluid_post_poly6(float distance_sq, float h) {
    return max(0.0f, 1.0f - distance_sq / (h * h));
}

// Same spacing-coordinate gradient as fluid_contract.slang, including coincident slots.
inline float3 fluid_post_spiky(float3 delta, float distance_sq, float h, uint i, uint j) {
    const float q = max(0.0f, 1.0f - sqrt(distance_sq) / h);
    const float scale = -(1024.0f / 1155.0f) * q * q;
    if (distance_sq > 2.5e-11f * h * h) return (delta * rsqrt(distance_sq)) * scale;
    const uint hash = min(i, j) * 1664525u + max(i, j) * 1013904223u;
    const float s = ((i < j) != ((hash & 0x80u) != 0u)) ? scale : -scale;
    const uint axis = (hash >> 14u) % 3u;
    return float3(axis == 0u ? s : 0.0f, axis == 1u ? s : 0.0f, axis == 2u ? s : 0.0f);
}

inline float3 fluid_post_contact_velocity(constant FluidPostParamsOverride& k,
                                          const device float4* grid_positions_and_contacts,
                                          uint slot, float3 p, float3 v) {
    if (k.bvh_node_count > 0u) {
        const uint index = k.active_capacity + 3u * slot;
        const float4 contact = grid_positions_and_contacts[index];
        const float3 surface = grid_positions_and_contacts[index + 1u].xyz;
        const float3 relative = v - surface;
        v = surface + (relative - contact.xyz * min(0.0f, dot(relative, contact.xyz)));
    }
    const float radius = k.particle_radius;
    const float slop = 1e-4f * (2.0f * radius);
    const float3 lo = float3(k.domain_min_x, k.domain_min_y, k.domain_min_z) + radius + slop;
    const float3 hi = float3(k.domain_max_x, k.domain_max_y, k.domain_max_z) - radius - slop;
    if ((p.x <= lo.x && v.x < 0.0f) || (p.x >= hi.x && v.x > 0.0f)) v.x = 0.0f;
    if ((p.y <= lo.y && v.y < 0.0f) || (p.y >= hi.y && v.y > 0.0f)) v.y = 0.0f;
    if ((p.z <= lo.z && v.z < 0.0f) || (p.z >= hi.z && v.z > 0.0f)) v.z = 0.0f;
    return v;
}

kernel void fluid_vorticity_override(
    constant FluidPostParamsOverride& k [[buffer(0)]],
    const device uint* active [[buffer(1)]],
    device float4* particle_velocities [[buffer(2)]],
    const device float4* particle_predicted [[buffer(3)]],
    const device float4* grid_positions_and_contacts [[buffer(4)]],
    const device float4* sorted_velocities [[buffer(5)]],
    const device uint* sorted_slots [[buffer(6)]],
    const device uint* cell_offsets [[buffer(7)]],
    const device uint4* particle_meta [[buffer(8)]],
    device float4* particle_positions [[buffer(9)]],
    device float4* particle_previous [[buffer(10)]],
    device float4* vorticity_buffer [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
    const uint live_count = cell_offsets[k.table_size];
    if (tid >= live_count) return;
    const float3 p = grid_positions_and_contacts[tid].xyz;
    const float3 v = sorted_velocities[tid].xyz;
    const float h = 4.0f * k.particle_radius;
    const FluidPostGridOverride grid = fluid_post_grid(k);
    const int3 center = fluid_post_cell(p, k, grid);
    const int3 lo = max(center - 1, int3(0));
    const int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    const uint width = uint(hi.x - lo.x + 1);
    const uint slot = sorted_slots[tid];
    float3 curl(0.0f);
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            const uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            const uint begin = cell_offsets[row];
            const uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                const float3 delta = p - grid_positions_and_contacts[n].xyz;
                const float distance_sq = dot(delta, delta);
                const float w = fluid_post_poly6(distance_sq, h);
                if (w <= 0.0f || n == tid) continue;
                curl += cross(fluid_post_spiky(delta, distance_sq, h, slot, sorted_slots[n]), sorted_velocities[n].xyz - v);
            }
        }
    }
    vorticity_buffer[tid] = float4(curl, length(curl));
}

kernel void fluid_velocity_post_override(
    constant FluidPostParamsOverride& k [[buffer(0)]],
    const device uint* active [[buffer(1)]],
    device float4* particle_velocities [[buffer(2)]],
    const device float4* particle_predicted [[buffer(3)]],
    const device float4* grid_positions_and_contacts [[buffer(4)]],
    const device float4* sorted_velocities [[buffer(5)]],
    const device uint* sorted_slots [[buffer(6)]],
    const device uint* cell_offsets [[buffer(7)]],
    const device uint4* particle_meta [[buffer(8)]],
    device float4* particle_positions [[buffer(9)]],
    device float4* particle_previous [[buffer(10)]],
    const device float4* vorticity_buffer [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
    const uint live_count = cell_offsets[k.table_size];
    if (tid >= live_count) return;
    const uint slot = sorted_slots[tid];
    const float3 p = grid_positions_and_contacts[tid].xyz;
    const float3 v = sorted_velocities[tid].xyz;
    const float h = 4.0f * k.particle_radius;
    const FluidPostGridOverride grid = fluid_post_grid(k);
    const int3 center = fluid_post_cell(p, k, grid);
    const int3 lo = max(center - 1, int3(0));
    const int3 hi = min(center + 1, int3(grid.nx, grid.ny, grid.nz) - 1);
    const uint width = uint(hi.x - lo.x + 1);
    const bool use_vorticity = k.vorticity > 0.0f;
    const float4 omega_i = use_vorticity ? vorticity_buffer[tid] : float4(0.0f);
    float3 xsph_sum(0.0f), eta(0.0f);
    float xsph_total = 1.0f;
    uint neighbor_count = 0u;
    float max_neighbor_speed_sq = dot(v, v);

    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            const uint row = uint(lo.x) + grid.nx * (uint(y) + grid.ny * uint(z));
            const uint begin = cell_offsets[row];
            const uint end = cell_offsets[row + width];
            for (uint n = begin; n < end; ++n) {
                const float3 delta = p - grid_positions_and_contacts[n].xyz;
                const float distance_sq = dot(delta, delta);
                const float base = fluid_post_poly6(distance_sq, h);
                if (base <= 0.0f || n == tid) continue;
                ++neighbor_count;
                const float3 neighbor_v = sorted_velocities[n].xyz;
                max_neighbor_speed_sq = max(max_neighbor_speed_sq, dot(neighbor_v, neighbor_v));
                if (k.xsph_blend > 0.0f) {
                    const float weight = base * base * base;
                    xsph_total += weight;
                    xsph_sum += (neighbor_v - v) * weight;
                }
                if (use_vorticity) {
                    eta += fluid_post_spiky(delta, distance_sq, h, slot, sorted_slots[n]) * (vorticity_buffer[n].w - omega_i.w);
                }
            }
        }
    }

    float3 next_v = v;
    if (k.xsph_blend > 0.0f) next_v += xsph_sum * (k.xsph_blend / xsph_total);
    if (use_vorticity && neighbor_count >= 8u) {
        const float eta_sq = dot(eta, eta);
        const float spacing = 2.0f * k.particle_radius;
        const float spacing_sq = spacing * spacing;
        if (eta_sq > 1e-8f * spacing_sq) {
            const float3 normal = eta * rsqrt(eta_sq);
            float3 dv = cross(normal, omega_i.xyz) * (k.vorticity * k.dt);
            const float cap = 0.25f * sqrt(max_neighbor_speed_sq);
            const float dv_sq = dot(dv, dv);
            if (dv_sq > cap * cap && dv_sq > 1e-12f * spacing_sq) dv *= cap * rsqrt(dv_sq);
            next_v += dv;
        }
    }
    particle_velocities[slot].xyz = fluid_post_contact_velocity(k, grid_positions_and_contacts, slot, p, next_v);
}
