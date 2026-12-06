#include "../common/platform.slang"

#ifndef XPBD_FLUID_CONTRACT_DEFINED
#define XPBD_FLUID_CONTRACT_DEFINED

static const uint XPBD_PHASE_FLUID = 1u << 2u;
static const uint FLUID_FINAL_CONTACT_PASS = 1u;
static const uint FLUID_APPLY_RIGID_DRAG_PASS = 2u;
// At h = 2 rest spacings, the cubic lattice gives sum(poly6 / poly6(0)) = 165/32.
// The normalized spiky gradient in spacing coordinates is (45/(pi*2^4)) /
// ((315/(64*pi*2^3)) * (165/32)) = 1024/1155.
static const float FLUID_REST_POLY6_SUM = 165.0 / 32.0;
static const float FLUID_SPIKY_SCALE = 1024.0 / 1155.0;
static const float FLUID_DENSITY_RELAXATION = 0.8;

struct FluidParams {
    float obstacle_margin;
    float obstacle_friction;
    uint active_capacity;
    uint table_size;
    uint frame_index;
    uint rigid_count;
    uint bvh_node_count;
    uint field_count;
    float dt;
    uint stage;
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
    uint emitter_count;
    uint outflow_count;
    uint grid_ny;
    uint grid_nz;
};

float3 fluid_domain_min() {
    return float3(fluid_params.domain_min_x, fluid_params.domain_min_y, fluid_params.domain_min_z);
}

float3 fluid_domain_max() {
    return float3(fluid_params.domain_max_x, fluid_params.domain_max_y, fluid_params.domain_max_z);
}

float fluid_spacing() { return 2.0 * fluid_params.particle_radius; }
float fluid_support_radius() { return 2.0 * fluid_spacing(); }

float fluid_poly6_base(float distance_sq, float h) {
    return max(0.0, 1.0 - distance_sq / (h * h));
}

// delta points from j to i. For coincident, distinct slots choose opposite
// unit directions deterministically, so density and correction still agree.
float3 fluid_pair_direction(float3 delta, float distance_sq, float h, uint i, uint j) {
    if (distance_sq > 2.5e-11 * h * h) return delta * rsqrt(distance_sq);
    uint hash = min(i, j) * 1664525u + max(i, j) * 1013904223u;
    float s = ((i < j) != ((hash & 0x80u) != 0u)) ? 1.0 : -1.0;
    uint axis = (hash >> 14u) % 3u;
    return float3(axis == 0u ? s : 0.0, axis == 1u ? s : 0.0, axis == 2u ? s : 0.0);
}

float3 fluid_spiky_gradient(float3 delta, float distance_sq, float h, uint i, uint j) {
    float q = max(0.0, 1.0 - sqrt(distance_sq) / h);
    return fluid_pair_direction(delta, distance_sq, h, i, j) * (-FLUID_SPIKY_SCALE * q * q);
}

float3 fluid_box_project(float3 p) {
    return clamp(p, fluid_domain_min() + fluid_params.particle_radius,
                 fluid_domain_max() - fluid_params.particle_radius);
}

float3 fluid_wall_velocity(float3 p, float3 v) {
    float radius = fluid_params.particle_radius;
    float slop = 1e-4 * fluid_spacing();
    float3 lo = fluid_domain_min() + radius + slop;
    float3 hi = fluid_domain_max() - radius - slop;
    if ((p.x <= lo.x && v.x < 0.0) || (p.x >= hi.x && v.x > 0.0)) v.x = 0.0;
    if ((p.y <= lo.y && v.y < 0.0) || (p.y >= hi.y && v.y > 0.0)) v.y = 0.0;
    if ((p.z <= lo.z && v.z < 0.0) || (p.z >= hi.z && v.z > 0.0)) v.z = 0.0;
    return v;
}

uint fluid_contact_index(uint slot) { return fluid_params.active_capacity + 3u * slot; }

float3 fluid_contact_velocity(StructuredBuffer<float4> grid_positions_and_contacts,
                              uint slot, float3 p, float3 v, bool apply_friction) {
    if (fluid_params.bvh_node_count > 0u) {
        uint index = fluid_contact_index(slot);
        float4 contact = grid_positions_and_contacts[index];
        float3 surface_velocity = grid_positions_and_contacts[index + 1u].xyz;
        float3 relative = v - surface_velocity;
        float vn = dot(relative, contact.xyz);
        relative -= contact.xyz * min(0.0, vn);
        if (apply_friction) relative -= (relative - contact.xyz * max(0.0, vn)) * contact.w;
        v = surface_velocity + relative;
    }
    return fluid_wall_velocity(p, v);
}

struct FluidGridInfo {
    uint nx;
    uint ny;
    uint nz;
    float3 cell_size;
};

FluidGridInfo fluid_grid_info() {
    FluidGridInfo grid;
    grid.ny = max(1u, fluid_params.grid_ny);
    grid.nz = max(1u, fluid_params.grid_nz);
    grid.nx = max(1u, fluid_params.table_size / (grid.ny * grid.nz));
    float3 extent = max(fluid_domain_max() - fluid_domain_min(), float3(fluid_support_radius()));
    grid.cell_size = max(extent / float3(grid.nx, grid.ny, grid.nz), float3(fluid_support_radius()));
    return grid;
}

int3 fluid_cell(float3 p, FluidGridInfo grid) {
    float3 q = (p - fluid_domain_min()) / grid.cell_size;
    return clamp(int3(floor(q)), int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

uint fluid_cell_index(int3 cell, FluidGridInfo grid) {
    return uint(cell.x) + grid.nx * (uint(cell.y) + grid.ny * uint(cell.z));
}

#endif
