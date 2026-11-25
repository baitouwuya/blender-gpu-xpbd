#include "../common/platform.slang"

#ifndef XPBD_FLUID_CONTRACT_DEFINED
#define XPBD_FLUID_CONTRACT_DEFINED

static const uint XPBD_PHASE_FLUID = 1u << 2u;
static const uint FLUID_MAX_GRID_CELLS = 4194304u;

struct FluidParams {
    uint particle_offset;
    uint particle_count;
    uint active_capacity;
    uint table_size;
    uint frame_index;
    uint rigid_count;
    uint bvh_node_count;
    uint field_count;
    float dt;
    float inv_dt;
    float rest_density;
    float particle_radius;
    float support_radius;
    float compliance;
    float pair_separation;
    float relaxation;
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
    uint fluid_entity_id;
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
    float3 extent = max(fluid_domain_max() - fluid_domain_min(), float3(max(fluid_params.support_radius, 1e-4)));
    grid.cell_size = extent / float3(grid.nx, grid.ny, grid.nz);
    return grid;
}

int3 fluid_cell(float3 p, FluidGridInfo grid) {
    float3 q = (p - fluid_domain_min()) / max(grid.cell_size, float3(1e-6));
    return clamp(int3(floor(q)), int3(0), int3(grid.nx, grid.ny, grid.nz) - 1);
}

uint fluid_cell_index(int3 cell, FluidGridInfo grid) {
    return uint(cell.x) + grid.nx * (uint(cell.y) + grid.ny * uint(cell.z));
}

#endif
