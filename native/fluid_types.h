// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

struct FluidVec3 {
    float x, y, z;
};

struct FluidQuat {
    float x, y, z, w;
};

struct FluidMat3 {
    float m[9];
};

enum FluidBodyShape : int {
    FLUID_BODY_SPHERE = 0,
    FLUID_BODY_MESH   = 1,
};

enum FluidTriFlags : unsigned int {
    FLUID_TRI_OPEN_SHELL   = 0u,
    FLUID_TRI_CLOSED_SOLID = 1u,
};

struct GpuXpbdFluidParams {
    float spacing;
    float frame_dt;
    FluidVec3 lower, upper;
    FluidVec3 gravity, initial_velocity;
    float compliance;
    float viscosity;
    float vorticity;
    float surface_tension;
    float obstacle_friction;
    float obstacle_margin;
    int substeps;
    int iterations;
};

struct GpuXpbdFluidBodyDesc {
    int shape_type;
    int vert_offset;
    int vert_count;
    int tri_offset;
    int tri_count;
    float radius;
    float density_ratio;
    float friction;
    FluidVec3 initial_pos;
    FluidVec3 initial_vel;
    FluidVec3 initial_omega;
};

struct GpuXpbdFluidBodyPose {
    FluidVec3 pos;
    FluidQuat rot;
};

struct GpuXpbdFluidEmitterSample {
    FluidVec3 pos;
    FluidVec3 vel;
    int frame_start;
    int frame_end;
};

struct GpuXpbdFluidOutflow {
    FluidVec3 center;
    FluidMat3 inv_basis;
    int frame_start;
    int frame_end;
};

// Device-internal structs shared between fluid_host.cpp and fluid_kernels.cu
struct FluidGrid {
    FluidVec3 size;  // in rest particle spacings
    int nx, ny, nz;
};

struct FluidBvhNode {
    FluidVec3 bmin;
    int left_or_tri;  // < 0 => leaf ~tri_idx; >= 0 => left child
    FluidVec3 bmax;
    int right;        // >= 0 => right child for internal nodes
};

struct FluidTri {
    FluidVec3 a, b, c;
    FluidVec3 normal;
    unsigned int flags;
};

constexpr int FLUID_MAX_BODY_HULL_VERTS = 64;

struct FluidBodyState {
    int shape_type;
    int hull_count;
    int sdf_nx, sdf_ny, sdf_nz;
    int sdf_offset;
    float sdf_inv_h;
    FluidVec3 sdf_origin;

    float radius;
    float bound_radius;
    float inv_mass;
    float friction;
    FluidMat3 inertia_body;
    FluidMat3 inv_inertia_body;

    FluidVec3 com;
    FluidQuat rot;
    FluidVec3 vel;
    FluidVec3 omega;

    FluidVec3 pred_com;
    FluidQuat pred_rot;
    FluidVec3 contact_com;
    FluidQuat contact_rot;
    FluidVec3 delta_lin;
    FluidVec3 delta_ang;

    float g_rhs[6];
    float A_mat[21];
    FluidVec3 dv_linear_sum;
    FluidVec3 dv_angular_sum;
    float weight_sum;
    float contact_scale;
    int contacts;

    FluidVec3 hull_local[FLUID_MAX_BODY_HULL_VERTS];
};

constexpr int GPUXPBD_FLUID_ABI_VERSION = 3;
constexpr int GPUXPBD_FLUID_MAX_PARTICLES = 300000;
constexpr int GPUXPBD_FLUID_MAX_CELLS = 4 * 1024 * 1024;
constexpr int GPUXPBD_FLUID_MAX_BODIES = 16;
constexpr int GPUXPBD_FLUID_MAX_OUTFLOWS = 16;
constexpr int FLUID_MAX_CELL_SCAN = 256;
constexpr float FLUID_SUPPORT_RADIUS = 2.0f;
constexpr float FLUID_WALL_CLEARANCE = 0.5f;
constexpr float FLUID_SPHERE_CLEARANCE = 0.5f;
constexpr float FLUID_OBSTACLE_CLEARANCE = 0.5f;
constexpr float FLUID_MIN_SPHERE_RADIUS = 2.0f;   // in rest particle spacings
constexpr float FLUID_MIN_DENSITY_RATIO = 0.05f;
constexpr float FLUID_MAX_DENSITY_RATIO = 20.0f;
constexpr float FLUID_INACTIVE_Z = -16.0f;        // in rest particle spacings

static_assert(sizeof(FluidVec3) == 12);
static_assert(sizeof(FluidQuat) == 16);
static_assert(sizeof(FluidMat3) == 36);
static_assert(sizeof(GpuXpbdFluidParams) == 88);
static_assert(sizeof(GpuXpbdFluidBodyDesc) == 68);
static_assert(sizeof(GpuXpbdFluidBodyPose) == 28);
static_assert(sizeof(GpuXpbdFluidEmitterSample) == 32);
static_assert(sizeof(GpuXpbdFluidOutflow) == 56);
static_assert(sizeof(FluidGrid) == 24);
static_assert(sizeof(FluidBvhNode) == 32);
static_assert(sizeof(FluidTri) == 52);
