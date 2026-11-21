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

#ifdef __cplusplus
#define FLUID_ABI_LAYOUT(T, S) static_assert(sizeof(T) == S && alignof(T) == 4, #T " ABI layout")
FLUID_ABI_LAYOUT(FluidVec3, 12);
FLUID_ABI_LAYOUT(FluidQuat, 16);
FLUID_ABI_LAYOUT(FluidMat3, 36);
FLUID_ABI_LAYOUT(GpuXpbdFluidParams, 88);
FLUID_ABI_LAYOUT(GpuXpbdFluidBodyDesc, 68);
FLUID_ABI_LAYOUT(GpuXpbdFluidBodyPose, 28);
FLUID_ABI_LAYOUT(GpuXpbdFluidEmitterSample, 32);
FLUID_ABI_LAYOUT(GpuXpbdFluidOutflow, 56);
FLUID_ABI_LAYOUT(FluidGrid, 24);
FLUID_ABI_LAYOUT(FluidBvhNode, 32);
FLUID_ABI_LAYOUT(FluidTri, 52);
FLUID_ABI_LAYOUT(FluidBodyState, 1172);
#undef FLUID_ABI_LAYOUT

// NVRTC receives this header in memory, without a host standard-library include path.
#if !defined(__CUDACC_RTC__)
#include <stddef.h>
#define FLUID_ABI_OFFSET(T, F, O) static_assert(offsetof(T, F) == O, #T "::" #F " ABI offset")
FLUID_ABI_OFFSET(FluidVec3, x, 0);
FLUID_ABI_OFFSET(FluidVec3, y, 4);
FLUID_ABI_OFFSET(FluidVec3, z, 8);
FLUID_ABI_OFFSET(FluidQuat, x, 0);
FLUID_ABI_OFFSET(FluidQuat, y, 4);
FLUID_ABI_OFFSET(FluidQuat, z, 8);
FLUID_ABI_OFFSET(FluidQuat, w, 12);
FLUID_ABI_OFFSET(FluidMat3, m, 0);

FLUID_ABI_OFFSET(GpuXpbdFluidParams, spacing, 0);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, frame_dt, 4);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, lower, 8);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, upper, 20);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, gravity, 32);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, initial_velocity, 44);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, compliance, 56);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, viscosity, 60);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, vorticity, 64);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, surface_tension, 68);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, obstacle_friction, 72);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, obstacle_margin, 76);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, substeps, 80);
FLUID_ABI_OFFSET(GpuXpbdFluidParams, iterations, 84);

FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, shape_type, 0);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, vert_offset, 4);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, vert_count, 8);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, tri_offset, 12);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, tri_count, 16);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, radius, 20);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, density_ratio, 24);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, friction, 28);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, initial_pos, 32);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, initial_vel, 44);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyDesc, initial_omega, 56);

FLUID_ABI_OFFSET(GpuXpbdFluidBodyPose, pos, 0);
FLUID_ABI_OFFSET(GpuXpbdFluidBodyPose, rot, 12);
FLUID_ABI_OFFSET(GpuXpbdFluidEmitterSample, pos, 0);
FLUID_ABI_OFFSET(GpuXpbdFluidEmitterSample, vel, 12);
FLUID_ABI_OFFSET(GpuXpbdFluidEmitterSample, frame_start, 24);
FLUID_ABI_OFFSET(GpuXpbdFluidEmitterSample, frame_end, 28);
FLUID_ABI_OFFSET(GpuXpbdFluidOutflow, center, 0);
FLUID_ABI_OFFSET(GpuXpbdFluidOutflow, inv_basis, 12);
FLUID_ABI_OFFSET(GpuXpbdFluidOutflow, frame_start, 48);
FLUID_ABI_OFFSET(GpuXpbdFluidOutflow, frame_end, 52);

FLUID_ABI_OFFSET(FluidGrid, size, 0);
FLUID_ABI_OFFSET(FluidGrid, nx, 12);
FLUID_ABI_OFFSET(FluidGrid, ny, 16);
FLUID_ABI_OFFSET(FluidGrid, nz, 20);
FLUID_ABI_OFFSET(FluidBvhNode, bmin, 0);
FLUID_ABI_OFFSET(FluidBvhNode, left_or_tri, 12);
FLUID_ABI_OFFSET(FluidBvhNode, bmax, 16);
FLUID_ABI_OFFSET(FluidBvhNode, right, 28);
FLUID_ABI_OFFSET(FluidTri, a, 0);
FLUID_ABI_OFFSET(FluidTri, b, 12);
FLUID_ABI_OFFSET(FluidTri, c, 24);
FLUID_ABI_OFFSET(FluidTri, normal, 36);
FLUID_ABI_OFFSET(FluidTri, flags, 48);

FLUID_ABI_OFFSET(FluidBodyState, shape_type, 0);
FLUID_ABI_OFFSET(FluidBodyState, hull_count, 4);
FLUID_ABI_OFFSET(FluidBodyState, sdf_nx, 8);
FLUID_ABI_OFFSET(FluidBodyState, sdf_ny, 12);
FLUID_ABI_OFFSET(FluidBodyState, sdf_nz, 16);
FLUID_ABI_OFFSET(FluidBodyState, sdf_offset, 20);
FLUID_ABI_OFFSET(FluidBodyState, sdf_inv_h, 24);
FLUID_ABI_OFFSET(FluidBodyState, sdf_origin, 28);
FLUID_ABI_OFFSET(FluidBodyState, radius, 40);
FLUID_ABI_OFFSET(FluidBodyState, bound_radius, 44);
FLUID_ABI_OFFSET(FluidBodyState, inv_mass, 48);
FLUID_ABI_OFFSET(FluidBodyState, friction, 52);
FLUID_ABI_OFFSET(FluidBodyState, inertia_body, 56);
FLUID_ABI_OFFSET(FluidBodyState, inv_inertia_body, 92);
FLUID_ABI_OFFSET(FluidBodyState, com, 128);
FLUID_ABI_OFFSET(FluidBodyState, rot, 140);
FLUID_ABI_OFFSET(FluidBodyState, vel, 156);
FLUID_ABI_OFFSET(FluidBodyState, omega, 168);
FLUID_ABI_OFFSET(FluidBodyState, pred_com, 180);
FLUID_ABI_OFFSET(FluidBodyState, pred_rot, 192);
FLUID_ABI_OFFSET(FluidBodyState, contact_com, 208);
FLUID_ABI_OFFSET(FluidBodyState, contact_rot, 220);
FLUID_ABI_OFFSET(FluidBodyState, delta_lin, 236);
FLUID_ABI_OFFSET(FluidBodyState, delta_ang, 248);
FLUID_ABI_OFFSET(FluidBodyState, g_rhs, 260);
FLUID_ABI_OFFSET(FluidBodyState, A_mat, 284);
FLUID_ABI_OFFSET(FluidBodyState, dv_linear_sum, 368);
FLUID_ABI_OFFSET(FluidBodyState, dv_angular_sum, 380);
FLUID_ABI_OFFSET(FluidBodyState, weight_sum, 392);
FLUID_ABI_OFFSET(FluidBodyState, contact_scale, 396);
FLUID_ABI_OFFSET(FluidBodyState, contacts, 400);
FLUID_ABI_OFFSET(FluidBodyState, hull_local, 404);
#undef FLUID_ABI_OFFSET
#endif
#endif
