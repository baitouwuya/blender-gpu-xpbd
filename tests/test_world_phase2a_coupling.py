#!/usr/bin/env python3
"""Phase 2A verification: Two-Way Multi-Physics Coupling (Fluid, Cloth, Hair, 6-DOF Rigid).

Covers Metal or CUDA and Vulkan, plus Metal Shader Validation on macOS:
  1. Waterfall hitting hanging cloth drape (deflection, push-back, wetness > 0, wet sag > dry control)
  2. Long hair immersed in flowing water (drag/buoyancy drift, fluid momentum disturbance, wetness)
  3. Cloth hammock catching heavy falling 6-DOF rigid sphere (zero penetration, sag, converging vel)
  4. Wind-driven cloth sail attached to floating 6-DOF boat in water (downwind accel, wake, attachment)
  5. Primary backend stress: 500k fluid + 50k cloth + 4 dynamic 6-DOF rigids (pool growth, 0 NaN, ms/frame)
"""

from __future__ import annotations

import ctypes as C
import math
import os
import statistics
import subprocess
import sys
import time
from test_world_phase0 import library_path, platform_backends, XPBD_BACKEND_METAL, XPBD_BACKEND_CUDA, XPBD_BACKEND_VULKAN

OK = 0

BUF_POS = 1
BUF_VEL = 4
BUF_RIGID_STATE = 9
BUF_RENDER_POS = 10
BUF_ACTIVE = 12
BUF_WETNESS = 13

FORCE_DIRECTIONAL = 2
FORCE_MASK_CLOTH = 1 << 0
FORCE_MASK_HAIR = 1 << 1
FORCE_MASK_FLUID = 1 << 2

CLOTH_HARD_PINS = 1 << 5

COUPLING_FLUID_CLOTH = 1 << 0
COUPLING_FLUID_HAIR = 1 << 1
COUPLING_CLOTH_RIGID = 1 << 2
COUPLING_HAIR_RIGID = 1 << 3

RIGID_SHAPE_SPHERE = 0
RIGID_SHAPE_MESH = 1


class WorldDesc(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32),
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("flags", C.c_uint32),
        ("initial_particle_capacity", C.c_uint32),
        ("initial_rigid_capacity", C.c_uint32),
        ("initial_constraint_capacity", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("gravity", C.c_float * 3),
        ("fixed_dt", C.c_float),
    ]


class ClothDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("vertex_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("inverse_masses", C.POINTER(C.c_float)),
        ("render_vertex_count", C.c_uint32),
        ("triangle_count", C.c_uint32),
        ("triangle_indices", C.POINTER(C.c_uint32)),
        ("sewing_edge_count", C.c_uint32),
        ("sewing_edge_indices", C.POINTER(C.c_uint32)),
        ("pin_weights", C.POINTER(C.c_float)),
        ("stretch_weights", C.POINTER(C.c_float)),
        ("bend_weights", C.POINTER(C.c_float)),
        ("friction_weights", C.POINTER(C.c_float)),
        ("thickness_weights", C.POINTER(C.c_float)),
        ("mass_weights", C.POINTER(C.c_float)),
        ("shrink_weights", C.POINTER(C.c_float)),
        ("weld_tolerance", C.c_float),
        ("stretch_compliance", C.c_float),
        ("bend_compliance", C.c_float),
        ("sew_compliance", C.c_float),
        ("pin_compliance", C.c_float),
        ("constraint_damping", C.c_float),
        ("thickness", C.c_float),
        ("friction", C.c_float),
        ("tether_max_scale", C.c_float),
        ("tether_stiffness", C.c_float),
        ("volume_compliance", C.c_float),
        ("volume_scale", C.c_float),
        ("pressure", C.c_float),
        ("air_drag", C.c_float),
        ("air_lift", C.c_float),
    ]


class HairDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("point_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("inverse_masses", C.POINTER(C.c_float)),
        ("strand_count", C.c_uint32),
        ("strand_offsets", C.POINTER(C.c_uint32)),
        ("segment_count", C.c_uint32),
        ("segment_indices", C.POINTER(C.c_uint32)),
        ("radii", C.POINTER(C.c_float)),
        ("pin_weights", C.POINTER(C.c_float)),
        ("root_stiffness", C.c_float),
        ("shape_retention", C.c_float),
        ("tip_taper", C.c_float),
        ("self_collision_radius", C.c_float),
        ("friction", C.c_float),
        ("thickness", C.c_float),
        ("constraint_damping", C.c_float),
        ("tether_max_scale", C.c_float),
        ("tether_stiffness", C.c_float),
        ("air_drag", C.c_float),
        ("air_lift", C.c_float),
        ("reserved0", C.c_uint32),
        ("linear_damping", C.c_float),
    ]


class Emitter(C.Structure):
    _fields_ = [
        ("position", C.c_float * 3),
        ("velocity", C.c_float * 3),
        ("frame_start", C.c_int32),
        ("frame_end", C.c_int32),
    ]


class Outflow(C.Structure):
    _fields_ = [
        ("center", C.c_float * 3),
        ("inverse_basis", C.c_float * 9),
        ("frame_start", C.c_int32),
        ("frame_end", C.c_int32),
    ]


class FluidDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("particle_count", C.c_uint32),
        ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)),
        ("velocities_xyz", C.POINTER(C.c_float)),
        ("particle_radius", C.c_float),
        ("rest_density", C.c_float),
        ("compliance", C.c_float),
        ("viscosity", C.c_float),
        ("vorticity", C.c_float),
        ("pair_separation", C.c_float),
        ("xsph_blend", C.c_float),
        ("surface_tension", C.c_float),
        ("obstacle_margin", C.c_float),
        ("obstacle_friction", C.c_float),
        ("domain_lower", C.c_float * 3),
        ("domain_upper", C.c_float * 3),
        ("initial_velocity", C.c_float * 3),
        ("emitter_count", C.c_uint32),
        ("emitters", C.POINTER(Emitter)),
        ("outflow_count", C.c_uint32),
        ("outflows", C.POINTER(Outflow)),
    ]


class RigidDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("position", C.c_float * 3),
        ("orientation_xyzw", C.c_float * 4),
        ("linear_velocity", C.c_float * 3),
        ("angular_velocity", C.c_float * 3),
        ("inverse_mass", C.c_float),
        ("inverse_inertia_body", C.c_float * 9),
        ("shape_type", C.c_int32),
        ("vertex_count", C.c_uint32),
        ("vertices_xyz", C.POINTER(C.c_float)),
        ("triangle_count", C.c_uint32),
        ("triangle_indices", C.POINTER(C.c_uint32)),
        ("radius", C.c_float),
        ("density", C.c_float),
        ("friction", C.c_float),
    ]


class RigidBodyGpuState(C.Structure):
    _fields_ = [
        ("com_inv_mass", C.c_float * 4),
        ("rot_xyzw", C.c_float * 4),
        ("vel_flags", C.c_float * 4),
        ("omega_shape", C.c_float * 4),
        ("pred_com_sdf_off", C.c_float * 4),
        ("pred_rot_xyzw", C.c_float * 4),
        ("shape_params", C.c_float * 4),
        ("sdf_origin", C.c_float * 4),
        ("inertia_body", C.c_float * 9),
        ("inv_inertia_body", C.c_float * 9),
        ("entity_id", C.c_uint32),
        ("sdf_count", C.c_uint32),
        ("hull_offset", C.c_uint32),
        ("hull_count", C.c_uint32),
        ("sdf_nx", C.c_uint32),
        ("sdf_ny", C.c_uint32),
        ("sdf_nz", C.c_uint32),
        ("shape_type", C.c_uint32),
        ("_pad_tail", C.c_uint32 * 2),
    ]


class ForceField(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("type", C.c_int32),
        ("flags", C.c_uint32),
        ("position", C.c_float * 3),
        ("direction", C.c_float * 3),
        ("strength", C.c_float),
        ("radius", C.c_float),
        ("frequency", C.c_float),
        ("phase", C.c_float),
    ]


class CouplingConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("compliance", C.c_float),
        ("damping", C.c_float),
        ("max_position_correction", C.c_float),
        ("wetness_mass_gain", C.c_float),
        ("fluid_cloth_compliance", C.c_float),
        ("fluid_cloth_drag", C.c_float),
        ("fluid_buoyancy", C.c_float),
        ("wetness_accumulation_rate", C.c_float),
        ("wetness_mass_multiplier", C.c_float),
        ("max_effective_mass_ratio", C.c_float),
        ("cloth_rigid_compliance", C.c_float),
        ("cloth_rigid_friction", C.c_float),
        ("max_rigid_mass_ratio", C.c_float),
    ]


class StepParams(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_uint32),
        ("dt", C.c_float),
        ("substeps", C.c_uint32),
        ("solver_iterations", C.c_uint32),
        ("self_collision_interval", C.c_uint32),
    ]


class StepStats(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("frame_index", C.c_uint32),
        ("substeps", C.c_uint32),
        ("particle_count", C.c_uint32),
        ("rigid_body_count", C.c_uint32),
        ("hot_kernel_override_active", C.c_uint32),
        ("max_position_delta", C.c_float),
        ("rigid_accumulator", C.c_float * 6),
    ]


class WorldInfo(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("backend", C.c_int32),
        ("particle_count", C.c_uint32),
        ("particle_capacity", C.c_uint32),
        ("rigid_body_count", C.c_uint32),
        ("rigid_body_capacity", C.c_uint32),
        ("constraint_capacity", C.c_uint32),
        ("active_mappings", C.c_uint32),
        ("hot_kernel_override_active", C.c_uint32),
        ("binary_archive_hit", C.c_uint32),
        ("binary_archive_bypassed", C.c_uint32),
        ("uma_zero_copy", C.c_uint32),
        ("shader_content_hash", C.c_uint64),
        ("device_name", C.c_char * 128),
        ("archive_path", C.c_char * 256),
    ]


class MappedView(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("byte_size", C.c_size_t),
        ("stride", C.c_uint32),
        ("entity_id", C.c_uint32),
        ("semantic", C.c_int32),
        ("token", C.c_uint32),
    ]


def load_library() -> C.CDLL:
    lib = C.CDLL(str(library_path()))
    lib.xpbd_world_abi_version.restype = C.c_uint32
    lib.xpbd_world_last_error.restype = C.c_char_p
    lib.xpbd_world_create.argtypes = [C.POINTER(WorldDesc)]
    lib.xpbd_world_create.restype = C.c_uint64
    lib.xpbd_world_destroy.argtypes = [C.c_uint64]
    lib.xpbd_world_destroy.restype = None
    lib.xpbd_world_get_info.argtypes = [C.c_uint64, C.POINTER(WorldInfo)]
    lib.xpbd_world_get_info.restype = C.c_int32
    lib.xpbd_add_cloth.argtypes = [C.c_uint64, C.POINTER(ClothDesc)]
    lib.xpbd_add_cloth.restype = C.c_uint32
    lib.xpbd_add_hair.argtypes = [C.c_uint64, C.POINTER(HairDesc)]
    lib.xpbd_add_hair.restype = C.c_uint32
    lib.xpbd_add_fluid_domain.argtypes = [C.c_uint64, C.POINTER(FluidDesc)]
    lib.xpbd_add_fluid_domain.restype = C.c_uint32
    lib.xpbd_add_rigid_body.argtypes = [C.c_uint64, C.POINTER(RigidDesc)]
    lib.xpbd_add_rigid_body.restype = C.c_uint32
    lib.xpbd_set_force_fields.argtypes = [C.c_uint64, C.POINTER(ForceField), C.c_uint32]
    lib.xpbd_set_force_fields.restype = C.c_int32
    lib.xpbd_set_coupling_matrix.argtypes = [C.c_uint64, C.POINTER(CouplingConfig)]
    lib.xpbd_set_coupling_matrix.restype = C.c_int32
    lib.xpbd_attach_particles_to_rigid.argtypes = [
        C.c_uint64, C.c_uint32, C.c_uint32,
        C.POINTER(C.c_uint32), C.POINTER(C.c_float), C.c_uint32, C.c_float,
    ]
    lib.xpbd_attach_particles_to_rigid.restype = C.c_int32
    lib.xpbd_world_step.argtypes = [C.c_uint64, C.POINTER(StepParams), C.POINTER(StepStats)]
    lib.xpbd_world_step.restype = C.c_int32
    lib.xpbd_map_entity_buffer.argtypes = [C.c_uint64, C.c_uint32, C.c_int32, C.POINTER(MappedView)]
    lib.xpbd_map_entity_buffer.restype = C.c_int32
    lib.xpbd_unmap_entity_buffer.argtypes = [C.c_uint64, C.POINTER(MappedView)]
    lib.xpbd_unmap_entity_buffer.restype = None
    return lib


def last_err(lib: C.CDLL) -> str:
    return (lib.xpbd_world_last_error() or b"").decode("utf-8", errors="replace")


def backend_name(backend: int) -> str:
    return {XPBD_BACKEND_METAL: "Metal", XPBD_BACKEND_CUDA: "CUDA", XPBD_BACKEND_VULKAN: "Vulkan"}[backend]


def create_world(lib: C.CDLL, backend: int, cap: int = 512, rigid_cap: int = 16, gravity=(0.0, 0.0, -9.81)) -> int:
    desc = WorldDesc(
        10000, C.sizeof(WorldDesc), backend, 0,
        cap, rigid_cap, max(256, cap * 4), 0,
        (C.c_float * 3)(*gravity), 1.0 / 60.0,
    )
    w = lib.xpbd_world_create(C.byref(desc))
    assert w, last_err(lib)
    return w


def step_world(lib: C.CDLL, world: int, frames: int = 1, dt: float = 1.0 / 60.0, substeps: int = 4, iters: int = 4) -> StepStats:
    params = StepParams(C.sizeof(StepParams), 0, dt, substeps, iters, 1)
    stats = StepStats()
    stats.struct_size = C.sizeof(StepStats)
    for _ in range(frames):
        rc = lib.xpbd_world_step(world, C.byref(params), C.byref(stats))
        assert rc == OK, f"step failed ({rc}): {last_err(lib)}"
    return stats


def read_float4(lib: C.CDLL, world: int, entity: int, semantic: int, limit: int | None = None) -> list[tuple[float, float, float, float]]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, semantic, C.byref(view)) == OK, last_err(lib)
    try:
        n = view.byte_size // view.stride
        if limit is not None:
            n = min(n, limit)
        ptr = C.cast(view.data, C.POINTER(C.c_float))
        return [(float(ptr[i * 4]), float(ptr[i * 4 + 1]), float(ptr[i * 4 + 2]), float(ptr[i * 4 + 3])) for i in range(n)]
    finally:
        lib.xpbd_unmap_entity_buffer(world, C.byref(view))


def read_floats(lib: C.CDLL, world: int, entity: int, semantic: int, limit: int | None = None) -> list[float]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, semantic, C.byref(view)) == OK, last_err(lib)
    try:
        n = view.byte_size // view.stride
        if limit is not None:
            n = min(n, limit)
        ptr = C.cast(view.data, C.POINTER(C.c_float))
        return [float(ptr[i]) for i in range(n)]
    finally:
        lib.xpbd_unmap_entity_buffer(world, C.byref(view))


def read_rigid_state(lib: C.CDLL, world: int, rigid_id: int) -> RigidBodyGpuState:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, rigid_id, BUF_RIGID_STATE, C.byref(view)) == OK, last_err(lib)
    try:
        assert view.byte_size >= C.sizeof(RigidBodyGpuState)
        out = RigidBodyGpuState()
        C.memmove(C.byref(out), view.data, C.sizeof(RigidBodyGpuState))
        return out
    finally:
        lib.xpbd_unmap_entity_buffer(world, C.byref(view))


def build_grid_cloth(nx: int, ny: int, pos_fn, pin_fn):
    verts: list[float] = []
    pins: list[float] = []
    for j in range(ny):
        for i in range(nx):
            x, y, z = pos_fn(i, j)
            verts.extend((x, y, z))
            pins.append(pin_fn(i, j))
    tris: list[int] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            tris.extend((v00, v10, v11, v00, v11, v01))
    return (C.c_float * len(verts))(*verts), (C.c_uint32 * len(tris))(*tris), (C.c_float * len(pins))(*pins)


def make_coupling_cfg(
    flags: int,
    *,
    fluid_cloth_compliance: float = 1e-6,
    fluid_cloth_drag: float = 1.5,
    fluid_buoyancy: float = 0.25,
    wetness_rate: float = 2.5,
    wetness_mass_mult: float = 1.5,
    max_eff_mass_ratio: float = 8.0,
    cloth_rigid_compliance: float = 1e-7,
    cloth_rigid_friction: float = 0.25,
    max_rigid_mass_ratio: float = 12.0,
    max_pos_corr: float = 0.05,
) -> CouplingConfig:
    cfg = CouplingConfig()
    cfg.struct_size = C.sizeof(CouplingConfig)
    cfg.flags = flags
    cfg.compliance = fluid_cloth_compliance
    cfg.damping = cloth_rigid_friction
    cfg.max_position_correction = max_pos_corr
    cfg.wetness_mass_gain = wetness_mass_mult
    cfg.fluid_cloth_compliance = fluid_cloth_compliance
    cfg.fluid_cloth_drag = fluid_cloth_drag
    cfg.fluid_buoyancy = fluid_buoyancy
    cfg.wetness_accumulation_rate = wetness_rate
    cfg.wetness_mass_multiplier = wetness_mass_mult
    cfg.max_effective_mass_ratio = max_eff_mass_ratio
    cfg.cloth_rigid_compliance = cloth_rigid_compliance
    cfg.cloth_rigid_friction = cloth_rigid_friction
    cfg.max_rigid_mass_ratio = max_rigid_mass_ratio
    return cfg


def quat_rotate(q, v):
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def make_closed_box_mesh(hx: float, hy: float, hz: float):
    verts = (C.c_float * 24)(
        -hx, -hy, -hz,
         hx, -hy, -hz,
         hx,  hy, -hz,
        -hx,  hy, -hz,
        -hx, -hy,  hz,
         hx, -hy,  hz,
         hx,  hy,  hz,
        -hx,  hy,  hz,
    )
    tris = (C.c_uint32 * 36)(
        0, 2, 1, 0, 3, 2,  # -z
        4, 5, 6, 4, 6, 7,  # +z
        0, 1, 5, 0, 5, 4,  # -y
        2, 3, 7, 2, 7, 6,  # +y
        0, 4, 7, 0, 7, 3,  # -x
        1, 2, 6, 1, 6, 5,  # +x
    )
    return verts, tris


# ---------------------------------------------------------------------------
# Scenario 1: Waterfall hitting hanging cloth drape (Wet vs Dry control)
# ---------------------------------------------------------------------------
def run_scenario1_waterfall_cloth(lib: C.CDLL, backend: int, compact: bool = False) -> dict[str, float]:
    def simulate(wetness_enabled: bool, coupling_enabled: bool = True):
        world = create_world(lib, backend, cap=1024)
        try:
            nx, ny = (9, 9) if compact else (11, 11)
            v_arr, t_arr, p_arr = build_grid_cloth(
                nx, ny,
                lambda i, j: (-0.36 + 0.72 * i / (nx - 1), 0.0, 0.20 + 0.65 * j / (ny - 1)),
                lambda i, j: 1.0 if j == ny - 1 else 0.0,
            )
            cdesc = ClothDesc()
            cdesc.struct_size = C.sizeof(ClothDesc)
            cdesc.flags = CLOTH_HARD_PINS
            cdesc.vertex_count = nx * ny
            cdesc.render_vertex_count = nx * ny
            cdesc.positions_xyz = C.cast(v_arr, C.POINTER(C.c_float))
            cdesc.triangle_count = len(t_arr) // 3
            cdesc.triangle_indices = C.cast(t_arr, C.POINTER(C.c_uint32))
            cdesc.pin_weights = C.cast(p_arr, C.POINTER(C.c_float))
            cdesc.stretch_compliance = 2.5e-3
            cdesc.bend_compliance = 5e-3
            cdesc.constraint_damping = 0.2
            cdesc.thickness = 0.005
            cloth_id = lib.xpbd_add_cloth(world, C.byref(cdesc))
            assert cloth_id, last_err(lib)

            # Waterfall stream aimed at the hanging cloth drape from y < 0 moving in +y, -z.
            fnx, fny, fnz = (5, 3, 6) if compact else (7, 4, 8)
            fpos_list, fvel_list = [], []
            for k in range(fnz):
                for j in range(fny):
                    for i in range(fnx):
                        fpos_list.extend((
                            -0.18 + 0.36 * i / max(1, fnx - 1),
                            -0.28 + 0.065 * j,
                            0.50 + 0.055 * k,
                        ))
                        fvel_list.extend((0.0, 2.4, -0.8))
            fpos = (C.c_float * len(fpos_list))(*fpos_list)
            fvel = (C.c_float * len(fvel_list))(*fvel_list)
            fdesc = FluidDesc()
            fdesc.struct_size = C.sizeof(FluidDesc)
            fdesc.particle_count = fnx * fny * fnz
            fdesc.material_id = 1
            fdesc.positions_xyz = C.cast(fpos, C.POINTER(C.c_float))
            fdesc.velocities_xyz = C.cast(fvel, C.POINTER(C.c_float))
            fdesc.particle_radius = 0.032
            fdesc.rest_density = 6.0
            fdesc.compliance = 1e-2
            fdesc.viscosity = 0.08
            fdesc.pair_separation = 0.032
            fdesc.xsph_blend = 0.08
            fdesc.domain_lower[:] = (-0.8, -0.8, 0.0)
            fdesc.domain_upper[:] = (0.8, 0.8, 1.4)
            fluid_id = lib.xpbd_add_fluid_domain(world, C.byref(fdesc))
            assert fluid_id, last_err(lib)

            cfg = make_coupling_cfg(
                COUPLING_FLUID_CLOTH if coupling_enabled else 0,
                fluid_cloth_compliance=1e-6,
                fluid_cloth_drag=2.0,
                fluid_buoyancy=0.0,
                wetness_rate=4.0 if wetness_enabled else 0.0,
                wetness_mass_mult=3.0 if wetness_enabled else 0.0,
                max_eff_mass_ratio=8.0,
                max_pos_corr=0.04,
            )
            assert lib.xpbd_set_coupling_matrix(world, C.byref(cfg)) == OK, last_err(lib)

            frames = 14 if compact else 28
            peak_cloth_y = 0.0
            impact_fluid_y = 0.0
            for f in range(1, frames + 1):
                step_world(lib, world, frames=1, substeps=4, iters=4)
                if f in (4, 8, 12) or f == frames:
                    cp = read_float4(lib, world, cloth_id, BUF_POS)
                    free_v = cp[: nx * (ny - 1)]
                    peak_cloth_y = max(peak_cloth_y, max(v[1] for v in free_v))
                if f == min(12, frames):
                    fp_mid = read_float4(lib, world, fluid_id, BUF_POS, limit=fdesc.particle_count)
                    impact_fluid_y = sum(p[1] for p in fp_mid) / len(fp_mid)

            cloth_pos = read_float4(lib, world, cloth_id, BUF_POS)
            fluid_pos = read_float4(lib, world, fluid_id, BUF_POS, limit=fdesc.particle_count)
            assert all(math.isfinite(x) for row in cloth_pos for x in row)
            assert all(math.isfinite(x) for row in fluid_pos for x in row)
            wet = read_floats(lib, world, cloth_id, BUF_WETNESS) if coupling_enabled else [0.0] * len(cloth_pos)
            assert all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in wet)

            free_verts = [cloth_pos[idx] for idx in range(nx * (ny - 1))]
            mean_cloth_z = sum(v[2] for v in free_verts) / len(free_verts)
            bottom_z = sum(cloth_pos[i][2] for i in range(nx)) / nx
            return {
                "peak_cloth_y": peak_cloth_y,
                "mean_cloth_z": mean_cloth_z,
                "bottom_z": bottom_z,
                "impact_fluid_y": impact_fluid_y,
                "max_wetness": max(wet),
                "wet_verts": float(sum(1 for w in wet if w > 0.05)),
            }
        finally:
            lib.xpbd_world_destroy(world)

    wet_res = simulate(wetness_enabled=True, coupling_enabled=True)
    dry_res = simulate(wetness_enabled=False, coupling_enabled=True)
    uncoupled_res = simulate(wetness_enabled=False, coupling_enabled=False)

    assert wet_res["peak_cloth_y"] > 0.05, f"Cloth not pushed back by waterfall: {wet_res}"
    assert wet_res["impact_fluid_y"] < uncoupled_res["impact_fluid_y"] - 0.05, (
        f"Water not deflected by cloth: coupled={wet_res['impact_fluid_y']:.4f}, uncoupled={uncoupled_res['impact_fluid_y']:.4f}"
    )
    assert wet_res["max_wetness"] > 0.1 and wet_res["wet_verts"] >= 4, f"Wetness did not accumulate: {wet_res}"
    assert dry_res["max_wetness"] == 0.0, f"Dry control should have 0 wetness: {dry_res}"
    sag_diff = dry_res["mean_cloth_z"] - wet_res["mean_cloth_z"]
    assert sag_diff > 0.004, f"Wet cloth did not sag heavier than dry control: sag_diff={sag_diff:.5f}, wet={wet_res}, dry={dry_res}"

    metrics = {
        "cloth_push_peak_y": wet_res["peak_cloth_y"],
        "water_deflect_dy": uncoupled_res["impact_fluid_y"] - wet_res["impact_fluid_y"],
        "max_wetness": wet_res["max_wetness"],
        "wet_sag_extra_m": sag_diff,
    }
    print(
        f"[PASS] {backend_name(backend):6s} Scenario 1 (Waterfall->Cloth): "
        f"peak_push_y={metrics['cloth_push_peak_y']:.4f}m, water_deflect={metrics['water_deflect_dy']:.4f}m, "
        f"max_wet={metrics['max_wetness']:.3f}, wet_sag_extra={metrics['wet_sag_extra_m']:.4f}m"
    )
    return metrics


# ---------------------------------------------------------------------------
# Scenario 2: Long hair immersed in flowing water
# ---------------------------------------------------------------------------
def run_scenario2_hair_water(lib: C.CDLL, backend: int, compact: bool = False) -> dict[str, float]:
    def simulate(coupling_enabled: bool):
        world = create_world(lib, backend, cap=1024)
        try:
            strands = 4 if compact else 6
            pts_per = 8 if compact else 10
            hpos_list, hpin_list, offsets = [], [], [0]
            for s in range(strands):
                y0 = -0.15 + 0.30 * s / max(1, strands - 1)
                for p in range(pts_per):
                    hpos_list.extend((-0.10, y0, 0.56 - 0.045 * p))
                    hpin_list.append(1.0 if p == 0 else 0.0)
                offsets.append(len(hpin_list))
            hpos = (C.c_float * len(hpos_list))(*hpos_list)
            hpin = (C.c_float * len(hpin_list))(*hpin_list)
            hoff = (C.c_uint32 * len(offsets))(*offsets)
            hdesc = HairDesc()
            hdesc.struct_size = C.sizeof(HairDesc)
            hdesc.flags = 0
            hdesc.point_count = strands * pts_per
            hdesc.material_id = 2
            hdesc.positions_xyz = C.cast(hpos, C.POINTER(C.c_float))
            hdesc.strand_count = strands
            hdesc.strand_offsets = C.cast(hoff, C.POINTER(C.c_uint32))
            hdesc.pin_weights = C.cast(hpin, C.POINTER(C.c_float))
            hdesc.root_stiffness = 1.0
            hdesc.thickness = 0.004
            hdesc.constraint_damping = 0.1
            hdesc.linear_damping = 1.25
            hair_id = lib.xpbd_add_hair(world, C.byref(hdesc))
            assert hair_id, last_err(lib)

            fnx, fny, fnz = (6, 4, 5) if compact else (8, 5, 6)
            fpos_list, fvel_list = [], []
            for k in range(fnz):
                for j in range(fny):
                    for i in range(fnx):
                        fpos_list.extend((
                            -0.36 + 0.07 * i,
                            -0.20 + 0.10 * j,
                            0.12 + 0.075 * k,
                        ))
                        fvel_list.extend((2.2, 0.0, 0.0))
            fpos = (C.c_float * len(fpos_list))(*fpos_list)
            fvel = (C.c_float * len(fvel_list))(*fvel_list)
            fdesc = FluidDesc()
            fdesc.struct_size = C.sizeof(FluidDesc)
            fdesc.particle_count = fnx * fny * fnz
            fdesc.material_id = 1
            fdesc.positions_xyz = C.cast(fpos, C.POINTER(C.c_float))
            fdesc.velocities_xyz = C.cast(fvel, C.POINTER(C.c_float))
            fdesc.particle_radius = 0.036
            fdesc.rest_density = 6.0
            fdesc.compliance = 1e-2
            fdesc.viscosity = 0.10
            fdesc.pair_separation = 0.045
            fdesc.xsph_blend = 0.10
            fdesc.domain_lower[:] = (-0.8, -0.5, 0.0)
            fdesc.domain_upper[:] = (2.6, 0.5, 1.0)
            fluid_id = lib.xpbd_add_fluid_domain(world, C.byref(fdesc))
            assert fluid_id, last_err(lib)

            # Gentle current on fluid only.
            field = ForceField(
                C.sizeof(ForceField), FORCE_DIRECTIONAL, FORCE_MASK_FLUID,
                (C.c_float * 3)(0, 0, 0), (C.c_float * 3)(2.2, 0.0, 0.0),
                0.8, 0.0, 0.0, 0.0,
            )
            assert lib.xpbd_set_force_fields(world, C.byref(field), 1) == OK, last_err(lib)

            cfg = make_coupling_cfg(
                COUPLING_FLUID_HAIR if coupling_enabled else 0,
                fluid_cloth_compliance=1e-5,
                fluid_cloth_drag=6.0,
                fluid_buoyancy=0.65,
                wetness_rate=3.0,
                wetness_mass_mult=0.4,
                max_eff_mass_ratio=8.0,
                max_pos_corr=0.04,
            )
            assert lib.xpbd_set_coupling_matrix(world, C.byref(cfg)) == OK, last_err(lib)

            step_world(lib, world, frames=10 if compact else 20, substeps=4, iters=4)
            hair_pos = read_float4(lib, world, hair_id, BUF_POS)
            fluid_vel = read_float4(lib, world, fluid_id, BUF_VEL, limit=fdesc.particle_count)
            assert all(math.isfinite(x) for row in hair_pos for x in row)
            assert all(math.isfinite(x) for row in fluid_vel for x in row)
            wet = read_floats(lib, world, hair_id, BUF_WETNESS) if coupling_enabled else [0.0] * len(hair_pos)
            tips = [hair_pos[s * pts_per + (pts_per - 1)] for s in range(strands)]
            mean_tip_x = sum(t[0] for t in tips) / len(tips)
            mean_tip_z = sum(t[2] for t in tips) / len(tips)
            mean_fluid_vx = sum(v[0] for v in fluid_vel) / len(fluid_vel)
            return {
                "mean_tip_x": mean_tip_x,
                "mean_tip_z": mean_tip_z,
                "mean_fluid_vx": mean_fluid_vx,
                "max_wetness": max(wet),
            }
        finally:
            lib.xpbd_world_destroy(world)

    coupled = simulate(True)
    uncoupled = simulate(False)

    drift_x = coupled["mean_tip_x"] - uncoupled["mean_tip_x"]
    lift_z = coupled["mean_tip_z"] - uncoupled["mean_tip_z"]
    fluid_dvx = abs(uncoupled["mean_fluid_vx"] - coupled["mean_fluid_vx"])
    assert drift_x > (0.025 if compact else 0.05), f"Hair did not drift downstream in flowing water: drift_x={drift_x:.4f}, coupled={coupled}"
    assert lift_z > (0.005 if compact else 0.01), f"Hair did not float/lift with buoyancy: lift_z={lift_z:.4f}, coupled={coupled}, uncoupled={uncoupled}"
    assert fluid_dvx > 1e-3, f"Hair did not disturb fluid momentum: dvx={fluid_dvx:.5f}"
    assert coupled["max_wetness"] > 0.1, f"Hair wetness did not accumulate: {coupled}"

    metrics = {"hair_drift_x": drift_x, "hair_lift_z": lift_z, "fluid_dvx": fluid_dvx, "max_wetness": coupled["max_wetness"]}
    print(
        f"[PASS] {backend_name(backend):6s} Scenario 2 (Hair in Water): "
        f"drift_x={drift_x:.4f}m, lift_z={lift_z:.4f}m, fluid_dvx={fluid_dvx:.4f}m/s, max_wet={coupled['max_wetness']:.3f}"
    )
    return metrics


# ---------------------------------------------------------------------------
# Scenario 3: Cloth hammock catching heavy falling 6-DOF rigid sphere
# ---------------------------------------------------------------------------
def run_scenario3_hammock_sphere(lib: C.CDLL, backend: int, compact: bool = False) -> dict[str, float]:
    world = create_world(lib, backend, cap=512, rigid_cap=8)
    try:
        nx, ny = (11, 11) if compact else (15, 15)
        v_arr, t_arr, p_arr = build_grid_cloth(
            nx, ny,
            lambda i, j: (-0.55 + 1.10 * i / (nx - 1), -0.55 + 1.10 * j / (ny - 1), 0.0),
            lambda i, j: 1.0 if (i in (0, nx - 1) and j in (0, ny - 1)) else 0.0,
        )
        cdesc = ClothDesc()
        cdesc.struct_size = C.sizeof(ClothDesc)
        cdesc.flags = CLOTH_HARD_PINS
        cdesc.vertex_count = nx * ny
        cdesc.render_vertex_count = nx * ny
        cdesc.positions_xyz = C.cast(v_arr, C.POINTER(C.c_float))
        cdesc.triangle_count = len(t_arr) // 3
        cdesc.triangle_indices = C.cast(t_arr, C.POINTER(C.c_uint32))
        cdesc.pin_weights = C.cast(p_arr, C.POINTER(C.c_float))
        cdesc.stretch_compliance = 1e-6
        cdesc.bend_compliance = 1e-3
        cdesc.constraint_damping = 0.12
        cdesc.thickness = 0.004
        cloth_id = lib.xpbd_add_cloth(world, C.byref(cdesc))
        assert cloth_id, last_err(lib)

        sphere_r = 0.18
        rdesc = RigidDesc()
        rdesc.struct_size = C.sizeof(RigidDesc)
        rdesc.position[:] = (0.0, 0.0, 0.30)
        rdesc.orientation_xyzw[:] = (0.0, 0.0, 0.0, 1.0)
        rdesc.shape_type = RIGID_SHAPE_SPHERE
        rdesc.radius = sphere_r
        rdesc.density = 35.0  # ~0.85 kg sphere (>120x single cloth vertex mass)
        rdesc.friction = 0.3
        rigid_id = lib.xpbd_add_rigid_body(world, C.byref(rdesc))
        assert rigid_id, last_err(lib)

        cfg = make_coupling_cfg(
            COUPLING_CLOTH_RIGID,
            cloth_rigid_compliance=1e-7,
            cloth_rigid_friction=0.4,
            max_rigid_mass_ratio=12.0,
            max_pos_corr=0.04,
        )
        assert lib.xpbd_set_coupling_matrix(world, C.byref(cfg)) == OK, last_err(lib)

        peak_speed = 0.0
        frames = 18 if compact else 55
        for _ in range(frames):
            step_world(lib, world, frames=1, substeps=6, iters=6)
            st = read_rigid_state(lib, world, rigid_id)
            spd = math.sqrt(st.vel_flags[0] ** 2 + st.vel_flags[1] ** 2 + st.vel_flags[2] ** 2)
            assert math.isfinite(spd) and all(math.isfinite(st.com_inv_mass[k]) for k in range(4))
            peak_speed = max(peak_speed, spd)

        st = read_rigid_state(lib, world, rigid_id)
        cloth_pos = read_float4(lib, world, cloth_id, BUF_POS)
        assert all(math.isfinite(x) for row in cloth_pos for x in row)

        cx, cy, cz = st.com_inv_mass[0], st.com_inv_mass[1], st.com_inv_mass[2]
        final_speed = math.sqrt(st.vel_flags[0] ** 2 + st.vel_flags[1] ** 2 + st.vel_flags[2] ** 2)
        min_dist = min(math.sqrt((v[0] - cx) ** 2 + (v[1] - cy) ** 2 + (v[2] - cz) ** 2) for v in cloth_pos)
        penetration = max(0.0, sphere_r - min_dist)
        center_idx = (ny // 2) * nx + (nx // 2)
        hammock_sag = -cloth_pos[center_idx][2]

        assert cz > -0.40, f"Sphere fell through hammock: cz={cz:.4f}"
        assert penetration < 0.012, f"Sphere penetrated hammock: pen={penetration:.5f}m (min_dist={min_dist:.5f}, r={sphere_r})"
        assert hammock_sag > 0.05, f"Hammock did not visibly sag under sphere: sag={hammock_sag:.4f}m"
        if not compact:
            assert final_speed < 0.85 and final_speed < peak_speed * 0.75, (
                f"Sphere velocity not converging: final={final_speed:.3f}, peak={peak_speed:.3f}"
            )

        metrics = {
            "sphere_z": cz,
            "hammock_sag_m": hammock_sag,
            "max_penetration_m": penetration,
            "peak_speed": peak_speed,
            "final_speed": final_speed,
        }
        print(
            f"[PASS] {backend_name(backend):6s} Scenario 3 (Hammock<-Sphere): "
            f"sphere_z={cz:.4f}m, sag={hammock_sag:.4f}m, pen={penetration:.5f}m, v={peak_speed:.2f}->{final_speed:.2f}m/s"
        )
        return metrics
    finally:
        lib.xpbd_world_destroy(world)


# ---------------------------------------------------------------------------
# Scenario 4: Wind-driven cloth sail pulling floating 6-DOF boat in water
# ---------------------------------------------------------------------------
def run_scenario4_sail_boat(lib: C.CDLL, backend: int, compact: bool = False) -> dict[str, float]:
    def simulate(wind_on: bool):
        world = create_world(lib, backend, cap=2048, rigid_cap=8)
        try:
            # Calm water basin
            fnx, fny, fnz = (10, 5, 4) if compact else (16, 7, 5)
            fpos_list = []
            for k in range(fnz):
                for j in range(fny):
                    for i in range(fnx):
                        fpos_list.extend((
                            -0.65 + 1.85 * i / max(1, fnx - 1),
                            -0.42 + 0.84 * j / max(1, fny - 1),
                            0.05 + 0.075 * k,
                        ))
            fpos = (C.c_float * len(fpos_list))(*fpos_list)
            fdesc = FluidDesc()
            fdesc.struct_size = C.sizeof(FluidDesc)
            fdesc.particle_count = fnx * fny * fnz
            fdesc.material_id = 1
            fdesc.positions_xyz = C.cast(fpos, C.POINTER(C.c_float))
            fdesc.particle_radius = 0.038
            fdesc.rest_density = 6.0
            fdesc.compliance = 1e-2
            fdesc.viscosity = 0.15
            fdesc.pair_separation = 0.06
            fdesc.xsph_blend = 0.15
            fdesc.domain_lower[:] = (-0.85, -0.55, 0.0)
            fdesc.domain_upper[:] = (1.60, 0.55, 1.5)
            fluid_id = lib.xpbd_add_fluid_domain(world, C.byref(fdesc))
            assert fluid_id, last_err(lib)

            # Closed 3D boat hull mesh (density 1.8 < water 6.0 -> floats calmly!)
            hx, hy, hz = 0.22, 0.14, 0.075
            bverts, btris = make_closed_box_mesh(hx, hy, hz)
            water_top = 0.05 + 0.075 * (fnz - 1) + 0.038
            boat_init = (-0.20, 0.0, water_top + hz + 0.005)
            rdesc = RigidDesc()
            rdesc.struct_size = C.sizeof(RigidDesc)
            rdesc.position[:] = boat_init
            rdesc.orientation_xyzw[:] = (0.0, 0.0, 0.0, 1.0)
            rdesc.shape_type = RIGID_SHAPE_MESH
            rdesc.vertex_count = 8
            rdesc.vertices_xyz = C.cast(bverts, C.POINTER(C.c_float))
            rdesc.triangle_count = 12
            rdesc.triangle_indices = C.cast(btris, C.POINTER(C.c_uint32))
            rdesc.density = 1.8
            rdesc.friction = 0.2
            boat_id = lib.xpbd_add_rigid_body(world, C.byref(rdesc))
            assert boat_id, last_err(lib)

            # Cloth sail mounted on a mast above the deck (y-z plane, catching +x wind)
            snx, sny = (6, 6)
            sail_z0 = boat_init[2] + hz + 0.03
            v_arr, t_arr, p_arr = build_grid_cloth(
                snx, sny,
                lambda i, j: (boat_init[0], -0.18 + 0.36 * i / (snx - 1), sail_z0 + 0.32 * j / (sny - 1)),
                lambda i, j: 0.0,
            )
            mw_arr = (C.c_float * (snx * sny))(*([0.08] * (snx * sny)))
            cdesc = ClothDesc()
            cdesc.struct_size = C.sizeof(ClothDesc)
            cdesc.flags = 0
            cdesc.vertex_count = snx * sny
            cdesc.render_vertex_count = snx * sny
            cdesc.positions_xyz = C.cast(v_arr, C.POINTER(C.c_float))
            cdesc.triangle_count = len(t_arr) // 3
            cdesc.triangle_indices = C.cast(t_arr, C.POINTER(C.c_uint32))
            cdesc.pin_weights = C.cast(p_arr, C.POINTER(C.c_float))
            cdesc.mass_weights = C.cast(mw_arr, C.POINTER(C.c_float))
            cdesc.stretch_compliance = 1e-6
            cdesc.bend_compliance = 2e-3
            cdesc.constraint_damping = 0.1
            cdesc.thickness = 0.004
            sail_id = lib.xpbd_add_cloth(world, C.byref(cdesc))
            assert sail_id, last_err(lib)

            # Attach bottom boom (j == 0) + top mast corners to rigid boat
            att_indices = []
            att_offsets = []
            for j in range(sny):
                for i in range(snx):
                    if j == 0 or (j == sny - 1 and i in (0, snx // 2, snx - 1)):
                        idx = j * snx + i
                        att_indices.append(idx)
                        att_offsets.extend((
                            0.0,
                            -0.18 + 0.36 * i / (snx - 1),
                            (sail_z0 - boat_init[2]) + 0.32 * j / (sny - 1),
                        ))
            att_idx_arr = (C.c_uint32 * len(att_indices))(*att_indices)
            att_off_arr = (C.c_float * len(att_offsets))(*att_offsets)
            assert lib.xpbd_attach_particles_to_rigid(
                world, sail_id, boat_id, att_idx_arr, att_off_arr, len(att_indices), 1e-6
            ) == OK, last_err(lib)

            if wind_on:
                wind = ForceField(
                    C.sizeof(ForceField), FORCE_DIRECTIONAL, FORCE_MASK_CLOTH,
                    (C.c_float * 3)(0, 0, 0), (C.c_float * 3)(2.0, 0.0, 0.0),
                    0.0015, 0.0, 0.0, 0.0,
                )
                assert lib.xpbd_set_force_fields(world, C.byref(wind), 1) == OK, last_err(lib)

            cfg = make_coupling_cfg(
                COUPLING_FLUID_CLOTH | COUPLING_CLOTH_RIGID,
                fluid_cloth_compliance=1e-6,
                fluid_cloth_drag=1.0,
                fluid_buoyancy=0.1,
                wetness_rate=0.5,
                wetness_mass_mult=0.2,
                cloth_rigid_compliance=1e-7,
                cloth_rigid_friction=0.25,
                max_rigid_mass_ratio=12.0,
                max_pos_corr=0.05,
            )
            assert lib.xpbd_set_coupling_matrix(world, C.byref(cfg)) == OK, last_err(lib)

            step_world(lib, world, frames=14 if compact else 42, substeps=4, iters=4)

            st = read_rigid_state(lib, world, boat_id)
            sail_pos = read_float4(lib, world, sail_id, BUF_POS)
            fluid_pos = read_float4(lib, world, fluid_id, BUF_POS, limit=fdesc.particle_count)
            fluid_vel = read_float4(lib, world, fluid_id, BUF_VEL, limit=fdesc.particle_count)

            assert all(math.isfinite(st.com_inv_mass[k]) for k in range(4))
            assert all(math.isfinite(st.vel_flags[k]) for k in range(3))
            assert all(math.isfinite(st.rot_xyzw[k]) for k in range(4))
            assert all(math.isfinite(x) for row in sail_pos for x in row)
            assert all(math.isfinite(x) for row in fluid_pos for x in row)
            assert all(math.isfinite(x) for row in fluid_vel for x in row)

            # Check max attachment error
            max_att_err = 0.0
            for k, idx in enumerate(att_indices):
                local = (att_offsets[k * 3], att_offsets[k * 3 + 1], att_offsets[k * 3 + 2])
                rot_off = quat_rotate(st.rot_xyzw, local)
                qx = st.com_inv_mass[0] + rot_off[0]
                qy = st.com_inv_mass[1] + rot_off[1]
                qz = st.com_inv_mass[2] + rot_off[2]
                sp = sail_pos[idx]
                err = math.sqrt((sp[0] - qx) ** 2 + (sp[1] - qy) ** 2 + (sp[2] - qz) ** 2)
                max_att_err = max(max_att_err, err)

            return {
                "boat_x": st.com_inv_mass[0],
                "boat_z": st.com_inv_mass[2],
                "boat_vx": st.vel_flags[0],
                "max_att_err": max_att_err,
                "fluid_pos": fluid_pos,
            }
        finally:
            lib.xpbd_world_destroy(world)

    wind_res = simulate(wind_on=True)
    calm_res = simulate(wind_on=False)

    dx = wind_res["boat_x"] - calm_res["boat_x"]
    wake_rms = math.sqrt(
        sum(
            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
            for a, b in zip(wind_res["fluid_pos"], calm_res["fluid_pos"])
        ) / len(wind_res["fluid_pos"])
    )
    assert 0.16 < wind_res["boat_z"] < 0.75, f"Boat not floating stably on water: z={wind_res['boat_z']:.4f}"
    assert dx > (0.015 if compact else 0.08), f"Sail did not accelerate boat downwind: dx={dx:.4f}, wind={wind_res['boat_x']:.4f}, calm={calm_res['boat_x']:.4f}"
    assert wind_res["boat_vx"] > 0.04, f"Boat downwind velocity too low: vx={wind_res['boat_vx']:.4f}"
    assert wind_res["max_att_err"] < 0.03, f"Sail detached from boat: err={wind_res['max_att_err']:.4f}"
    assert wake_rms > 0.002, f"Boat did not displace water wake: wake_rms={wake_rms:.5f}"

    metrics = {
        "boat_dx": dx,
        "boat_vx": wind_res["boat_vx"],
        "boat_z": wind_res["boat_z"],
        "max_att_err": wind_res["max_att_err"],
        "wake_rms": wake_rms,
    }
    print(
        f"[PASS] {backend_name(backend):6s} Scenario 4 (Sail->Boat in Water): "
        f"boat_dx={dx:.4f}m, vx={wind_res['boat_vx']:.3f}m/s, z={wind_res['boat_z']:.3f}m, "
        f"att_err={wind_res['max_att_err']:.5f}m, wake_rms={wake_rms:.4f}m"
    )
    return metrics


# ---------------------------------------------------------------------------
# Scenario 5: Extreme hybrid stress on the platform's primary backend.
# ---------------------------------------------------------------------------
def run_scenario5_stress(lib: C.CDLL, backend: int) -> dict[str, float]:
    import numpy as np

    # Start with small initial capacity to prove dynamic 2x pool growth to 550k+
    world = create_world(lib, backend, cap=1024, rigid_cap=4)
    try:
        # 50,176 cloth vertices (224 x 224 grid, 99,458 triangles)
        nx, ny = 224, 224
        n_cloth = nx * ny
        gx, gy = np.meshgrid(
            np.linspace(-1.5, 1.5, nx, dtype=np.float32),
            np.linspace(-1.5, 1.5, ny, dtype=np.float32),
            indexing="xy",
        )
        cloth_pos = np.empty((n_cloth, 3), dtype=np.float32)
        cloth_pos[:, 0] = gx.reshape(-1)
        cloth_pos[:, 1] = gy.reshape(-1)
        cloth_pos[:, 2] = 0.65
        pins = np.zeros(n_cloth, dtype=np.float32)
        pins[0] = pins[nx - 1] = pins[(ny - 1) * nx] = pins[n_cloth - 1] = 1.0

        jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
        v00 = (jj * nx + ii).reshape(-1)
        v10 = v00 + 1
        v01 = v00 + nx
        v11 = v01 + 1
        tris = np.empty((v00.size * 2, 3), dtype=np.uint32)
        tris[0::2, 0] = v00; tris[0::2, 1] = v10; tris[0::2, 2] = v11
        tris[1::2, 0] = v00; tris[1::2, 1] = v11; tris[1::2, 2] = v01

        cdesc = ClothDesc()
        cdesc.struct_size = C.sizeof(ClothDesc)
        cdesc.flags = CLOTH_HARD_PINS
        cdesc.vertex_count = n_cloth
        cdesc.render_vertex_count = n_cloth
        cdesc.positions_xyz = cloth_pos.ctypes.data_as(C.POINTER(C.c_float))
        cdesc.triangle_count = tris.shape[0]
        cdesc.triangle_indices = tris.ctypes.data_as(C.POINTER(C.c_uint32))
        cdesc.pin_weights = pins.ctypes.data_as(C.POINTER(C.c_float))
        cdesc.stretch_compliance = 1e-5
        cdesc.bend_compliance = 1e-3
        cdesc.constraint_damping = 0.05
        cdesc.thickness = 0.004
        cloth_id = lib.xpbd_add_cloth(world, C.byref(cdesc))
        assert cloth_id, last_err(lib)

        # 500,000 fluid particles (100 x 100 x 50 grid)
        fnx, fny, fnz = 100, 100, 50
        n_fluid = fnx * fny * fnz
        fx, fy, fz = np.meshgrid(
            np.linspace(-1.4, 1.4, fnx, dtype=np.float32),
            np.linspace(-1.4, 1.4, fny, dtype=np.float32),
            np.linspace(0.85, 2.25, fnz, dtype=np.float32),
            indexing="ij",
        )
        fluid_pos = np.empty((n_fluid, 3), dtype=np.float32)
        fluid_pos[:, 0] = fx.reshape(-1)
        fluid_pos[:, 1] = fy.reshape(-1)
        fluid_pos[:, 2] = fz.reshape(-1)

        fdesc = FluidDesc()
        fdesc.struct_size = C.sizeof(FluidDesc)
        fdesc.particle_count = n_fluid
        fdesc.material_id = 1
        fdesc.positions_xyz = fluid_pos.ctypes.data_as(C.POINTER(C.c_float))
        fdesc.particle_radius = 0.014
        fdesc.rest_density = 6.0
        fdesc.compliance = 1e-2
        fdesc.viscosity = 0.08
        fdesc.pair_separation = 0.018
        fdesc.xsph_blend = 0.08
        fdesc.domain_lower[:] = (-2.0, -2.0, 0.0)
        fdesc.domain_upper[:] = (2.0, 2.0, 3.0)
        fluid_id = lib.xpbd_add_fluid_domain(world, C.byref(fdesc))
        assert fluid_id, last_err(lib)

        # 4 dynamic 6-DOF rigid spheres
        rigid_ids = []
        for idx, (rx, ry, rz) in enumerate(((-0.5, -0.5, 0.9), (0.5, -0.5, 0.9), (-0.5, 0.5, 0.9), (0.5, 0.5, 0.9))):
            rdesc = RigidDesc()
            rdesc.struct_size = C.sizeof(RigidDesc)
            rdesc.position[:] = (rx, ry, rz)
            rdesc.orientation_xyzw[:] = (0.0, 0.0, 0.0, 1.0)
            rdesc.shape_type = RIGID_SHAPE_SPHERE
            rdesc.radius = 0.14
            rdesc.density = 15.0
            rdesc.friction = 0.2
            rid = lib.xpbd_add_rigid_body(world, C.byref(rdesc))
            assert rid, last_err(lib)
            rigid_ids.append(rid)

        cfg = make_coupling_cfg(
            COUPLING_FLUID_CLOTH | COUPLING_CLOTH_RIGID,
            fluid_cloth_compliance=1e-6,
            fluid_cloth_drag=1.0,
            fluid_buoyancy=0.1,
            wetness_rate=1.0,
            wetness_mass_mult=0.5,
            cloth_rigid_compliance=1e-7,
            cloth_rigid_friction=0.2,
            max_rigid_mass_ratio=8.0,
            max_pos_corr=0.04,
        )
        assert lib.xpbd_set_coupling_matrix(world, C.byref(cfg)) == OK, last_err(lib)

        info = WorldInfo()
        info.struct_size = C.sizeof(WorldInfo)
        assert lib.xpbd_world_get_info(world, C.byref(info)) == OK, last_err(lib)
        assert info.particle_count == n_cloth + n_fluid
        assert info.particle_capacity >= n_cloth + n_fluid
        assert info.rigid_body_count == 4

        # Warmup 1 frame + measure 5 frames (substeps=1, iters=1 + also report substeps=2, iters=2)
        step_world(lib, world, frames=1, substeps=1, iters=1)
        frame_ms_1x1 = []
        stats = None
        for _ in range(5):
            t0 = time.perf_counter()
            stats = step_world(lib, world, frames=1, substeps=1, iters=1)
            frame_ms_1x1.append((time.perf_counter() - t0) * 1000.0)
        assert stats is not None and math.isfinite(stats.max_position_delta)
        assert all(math.isfinite(stats.rigid_accumulator[k]) for k in range(6))

        frame_ms_2x2 = []
        for _ in range(3):
            t0 = time.perf_counter()
            stats = step_world(lib, world, frames=1, substeps=2, iters=2)
            frame_ms_2x2.append((time.perf_counter() - t0) * 1000.0)

        # Verify zero NaN/Inf across ALL 50k cloth + 500k fluid + 4 rigids via zero-copy numpy view!
        for eid, expected_n in ((cloth_id, n_cloth), (fluid_id, n_fluid)):
            view = MappedView()
            assert lib.xpbd_map_entity_buffer(world, eid, BUF_POS, C.byref(view)) == OK, last_err(lib)
            try:
                assert view.stride == 16 and view.byte_size >= expected_n * view.stride
                arr = np.ctypeslib.as_array(C.cast(view.data, C.POINTER(C.c_float)), shape=(expected_n, 4))
                assert np.all(np.isfinite(arr)), f"Non-finite positions in entity {eid}"
            finally:
                lib.xpbd_unmap_entity_buffer(world, C.byref(view))
        for rid in rigid_ids:
            st = read_rigid_state(lib, world, rid)
            assert all(math.isfinite(st.com_inv_mass[k]) for k in range(4))
            assert all(math.isfinite(st.vel_flags[k]) for k in range(3))

        med_1x1 = statistics.median(frame_ms_1x1)
        med_2x2 = statistics.median(frame_ms_2x2)
        print(
            f"[PASS] {backend_name(backend)} Scenario 5 (Hybrid Stress 500k fluid + 50k cloth + 4 rigids): "
            f"particles={info.particle_count} (cap={info.particle_capacity}), "
            f"1x1={med_1x1:.2f}ms/frame, 2x2={med_2x2:.2f}ms/frame, 0 NaN/Inf"
        )
        return {
            "particles": float(info.particle_count),
            "capacity": float(info.particle_capacity),
            "ms_1x1": med_1x1,
            "ms_2x2": med_2x2,
        }
    finally:
        lib.xpbd_world_destroy(world)


def validation_child() -> int:
    lib = load_library()
    primary = platform_backends()[0]
    run_scenario1_waterfall_cloth(lib, primary, compact=False)
    run_scenario2_hair_water(lib, primary, compact=False)
    run_scenario3_hammock_sphere(lib, primary, compact=False)
    run_scenario4_sail_boat(lib, primary, compact=False)
    print("VALIDATION_CHILD_PASS")
    return 0


def main() -> int:
    if "--validation-child" in sys.argv:
        return validation_child()
    lib = load_library()
    assert lib.xpbd_world_abi_version() == 10000

    backends = platform_backends()
    for backend in backends:
        run_scenario1_waterfall_cloth(lib, backend)
        run_scenario2_hair_water(lib, backend)
        run_scenario3_hammock_sphere(lib, backend)
        run_scenario4_sail_boat(lib, backend)

    if sys.platform == "darwin":
        env = os.environ.copy()
        env["MTL_DEBUG_LAYER"] = "1"
        env["MTL_SHADER_VALIDATION"] = "1"
        proc = subprocess.run(
            [sys.executable, __file__, "--validation-child"],
            env=env, capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "VALIDATION_CHILD_PASS" in proc.stdout, proc.stdout + proc.stderr
        lowered = (proc.stdout + proc.stderr).lower()
        assert not any(tok in lowered for tok in ("validation failed", "shader validation", "error:", "fault")), (
            proc.stdout + proc.stderr
        )
        print("[PASS] Metal Debug Layer + Shader Validation (all 4 coupling scenarios): 0 validation errors")

    run_scenario5_stress(lib, backends[0])
    print("=== ALL PHASE 2A MULTI-PHYSICS COUPLING GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
