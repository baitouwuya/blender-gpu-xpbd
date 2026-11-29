#!/usr/bin/env python3
"""
Phase 0 Verification Suite — Unified XPBD Multi-Physics Engine (v1.0)

Verifies all Phase 0 acceptance gates:
  1. Single-library C ABI v1.0 (XPBD_WORLD_ABI_VERSION == 10000) & zero external runtime deps.
  2. Cross-backend single-source Slang equivalence: Metal or CUDA vs Vulkan match < 1e-5
     on particle positions, velocities, and signed 6-DOF wave-reduced atomic accumulators.
  3. Hot-kernel Metal override (shaders/overrides/metal/phase0_override.metal) empirically active.
  4. Dynamic 2x-growable ParticlePool (> 300k particles) & RigidBodyPool (> 16 rigid bodies)
     with data preservation, on-demand fluid allocation, and UMA zero-copy map/unmap guard.
  5. Strict-keyed MTLBinaryArchive warm reload cache hits AND automatic bypass with 0 errors
     under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "addon" / "gpu_xpbd_cloth" / "bin"

XPBD_WORLD_ABI_VERSION = 10000

XPBD_STATUS_OK = 0
XPBD_STATUS_INVALID_ARGUMENT = -1
XPBD_STATUS_INVALID_HANDLE = -2
XPBD_STATUS_UNSUPPORTED_BACKEND = -3
XPBD_STATUS_BACKEND_FAILURE = -4
XPBD_STATUS_CAPACITY_FAILURE = -5
XPBD_STATUS_BUFFER_MAPPED = -6

XPBD_BACKEND_AUTO = 0
XPBD_BACKEND_METAL = 1
XPBD_BACKEND_CUDA = 2
XPBD_BACKEND_VULKAN = 3

XPBD_BUFFER_POS = 1
XPBD_BUFFER_PREV_POS = 2
XPBD_BUFFER_PRED_POS = 3
XPBD_BUFFER_VEL = 4
XPBD_BUFFER_EXT_FORCE = 5
XPBD_BUFFER_META = 6
XPBD_BUFFER_LAMBDA_DENSITY = 7
XPBD_BUFFER_PIN_TARGET = 8
XPBD_BUFFER_RIGID_STATE = 9

XPBD_COLLIDER_MESH = 1
XPBD_FORCE_VORTEX = 4
XPBD_STEP_FLAG_NONE = 0
XPBD_STEP_FLAG_PROBE_OVERRIDE = 1 << 0
XPBD_STEP_FLAG_RHI_DIAGNOSTIC = 1 << 1


class XpbdWorldDesc(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("initial_particle_capacity", ctypes.c_uint32),
        ("initial_rigid_capacity", ctypes.c_uint32),
        ("initial_constraint_capacity", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("gravity", ctypes.c_float * 3),
        ("fixed_dt", ctypes.c_float),
    ]


class XpbdClothDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("vertex_count", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("positions_xyz", ctypes.POINTER(ctypes.c_float)),
        ("velocities_xyz", ctypes.POINTER(ctypes.c_float)),
        ("inverse_masses", ctypes.POINTER(ctypes.c_float)),
        ("render_vertex_count", ctypes.c_uint32),
        ("triangle_count", ctypes.c_uint32),
        ("triangle_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("sewing_edge_count", ctypes.c_uint32),
        ("sewing_edge_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("pin_weights", ctypes.POINTER(ctypes.c_float)),
        ("stretch_weights", ctypes.POINTER(ctypes.c_float)),
        ("bend_weights", ctypes.POINTER(ctypes.c_float)),
        ("friction_weights", ctypes.POINTER(ctypes.c_float)),
        ("thickness_weights", ctypes.POINTER(ctypes.c_float)),
        ("mass_weights", ctypes.POINTER(ctypes.c_float)),
        ("shrink_weights", ctypes.POINTER(ctypes.c_float)),
        ("weld_tolerance", ctypes.c_float),
        ("stretch_compliance", ctypes.c_float),
        ("bend_compliance", ctypes.c_float),
        ("sew_compliance", ctypes.c_float),
        ("pin_compliance", ctypes.c_float),
        ("constraint_damping", ctypes.c_float),
        ("thickness", ctypes.c_float),
        ("friction", ctypes.c_float),
        ("tether_max_scale", ctypes.c_float),
        ("tether_stiffness", ctypes.c_float),
        ("volume_compliance", ctypes.c_float),
        ("volume_scale", ctypes.c_float),
        ("pressure", ctypes.c_float),
        ("air_drag", ctypes.c_float),
        ("air_lift", ctypes.c_float),
    ]


class XpbdHairDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("point_count", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("positions_xyz", ctypes.POINTER(ctypes.c_float)),
        ("velocities_xyz", ctypes.POINTER(ctypes.c_float)),
        ("inverse_masses", ctypes.POINTER(ctypes.c_float)),
        ("strand_count", ctypes.c_uint32),
        ("strand_offsets", ctypes.POINTER(ctypes.c_uint32)),
        ("segment_count", ctypes.c_uint32),
        ("segment_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("radii", ctypes.POINTER(ctypes.c_float)),
        ("pin_weights", ctypes.POINTER(ctypes.c_float)),
        ("root_stiffness", ctypes.c_float),
        ("shape_retention", ctypes.c_float),
        ("tip_taper", ctypes.c_float),
        ("self_collision_radius", ctypes.c_float),
        ("friction", ctypes.c_float),
        ("thickness", ctypes.c_float),
        ("constraint_damping", ctypes.c_float),
        ("tether_max_scale", ctypes.c_float),
        ("tether_stiffness", ctypes.c_float),
        ("air_drag", ctypes.c_float),
        ("air_lift", ctypes.c_float),
    ]


class XpbdFluidEmitterSample(ctypes.Structure):
    _fields_ = [
        ("position", ctypes.c_float * 3),
        ("velocity", ctypes.c_float * 3),
        ("frame_start", ctypes.c_int32),
        ("frame_end", ctypes.c_int32),
    ]


class XpbdFluidOutflow(ctypes.Structure):
    _fields_ = [
        ("center", ctypes.c_float * 3),
        ("inverse_basis", ctypes.c_float * 9),
        ("frame_start", ctypes.c_int32),
        ("frame_end", ctypes.c_int32),
    ]


class XpbdFluidDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("particle_count", ctypes.c_uint32),
        ("material_id", ctypes.c_uint32),
        ("positions_xyz", ctypes.POINTER(ctypes.c_float)),
        ("velocities_xyz", ctypes.POINTER(ctypes.c_float)),
        ("particle_radius", ctypes.c_float),
        ("rest_density", ctypes.c_float),
        ("compliance", ctypes.c_float),
        ("viscosity", ctypes.c_float),
        ("vorticity", ctypes.c_float),
        ("pair_separation", ctypes.c_float),
        ("xsph_blend", ctypes.c_float),
        ("surface_tension", ctypes.c_float),
        ("obstacle_margin", ctypes.c_float),
        ("obstacle_friction", ctypes.c_float),
        ("domain_lower", ctypes.c_float * 3),
        ("domain_upper", ctypes.c_float * 3),
        ("initial_velocity", ctypes.c_float * 3),
        ("emitter_count", ctypes.c_uint32),
        ("emitters", ctypes.POINTER(XpbdFluidEmitterSample)),
        ("outflow_count", ctypes.c_uint32),
        ("outflows", ctypes.POINTER(XpbdFluidOutflow)),
    ]


class XpbdRigidBodyDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("position", ctypes.c_float * 3),
        ("orientation_xyzw", ctypes.c_float * 4),
        ("linear_velocity", ctypes.c_float * 3),
        ("angular_velocity", ctypes.c_float * 3),
        ("inverse_mass", ctypes.c_float),
        ("inverse_inertia_body", ctypes.c_float * 9),
        ("shape_type", ctypes.c_int32),
        ("vertex_count", ctypes.c_uint32),
        ("vertices_xyz", ctypes.POINTER(ctypes.c_float)),
        ("triangle_count", ctypes.c_uint32),
        ("triangle_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("radius", ctypes.c_float),
        ("density", ctypes.c_float),
        ("friction", ctypes.c_float),
    ]


class XpbdColliderDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("type", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("vertex_count", ctypes.c_uint32),
        ("vertices_xyz", ctypes.POINTER(ctypes.c_float)),
        ("position", ctypes.c_float * 3),
        ("radius", ctypes.c_float),
        ("triangle_count", ctypes.c_uint32),
        ("triangle_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("margin", ctypes.c_float),
        ("friction", ctypes.c_float),
    ]


class XpbdForceField(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("type", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("position", ctypes.c_float * 3),
        ("direction", ctypes.c_float * 3),
        ("strength", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("frequency", ctypes.c_float),
        ("phase", ctypes.c_float),
    ]


class XpbdCouplingConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("compliance", ctypes.c_float),
        ("damping", ctypes.c_float),
        ("max_position_correction", ctypes.c_float),
        ("wetness_mass_gain", ctypes.c_float),
        ("fluid_cloth_compliance", ctypes.c_float),
        ("fluid_cloth_drag", ctypes.c_float),
        ("fluid_buoyancy", ctypes.c_float),
        ("wetness_accumulation_rate", ctypes.c_float),
        ("wetness_mass_multiplier", ctypes.c_float),
        ("max_effective_mass_ratio", ctypes.c_float),
        ("cloth_rigid_compliance", ctypes.c_float),
        ("cloth_rigid_friction", ctypes.c_float),
        ("max_rigid_mass_ratio", ctypes.c_float),
    ]


class XpbdStepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dt", ctypes.c_float),
        ("substeps", ctypes.c_uint32),
        ("solver_iterations", ctypes.c_uint32),
        ("self_collision_interval", ctypes.c_uint32),
    ]


class XpbdStepStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("frame_index", ctypes.c_uint32),
        ("substeps", ctypes.c_uint32),
        ("particle_count", ctypes.c_uint32),
        ("rigid_body_count", ctypes.c_uint32),
        ("hot_kernel_override_active", ctypes.c_uint32),
        ("max_position_delta", ctypes.c_float),
        ("rigid_accumulator", ctypes.c_float * 6),
    ]


class XpbdMappedView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("byte_size", ctypes.c_size_t),
        ("stride", ctypes.c_uint32),
        ("entity_id", ctypes.c_uint32),
        ("semantic", ctypes.c_int32),
        ("token", ctypes.c_uint32),
    ]


class XpbdWorldInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("particle_count", ctypes.c_uint32),
        ("particle_capacity", ctypes.c_uint32),
        ("rigid_body_count", ctypes.c_uint32),
        ("rigid_body_capacity", ctypes.c_uint32),
        ("constraint_capacity", ctypes.c_uint32),
        ("active_mappings", ctypes.c_uint32),
        ("hot_kernel_override_active", ctypes.c_uint32),
        ("binary_archive_hit", ctypes.c_uint32),
        ("binary_archive_bypassed", ctypes.c_uint32),
        ("uma_zero_copy", ctypes.c_uint32),
        ("shader_content_hash", ctypes.c_uint64),
        ("device_name", ctypes.c_char * 128),
        ("archive_path", ctypes.c_char * 256),
    ]


def library_path() -> Path:
    if sys.platform == "darwin":
        return BIN_DIR / "libgpu_xpbd_world.dylib"
    if sys.platform == "win32":
        return BIN_DIR / "gpu_xpbd_world.dll"
    return BIN_DIR / "libgpu_xpbd_world.so"


def platform_backends() -> tuple[int, ...]:
    if sys.platform == "darwin":
        return (XPBD_BACKEND_METAL, XPBD_BACKEND_VULKAN)
    if sys.platform == "win32":
        return (XPBD_BACKEND_CUDA, XPBD_BACKEND_VULKAN)
    # Probe the driver, not world_create: a broken embedded CUDA shader is a
    # test failure on a CUDA host, not a reason to skip that backend.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        if "libcuda.so.1: cannot open shared object file: No such file" not in str(exc):
            raise
        return (XPBD_BACKEND_VULKAN,)
    rc = driver.cuInit(0)
    if rc == 100:  # CUDA_ERROR_NO_DEVICE
        return (XPBD_BACKEND_VULKAN,)
    assert rc == 0, f"cuInit failed: {rc}"
    count = ctypes.c_int()
    assert driver.cuDeviceGetCount(ctypes.byref(count)) == 0
    return (XPBD_BACKEND_CUDA, XPBD_BACKEND_VULKAN) if count.value else (XPBD_BACKEND_VULKAN,)


def load_world_lib() -> ctypes.CDLL:
    path = library_path()
    assert path.is_file(), f"Missing world library: {path}"
    lib = ctypes.CDLL(str(path))

    lib.xpbd_world_abi_version.argtypes = []
    lib.xpbd_world_abi_version.restype = ctypes.c_uint32

    lib.xpbd_world_last_error.argtypes = []
    lib.xpbd_world_last_error.restype = ctypes.c_char_p

    lib.xpbd_world_create.argtypes = [ctypes.POINTER(XpbdWorldDesc)]
    lib.xpbd_world_create.restype = ctypes.c_uint64

    lib.xpbd_world_destroy.argtypes = [ctypes.c_uint64]
    lib.xpbd_world_destroy.restype = None

    lib.xpbd_world_get_info.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdWorldInfo)]
    lib.xpbd_world_get_info.restype = ctypes.c_int32

    lib.xpbd_add_cloth.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdClothDesc)]
    lib.xpbd_add_cloth.restype = ctypes.c_uint32

    lib.xpbd_add_hair.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdHairDesc)]
    lib.xpbd_add_hair.restype = ctypes.c_uint32

    lib.xpbd_add_fluid_domain.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdFluidDesc)]
    lib.xpbd_add_fluid_domain.restype = ctypes.c_uint32

    lib.xpbd_add_rigid_body.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdRigidBodyDesc)]
    lib.xpbd_add_rigid_body.restype = ctypes.c_uint32

    lib.xpbd_add_collider.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdColliderDesc)]
    lib.xpbd_add_collider.restype = ctypes.c_uint32

    lib.xpbd_remove_entity.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.xpbd_remove_entity.restype = ctypes.c_int32

    lib.xpbd_update_collider_mesh.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32
    ]
    lib.xpbd_update_collider_mesh.restype = ctypes.c_int32

    lib.xpbd_update_pins.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32
    ]
    lib.xpbd_update_pins.restype = ctypes.c_int32

    lib.xpbd_set_force_fields.argtypes = [
        ctypes.c_uint64, ctypes.POINTER(XpbdForceField), ctypes.c_uint32
    ]
    lib.xpbd_set_force_fields.restype = ctypes.c_int32

    lib.xpbd_set_coupling_matrix.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdCouplingConfig)]
    lib.xpbd_set_coupling_matrix.restype = ctypes.c_int32

    lib.xpbd_world_step.argtypes = [
        ctypes.c_uint64, ctypes.POINTER(XpbdStepParams), ctypes.POINTER(XpbdStepStats)
    ]
    lib.xpbd_world_step.restype = ctypes.c_int32

    lib.xpbd_map_entity_buffer.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(XpbdMappedView)
    ]
    lib.xpbd_map_entity_buffer.restype = ctypes.c_int32

    lib.xpbd_unmap_entity_buffer.argtypes = [ctypes.c_uint64, ctypes.POINTER(XpbdMappedView)]
    lib.xpbd_unmap_entity_buffer.restype = None

    return lib


def last_err(lib: ctypes.CDLL) -> str:
    raw = lib.xpbd_world_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def read_mapped_float4s(lib: ctypes.CDLL, world: int, entity: int, semantic: int) -> list[tuple[float, float, float, float]]:
    view = XpbdMappedView()
    rc = lib.xpbd_map_entity_buffer(world, entity, semantic, ctypes.byref(view))
    assert rc == XPBD_STATUS_OK, f"map_entity_buffer failed ({rc}): {last_err(lib)}"
    assert view.data and view.stride == 16 and view.byte_size % 16 == 0
    count = view.byte_size // 16
    arr = (ctypes.c_float * (count * 4)).from_address(view.data)
    out = [(arr[i * 4], arr[i * 4 + 1], arr[i * 4 + 2], arr[i * 4 + 3]) for i in range(count)]
    lib.xpbd_unmap_entity_buffer(world, ctypes.byref(view))
    assert view.data is None and view.token == 0
    return out


def make_world_desc(backend: int, gravity=(1.25, -0.75, -9.81), init_p=64, init_r=4, init_c=16) -> XpbdWorldDesc:
    desc = XpbdWorldDesc()
    desc.abi_version = XPBD_WORLD_ABI_VERSION
    desc.struct_size = ctypes.sizeof(XpbdWorldDesc)
    desc.backend = backend
    desc.flags = 0
    desc.initial_particle_capacity = init_p
    desc.initial_rigid_capacity = init_r
    desc.initial_constraint_capacity = init_c
    desc.gravity[0], desc.gravity[1], desc.gravity[2] = gravity
    desc.fixed_dt = 1.0 / 60.0
    return desc


def test_abi_and_runtime_deps(lib: ctypes.CDLL) -> None:
    assert lib.xpbd_world_abi_version() == XPBD_WORLD_ABI_VERSION
    expected_sizes = {
        XpbdWorldDesc: 48,
        XpbdClothDesc: 192,
        XpbdHairDesc: 136,
        XpbdFluidEmitterSample: 32,
        XpbdFluidOutflow: 56,
        XpbdFluidDesc: 136,
        XpbdRigidBodyDesc: 152,
        XpbdColliderDesc: 64,
        XpbdForceField: 52,
        XpbdCouplingConfig: 60,
        XpbdStepParams: 24,
        XpbdStepStats: 56,
        XpbdMappedView: 32,
        XpbdWorldInfo: 440,
    }
    for cls, expected in expected_sizes.items():
        actual = ctypes.sizeof(cls)
        assert actual == expected, f"{cls.__name__} size {actual} != {expected}"

    # Verify ABI mismatch is rejected cleanly.
    bad = make_world_desc(XPBD_BACKEND_AUTO)
    bad.abi_version = 9999
    assert lib.xpbd_world_create(ctypes.byref(bad)) == 0
    assert "ABI version mismatch" in last_err(lib)

    # Verify zero external runtime SDK dependencies on macOS.
    if sys.platform == "darwin":
        proc = subprocess.run(["otool", "-L", str(library_path())], capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines()[1:]:
            dep = line.strip().split(" ", 1)[0]
            allowed = (
                dep.startswith("@rpath/libgpu_xpbd_world.dylib")
                or dep.startswith("/System/Library/Frameworks/")
                or dep.startswith("/usr/lib/")
            )
            assert allowed, f"Forbidden external runtime dependency in dylib: {dep}"

    # Verify AUTO selects Metal on macOS and strict struct_size rejects legacy truncated descriptors.
    desc = make_world_desc(XPBD_BACKEND_AUTO)
    w = lib.xpbd_world_create(ctypes.byref(desc))
    assert w != 0, f"AUTO world create failed: {last_err(lib)}"
    try:
        bad_cloth = XpbdClothDesc(struct_size=40)
        assert lib.xpbd_add_cloth(w, ctypes.byref(bad_cloth)) == 0
        assert "struct_size mismatch" in last_err(lib)

        info = XpbdWorldInfo()
        info.struct_size = ctypes.sizeof(XpbdWorldInfo)
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK
        assert info.backend == platform_backends()[0]
        if sys.platform == "darwin":
            assert info.uma_zero_copy == 1
            assert info.hot_kernel_override_active == 1
        print(
            f"[PASS] ABI v{XPBD_WORLD_ABI_VERSION} & strict struct_size & zero external deps | "
            f"AUTO -> backend={info.backend} ({info.device_name.decode()}) hash=0x{info.shader_content_hash:016x}"
        )
    finally:
        lib.xpbd_world_destroy(w)


def run_cross_backend_scenario(lib: ctypes.CDLL, backend: int):
    gravity = (1.25, -0.75, -9.81)
    desc = make_world_desc(backend, gravity=gravity, init_p=128, init_r=4, init_c=16)
    w = lib.xpbd_world_create(ctypes.byref(desc))
    assert w != 0, f"Create backend={backend} failed: {last_err(lib)}"

    try:
        n_cloth = 512
        n_hair = 256
        n_fluid = 256

        c_pos = (ctypes.c_float * (n_cloth * 3))()
        c_vel = (ctypes.c_float * (n_cloth * 3))()
        c_inv = (ctypes.c_float * n_cloth)()
        for i in range(n_cloth):
            c_pos[i * 3 + 0] = -1.5 + 0.006 * i
            c_pos[i * 3 + 1] = 0.75 * math.sin(i * 0.13)
            c_pos[i * 3 + 2] = 2.0 + 0.5 * math.cos(i * 0.07)
            c_vel[i * 3 + 0] = 0.2 * math.cos(i * 0.05)
            c_vel[i * 3 + 1] = -0.15
            c_vel[i * 3 + 2] = 0.1 * math.sin(i * 0.11)
            c_inv[i] = 0.0 if (i % 64 == 0) else (0.5 + 0.5 * ((i % 7) / 6.0))

        cdesc = XpbdClothDesc(
            struct_size=ctypes.sizeof(XpbdClothDesc),
            flags=0,
            vertex_count=n_cloth,
            material_id=1,
            positions_xyz=c_pos,
            velocities_xyz=c_vel,
            inverse_masses=c_inv,
        )
        cloth_id = lib.xpbd_add_cloth(w, ctypes.byref(cdesc))
        assert cloth_id != 0, last_err(lib)

        h_pos = (ctypes.c_float * (n_hair * 3))()
        h_inv = (ctypes.c_float * n_hair)()
        for i in range(n_hair):
            h_pos[i * 3 + 0] = 0.4 * math.cos(i * 0.2)
            h_pos[i * 3 + 1] = -0.8 + 0.005 * i
            h_pos[i * 3 + 2] = 1.2
            h_inv[i] = 0.8
        hdesc = XpbdHairDesc(
            struct_size=ctypes.sizeof(XpbdHairDesc),
            flags=0,
            point_count=n_hair,
            material_id=2,
            positions_xyz=h_pos,
            velocities_xyz=None,
            inverse_masses=h_inv,
        )
        hair_id = lib.xpbd_add_hair(w, ctypes.byref(hdesc))
        assert hair_id != 0, last_err(lib)

        f_pos = (ctypes.c_float * (n_fluid * 3))()
        for i in range(n_fluid):
            f_pos[i * 3 + 0] = -0.6 + 0.004 * i
            f_pos[i * 3 + 1] = 0.3 * math.cos(i * 0.17)
            f_pos[i * 3 + 2] = 0.5 + 0.003 * i
        fdesc = XpbdFluidDesc(
            struct_size=ctypes.sizeof(XpbdFluidDesc),
            flags=0,
            particle_count=n_fluid,
            material_id=3,
            positions_xyz=f_pos,
            velocities_xyz=None,
            particle_radius=0.025,
            rest_density=1000.0,
            domain_lower=(ctypes.c_float * 3)(-1, -1, 0),
            domain_upper=(ctypes.c_float * 3)(1, 1, 2),
        )
        fluid_id = lib.xpbd_add_fluid_domain(w, ctypes.byref(fdesc))
        assert fluid_id != 0, last_err(lib)

        # Exercise collider, pins, force fields, and coupling config APIs.
        coll_verts = (ctypes.c_float * 9)(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        coll_desc = XpbdColliderDesc(
            struct_size=ctypes.sizeof(XpbdColliderDesc),
            type=XPBD_COLLIDER_MESH,
            flags=0,
            vertex_count=3,
            vertices_xyz=coll_verts,
            position=(ctypes.c_float * 3)(0.0, 0.0, 0.0),
            radius=0.0,
        )
        coll_id = lib.xpbd_add_collider(w, ctypes.byref(coll_desc))
        assert coll_id != 0
        assert lib.xpbd_update_collider_mesh(w, coll_id, coll_verts, 3) == XPBD_STATUS_OK

        pins = (ctypes.c_float * 4)(0.0, 0.0, 2.0, 1.0)
        assert lib.xpbd_update_pins(w, cloth_id, pins, 1) == XPBD_STATUS_OK

        ff = XpbdForceField(
            struct_size=ctypes.sizeof(XpbdForceField),
            type=XPBD_FORCE_VORTEX,
            flags=0,
            position=(ctypes.c_float * 3)(0.0, 0.0, 0.0),
            direction=(ctypes.c_float * 3)(0.0, 0.0, 1.0),
            strength=2.5,
            radius=3.0,
            frequency=1.0,
            phase=0.0,
        )
        assert lib.xpbd_set_force_fields(w, ctypes.byref(ff), 1) == XPBD_STATUS_OK

        cc = XpbdCouplingConfig(
            struct_size=ctypes.sizeof(XpbdCouplingConfig),
            flags=0,
            compliance=1e-6,
            damping=0.05,
            max_position_correction=0.05,
            wetness_mass_gain=0.4,
        )
        assert lib.xpbd_set_coupling_matrix(w, ctypes.byref(cc)) == XPBD_STATUS_OK

        # Step 3 RHI diagnostic frames (substeps=4, dt=1/60)
        step = XpbdStepParams(
            struct_size=ctypes.sizeof(XpbdStepParams),
            flags=XPBD_STEP_FLAG_RHI_DIAGNOSTIC,
            dt=1.0 / 60.0,
            substeps=4,
            solver_iterations=2,
            self_collision_interval=1,
        )
        stats = XpbdStepStats()
        stats.struct_size = ctypes.sizeof(XpbdStepStats)
        for frame in range(3):
            rc = lib.xpbd_world_step(w, ctypes.byref(step), ctypes.byref(stats))
            assert rc == XPBD_STATUS_OK, f"step failed on backend={backend}: {last_err(lib)}"
            assert stats.frame_index == frame + 1
            assert stats.particle_count == n_cloth + n_hair + n_fluid

        normal_accum = [float(stats.rigid_accumulator[i]) for i in range(6)]
        cloth_pos = read_mapped_float4s(lib, w, cloth_id, XPBD_BUFFER_POS)
        cloth_vel = read_mapped_float4s(lib, w, cloth_id, XPBD_BUFFER_VEL)
        fluid_pos = read_mapped_float4s(lib, w, fluid_id, XPBD_BUFFER_POS)[:n_fluid]

        # Verify pinned vertex (i=0, inv_mass=0) did NOT move, while dynamic vertex (i=1) moved accurately.
        assert abs(cloth_pos[0][0] - (-1.5)) < 1e-6 and abs(cloth_pos[0][2] - 2.5) < 1e-6
        assert cloth_pos[1][2] < (2.0 + 0.5 * math.cos(0.07))

        # Now run a 0-substep-dt probe step (very tiny dt) to measure override_mode==1 delta directly.
        probe_step = XpbdStepParams(
            struct_size=ctypes.sizeof(XpbdStepParams),
            flags=XPBD_STEP_FLAG_RHI_DIAGNOSTIC | XPBD_STEP_FLAG_PROBE_OVERRIDE,
            dt=1e-7,
            substeps=1,
            solver_iterations=1,
            self_collision_interval=1,
        )
        probe_stats = XpbdStepStats()
        probe_stats.struct_size = ctypes.sizeof(XpbdStepStats)
        assert lib.xpbd_world_step(w, ctypes.byref(probe_step), ctypes.byref(probe_stats)) == XPBD_STATUS_OK
        probe_accum = [float(probe_stats.rigid_accumulator[i]) for i in range(6)]

        info = XpbdWorldInfo(struct_size=ctypes.sizeof(XpbdWorldInfo))
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK
        assert info.backend == stats.backend == backend and info.shader_content_hash != 0
        assert info.hot_kernel_override_active == stats.hot_kernel_override_active
        if sys.platform == "win32":
            assert info.uma_zero_copy == 0 and info.binary_archive_bypassed == 0
            if backend == XPBD_BACKEND_CUDA or not info.archive_path:
                assert not info.archive_path and not info.binary_archive_hit
            elif info.binary_archive_hit:
                assert Path(os.fsdecode(info.archive_path)).is_file()

        return {
            "backend": stats.backend,
            "override_active": int(stats.hot_kernel_override_active),
            "normal_accum": normal_accum,
            "probe_accum": probe_accum,
            "cloth_pos": cloth_pos,
            "cloth_vel": cloth_vel,
            "fluid_pos": fluid_pos,
        }
    finally:
        lib.xpbd_world_destroy(w)


def test_backend_equivalence_and_override(lib: ctypes.CDLL, backends: tuple[int, ...]) -> None:
    results = {}
    for backend in backends:
        result = run_cross_backend_scenario(lib, backend)
        delta = result["probe_accum"][0] - result["normal_accum"][0]
        expected = 1.0 if backend == XPBD_BACKEND_METAL else -0.75
        assert abs(delta - expected) < 1e-4, (backend, delta, expected)
        assert result["normal_accum"][2] < -1.0
        if backend == XPBD_BACKEND_METAL:
            assert result["override_active"] == 1
        elif backend == XPBD_BACKEND_VULKAN:
            assert result["override_active"] == 0
        print(f"[PASS] backend={backend} Phase 0 GPU probe: delta={delta:+.4f}")
        results[backend] = result
    if len(backends) == 1:
        return
    primary, vk = (results[b] for b in backends)

    primary_pos = primary["cloth_pos"] + primary["fluid_pos"]
    vk_pos = vk["cloth_pos"] + vk["fluid_pos"]
    assert len(primary_pos) == len(vk_pos)
    max_pos_diff = 0.0
    for a, b in zip(primary_pos, vk_pos):
        for k in range(4):
            max_pos_diff = max(max_pos_diff, abs(a[k] - b[k]))

    assert len(primary["cloth_vel"]) == len(vk["cloth_vel"])
    max_vel_diff = 0.0
    for a, b in zip(primary["cloth_vel"], vk["cloth_vel"]):
        for k in range(4):
            max_vel_diff = max(max_vel_diff, abs(a[k] - b[k]))

    accum_diffs = [abs(primary["normal_accum"][i] - vk["normal_accum"][i]) for i in range(6)]
    max_accum_diff = max(accum_diffs)

    assert max(max_pos_diff, max_vel_diff, max_accum_diff) < 1e-5, (max_pos_diff, max_vel_diff, max_accum_diff)
    print(
        f"[PASS] backends={backends} Slang equivalence: "
        f"max_pos_diff={max_pos_diff:.2e}, max_vel_diff={max_vel_diff:.2e}, max_accum_diff={max_accum_diff:.2e}"
    )


def test_dynamic_pools_and_mapping_guard(lib: ctypes.CDLL, backend: int) -> None:
    desc = make_world_desc(backend, init_p=64, init_r=4, init_c=16)
    w = lib.xpbd_world_create(ctypes.byref(desc))
    assert w != 0, last_err(lib)

    try:
        # 1. Add initial small cloth entity with known sentinel coordinates.
        p0 = (ctypes.c_float * 9)(1.25, -2.5, 3.75, 4.0, 5.0, 6.0, -7.0, 8.5, -9.25)
        cdesc = XpbdClothDesc(
            struct_size=ctypes.sizeof(XpbdClothDesc),
            flags=0,
            vertex_count=3,
            material_id=1,
            positions_xyz=p0,
            velocities_xyz=None,
            inverse_masses=None,
        )
        sentinel_cloth = lib.xpbd_add_cloth(w, ctypes.byref(cdesc))
        assert sentinel_cloth != 0

        # Verify on-demand memory: LAMBDA_DENSITY is NOT allocated yet for a pure-cloth world!
        bad_view = XpbdMappedView()
        assert lib.xpbd_map_entity_buffer(w, sentinel_cloth, XPBD_BUFFER_LAMBDA_DENSITY, ctypes.byref(bad_view)) == XPBD_STATUS_INVALID_ARGUMENT

        # 2. Grow ParticlePool past 300k limit (to 320,003 particles across multiple 2x growths).
        for chunk in (50_000, 120_000, 150_000):
            fdesc = XpbdFluidDesc(
                struct_size=ctypes.sizeof(XpbdFluidDesc),
                flags=0,
                particle_count=chunk,
                material_id=2,
                positions_xyz=None,
                velocities_xyz=None,
                particle_radius=0.02,
                rest_density=1000.0,
                domain_lower=(ctypes.c_float * 3)(-1, -1, -1),
                domain_upper=(ctypes.c_float * 3)(1, 1, 1),
            )
            fid = lib.xpbd_add_fluid_domain(w, ctypes.byref(fdesc))
            assert fid != 0, f"Fluid chunk {chunk} growth failed: {last_err(lib)}"

        # 3. Grow RigidBodyPool past v0.2.6 16-body limit (to 32 rigid bodies).
        rigid_ids = []
        sphere_radius = 0.1
        sphere_density = 1.0
        expected_inv_mass = 1.0 / (4.188790204786 * (sphere_radius ** 3) * sphere_density)
        for idx in range(32):
            rdesc = XpbdRigidBodyDesc(
                struct_size=ctypes.sizeof(XpbdRigidBodyDesc),
                flags=0,
                position=(ctypes.c_float * 3)(float(idx), -float(idx) * 0.5, 1.0 + float(idx)),
                orientation_xyzw=(ctypes.c_float * 4)(0.0, 0.0, 0.0, 1.0),
                linear_velocity=(ctypes.c_float * 3)(0.0, 0.0, 0.0),
                angular_velocity=(ctypes.c_float * 3)(0.0, 0.0, 0.0),
                inverse_mass=expected_inv_mass,
                inverse_inertia_body=(ctypes.c_float * 9)(1, 0, 0, 0, 1, 0, 0, 0, 1),
                shape_type=0,
                radius=sphere_radius,
                density=sphere_density,
                friction=0.2,
            )
            rid = lib.xpbd_add_rigid_body(w, ctypes.byref(rdesc))
            assert rid != 0, f"Rigid body {idx} failed: {last_err(lib)}"
            rigid_ids.append(rid)

        info = XpbdWorldInfo()
        info.struct_size = ctypes.sizeof(XpbdWorldInfo)
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK
        assert info.particle_count == 320_003
        assert info.particle_capacity >= 320_003
        assert info.rigid_body_count == 32
        assert info.rigid_body_capacity >= 32

        # Verify sentinel cloth GPU positions survived multiple 2x GPU buffer copies intact!
        preserved = read_mapped_float4s(lib, w, sentinel_cloth, XPBD_BUFFER_POS)
        assert abs(preserved[0][0] - 1.25) < 1e-6 and abs(preserved[0][1] - (-2.5)) < 1e-6 and abs(preserved[0][2] - 3.75) < 1e-6
        assert abs(preserved[2][0] - (-7.0)) < 1e-6 and abs(preserved[2][2] - (-9.25)) < 1e-6

        # Verify rigid body #0 and #31 survived RigidBodyPool 2x growth intact!
        for check_idx in (0, 31):
            rview = XpbdMappedView()
            assert lib.xpbd_map_entity_buffer(w, rigid_ids[check_idx], XPBD_BUFFER_RIGID_STATE, ctypes.byref(rview)) == XPBD_STATUS_OK
            com = (ctypes.c_float * 4).from_address(rview.data)
            assert abs(com[0] - float(check_idx)) < 1e-6 and abs(com[3] - expected_inv_mass) < 1e-3
            lib.xpbd_unmap_entity_buffer(w, ctypes.byref(rview))

        # The mapping lifetime guard applies to both UMA and staging mappings.
        view = XpbdMappedView()
        assert lib.xpbd_map_entity_buffer(w, sentinel_cloth, XPBD_BUFFER_POS, ctypes.byref(view)) == XPBD_STATUS_OK
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK
        assert info.active_mappings == 1

        step = XpbdStepParams(
            struct_size=ctypes.sizeof(XpbdStepParams),
            flags=XPBD_STEP_FLAG_RHI_DIAGNOSTIC,
            dt=1.0 / 60.0,
            substeps=2,
            solver_iterations=1,
            self_collision_interval=1,
        )
        stats = XpbdStepStats()
        stats.struct_size = ctypes.sizeof(XpbdStepStats)
        assert lib.xpbd_world_step(w, ctypes.byref(step), ctypes.byref(stats)) == XPBD_STATUS_BUFFER_MAPPED

        lib.xpbd_unmap_entity_buffer(w, ctypes.byref(view))
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK
        assert info.active_mappings == 0

        # 5. Execute GPU step on 320,003 particles + 32 rigid bodies and verify finite outputs.
        assert lib.xpbd_world_step(w, ctypes.byref(step), ctypes.byref(stats)) == XPBD_STATUS_OK
        assert stats.particle_count == 320_003 and stats.rigid_body_count == 32
        assert all(math.isfinite(stats.rigid_accumulator[i]) for i in range(6))

        print(
            f"[PASS] backend={backend} dynamic pools & mapping guard: particles={info.particle_count} (cap={info.particle_capacity}), "
            f"rigids={info.rigid_body_count} (cap={info.rigid_body_capacity}), map/unmap guard verified"
        )
    finally:
        lib.xpbd_world_destroy(w)


def run_metal_child_probe() -> None:
    lib = load_world_lib()
    desc = make_world_desc(XPBD_BACKEND_METAL, init_p=256, init_r=4, init_c=16)
    w = lib.xpbd_world_create(ctypes.byref(desc))
    assert w != 0, f"Child Metal create failed: {last_err(lib)}"
    try:
        info = XpbdWorldInfo()
        info.struct_size = ctypes.sizeof(XpbdWorldInfo)
        assert lib.xpbd_world_get_info(w, ctypes.byref(info)) == XPBD_STATUS_OK

        # Run real GPU compute dispatches under this environment (incl. MTL_DEBUG_LAYER / MTL_SHADER_VALIDATION).
        pos = (ctypes.c_float * (512 * 3))()
        for i in range(512):
            pos[i * 3 + 0] = 0.01 * i
            pos[i * 3 + 1] = -0.005 * i
            pos[i * 3 + 2] = 1.0
        cdesc = XpbdClothDesc(
            struct_size=ctypes.sizeof(XpbdClothDesc),
            flags=0,
            vertex_count=512,
            material_id=1,
            positions_xyz=pos,
            velocities_xyz=None,
            inverse_masses=None,
        )
        cid = lib.xpbd_add_cloth(w, ctypes.byref(cdesc))
        assert cid != 0

        step = XpbdStepParams(
            struct_size=ctypes.sizeof(XpbdStepParams),
            flags=XPBD_STEP_FLAG_RHI_DIAGNOSTIC,
            dt=1.0 / 60.0,
            substeps=2,
            solver_iterations=1,
            self_collision_interval=1,
        )
        stats = XpbdStepStats()
        stats.struct_size = ctypes.sizeof(XpbdStepStats)
        assert lib.xpbd_world_step(w, ctypes.byref(step), ctypes.byref(stats)) == XPBD_STATUS_OK
        out_pos = read_mapped_float4s(lib, w, cid, XPBD_BUFFER_POS)
        assert all(math.isfinite(out_pos[0][k]) for k in range(4))

        payload = {
            "binary_archive_hit": int(info.binary_archive_hit),
            "binary_archive_bypassed": int(info.binary_archive_bypassed),
            "hot_kernel_override_active": int(info.hot_kernel_override_active),
            "archive_path": info.archive_path.decode("utf-8", errors="replace"),
            "shader_content_hash": f"0x{info.shader_content_hash:016x}",
            "rigid_accum_z": float(stats.rigid_accumulator[2]),
        }
        print("CHILD_JSON:" + json.dumps(payload))
    finally:
        lib.xpbd_world_destroy(w)


def test_metal_archive_and_shader_validation() -> None:
    if sys.platform != "darwin":
        return

    with tempfile.TemporaryDirectory(prefix="xpbd-world-archive-") as archive_dir:
        base_env = os.environ.copy()
        for k in list(base_env):
            if k.startswith(("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION", "METAL_DEVICE_WRAPPER")):
                base_env.pop(k)
        base_env["XPBD_WORLD_ARCHIVE_DIR"] = archive_dir

        def invoke(env: dict[str, str]):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--metal-child-probe"],
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"Child probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            for line in proc.stdout.splitlines():
                if line.startswith("CHILD_JSON:"):
                    return json.loads(line[len("CHILD_JSON:") :]), proc.stderr
            raise AssertionError(f"Missing CHILD_JSON in output:\n{proc.stdout}\n{proc.stderr}")

        # 1. Cold run: compiles pipelines & atomically serializes MTLBinaryArchive.
        cold, cold_err = invoke(base_env)
        assert cold["binary_archive_bypassed"] == 0
        assert cold["binary_archive_hit"] == 0
        assert cold["archive_path"] and Path(cold["archive_path"]).is_file(), f"Archive not created: {cold}"

        # 2. Warm reload in fresh process: strict MTLPipelineOptionFailOnBinaryArchiveMiss hit!
        warm, warm_err = invoke(base_env)
        assert warm["binary_archive_bypassed"] == 0
        assert warm["binary_archive_hit"] == 1, f"Expected strict warm archive cache hit, got: {warm}"
        assert warm["archive_path"] == cold["archive_path"]

        # 3. Metal Debug Layer + Shader Validation: automatic archive bypass + 0 validation errors!
        val_env = base_env.copy()
        val_env["MTL_DEBUG_LAYER"] = "1"
        val_env["MTL_SHADER_VALIDATION"] = "1"
        val, val_err = invoke(val_env)
        assert val["binary_archive_bypassed"] == 1, f"Expected archive bypass under validation, got: {val}"
        assert val["binary_archive_hit"] == 0
        lowered = val_err.lower()
        for bad_token in ("validation failed", "shader validation", "error:", "fault", "assertion"):
            assert bad_token not in lowered, f"Metal validation reported issue in stderr:\n{val_err}"

        print(
            f"[PASS] MTLBinaryArchive warm reload strict cache hit "
            f"(cold hit={cold['binary_archive_hit']}, warm hit={warm['binary_archive_hit']}, file={Path(warm['archive_path']).name})"
        )
        print(
            f"[PASS] MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1: "
            f"archive_bypassed={val['binary_archive_bypassed']}, 0 validation errors"
        )


def main() -> int:
    if "--metal-child-probe" in sys.argv:
        run_metal_child_probe()
        return 0

    lib = load_world_lib()
    test_abi_and_runtime_deps(lib)
    backends = platform_backends()
    test_backend_equivalence_and_override(lib, backends)
    for backend in backends:
        test_dynamic_pools_and_mapping_guard(lib, backend)
    if sys.platform == "darwin":
        test_metal_archive_and_shader_validation()
    print("=== ALL PHASE 0 GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
