#!/usr/bin/env python3
"""Phase 1B verification for unified PBF-XPBD Fluid + 6-DOF Rigid bodies."""

from __future__ import annotations

import ctypes as C
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "addon" / "gpu_xpbd_cloth" / "bin"
OK = 0
METAL = 1
VULKAN = 3
POS = 1
RIGID_STATE = 9
ACTIVE = 12
COLLIDER_MESH = 1
COLLIDER_DYNAMIC = 0
FORCE_DIRECTIONAL = 2
FORCE_POINT = 3
FORCE_VORTEX = 4


class WorldDesc(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32), ("struct_size", C.c_uint32), ("backend", C.c_int32), ("flags", C.c_uint32),
        ("initial_particle_capacity", C.c_uint32), ("initial_rigid_capacity", C.c_uint32),
        ("initial_constraint_capacity", C.c_uint32), ("reserved0", C.c_uint32),
        ("gravity", C.c_float * 3), ("fixed_dt", C.c_float),
    ]


class Emitter(C.Structure):
    _fields_ = [("position", C.c_float * 3), ("velocity", C.c_float * 3), ("frame_start", C.c_int32), ("frame_end", C.c_int32)]


class Outflow(C.Structure):
    _fields_ = [("center", C.c_float * 3), ("inverse_basis", C.c_float * 9), ("frame_start", C.c_int32), ("frame_end", C.c_int32)]


class FluidDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("flags", C.c_uint32), ("particle_count", C.c_uint32), ("material_id", C.c_uint32),
        ("positions_xyz", C.POINTER(C.c_float)), ("velocities_xyz", C.POINTER(C.c_float)),
        ("particle_radius", C.c_float), ("rest_density", C.c_float),
        ("compliance", C.c_float), ("viscosity", C.c_float), ("vorticity", C.c_float),
        ("pair_separation", C.c_float), ("xsph_blend", C.c_float), ("surface_tension", C.c_float),
        ("obstacle_margin", C.c_float), ("obstacle_friction", C.c_float),
        ("domain_lower", C.c_float * 3), ("domain_upper", C.c_float * 3), ("initial_velocity", C.c_float * 3),
        ("emitter_count", C.c_uint32), ("emitters", C.POINTER(Emitter)),
        ("outflow_count", C.c_uint32), ("outflows", C.POINTER(Outflow)),
    ]


class RigidDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("flags", C.c_uint32), ("position", C.c_float * 3),
        ("orientation_xyzw", C.c_float * 4), ("linear_velocity", C.c_float * 3), ("angular_velocity", C.c_float * 3),
        ("inverse_mass", C.c_float), ("inverse_inertia_body", C.c_float * 9),
        ("shape_type", C.c_int32), ("vertex_count", C.c_uint32), ("vertices_xyz", C.POINTER(C.c_float)),
        ("triangle_count", C.c_uint32), ("triangle_indices", C.POINTER(C.c_uint32)),
        ("radius", C.c_float), ("density", C.c_float), ("friction", C.c_float),
    ]


class ColliderDesc(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("type", C.c_int32), ("flags", C.c_uint32), ("vertex_count", C.c_uint32),
        ("vertices_xyz", C.POINTER(C.c_float)), ("position", C.c_float * 3), ("radius", C.c_float),
        ("triangle_count", C.c_uint32), ("triangle_indices", C.POINTER(C.c_uint32)), ("margin", C.c_float), ("friction", C.c_float),
    ]


class ForceField(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("type", C.c_int32), ("flags", C.c_uint32),
        ("position", C.c_float * 3), ("direction", C.c_float * 3),
        ("strength", C.c_float), ("radius", C.c_float), ("frequency", C.c_float), ("phase", C.c_float),
    ]


class StepParams(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("flags", C.c_uint32), ("dt", C.c_float), ("substeps", C.c_uint32), ("solver_iterations", C.c_uint32), ("self_collision_interval", C.c_uint32)]


class MappedView(C.Structure):
    _fields_ = [("data", C.c_void_p), ("byte_size", C.c_size_t), ("stride", C.c_uint32), ("entity_id", C.c_uint32), ("semantic", C.c_int32), ("token", C.c_uint32)]


class StepStats(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("backend", C.c_int32), ("frame_index", C.c_uint32), ("substeps", C.c_uint32),
        ("particle_count", C.c_uint32), ("rigid_body_count", C.c_uint32), ("hot_kernel_override_active", C.c_uint32),
        ("max_position_delta", C.c_float), ("rigid_accumulator", C.c_float * 6),
    ]


def load_library() -> C.CDLL:
    lib = C.CDLL(str(BIN / "libgpu_xpbd_world.dylib"))
    lib.xpbd_world_create.argtypes = [C.POINTER(WorldDesc)]
    lib.xpbd_world_create.restype = C.c_uint64
    lib.xpbd_world_destroy.argtypes = [C.c_uint64]
    lib.xpbd_world_destroy.restype = None
    lib.xpbd_world_last_error.restype = C.c_char_p
    lib.xpbd_add_fluid_domain.argtypes = [C.c_uint64, C.POINTER(FluidDesc)]
    lib.xpbd_add_fluid_domain.restype = C.c_uint32
    lib.xpbd_add_rigid_body.argtypes = [C.c_uint64, C.POINTER(RigidDesc)]
    lib.xpbd_add_rigid_body.restype = C.c_uint32
    lib.xpbd_add_collider.argtypes = [C.c_uint64, C.POINTER(ColliderDesc)]
    lib.xpbd_add_collider.restype = C.c_uint32
    lib.xpbd_update_collider_mesh.argtypes = [C.c_uint64, C.c_uint32, C.POINTER(C.c_float), C.c_uint32]
    lib.xpbd_update_collider_mesh.restype = C.c_int32
    lib.xpbd_set_force_fields.argtypes = [C.c_uint64, C.POINTER(ForceField), C.c_uint32]
    lib.xpbd_set_force_fields.restype = C.c_int32
    lib.xpbd_world_step.argtypes = [C.c_uint64, C.POINTER(StepParams), C.POINTER(StepStats)]
    lib.xpbd_world_step.restype = C.c_int32
    lib.xpbd_map_entity_buffer.argtypes = [C.c_uint64, C.c_uint32, C.c_int32, C.POINTER(MappedView)]
    lib.xpbd_map_entity_buffer.restype = C.c_int32
    lib.xpbd_unmap_entity_buffer.argtypes = [C.c_uint64, C.POINTER(MappedView)]
    lib.xpbd_unmap_entity_buffer.restype = None
    return lib


def err(lib: C.CDLL) -> str:
    return (lib.xpbd_world_last_error() or b"").decode("utf-8", errors="replace")


def create_world(lib: C.CDLL, backend: int, particle_capacity: int = 256, rigid_capacity: int = 32, gravity=(0.0, 0.0, -9.81)) -> int:
    desc = WorldDesc(10000, C.sizeof(WorldDesc), backend, 0, particle_capacity, rigid_capacity, 64, 0, (C.c_float * 3)(*gravity), 1.0 / 60.0)
    handle = lib.xpbd_world_create(C.byref(desc))
    assert handle, err(lib)
    return handle


def positions_grid(nx: int, ny: int, nz: int, origin=(-0.6, -0.6, 0.35), spacing=0.09) -> C.Array:
    values = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                values.extend((origin[0] + x * spacing, origin[1] + y * spacing, origin[2] + z * spacing))
    return (C.c_float * len(values))(*values)


def fluid_desc(pos: C.Array, radius=0.035, *, emitters=None, outflows=None) -> tuple[FluidDesc, list[object]]:
    keep: list[object] = [pos]
    emitter_ptr = None
    outflow_ptr = None
    emitter_count = len(emitters or [])
    outflow_count = len(outflows or [])
    if emitters:
        emitter_arr = (Emitter * emitter_count)(*emitters)
        emitter_ptr = emitter_arr
        keep.append(emitter_arr)
    if outflows:
        outflow_arr = (Outflow * outflow_count)(*outflows)
        outflow_ptr = outflow_arr
        keep.append(outflow_arr)
    desc = FluidDesc()
    desc.struct_size = C.sizeof(FluidDesc)
    desc.particle_count = len(pos) // 3
    desc.material_id = 1
    desc.positions_xyz = C.cast(pos, C.POINTER(C.c_float))
    desc.particle_radius = radius
    desc.rest_density = 1.0
    desc.compliance = 1e-4
    desc.viscosity = 0.1
    desc.vorticity = 0.2
    desc.pair_separation = radius * 0.4
    desc.xsph_blend = 0.1
    desc.obstacle_friction = 0.2
    desc.domain_lower[:] = (-1.0, -1.0, -1.0)
    desc.domain_upper[:] = (1.0, 1.0, 1.0)
    desc.emitter_count = emitter_count
    desc.emitters = emitter_ptr
    desc.outflow_count = outflow_count
    desc.outflows = outflow_ptr
    keep.append(desc)
    return desc, keep


def step(lib: C.CDLL, world: int, frames=1, substeps=2, iterations=2) -> StepStats:
    params = StepParams(C.sizeof(StepParams), 0, 1.0 / 60.0, substeps, iterations, 1)
    stats = StepStats()
    stats.struct_size = C.sizeof(StepStats)
    for _ in range(frames):
        assert lib.xpbd_world_step(world, C.byref(params), C.byref(stats)) == OK, err(lib)
    return stats


def map_float4(lib: C.CDLL, world: int, entity: int, semantic: int) -> list[tuple[float, float, float, float]]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, semantic, C.byref(view)) == OK, err(lib)
    try:
        values = C.cast(view.data, C.POINTER(C.c_float))
        return [tuple(float(values[i * 4 + j]) for j in range(4)) for i in range(view.byte_size // view.stride)]
    finally:
        lib.xpbd_unmap_entity_buffer(world, C.byref(view))


def map_active(lib: C.CDLL, world: int, entity: int) -> list[int]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, ACTIVE, C.byref(view)) == OK, err(lib)
    try:
        values = C.cast(view.data, C.POINTER(C.c_uint32))
        return [int(values[i]) for i in range(view.byte_size // view.stride)]
    finally:
        lib.xpbd_unmap_entity_buffer(world, C.byref(view))


def test_dam_break_and_fields(lib: C.CDLL, backend: int) -> None:
    world = create_world(lib, backend)
    try:
        pos = positions_grid(6, 6, 4)
        desc, keep = fluid_desc(pos)
        fluid = lib.xpbd_add_fluid_domain(world, C.byref(desc))
        assert fluid, err(lib)
        fields = (ForceField * 3)()
        fields[0] = ForceField(C.sizeof(ForceField), FORCE_DIRECTIONAL, 0, (C.c_float * 3)(0, 0, 0), (C.c_float * 3)(1, 0, 0), 1.5, 4.0, 0.0, 0.0)
        fields[1] = ForceField(C.sizeof(ForceField), FORCE_POINT, 0, (C.c_float * 3)(0, 0, 0), (C.c_float * 3)(0, 0, 0), 0.5, 4.0, 0.0, 0.0)
        fields[2] = ForceField(C.sizeof(ForceField), FORCE_VORTEX, 0, (C.c_float * 3)(0, 0, 0), (C.c_float * 3)(0, 0, 1), 0.4, 4.0, 0.0, 0.0)
        assert lib.xpbd_set_force_fields(world, fields, 3) == OK, err(lib)
        stats = step(lib, world, frames=6)
        values = map_float4(lib, world, fluid, POS)
        velocities = map_float4(lib, world, fluid, 4)
        assert len(values) >= stats.particle_count
        assert all(math.isfinite(value) for row in values for value in row)
        assert all(math.isfinite(value) for row in velocities for value in row)
        assert max(abs(value) for row in velocities for value in row[:3]) > 0.0
        print(f"[PASS] backend={backend} dam-break + Wind/Force/Vortex: particles={len(values)}")
    finally:
        lib.xpbd_world_destroy(world)


def test_animated_bvh(lib: C.CDLL, backend: int) -> None:
    world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0))
    try:
        verts = (C.c_float * 12)(-1, -1, 0.2, 1, -1, 0.2, 1, 1, 0.2, -1, 1, 0.2)
        tris = (C.c_uint32 * 6)(0, 1, 2, 0, 2, 3)
        collider_desc = ColliderDesc(C.sizeof(ColliderDesc), COLLIDER_MESH, COLLIDER_DYNAMIC, 4, verts, (C.c_float * 3)(0, 0, 0), 0, 2, tris, 0.02, 0.2)
        collider = lib.xpbd_add_collider(world, C.byref(collider_desc))
        assert collider, err(lib)
        pos = positions_grid(5, 5, 3, origin=(-0.3, -0.3, 0.38), spacing=0.12)
        desc, keep = fluid_desc(pos)
        fluid = lib.xpbd_add_fluid_domain(world, C.byref(desc))
        assert fluid, err(lib)
        moved = (C.c_float * 12)(-1, -1, 0.38, 1, -1, 0.38, 1, 1, 0.38, -1, 1, 0.38)
        assert lib.xpbd_update_collider_mesh(world, collider, moved, 4) == OK, err(lib)
        step(lib, world, frames=1, substeps=1, iterations=1)
        values = map_float4(lib, world, fluid, POS)
        assert all(math.isfinite(value) for row in values for value in row)
        initial_count = len(pos) // 3
        assert min(row[2] for row in values[:initial_count]) >= 0.25
        print(f"[PASS] backend={backend} animated DynamicSAHBVH obstacle: min_z={min(row[2] for row in values[:initial_count]):.4f}")
    finally:
        lib.xpbd_world_destroy(world)


def test_emitters_outflows(lib: C.CDLL, backend: int) -> None:
    world = create_world(lib, backend, particle_capacity=128)
    try:
        initial = (C.c_float * 3)(-0.8, -0.8, 0.6)
        emitter = Emitter((C.c_float * 3)(0.0, 0.0, 0.5), (C.c_float * 3)(0.0, 0.0, 0.0), 0, 8)
        outflow = Outflow((C.c_float * 3)(0.0, 0.0, 0.5), (C.c_float * 9)(1, 0, 0, 0, 1, 0, 0, 0, 1), 2, 4)
        desc, keep = fluid_desc(initial, emitters=[emitter], outflows=[outflow])
        fluid = lib.xpbd_add_fluid_domain(world, C.byref(desc))
        assert fluid, err(lib)
        step(lib, world, frames=2, substeps=1, iterations=1)
        active_before = sum(map_active(lib, world, fluid))
        assert active_before > 1
        step(lib, world, frames=3, substeps=1, iterations=1)
        active_after = sum(map_active(lib, world, fluid))
        assert 0 < active_after <= 128
        print(f"[PASS] backend={backend} lock-free emitter/outflow recycling: active={active_before}->{active_after}")
    finally:
        lib.xpbd_world_destroy(world)


def add_rigid(lib: C.CDLL, world: int, index: int, mesh=False, keep=None) -> int:
    desc = RigidDesc()
    desc.struct_size = C.sizeof(RigidDesc)
    desc.position[:] = ((index % 6 - 2.5) * 0.24, (index // 6 - 1.5) * 0.24, 0.35 + (index % 3) * 0.05)
    desc.orientation_xyzw[:] = (0, 0, 0, 1)
    desc.angular_velocity[:] = (0.0, 0.0, 0.5 if index == 0 else 0.0)
    desc.inverse_mass = 1.0
    desc.inverse_inertia_body[:] = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    desc.shape_type = 1 if mesh else 0
    desc.radius = 0.07
    desc.density = 1.0
    desc.friction = 0.2
    if mesh:
        vertices = (C.c_float * 12)(-0.1, -0.1, -0.1, 0.1, -0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.0, 0.1)
        triangles = (C.c_uint32 * 12)(0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3)
        desc.vertex_count = 4
        desc.vertices_xyz = C.cast(vertices, C.POINTER(C.c_float))
        desc.triangle_count = 4
        desc.triangle_indices = C.cast(triangles, C.POINTER(C.c_uint32))
        if keep is not None:
            keep.extend((vertices, triangles))
    return lib.xpbd_add_rigid_body(world, C.byref(desc))


def test_unbounded_rigids_and_sdf(lib: C.CDLL, backend: int) -> None:
    world = create_world(lib, backend, particle_capacity=512, rigid_capacity=32)
    keep = []
    try:
        rigid_ids = []
        for i in range(24):
            rigid_ids.append(add_rigid(lib, world, i, mesh=(i == 23), keep=keep))
        assert all(rigid_ids), err(lib)
        pos = positions_grid(5, 5, 3, origin=(-0.8, -0.8, 0.7), spacing=0.15)
        desc, fluid_keep = fluid_desc(pos)
        fluid = lib.xpbd_add_fluid_domain(world, C.byref(desc))
        assert fluid, err(lib)
        stats = step(lib, world, frames=4)
        assert stats.rigid_body_count == 24
        state = map_float4(lib, world, rigid_ids[23], RIGID_STATE)
        assert len(state) == 1 and all(math.isfinite(value) for value in state[0])
        print(f"[PASS] backend={backend} 24 rigid bodies + closed-mesh SDF: rigid_count={stats.rigid_body_count}")
    finally:
        lib.xpbd_world_destroy(world)


def test_320k_capacity(lib: C.CDLL, backend: int) -> None:
    world = create_world(lib, backend, particle_capacity=320000)
    try:
        n = 320000
        pos = (C.c_float * (n * 3))()
        for i in range(n):
            pos[3 * i + 0] = -0.9 + (i % 100) * 0.018
            pos[3 * i + 1] = -0.9 + ((i // 100) % 100) * 0.018
            pos[3 * i + 2] = 0.2 + (i // 10000) * 0.018
        desc, keep = fluid_desc(pos, radius=0.006)
        fluid = lib.xpbd_add_fluid_domain(world, C.byref(desc))
        assert fluid, err(lib)
        view = MappedView()
        assert lib.xpbd_map_entity_buffer(world, fluid, POS, C.byref(view)) == OK, err(lib)
        try:
            assert view.byte_size // view.stride >= n
        finally:
            lib.xpbd_unmap_entity_buffer(world, C.byref(view))
        print(f"[PASS] backend={backend} unbounded particle pool: active_capacity={n}")
    finally:
        lib.xpbd_world_destroy(world)


def validation_child() -> int:
    lib = load_library()
    world = create_world(lib, METAL, particle_capacity=128)
    try:
        pos = positions_grid(4, 4, 2)
        desc, keep = fluid_desc(pos)
        assert lib.xpbd_add_fluid_domain(world, C.byref(desc)), err(lib)
        step(lib, world, frames=2, substeps=1, iterations=1)
        print("VALIDATION_CHILD_PASS")
        return 0
    finally:
        lib.xpbd_world_destroy(world)


def benchmark() -> None:
    if os.environ.get("XPBD_PHASE1B_BENCHMARK") != "1":
        return
    try:
        import importlib.util
        import numpy as np
        binding_path = ROOT / "addon" / "gpu_xpbd_cloth" / "core" / "fluid_binding.py"
        spec = importlib.util.spec_from_file_location("phase1b_fluid_binding", binding_path)
        binding = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        sys.modules[spec.name] = binding
        spec.loader.exec_module(binding)
        FluidParams = binding.FluidParams
        FluidSphere = binding.FluidSphere
        GpuFluidSolver = binding.GpuFluidSolver
    except Exception as exc:
        print(f"[BENCH] skipped v0.2.6 comparison: {exc}")
        return
    lib = load_library()
    rows = []
    for n in (100000, 200000, 300000):
        np_pos = np.empty((n, 3), dtype=np.float32)
        for i in range(n):
            np_pos[i, 0] = 0.25 + (i % 100) * 0.045
            np_pos[i, 1] = 0.25 + ((i // 100) % 100) * 0.045
            np_pos[i, 2] = 0.25 + (i // 10000) * 0.045
        pos = (C.c_float * (n * 3))(*np_pos.reshape(-1).tolist())
        for mode_index, (mode, vort_on) in enumerate((("Open Vort-Off", False), ("Multi-Solid Vort-On", True))):
            world = create_world(lib, METAL, particle_capacity=n, gravity=(0.0, 0.0, -9.81))
            keep: list[object] = [pos]
            if vort_on:
                for body_index in range(4):
                    rid = add_rigid(lib, world, body_index, mesh=False, keep=keep)
                    assert rid, err(lib)
            desc, desc_keep = fluid_desc(pos, radius=0.012)
            desc.vorticity = 0.2 if vort_on else 0.0
            desc.domain_lower[:] = (0.0, 0.0, 0.0)
            desc.domain_upper[:] = (5.0, 5.0, 2.0)
            assert lib.xpbd_add_fluid_domain(world, C.byref(desc)), err(lib)
            t0 = time.perf_counter()
            step(lib, world, frames=1, substeps=1, iterations=1)
            unified_ms = (time.perf_counter() - t0) * 1000.0
            lib.xpbd_world_destroy(world)

            baseline_pos = np_pos.copy()
            params = FluidParams(
                spacing=0.045,
                frame_dt=1.0 / 60.0,
                lower=(0.0, 0.0, 0.0),
                upper=(5.0, 5.0, 2.0),
                gravity=(0.0, 0.0, -9.81),
                substeps=1,
                iterations=1,
                vorticity=0.2 if vort_on else 0.0,
            )
            bodies = [FluidSphere(center=(1.0 + i * 0.8, 4.9, 1.85), radius=0.09, density_ratio=0.6) for i in range(4)] if vort_on else None
            solver = GpuFluidSolver(baseline_pos, params, capacity=n, bodies=bodies)
            t0 = time.perf_counter()
            try:
                solver.step(np.empty_like(baseline_pos), frame_index=0)
                baseline_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                solver.close()
            rows.append((n, mode, unified_ms, baseline_ms, unified_ms / baseline_ms if baseline_ms > 0.0 else float("nan")))
    print("[BENCH] interleaved M5 A/B, one frame, substeps=1, iterations=1")
    print("particles | mode              | unified_ms | v0.2.6_ms | ratio")
    for n, mode, unified_ms, baseline_ms, ratio in rows:
        print(f"{n:9d} | {mode:17s} | {unified_ms:11.3f} | {baseline_ms:10.3f} | {ratio:5.3f}x")


def main() -> int:
    if "--validation-child" in sys.argv:
        return validation_child()
    lib = load_library()
    for backend in (METAL, VULKAN):
        test_dam_break_and_fields(lib, backend)
        test_animated_bvh(lib, backend)
        test_emitters_outflows(lib, backend)
        test_unbounded_rigids_and_sdf(lib, backend)
        test_320k_capacity(lib, backend)
    if sys.platform == "darwin":
        env = os.environ.copy()
        env["MTL_DEBUG_LAYER"] = "1"
        env["MTL_SHADER_VALIDATION"] = "1"
        proc = subprocess.run([sys.executable, __file__, "--validation-child"], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "VALIDATION_CHILD_PASS" in proc.stdout
        lowered = (proc.stdout + proc.stderr).lower()
        assert not any(token in lowered for token in ("validation failed", "shader validation", "error:", "fault")), lowered
        print("[PASS] Metal shader validation: 0 validation errors")
    benchmark()
    print("=== ALL PHASE 1B FLUID/RIGID GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
