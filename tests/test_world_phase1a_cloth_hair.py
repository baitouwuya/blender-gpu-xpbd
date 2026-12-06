#!/usr/bin/env python3
"""Phase 1A verification for the unified Cloth/Hair world module."""

from __future__ import annotations

import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from test_world_phase0 import library_path, platform_backends

ROOT = Path(__file__).resolve().parents[1]
STATUS_OK = 0

BUFFER_POS = 1
BUFFER_PREV_POS = 2
BUFFER_PRED_POS = 3
BUFFER_VEL = 4
BUFFER_RENDER_POS = 10
BUFFER_RESIDUAL_ERROR = 11

FORCE_DIRECTIONAL = 2
FORCE_POINT = 3
FORCE_VORTEX = 4
FORCE_HARMONIC = 5
FORCE_TURBULENCE = 6
FORCE_HAIR_WIND = 7
PHASE_CLOTH = 1 << 0
PHASE_HAIR = 1 << 1

CLOTH_SELF = 1 << 0
CLOTH_BODY = 1 << 1
CLOTH_GROUND = 1 << 2
CLOTH_PRESSURE = 1 << 3
CLOTH_TETHER = 1 << 4
CLOTH_HARD_PINS = 1 << 5

COLLIDER_STATIC = 1 << 0


class WorldDesc(ctypes.Structure):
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


class ClothDesc(ctypes.Structure):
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


class HairDesc(ctypes.Structure):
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
        ("reserved0", ctypes.c_uint32),
        ("linear_damping", ctypes.c_float),
    ]


class ColliderDesc(ctypes.Structure):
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


class ForceField(ctypes.Structure):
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


class StepParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dt", ctypes.c_float),
        ("substeps", ctypes.c_uint32),
        ("solver_iterations", ctypes.c_uint32),
        ("self_collision_interval", ctypes.c_uint32),
    ]


class StepStats(ctypes.Structure):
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


class MappedView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("byte_size", ctypes.c_size_t),
        ("stride", ctypes.c_uint32),
        ("entity_id", ctypes.c_uint32),
        ("semantic", ctypes.c_int32),
        ("token", ctypes.c_uint32),
    ]


def load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(library_path()))
    lib.xpbd_world_create.argtypes = [ctypes.POINTER(WorldDesc)]
    lib.xpbd_world_create.restype = ctypes.c_uint64
    lib.xpbd_world_destroy.argtypes = [ctypes.c_uint64]
    lib.xpbd_world_destroy.restype = None
    lib.xpbd_world_last_error.argtypes = []
    lib.xpbd_world_last_error.restype = ctypes.c_char_p
    lib.xpbd_add_cloth.argtypes = [ctypes.c_uint64, ctypes.POINTER(ClothDesc)]
    lib.xpbd_add_cloth.restype = ctypes.c_uint32
    lib.xpbd_add_hair.argtypes = [ctypes.c_uint64, ctypes.POINTER(HairDesc)]
    lib.xpbd_add_hair.restype = ctypes.c_uint32
    lib.xpbd_update_pins.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
    lib.xpbd_update_pins.restype = ctypes.c_int32
    lib.xpbd_remove_entity.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.xpbd_remove_entity.restype = ctypes.c_int32
    lib.xpbd_add_collider.argtypes = [ctypes.c_uint64, ctypes.POINTER(ColliderDesc)]
    lib.xpbd_add_collider.restype = ctypes.c_uint32
    lib.xpbd_update_collider_mesh.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
    lib.xpbd_update_collider_mesh.restype = ctypes.c_int32
    lib.xpbd_set_force_fields.argtypes = [ctypes.c_uint64, ctypes.POINTER(ForceField), ctypes.c_uint32]
    lib.xpbd_set_force_fields.restype = ctypes.c_int32
    lib.xpbd_world_step.argtypes = [ctypes.c_uint64, ctypes.POINTER(StepParams), ctypes.POINTER(StepStats)]
    lib.xpbd_world_step.restype = ctypes.c_int32
    lib.xpbd_map_entity_buffer.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(MappedView)]
    lib.xpbd_map_entity_buffer.restype = ctypes.c_int32
    lib.xpbd_unmap_entity_buffer.argtypes = [ctypes.c_uint64, ctypes.POINTER(MappedView)]
    lib.xpbd_unmap_entity_buffer.restype = None
    return lib


def last_error(lib: ctypes.CDLL) -> str:
    return (lib.xpbd_world_last_error() or b"").decode("utf-8", errors="replace")


def create_world(lib: ctypes.CDLL, backend: int, gravity=(0.0, 0.0, -9.81), capacity=256) -> int:
    d = WorldDesc()
    d.abi_version = 10000
    d.struct_size = ctypes.sizeof(WorldDesc)
    d.backend = backend
    d.initial_particle_capacity = capacity
    d.initial_constraint_capacity = max(256, capacity * 4)
    d.gravity[:] = gravity
    d.fixed_dt = 1.0 / 60.0
    world = lib.xpbd_world_create(ctypes.byref(d))
    assert world, last_error(lib)
    return world


def step(lib: ctypes.CDLL, world: int, dt=1.0 / 60.0, substeps=2, iterations=4, self_collision_interval=1) -> StepStats:
    params = StepParams(ctypes.sizeof(StepParams), 0, dt, substeps, iterations, self_collision_interval)
    stats = StepStats()
    stats.struct_size = ctypes.sizeof(StepStats)
    assert lib.xpbd_world_step(world, ctypes.byref(params), ctypes.byref(stats)) == STATUS_OK, last_error(lib)
    return stats


def read_float4(lib: ctypes.CDLL, world: int, entity: int, semantic: int) -> list[tuple[float, float, float, float]]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, semantic, ctypes.byref(view)) == STATUS_OK, last_error(lib)
    try:
        count = view.byte_size // view.stride
        values = ctypes.cast(view.data, ctypes.POINTER(ctypes.c_float))
        return [tuple(float(values[i * 4 + j]) for j in range(4)) for i in range(count)]
    finally:
        lib.xpbd_unmap_entity_buffer(world, ctypes.byref(view))


def read_floats(lib: ctypes.CDLL, world: int, entity: int, semantic: int) -> list[float]:
    view = MappedView()
    assert lib.xpbd_map_entity_buffer(world, entity, semantic, ctypes.byref(view)) == STATUS_OK, last_error(lib)
    try:
        values = ctypes.cast(view.data, ctypes.POINTER(ctypes.c_float))
        return [float(values[i]) for i in range(view.byte_size // ctypes.sizeof(ctypes.c_float))]
    finally:
        lib.xpbd_unmap_entity_buffer(world, ctypes.byref(view))


def add_plane(lib: ctypes.CDLL, world: int, z: float = 0.0, margin: float = 0.005, friction: float = 0.3) -> tuple[int, ctypes.Array[ctypes.c_float]]:
    verts = (ctypes.c_float * 12)(-4.0, -4.0, z, 4.0, -4.0, z, 4.0, 4.0, z, -4.0, 4.0, z)
    tris = (ctypes.c_uint32 * 6)(0, 1, 2, 0, 2, 3)
    d = ColliderDesc()
    d.struct_size = ctypes.sizeof(ColliderDesc)
    d.type = 1
    d.flags = COLLIDER_STATIC
    d.vertex_count = 4
    d.vertices_xyz = verts
    d.triangle_count = 2
    d.triangle_indices = tris
    d.margin = margin
    d.friction = friction
    entity = lib.xpbd_add_collider(world, ctypes.byref(d))
    assert entity, last_error(lib)
    return entity, verts


def make_cloth_desc(
    positions: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
    inverse_masses: list[float],
    flags: int = 0,
    pins: list[float] | None = None,
    sewing: list[tuple[int, int]] | None = None,
    weld_tolerance: float = 0.0,
    tether_stiffness: float = 0.0,
    volume_compliance: float = -1.0,
    volume_scale: float = 1.0,
    pressure: float = 0.0,
    air_drag: float = 0.0,
    air_lift: float = 0.0,
) -> tuple[ClothDesc, list[ctypes.Array]]:
    flat = [v for p in positions for v in p]
    pos = (ctypes.c_float * len(flat))(*flat)
    inv = (ctypes.c_float * len(inverse_masses))(*inverse_masses)
    tri_flat = [v for tri in triangles for v in tri]
    tri = (ctypes.c_uint32 * len(tri_flat))(*tri_flat)
    pin = (ctypes.c_float * len(pins))(*pins) if pins is not None else None
    sew_flat = [v for edge in (sewing or []) for v in edge]
    sew = (ctypes.c_uint32 * len(sew_flat))(*sew_flat) if sew_flat else None
    d = ClothDesc()
    d.struct_size = ctypes.sizeof(ClothDesc)
    d.flags = flags
    d.vertex_count = len(positions)
    d.material_id = 1
    d.positions_xyz = pos
    d.inverse_masses = inv
    d.render_vertex_count = len(positions)
    d.triangle_count = len(triangles)
    d.triangle_indices = tri
    d.sewing_edge_count = len(sewing or [])
    d.sewing_edge_indices = sew
    d.pin_weights = pin
    d.weld_tolerance = weld_tolerance
    d.stretch_compliance = 1e-7
    d.bend_compliance = 1e-6
    d.sew_compliance = 1e-8
    d.pin_compliance = 1e-8
    d.constraint_damping = 0.03
    d.thickness = 0.015
    d.friction = 0.4
    d.tether_max_scale = 2.0
    d.tether_stiffness = tether_stiffness
    d.volume_compliance = volume_compliance
    d.volume_scale = volume_scale
    d.pressure = pressure
    d.air_drag = air_drag
    d.air_lift = air_lift
    return d, [pos, inv, tri, pin, sew]


def make_hair_desc() -> tuple[HairDesc, list[ctypes.Array]]:
    positions = (ctypes.c_float * 18)(
        -0.18, 0.0, 1.5, -0.18, 0.0, 1.15, -0.18, 0.0, 0.8,
        0.18, 0.0, 1.5, 0.18, 0.0, 1.15, 0.18, 0.0, 0.8,
    )
    inverse = (ctypes.c_float * 6)(0, 1, 1, 0, 1, 1)
    offsets = (ctypes.c_uint32 * 3)(0, 3, 6)
    segments = (ctypes.c_uint32 * 8)(0, 1, 1, 2, 3, 4, 4, 5)
    pins = (ctypes.c_float * 6)(1, 0, 0, 1, 0, 0)
    radii = (ctypes.c_float * 6)(*[0.025] * 6)
    d = HairDesc()
    d.struct_size = ctypes.sizeof(HairDesc)
    d.flags = CLOTH_BODY | CLOTH_GROUND | CLOTH_SELF | CLOTH_TETHER
    d.point_count = 6
    d.material_id = 2
    d.positions_xyz = positions
    d.inverse_masses = inverse
    d.strand_count = 2
    d.strand_offsets = offsets
    d.segment_count = 4
    d.segment_indices = segments
    d.radii = radii
    d.pin_weights = pins
    d.root_stiffness = 1.0
    d.shape_retention = 0.7
    d.tip_taper = 0.5
    d.self_collision_radius = 0.025
    d.friction = 0.4
    d.thickness = 0.025
    d.constraint_damping = 0.03
    d.tether_max_scale = 2.0
    d.tether_stiffness = 0.7
    d.air_drag = 0.1
    d.air_lift = 0.05
    d.linear_damping = 1.25
    return d, [positions, inverse, offsets, segments, pins, radii]


def assert_finite(values: list[tuple[float, float, float, float]]) -> None:
    assert all(math.isfinite(v) for row in values for v in row)


def test_cloth_bvh_pins_lra(lib: ctypes.CDLL, backend: int) -> None:
    world = create_world(lib, backend, capacity=128)
    try:
        collider, plane = add_plane(lib, world)
        positions = [(x * 0.25, y * 0.25, 1.25) for y in range(4) for x in range(4)]
        triangles = []
        for y in range(3):
            for x in range(3):
                i = y * 4 + x
                triangles.extend([(i, i + 1, i + 4), (i + 1, i + 5, i + 4)])
        inv = [0.0 if y == 3 else 1.0 for y in range(4) for _ in range(4)]
        pins = [1.0 if y == 3 else 0.0 for y in range(4) for _ in range(4)]
        desc, keep = make_cloth_desc(positions, triangles, inv, CLOTH_BODY | CLOTH_GROUND | CLOTH_TETHER, pins=pins, tether_stiffness=0.8, air_drag=0.05, air_lift=0.02)
        entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        for frame in range(8):
            moved = (ctypes.c_float * 12)(-4.0, -4.0, 0.03 * math.sin(frame * 0.5), 4.0, -4.0, 0.03 * math.sin(frame * 0.5), 4.0, 4.0, 0.03 * math.sin(frame * 0.5), -4.0, 4.0, 0.03 * math.sin(frame * 0.5))
            assert lib.xpbd_update_collider_mesh(world, collider, moved, 4) == STATUS_OK, last_error(lib)
            step(lib, world, substeps=2, iterations=3)
        values = read_float4(lib, world, entity, BUFFER_POS)
        assert_finite(values)
        assert min(row[2] for row in values) >= -0.03
        assert max(abs(values[i][2] - 1.25) for i in (12, 13, 14, 15)) < 1e-4
        print(f"[PASS] backend={backend} animated BVH drape + pins/LRA: min_z={min(v[2] for v in values):.5f}")
    finally:
        lib.xpbd_world_destroy(world)


def signed_tetra_volume(values: list[tuple[float, float, float, float]]) -> float:
    a, b, c, d = (v[:3] for v in values)
    ax, ay, az = (a[i] - d[i] for i in range(3))
    bx, by, bz = (b[i] - d[i] for i in range(3))
    cx, cy, cz = (c[i] - d[i] for i in range(3))
    return (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6.0


def test_closed_volume(lib: ctypes.CDLL, backend: int) -> None:
    world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0), capacity=32)
    try:
        positions = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)]
        triangles = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        desc, keep = make_cloth_desc(positions, triangles, [1.0] * 4, CLOTH_PRESSURE, volume_compliance=1e-8, volume_scale=1.15)
        entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        rest = abs(signed_tetra_volume(read_float4(lib, world, entity, BUFFER_POS)))
        for _ in range(8):
            step(lib, world, substeps=1, iterations=16)
        final = abs(signed_tetra_volume(read_float4(lib, world, entity, BUFFER_POS)))
        assert math.isfinite(final) and final > rest * 1.02
        assert abs(final / rest - 1.15) < 0.20
        print(f"[PASS] backend={backend} closed volume/inflation: rest={rest:.6f} final={final:.6f}")
    finally:
        lib.xpbd_world_destroy(world)


def test_dense_self_collision(lib: ctypes.CDLL, backends: tuple[int, ...]) -> None:
    n, edge = 17, 1.0 / 64
    xyz = [(x * edge, y * edge, 0.) for y in range(n) for x in range(n)]
    faces = [t for i in range(n * (n - 1)) if i % n != n - 1
             for t in ((i, i + 1, i + n), (i + 1, i + n + 1, i + n))]
    reference = None
    for backend in backends:
        world = create_world(lib, backend, gravity=(0., 0., 0.))
        try:
            # Prime the GPU tables, then retire a near-overlapping entity
            # without renumbering the remaining particles.
            old, _keep_old = make_cloth_desc([(x, y, edge / 4) for x, y, _ in xyz[:2] + [xyz[n]]],
                                              [(0, 1, 2)], [1.] * 3, CLOTH_SELF)
            retired = lib.xpbd_add_cloth(world, ctypes.byref(old))
            assert retired, last_error(lib)
            step(lib, world, substeps=1, iterations=1)
            desc, _keep = make_cloth_desc(xyz, faces, [1.] * len(xyz), CLOTH_SELF)
            # Only direct horizontal/vertical neighbors overlap, never the opposite quad diagonal.
            desc.thickness = 0.625 * edge
            entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
            assert entity and lib.xpbd_remove_entity(world, retired) == STATUS_OK, last_error(lib)
            for _ in range(3):
                step(lib, world, substeps=2, iterations=3)
            out = read_float4(lib, world, entity, BUFFER_RENDER_POS)
            residual = read_floats(lib, world, entity, BUFFER_RESIDUAL_ERROR)
            assert_finite(out)
            assert len(residual) == len(xyz) and all(0 <= r < 1e-3 for r in residual), max(residual)
            drift = max(math.dist(p[:3], q) for p, q in zip(out, xyz, strict=True))
            assert drift < 1e-3 * edge, (backend, drift)
            if reference is not None:
                assert max(math.dist(p[:3], q[:3]) for p, q in zip(out, reference, strict=True)) < 1e-3 * edge
            reference = out
            print(f"[PASS] backend={backend} dense 1-ring: drift={drift:.3g}, residual={max(residual):.3g}")
        finally:
            lib.xpbd_world_destroy(world)


def test_high_inv_mass_volume(lib: ctypes.CDLL, backend: int) -> None:
    # Closed outward tetrahedron; refine one corner for high inverse mass without
    # shrinking the whole shell (scaling it uniformly would also shrink |grad V|).
    xyz = [(0., 0., 0.)] + [tuple(size if k == axis else 0. for k in range(3))
                              for size in (4., 0.025) for axis in range(3)]
    faces = [(1, 2, 3)] + [t for i, j in ((2, 1), (1, 3), (3, 2))
                            for t in ((0, i + 3, j + 3), (i + 3, i, j), (i + 3, j, j + 3))]
    world = create_world(lib, backend, gravity=(0., 0., 0.))
    try:
        desc, _keep = make_cloth_desc(xyz, faces, [1.] * len(xyz), CLOTH_PRESSURE,
                                      volume_compliance=0., volume_scale=1.02)
        mass_weights = (ctypes.c_float * len(xyz))(*([0.02] * len(xyz)))
        desc.mass_weights = mass_weights
        entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        rest = read_float4(lib, world, entity, BUFFER_POS)
        gradients = [[0.] * 3 for _ in rest]
        for a, b, c in faces:
            for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                for d in range(3):
                    u, v = (d + 1) % 3, (d + 2) % 3
                    gradients[i][d] += (rest[j][u] * rest[k][v] - rest[j][v] * rest[k][u]) / 6.
        denom = sum(p[3] * sum(gd * gd for gd in g) for p, g in zip(rest, gradients, strict=True))
        assert max(p[3] for p in rest) > 3000 and denom > 2048, (rest, denom)
        volume = sum(signed_tetra_volume([rest[a], rest[b], rest[c], xyz[0]]) for a, b, c in faces)
        dlambda = volume * (desc.volume_scale - 1.) / denom
        expected = [tuple(p[d] + p[3] * dlambda * g[d] for d in range(3))
                    for p, g in zip(rest, gradients, strict=True)]
        step(lib, world, substeps=1, iterations=1)
        out = read_float4(lib, world, entity, BUFFER_POS)
        assert_finite(out)
        error = max(math.dist(p[:3], q) for p, q in zip(out, expected, strict=True))
        inflated = sum(signed_tetra_volume([out[a], out[b], out[c], xyz[0]]) for a, b, c in faces)
        assert error < 1e-4 and abs(inflated / volume - desc.volume_scale) < 0.002, (backend, denom, error, inflated)
        print(f"[PASS] backend={backend} high-inverse-mass shell: denom={denom:.1f}, projection error={error:.3g}")
    finally:
        lib.xpbd_world_destroy(world)


def make_force(kind: int) -> ForceField:
    f = ForceField()
    f.struct_size = ctypes.sizeof(ForceField)
    f.type = kind
    f.position[:] = (0.0, 0.0, 0.0)
    f.direction[:] = (2.0, 0.0, 0.0) if kind == FORCE_DIRECTIONAL else (0.0, 0.0, 1.0)
    f.strength = 8.0
    f.radius = 5.0
    f.frequency = 1.0
    f.phase = 0.25
    return f


def test_force_fields(lib: ctypes.CDLL, backend: int) -> None:
    displacements = {}
    for kind, name in ((FORCE_DIRECTIONAL, "Wind"), (FORCE_POINT, "Force"), (FORCE_VORTEX, "Vortex"), (FORCE_TURBULENCE, "Turbulence"), (FORCE_HARMONIC, "Harmonic")):
        world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0), capacity=8)
        try:
            desc, keep = make_cloth_desc([(1.0, 0.0, 0.5), (1.0, 0.2, 0.5), (1.0, -0.2, 0.5)], [(0, 1, 2)], [1.0, 1.0, 1.0])
            entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
            assert entity, last_error(lib)
            field = make_force(kind)
            assert lib.xpbd_set_force_fields(world, ctypes.byref(field), 1) == STATUS_OK, last_error(lib)
            before = read_float4(lib, world, entity, BUFFER_POS)[0]
            for _ in range(3): step(lib, world, substeps=1, iterations=1)
            after = read_float4(lib, world, entity, BUFFER_POS)[0]
            delta = math.sqrt(sum((after[i] - before[i]) ** 2 for i in range(3)))
            assert math.isfinite(delta) and delta > 1e-5, f"{name} produced no motion"
            displacements[name] = delta
        finally:
            lib.xpbd_world_destroy(world)
    print("[PASS] backend=%d five spatial force fields: %s" % (backend, ", ".join(f"{k}={v:.4g}" for k, v in displacements.items())))


def test_hair_wind_drag(lib: ctypes.CDLL, backend: int) -> None:
    assert ctypes.sizeof(ForceField) == 52
    assert ForceField.direction.offset == 24 and ForceField.strength.offset == 36
    dt = 1.0 / 30.0
    air_speed, initial_speed = 0.46, -4.0
    inverse_masses = (1.0, 1e7)
    for kind, strength, phase_mask in (
        (FORCE_HAIR_WIND, 0.45, PHASE_HAIR),
        (FORCE_HAIR_WIND, 0.45, PHASE_CLOTH),
        (FORCE_DIRECTIONAL, 0.0025, PHASE_HAIR),
    ):
        for substeps in (1, 10):
            world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0), capacity=8)
            try:
                # Independent, unconstrained knots isolate drag from pins and rod constraints.
                desc = HairDesc()
                desc.struct_size = ctypes.sizeof(HairDesc)
                desc.point_count = len(inverse_masses)
                desc.positions_xyz = (ctypes.c_float * 6)(0, 0, 0, 0, 0.1, 0)
                desc.velocities_xyz = (ctypes.c_float * 6)(initial_speed, 0, 0, initial_speed, 0, 0)
                desc.inverse_masses = (ctypes.c_float * 2)(*inverse_masses)
                entity = lib.xpbd_add_hair(world, ctypes.byref(desc))
                assert entity, last_error(lib)
                field = make_force(kind)
                field.flags = phase_mask
                field.strength = strength
                field.radius = 0.0
                field.direction[:] = (air_speed, 0.0, 0.0)
                assert lib.xpbd_set_force_fields(world, ctypes.byref(field), 1) == STATUS_OK, last_error(lib)
                step(lib, world, dt=dt, substeps=substeps, iterations=1)
                velocities = read_float4(lib, world, entity, BUFFER_VEL)
                assert len(velocities) == len(inverse_masses)
                for velocity, inverse_mass in zip(velocities, inverse_masses):
                    drag = 0.0 if phase_mask == PHASE_CLOTH else strength
                    if kind == FORCE_DIRECTIONAL:
                        drag *= inverse_mass
                    rel = air_speed - initial_speed
                    expected = air_speed - rel / (1.0 + dt * drag * rel)
                    assert abs(velocity[0] - expected) < 2e-4, (backend, kind, phase_mask, substeps, velocity, expected)
                    assert initial_speed - 1e-5 <= velocity[0] <= air_speed
            finally:
                lib.xpbd_world_destroy(world)
    print(f"[PASS] backend={backend} mass-specific hair wind, phase isolation, and stiff directional drag without overshoot")


def test_sewing_weld_scatter_residual(lib: ctypes.CDLL, backend: int) -> None:
    world = create_world(lib, backend, gravity=(0.0, 0.0, -1.0), capacity=32)
    try:
        positions = [(-0.5, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (-0.5, 0.5, 1.0), (0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (0.5, 0.5, 1.0), (0.0, 0.5, 1.0)]
        triangles = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
        desc, keep = make_cloth_desc(positions, triangles, [1.0] * 8, CLOTH_SELF | CLOTH_TETHER, sewing=[(1, 5)], weld_tolerance=1e-5, tether_stiffness=0.5)
        entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        other_desc, other_keep = make_cloth_desc(
            [(0.01, 0.0, 1.0), (0.51, 0.0, 1.0), (0.01, 0.5, 1.0)],
            [(0, 1, 2)], [1.0, 1.0, 1.0], CLOTH_SELF
        )
        other_entity = lib.xpbd_add_cloth(world, ctypes.byref(other_desc))
        assert other_entity, last_error(lib)
        for _ in range(3): step(lib, world, substeps=2, iterations=3)
        render = read_float4(lib, world, entity, BUFFER_RENDER_POS)
        residual = read_floats(lib, world, entity, BUFFER_RESIDUAL_ERROR)
        other_positions = read_float4(lib, world, other_entity, BUFFER_POS)
        assert_finite(render)
        assert len(render) == 8 and len(residual) == 8
        assert max(abs(render[1][i] - render[4][i]) for i in range(3)) < 1e-4
        separation = math.sqrt(sum((render[1][i] - other_positions[0][i]) ** 2 for i in range(3)))
        assert separation >= 0.02, f"cross-garment self collision did not separate: {separation}"
        assert all(math.isfinite(x) and x >= 0.0 for x in residual)
        print(f"[PASS] backend={backend} sewing + UV weld scatter + cross-garment self collision + residual: separation={separation:.5f}")
    finally:
        lib.xpbd_world_destroy(world)


def test_hair(lib: ctypes.CDLL, backend: int) -> None:
    world = create_world(lib, backend, capacity=32)
    try:
        collider, plane = add_plane(lib, world)
        desc, keep = make_hair_desc()
        entity = lib.xpbd_add_hair(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        for _ in range(6): step(lib, world, substeps=2, iterations=3)
        values = read_float4(lib, world, entity, BUFFER_POS)
        assert_finite(values)
        assert min(v[2] for v in values) >= -0.04
        assert max(abs(values[i][2] - 1.5) for i in (0, 3)) < 1e-4
        print(f"[PASS] backend={backend} hair rods + collider + roots: min_z={min(v[2] for v in values):.5f}")
    finally:
        lib.xpbd_world_destroy(world)


def test_hair_velocity_decay(lib: ctypes.CDLL, backend: int) -> None:
    # In rigid translation every distance residual vanishes. Only velocity
    # damping may change the translation speed, including for a legacy caller.
    dt, substeps, speed = 1.0 / 30.0, 12, 2.0
    legacy_size = 136
    assert ctypes.sizeof(HairDesc) == 144 and HairDesc.linear_damping.offset == legacy_size
    for constraint, linear, legacy in ((0.03, 1.45, False), (1.45, 0.0, False), (1.45, 0.0, True)):
        world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0))
        try:
            desc, _keep = make_hair_desc()
            desc.flags = 0
            desc.inverse_masses = (ctypes.c_float * 6)(*([1.0] * 6))
            desc.pin_weights = (ctypes.c_float * 6)()
            desc.velocities_xyz = (ctypes.c_float * 18)(*([speed, 0.0, 0.0] * 6))
            desc.constraint_damping = constraint
            desc.linear_damping = linear
            if legacy:
                desc.struct_size = legacy_size
                raw = (ctypes.c_uint64 * (legacy_size // 8)).from_buffer_copy(bytes(desc)[:legacy_size])
                pointer = ctypes.cast(raw, ctypes.POINTER(HairDesc))
            else:
                pointer = ctypes.pointer(desc)
            entity = lib.xpbd_add_hair(world, pointer)
            assert entity, last_error(lib)
            step(lib, world, dt=dt, substeps=substeps)
            velocities = read_float4(lib, world, entity, BUFFER_VEL)
            expected = speed * (1.0 - (constraint if legacy else linear) * dt / substeps) ** substeps
            assert max(math.dist(v[:3], (expected, 0.0, 0.0)) for v in velocities) < 3e-4, (
                backend, constraint, linear, legacy, expected, velocities,
            )
        finally:
            lib.xpbd_world_destroy(world)
    print(f"[PASS] backend={backend} independent hair velocity decay and 136-byte descriptor")


class HairCohesionRow(ctypes.Structure):
    _fields_ = [("first", ctypes.c_uint32), ("second", ctypes.c_uint32),
                ("compliance", ctypes.c_float), ("slack", ctypes.c_float)]


class HairCohesionDesc(ctypes.Structure):
    _fields_ = HairDesc._fields_ + [("reserved1", ctypes.c_uint32), ("cohesion_count", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32), ("cohesion", ctypes.POINTER(HairCohesionRow))]


def test_hair_rest_chords(lib: ctypes.CDLL, backend: int) -> None:
    """Exercise the ordered topology and the multi-hop solve without pose targets."""
    rest_chords = 1 << 7
    count = 8
    shape = [(0.20 * math.sin(.4 * i), 0., .20 * math.cos(.4 * i)) for i in range(count)]
    world = create_world(lib, backend, gravity=(0., 0., 0.))
    try:
        desc = HairDesc()
        desc.struct_size = ctypes.sizeof(desc)  # Pre-cohesion descriptor remains supported.
        desc.flags = rest_chords
        desc.point_count = count
        desc.positions_xyz = (ctypes.c_float * (3 * count))(*(component for p in shape for component in p))
        assert lib.xpbd_add_hair(world, ctypes.byref(desc)) == 0
        assert 'ordered strand offsets' in last_error(lib)
        desc.strand_count = 1
        desc.strand_offsets = (ctypes.c_uint32 * 2)(0, count)
        desc.velocities_xyz = (ctypes.c_float * (3 * count))(*([.12, .06, -.04] * count))
        entity = lib.xpbd_add_hair(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        for _ in range(12):
            step(lib, world, substeps=4, iterations=6)
        solved = read_float4(lib, world, entity, BUFFER_POS)
        for i, (x, y, z) in enumerate(shape):
            assert math.dist(solved[i][:3], (x + .024, y + .012, z - .008)) < 3e-5
        for hop in (2, 3):
            for i in range(count - hop):
                assert abs(math.dist(solved[i][:3], solved[i + hop][:3]) - math.dist(shape[i], shape[i + hop])) < 3e-5
        print(f"[PASS] backend={backend} ordered rest chords with free rigid transport and legacy descriptor")
    finally:
        lib.xpbd_world_destroy(world)


def test_hair_cohesion(lib: ctypes.CDLL, backend: int) -> None:
    assert ctypes.sizeof(HairCohesionDesc) == 160 and HairCohesionDesc.cohesion.offset == 152
    separations = []
    # Test compression on the same geometry to check that slack never pushes guides apart.
    for direction in (1.0, -1.0):
        pair = []
        for linked in (False, True):
            world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0))
            try:
                d = HairCohesionDesc()
                d.struct_size = ctypes.sizeof(d)
                d.point_count = 8
                d.strand_count = 2
                d.strand_offsets = (ctypes.c_uint32 * 3)(0, 4, 8)
                d.positions_xyz = (ctypes.c_float * 24)(*[v for x in (0.0, .25) for j in range(4)
                                                         for v in (x, 0.0, .1 * j)])
                d.velocities_xyz = (ctypes.c_float * 24)(*([-direction, 0., 0.] * 4 + [direction, 0., 0.] * 4))
                d.inverse_masses = (ctypes.c_float * 8)(*([1.] * 8))
                rows = (HairCohesionRow * 3)(*[HairCohesionRow(j, j + 4, 1e-6, .01) for j in range(3)])
                pointer = ctypes.cast(ctypes.pointer(d), ctypes.POINTER(HairDesc))
                if linked:
                    d.cohesion_count, d.cohesion = len(rows), rows
                    rows[0].second = 1
                    assert lib.xpbd_add_hair(world, pointer) == 0 and 'intra-strand' in last_error(lib)
                    rows[0].second = 4
                entity = lib.xpbd_add_hair(world, pointer)
                assert entity, last_error(lib)
                step(lib, world, dt=1.0 / 30, substeps=6)
                p = read_float4(lib, world, entity, BUFFER_POS)
                pair.append(math.dist(p[1][:3], p[5][:3]))
            finally:
                lib.xpbd_world_destroy(world)
        separations.append(pair)
    (free, bound), (free_slack, bound_slack) = separations
    assert free > .30 and .24 < bound < .28, (backend, separations)
    assert abs(free_slack - bound_slack) < 1e-5, (backend, separations)
    print(f"[PASS] backend={backend} tension-only colored hair cohesion and descriptor validation")


def test_moving_hair_pin(lib: ctypes.CDLL, backend: int) -> None:
    world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0))
    try:
        plane_z = 0.79
        add_plane(lib, world, z=plane_z)
        desc, _keep = make_hair_desc()
        desc.flags = CLOTH_BODY | CLOTH_HARD_PINS
        desc.pin_weights = (ctypes.c_float * 6)(0.5, 0, 0, 1, 0, 0)
        desc.inverse_masses = (ctypes.c_float * 6)(*([1.0] * 6))
        desc.linear_damping = 0.0
        entity = lib.xpbd_add_hair(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        base_inverse_mass = read_float4(lib, world, entity, BUFFER_POS)[0][3]
        assert base_inverse_mass > 0.0
        dt, substeps = 1.0 / 24.0, 12
        # The left root moves inside the collider. The collider still acts on free
        # particles. The root must reach the target along a linear substep path.
        targets = (ctypes.c_float * 24)(*(
            component for i in range(6)
            for component in (desc.positions_xyz[3 * i], 0.0,
                              0.795 if i == 0 else desc.positions_xyz[3 * i + 2],
                              desc.pin_weights[i])
        ))
        assert lib.xpbd_update_pins(world, entity, targets, 6) == STATUS_OK, last_error(lib)
        step(lib, world, dt=dt, substeps=substeps)
        pos = read_float4(lib, world, entity, BUFFER_POS)
        pred = read_float4(lib, world, entity, BUFFER_PRED_POS)
        prev = read_float4(lib, world, entity, BUFFER_PREV_POS)
        assert math.dist(pos[0][:3], targets[:3]) < 1e-6, pos[0]
        assert abs(prev[0][2] - (0.795 + (1.50 - 0.795) / substeps)) < 1e-6, prev[0]
        assert pred[0][3] == 0.0 and pos[0][3] == base_inverse_mass, (pred[0], pos[0])
        assert pos[5][2] >= plane_z + 0.02, pos[5]
        # Releasing the root restores its dynamic inverse mass without a reset.
        targets[3] = 0.0
        assert lib.xpbd_update_pins(world, entity, targets, 6) == STATUS_OK, last_error(lib)
        step(lib, world, dt=dt, substeps=substeps)
        assert read_float4(lib, world, entity, BUFFER_PRED_POS)[0][3] == base_inverse_mass
        print(f"[PASS] backend={backend} moving hard hair root, collider and pin release")
    finally:
        lib.xpbd_world_destroy(world)


def test_hair_swept_collider(lib: ctypes.CDLL, backend: int) -> None:
    # Inside a watertight collider, collision must resolve to the outside,
    # independent of source winding. A moving collider must also interact
    # along its path, including when it starts/ends clear of the strand.
    points = (ctypes.c_float * 3)(0.0, 0.0, 0.0)
    indices = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
               1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
    local = [(-.1, -.1, -.1), (.1, -.1, -.1), (.1, .1, -.1), (-.1, .1, -.1),
             (-.1, -.1, .1), (.1, -.1, .1), (.1, .1, .1), (-.1, .1, .1)]

    def vertices(x, z):
        return (ctypes.c_float * 24)(*(d for a, b, c in local for d in (a+x, b, c+z)))

    for invert, sweep in ((False, False), (True, False), (False, True)):
        world = create_world(lib, backend, gravity=(0.0, 0.0, 0.0))
        try:
            tris = indices[:]
            if invert:
                tris[1::3], tris[2::3] = tris[2::3], tris[1::3]
            start_x, z = (-.3, -.096) if sweep else (0.0, -.096)
            body = ColliderDesc()
            body.struct_size = ctypes.sizeof(body)
            body.type = 1
            body.vertex_count = 8
            body.vertices_xyz = vertices(start_x, z)
            body.triangle_count = len(tris) // 3
            body.triangle_indices = (ctypes.c_uint32 * len(tris))(*tris)
            collider = lib.xpbd_add_collider(world, ctypes.byref(body))
            assert collider, last_error(lib)
            desc = HairDesc()
            desc.struct_size = ctypes.sizeof(HairDesc)
            desc.flags = CLOTH_BODY
            desc.point_count = 1
            desc.positions_xyz = points
            desc.thickness = 0.001
            hair = lib.xpbd_add_hair(world, ctypes.byref(desc))
            assert hair, last_error(lib)
            if sweep:
                assert lib.xpbd_update_collider_mesh(world, collider, vertices(.3, z), 8) == STATUS_OK
            step(lib, world, dt=1.0 / 30.0, substeps=12)
            pos = read_float4(lib, world, hair, BUFFER_POS)[0]
            assert pos[2] >= 0.0049, (backend, invert, sweep, pos)
        finally:
            lib.xpbd_world_destroy(world)
    print(f"[PASS] backend={backend} hair contact across animated collider sweep and both closed windings")


def test_counting_sort() -> None:
    source = (ROOT / "native" / "core" / "counting_sort_grid.h").read_text(encoding="utf-8")
    assert "bucket_offsets[i + 1u]" in source and "order[write[keys[i]]++]" in source
    positions = [(0.01, 0.0, 0.0, 1.0), (5.0, 0.0, 0.0, 2.0), (0.02, 0.0, 0.0, 3.0)]
    keys = [int(math.floor(p[0] / 0.02)) for p in positions]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    offsets = {}
    running = 0
    for key in sorted(counts):
        offsets[key] = running
        running += counts[key]
    write = dict(offsets)
    order = [0] * len(positions)
    for index, key in enumerate(keys):
        order[write[key]] = index
        write[key] += 1
    assert [keys[index] for index in order] == sorted(keys)
    assert order == [0, 2, 1]
    print("[PASS] shared Counting-Sort Grid host contract: stable permutation and bucket offsets")


def run_validation_child() -> None:
    lib = load_library()
    world = create_world(lib, platform_backends()[0], capacity=32)
    try:
        plane, keep_plane = add_plane(lib, world)
        desc, keep = make_cloth_desc([(0.0, 0.0, 0.8), (0.2, 0.0, 0.8), (0.0, 0.2, 0.8)], [(0, 1, 2)], [1.0] * 3, CLOTH_BODY | CLOTH_GROUND)
        entity = lib.xpbd_add_cloth(world, ctypes.byref(desc))
        assert entity, last_error(lib)
        stats = step(lib, world, substeps=1, iterations=1)
        print("CHILD_JSON:" + json.dumps({"backend": int(stats.backend), "finite": all(math.isfinite(x) for x in read_float4(lib, world, entity, BUFFER_POS)[0])}))
    finally:
        lib.xpbd_world_destroy(world)


def run_performance_benchmark() -> None:
    backend = platform_backends()[0]
    import numpy as np

    def grid(size: int):
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        vertices = np.stack([xx.ravel(), yy.ravel(), np.ones(size * size, dtype=np.float32)], axis=1)
        triangles = []
        for y in range(size - 1):
            for x in range(size - 1):
                i = y * size + x
                triangles.extend((i, i + 1, i + size, i + 1, i + size + 1, i + size))
        return vertices, np.asarray(triangles, dtype=np.int32).reshape(-1, 3)

    def bench_cloth(size: int) -> tuple[float, list[float]]:
        vertices, triangles = grid(size)
        pins = np.zeros(vertices.shape[0], dtype=np.float32)
        pins[:size] = 1.0
        world_lib = load_library()
        world = create_world(world_lib, backend, capacity=int(vertices.shape[0]))
        try:
            desc, keep = make_cloth_desc(
                [tuple(row) for row in vertices],
                [tuple(row) for row in triangles],
                [0.0 if value else 1.0 for value in pins],
                CLOTH_GROUND | CLOTH_TETHER,
                pins=pins.tolist(),
                tether_stiffness=0.8,
            )
            entity = world_lib.xpbd_add_cloth(world, ctypes.byref(desc))
            assert entity, last_error(world_lib)
            samples = []
            for _ in range(4):
                t0 = time.perf_counter()
                step(world_lib, world, substeps=2, iterations=3)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return float(statistics.median(samples[1:])), samples
        finally:
            world_lib.xpbd_world_destroy(world)

    results = []
    for size in (101, 201, 331):
        world_ms, world_samples = bench_cloth(size)
        results.append({
            "workload": f"cloth_{size * size}",
            "world_ms": world_ms,
            "world_samples": world_samples,
        })

    def strands(count: int, points_per_strand: int = 10):
        total = count * points_per_strand
        vertices = np.zeros((total, 3), dtype=np.float32)
        pins = np.zeros(total, dtype=np.float32)
        offsets = np.arange(0, total + 1, points_per_strand, dtype=np.uint32)
        segments = []
        for strand in range(count):
            base = strand * points_per_strand
            x = ((strand % 100) - 50) * 0.006
            y = ((strand // 100) - 50) * 0.006
            for point in range(points_per_strand):
                vertices[base + point] = (x, y, 1.2 - point * 0.01)
            pins[base] = 1.0
            for point in range(points_per_strand - 1):
                segments.extend((base + point, base + point + 1))
        return vertices, pins, offsets, np.asarray(segments, dtype=np.uint32)

    def bench_hair(count: int) -> tuple[float, list[float]]:
        vertices, pins, offsets, segments = strands(count)
        total = int(vertices.shape[0])
        world_lib = load_library()
        world = create_world(world_lib, backend, capacity=total)
        try:
            positions = (ctypes.c_float * (total * 3))(*vertices.ravel().tolist())
            inverse = (ctypes.c_float * total)(*[1.0] * total)
            offset_array = (ctypes.c_uint32 * len(offsets))(*offsets.tolist())
            segment_array = (ctypes.c_uint32 * len(segments))(*segments.tolist())
            pin_array = (ctypes.c_float * total)(*pins.tolist())
            radii = (ctypes.c_float * total)(*[0.01] * total)
            desc = HairDesc()
            desc.struct_size = ctypes.sizeof(HairDesc)
            desc.flags = CLOTH_GROUND | CLOTH_TETHER
            desc.point_count = total
            desc.material_id = 2
            desc.positions_xyz = positions
            desc.inverse_masses = inverse
            desc.strand_count = count
            desc.strand_offsets = offset_array
            desc.segment_count = len(segments) // 2
            desc.segment_indices = segment_array
            desc.pin_weights = pin_array
            desc.radii = radii
            desc.root_stiffness = 1.0
            desc.shape_retention = 0.7
            desc.self_collision_radius = 0.01
            desc.thickness = 0.01
            desc.tether_max_scale = 2.0
            desc.tether_stiffness = 0.7
            entity = world_lib.xpbd_add_hair(world, ctypes.byref(desc))
            assert entity, last_error(world_lib)
            samples = []
            for _ in range(4):
                t0 = time.perf_counter()
                step(world_lib, world, substeps=2, iterations=3)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return float(statistics.median(samples[1:])), samples
        finally:
            world_lib.xpbd_world_destroy(world)

    for count in (1000, 4000, 10900):
        world_ms, world_samples = bench_hair(count)
        results.append({
            "workload": f"hair_{count * 10}",
            "world_ms": world_ms,
            "world_samples": world_samples,
        })
    print("UNIFIED_V1_BENCH_JSON:" + json.dumps(results))


def main() -> int:
    if "--validation-child" in sys.argv:
        run_validation_child()
        return 0
    if "--benchmark" in sys.argv:
        run_performance_benchmark()
        return 0
    lib = load_library()
    test_counting_sort()
    backends = platform_backends()
    test_dense_self_collision(lib, backends)
    for backend in backends:
        test_high_inv_mass_volume(lib, backend)
        test_cloth_bvh_pins_lra(lib, backend)
        test_closed_volume(lib, backend)
        test_force_fields(lib, backend)
        test_hair_wind_drag(lib, backend)
        test_sewing_weld_scatter_residual(lib, backend)
        test_hair(lib, backend)
        test_hair_velocity_decay(lib, backend)
        test_hair_cohesion(lib, backend)
        test_hair_rest_chords(lib, backend)
        test_moving_hair_pin(lib, backend)
        test_hair_swept_collider(lib, backend)
    if sys.platform == "darwin":
        env = os.environ.copy()
        env["MTL_DEBUG_LAYER"] = "1"
        env["MTL_SHADER_VALIDATION"] = "1"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--validation-child"], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"Metal validation child failed:\n{proc.stdout}\n{proc.stderr}"
        lowered = proc.stderr.lower()
        assert not any(token in lowered for token in ("validation failed", "shader validation", "error:", "fault", "assertion")), proc.stderr
        print("[PASS] MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1: 0 validation errors")
    print("=== ALL PHASE 1A CLOTH/HAIR GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
