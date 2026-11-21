# SPDX-License-Identifier: GPL-2.0-or-later
"""Blender input, fixed-slot cache, 6-DOF rigid body publishing, and surface display for GPU liquid."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy_extras.anim_utils import action_ensure_channelbag_for_slot
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .fluid_binding import (
    FLUID_BACKEND_NAME,
    FLUID_INACTIVE_Z,
    FLUID_MAX_BODIES,
    FLUID_MAX_CELLS,
    FLUID_MAX_OUTFLOWS,
    FLUID_MAX_PARTICLES,
    FLUID_MIN_SPHERE_RADIUS,
    FLUID_SPHERE_CLEARANCE,
    FluidEmitterSample,
    FluidMeshBody,
    FluidOutflow,
    FluidParams,
    FluidSphere,
    GpuFluidSolver,
)
from .pc2_io import Pc2StreamWriter, ensure_mesh_cache_modifier

DISPLAY_MODIFIER = "XPBD Liquid Display"
_DISPLAY_TAG = "gpuxpbd_liquid_display_version"
_MAX_SAMPLE_CELLS = 2_000_000
_MAX_CACHE_BYTES = 2**31 - 1


@dataclass
class _BakeBodyRecord:
    source_obj: bpy.types.Object
    name: str
    is_mesh: bool
    radius: float
    descriptor: FluidSphere | FluidMeshBody


def domain_bounds(domain, depsgraph) -> tuple[Vector, Vector]:
    """Return the world-space lower corner and dimensions of the unrotated cube Empty."""
    if domain is None or domain.type != "EMPTY" or domain.empty_display_type != "CUBE":
        raise ValueError("Choose a cube Empty for the liquid domain")
    ob = domain.evaluated_get(depsgraph)
    mw = ob.matrix_world
    basis = mw.to_3x3()
    axis_scale = [v.length for v in basis.col]
    if any(not math.isfinite(s) or s <= 0.0 for s in axis_scale) or any(
        abs(mw[row][col]) > axis_scale[col] * 1e-5 for row in range(3) for col in range(3) if row != col
    ):
        raise ValueError("The liquid domain must have positive size and no rotation or shear")
    half = Vector(axis_scale) * ob.empty_display_size
    return mw.translation - half, 2.0 * half


def source_bounds(source, depsgraph) -> tuple[Vector, Vector]:
    ob = source.evaluated_get(depsgraph)
    bounds = [ob.matrix_world @ Vector(corner) for corner in ob.bound_box]
    return tuple(Vector(fn(p[i] for p in bounds) for i in range(3)) for fn in (min, max))


def _is_generated_liquid_object(obj) -> bool:
    return bool(
        obj is None
        or obj.get("gpuxpbd_liquid_result", False)
        or obj.get("gpuxpbd_liquid_sphere_result", False)
        or obj.get("gpuxpbd_liquid_body_result", False)
    )


def _evaluated_triangles_domain_local(obj, depsgraph, lower: Vector) -> tuple[np.ndarray, np.ndarray]:
    """Extract world-evaluated mesh vertices (shifted by -lower) and loop triangles."""
    ob = obj.evaluated_get(depsgraph)
    mesh = ob.to_mesh()
    if mesh is None:
        raise ValueError(f"Object '{obj.name}' has no evaluated mesh")
    try:
        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        n_tris = len(mesh.loop_triangles)
        if n_verts == 0 or n_tris == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
        verts = np.empty(n_verts * 3, dtype=np.float32)
        tris = np.empty(n_tris * 3, dtype=np.int32)
        mesh.vertices.foreach_get("co", verts)
        mesh.loop_triangles.foreach_get("vertices", tris)
        verts = verts.reshape(-1, 3)
        tris = tris.reshape(-1, 3)
        xform = Matrix.Translation(-lower) @ ob.matrix_world
        rot = np.asarray(xform.to_3x3(), dtype=np.float32)
        trans = np.asarray(xform.translation, dtype=np.float32)
        verts_world = verts @ rot.T + trans
        return np.ascontiguousarray(verts_world, dtype=np.float32), np.ascontiguousarray(tris, dtype=np.int32)
    finally:
        ob.to_mesh_clear()


def _sphere_input(sphere, depsgraph, lower: Vector, spacing: float, density_ratio: float, friction: float) -> FluidSphere:
    ob = sphere.evaluated_get(depsgraph)
    axes = tuple(ob.matrix_world.to_3x3().col)
    scales = tuple(axis.length for axis in axes)
    if (
        any(not math.isfinite(s) or s <= 0.0 for s in scales)
        or max(scales) - min(scales) > 1e-5 * max(scales)
        or any(abs(axes[i].dot(axes[j])) > 1e-5 * scales[i] * scales[j] for i in range(3) for j in range(i))
    ):
        raise ValueError("The liquid sphere must have uniform scale and no shear")
    radius = ob.empty_display_size * scales[0]
    if radius < FLUID_MIN_SPHERE_RADIUS * spacing:
        raise ValueError("Liquid sphere radius must span at least two particle spacings")
    return FluidSphere((ob.matrix_world.translation - lower)[:], radius, density_ratio, friction=friction)


def _mesh_body_input(obj, depsgraph, lower: Vector, default_density: float, default_friction: float) -> FluidMeshBody:
    verts, tris = _evaluated_triangles_domain_local(obj, depsgraph, lower)
    if len(verts) < 4 or len(tris) < 4:
        raise ValueError("Rigid body mesh must be a closed manifold mesh")
    density = float(obj.get("gpuxpbd_density_ratio", default_density))
    friction = float(obj.get("gpuxpbd_body_friction", default_friction))
    init_vel = tuple(float(x) for x in obj.get("gpuxpbd_initial_velocity", (0.0, 0.0, 0.0)))
    init_omega = tuple(float(x) for x in obj.get("gpuxpbd_initial_omega", (0.0, 0.0, 0.0)))
    return FluidMeshBody(
        vertices=verts,
        triangles=tris,
        density_ratio=density,
        friction=friction,
        initial_vel=init_vel,
        initial_omega=init_omega,
    )


def _ray_crossings(bvh, start_x: float, end_x: float, y: float, z: float) -> list[float]:
    hits = []
    point = Vector((start_x, y, z))
    direction = Vector((1, 0, 0))
    while point.x < end_x:
        at, _normal, _index, _dist = bvh.ray_cast(point, direction, end_x - point.x)
        if at is None:
            break
        hits.append(at.x)
        hit_x = max(point.x, at.x)
        next_x = float(np.nextafter(np.float32(hit_x), np.float32(np.inf)))
        point.x = max(hit_x + 1e-4, next_x)
    return hits


def _carve_mesh_body(points: np.ndarray, body: FluidMeshBody, clearance: float) -> np.ndarray:
    """Remove initial water particles inside or within clearance of a submerged mesh rigid body."""
    if len(points) == 0:
        return points
    bmin = body.vertices.min(axis=0) - clearance
    bmax = body.vertices.max(axis=0) + clearance
    in_aabb = np.all((points >= bmin) & (points <= bmax), axis=1)
    if not np.any(in_aabb):
        return points

    bm = bmesh.new()
    try:
        for co in body.vertices:
            bm.verts.new((float(co[0]), float(co[1]), float(co[2])))
        bm.verts.ensure_lookup_table()
        for tri in body.triangles:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            if i0 != i1 and i1 != i2 and i2 != i0:
                try:
                    bm.faces.new((bm.verts[i0], bm.verts[i1], bm.verts[i2]))
                except ValueError:
                    pass
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    keep = np.ones(len(points), dtype=bool)
    max_x = float(bmax[0] + 1.0)
    for idx in np.flatnonzero(in_aabb):
        pt = points[idx]
        p_vec = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        loc, _norm, _fidx, dist = bvh.find_nearest(p_vec, clearance)
        if loc is not None and dist is not None and dist < clearance:
            keep[idx] = False
            continue
        crossings = _ray_crossings(bvh, float(pt[0]), max_x, float(pt[1]) + 1.3e-4, float(pt[2]) + 1.7e-4)
        if len(crossings) % 2 == 1:
            keep[idx] = False
    return points[keep]


def _carve_static_obstacle(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    clearance: float,
) -> np.ndarray:
    """Remove initial water particles within clearance of (or inside closed manifold) static obstacles."""
    if len(points) == 0 or len(triangles) == 0:
        return points
    bmin = vertices.min(axis=0) - clearance
    bmax = vertices.max(axis=0) + clearance
    in_aabb = np.all((points >= bmin) & (points <= bmax), axis=1)
    if not np.any(in_aabb):
        return points

    bm = bmesh.new()
    try:
        for co in vertices:
            bm.verts.new((float(co[0]), float(co[1]), float(co[2])))
        bm.verts.ensure_lookup_table()
        for tri in triangles:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            if i0 != i1 and i1 != i2 and i2 != i0:
                try:
                    bm.faces.new((bm.verts[i0], bm.verts[i1], bm.verts[i2]))
                except ValueError:
                    pass
        is_closed = bool(bm.faces) and all(e.is_manifold for e in bm.edges)
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    keep = np.ones(len(points), dtype=bool)
    max_x = float(bmax[0] + 1.0)
    for idx in np.flatnonzero(in_aabb):
        pt = points[idx]
        p_vec = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        loc, _norm, _fidx, dist = bvh.find_nearest(p_vec, clearance)
        if loc is not None and dist is not None and dist < clearance:
            keep[idx] = False
            continue
        if is_closed:
            crossings = _ray_crossings(bvh, float(pt[0]), max_x, float(pt[1]) + 1.3e-4, float(pt[2]) + 1.7e-4)
            if len(crossings) % 2 == 1:
                keep[idx] = False
    return points[keep]


def sample_liquid_volume(source, depsgraph, lower: Vector, size: Vector, spacing: float) -> np.ndarray:
    """Seed a rest lattice inside the evaluated source with parity rays along lattice rows."""
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Liquid particle spacing must be positive")
    grid_size = tuple(x / spacing for x in size)
    if any(not math.isfinite(x) or x < 2 for x in grid_size):
        raise ValueError("The liquid domain must span at least two particle spacings on each axis")
    if math.prod(math.ceil(x / 2) for x in grid_size) > FLUID_MAX_CELLS:
        raise ValueError("Liquid neighbor grid is too large; increase particle spacing or shrink the domain")
    ob = source.evaluated_get(depsgraph)
    mesh = ob.to_mesh()
    if mesh is None:
        raise ValueError("Liquid source has no evaluated mesh")
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not bm.faces or any(not e.is_manifold for e in bm.edges) or any(not v.link_faces for v in bm.verts):
            raise ValueError("Liquid source must be a closed manifold mesh")
        bm.transform(Matrix.Scale(1.0 / spacing, 4) @ Matrix.Translation(-lower) @ ob.matrix_world)
        bb_min = [min(v.co[i] for v in bm.verts) for i in range(3)]
        bb_max = [max(v.co[i] for v in bm.verts) for i in range(3)]
        if any(not math.isfinite(x) for x in bb_min + bb_max):
            raise ValueError("Liquid source has non-finite coordinates")
        if any(lo < -1e-4 or hi > n + 1e-4 for lo, hi, n in zip(bb_min, bb_max, grid_size)):
            raise ValueError("The liquid source must fit inside the domain at the first bake frame")
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()
        ob.to_mesh_clear()

    # Shift the lattice off commonly aligned source faces without changing particle spacing.
    phase = (0.50013, 0.50017, 0.50029)
    start = [max(0, math.ceil(x - f)) for x, f in zip(bb_min, phase)]
    end = [math.floor(min(x, n - 0.5) - f) + 1 for x, n, f in zip(bb_max, grid_size, phase)]
    if any(a >= b for a, b in zip(start, end)):
        raise ValueError("No liquid samples fit inside the source; reduce particle spacing")
    if math.prod(b - a for a, b in zip(start, end)) > _MAX_SAMPLE_CELLS:
        raise ValueError("Too many liquid sample cells; increase particle spacing")

    xs = np.arange(start[0], end[0], dtype=np.float32) + phase[0]
    rows = []
    count = 0
    for z in range(start[2], end[2]):
        for y in range(start[1], end[1]):
            hit_y, hit_z = y + phase[1], z + phase[2]
            hits = _ray_crossings(bvh, bb_min[0] - 1, bb_max[0] + 1, hit_y, hit_z)
            if len(hits) % 2:
                hits = _ray_crossings(bvh, bb_min[0] - 1, bb_max[0] + 1, hit_y - 0.00046, hit_z - 0.00046)
            if len(hits) % 2:
                raise ValueError("Could not sample the liquid volume; check for self-intersections or degenerate faces")
            for entrance, exit_ in zip(hits[::2], hits[1::2]):
                lo = xs.searchsorted(entrance, side="right")
                hi = xs.searchsorted(exit_, side="left")
                if hi <= lo:
                    continue
                count += hi - lo
                if count > FLUID_MAX_PARTICLES:
                    raise ValueError(f"Liquid source exceeds {FLUID_MAX_PARTICLES:,} particles; increase particle spacing")
                row = np.empty((hi - lo, 3), dtype=np.float32)
                row[:, 0] = xs[lo:hi]
                row[:, 1] = hit_y
                row[:, 2] = hit_z
                rows.append(row)
    if not rows:
        raise ValueError("No liquid samples fit inside the source; reduce particle spacing")
    return np.concatenate(rows, axis=0) * np.float32(spacing)


def sample_inflow_emitter(
    emitter,
    depsgraph,
    lower: Vector,
    size: Vector,
    spacing: float,
    velocity: tuple[float, float, float],
    local_space: bool,
    frame_start: int,
    frame_end: int,
) -> tuple[list[FluidEmitterSample], float]:
    """Sample nozzle candidate points from either a closed volume mesh or an open planar disc/grid."""
    ob_eval = emitter.evaluated_get(depsgraph)
    vel_vec = Vector(velocity)
    if local_space:
        basis = ob_eval.matrix_world.to_3x3()
        cols = [col.normalized() for col in basis.col]
        rot = Matrix((cols[0], cols[1], cols[2])).transposed()
        vel_vec = rot @ vel_vec
    vel_tuple = (float(vel_vec.x), float(vel_vec.y), float(vel_vec.z))
    jet_speed = float(vel_vec.length)

    pts_local: np.ndarray | None = None
    try:
        pts_vol = sample_liquid_volume(emitter, depsgraph, lower, size, spacing)
        # Keep only the front 1.5-spacing nozzle sheet along jet direction so nozzles emit cleanly.
        if jet_speed > 1e-5 and len(pts_vol) > 0:
            dir_np = np.asarray(vel_tuple, dtype=np.float32) / np.float32(jet_speed)
            proj = pts_vol @ dir_np
            pts_local = pts_vol[proj >= proj.max() - 1.25 * spacing]
        else:
            pts_local = pts_vol
    except ValueError:
        pts_local = None

    if pts_local is None or len(pts_local) == 0:
        verts, tris = _evaluated_triangles_domain_local(emitter, depsgraph, lower)
        if len(tris) == 0:
            raise ValueError("Inflow emitter has no faces inside the liquid domain")
        candidates: list[np.ndarray] = []
        for tri in tris:
            a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            ab = b - a
            ac = c - a
            nu = max(1, int(math.ceil(float(np.linalg.norm(ab)) / spacing)))
            nv = max(1, int(math.ceil(float(np.linalg.norm(ac)) / spacing)))
            us = (np.arange(nu, dtype=np.float32) + 0.5) / nu
            vs = (np.arange(nv, dtype=np.float32) + 0.5) / nv
            uu, vv = np.meshgrid(us, vs, indexing="ij")
            mask = (uu + vv) <= 1.0
            uu = uu[mask]
            vv = vv[mask]
            pts_tri = a[None, :] + uu[:, None] * ab[None, :] + vv[:, None] * ac[None, :]
            candidates.append(pts_tri)
        pts_local = np.concatenate(candidates, axis=0) if candidates else np.empty((0, 3), dtype=np.float32)

    edge = 0.52 * spacing
    lim = np.asarray(size, dtype=np.float32) - edge
    in_dom = np.all((pts_local >= edge) & (pts_local <= lim), axis=1)
    pts_local = pts_local[in_dom]
    if len(pts_local) == 0:
        raise ValueError("Inflow emitter must have nozzle surface or volume inside the liquid domain")

    # Quantize/deduplicate on spacing grid so simultaneous candidates are >= ~1 spacing apart.
    kept: list[np.ndarray] = []
    min_d2 = (0.94 * spacing) ** 2
    for pt in pts_local:
        if all(float(np.sum((pt - prev) ** 2)) >= min_d2 for prev in kept):
            kept.append(pt)

    samples = [
        FluidEmitterSample(
            pos=(float(pt[0]), float(pt[1]), float(pt[2])),
            vel=vel_tuple,
            frame_start=frame_start,
            frame_end=frame_end,
        )
        for pt in kept
    ]
    return samples, jet_speed


def extract_outflow_box(outflow, depsgraph, lower: Vector, frame_start: int, frame_end: int) -> FluidOutflow:
    """Convert a Cube/Sphere Empty or Mesh object's world OBB into a domain-local FluidOutflow."""
    ob = outflow.evaluated_get(depsgraph)
    mw = ob.matrix_world
    if ob.type == "EMPTY":
        half = float(ob.empty_display_size)
        if not math.isfinite(half) or half <= 1e-6:
            raise ValueError("Outflow Empty must have positive display size")
        local_center = Vector((0.0, 0.0, 0.0))
        local_half = Vector((half, half, half))
    elif ob.type == "MESH":
        corners = [Vector(c) for c in ob.bound_box]
        bmin = Vector((min(p[i] for p in corners) for i in range(3)))
        bmax = Vector((max(p[i] for p in corners) for i in range(3)))
        local_center = (bmin + bmax) * 0.5
        local_half = Vector((max(1e-4, (bmax[i] - bmin[i]) * 0.5) for i in range(3)))
    else:
        raise ValueError("Outflow object must be a Mesh or Empty")

    world_center = (mw @ local_center) - lower
    basis = mw.to_3x3() @ Matrix.Diagonal(local_half)
    try:
        inv_b = basis.inverted()
    except ValueError as exc:
        raise ValueError("Outflow object has singular zero scale") from exc

    flat_inv = tuple(float(inv_b[r][c]) for r in range(3) for c in range(3))
    return FluidOutflow(
        center=(float(world_center.x), float(world_center.y), float(world_center.z)),
        inv_basis=flat_inv,
        frame_start=frame_start,
        frame_end=frame_end,
    )


def _display_group():
    surface = bpy.app.build_options.openvdb
    version = 4 if surface else 2
    for tree in bpy.data.node_groups:
        if tree.bl_idname == "GeometryNodeTree" and tree.get(_DISPLAY_TAG) == version:
            return tree
    tree = bpy.data.node_groups.new(DISPLAY_MODIFIER, "GeometryNodeTree")
    try:
        tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        radius = tree.interface.new_socket(name="Particle Radius", in_out="INPUT", socket_type="NodeSocketFloat")
        radius.default_value = 0.05
        radius.min_value = 1e-6
        if surface:
            surface_radius = tree.interface.new_socket(name="Surface Radius", in_out="INPUT", socket_type="NodeSocketFloat")
            surface_radius.default_value = 0.1
            surface_radius.min_value = 1e-6
            voxel = tree.interface.new_socket(name="Liquid Voxel Size", in_out="INPUT", socket_type="NodeSocketFloat")
            voxel.default_value = 0.05
            voxel.min_value = 1e-6
            smooth_iters = tree.interface.new_socket(name="Surface Smooth", in_out="INPUT", socket_type="NodeSocketInt")
            smooth_iters.default_value = 2
            smooth_iters.min_value = 0
            smooth_iters.max_value = 8
            show = tree.interface.new_socket(name="Liquid Surface", in_out="INPUT", socket_type="NodeSocketBool")
            show.default_value = True

        nodes, links = tree.nodes, tree.links
        group_in = nodes.new("NodeGroupInput")
        group_in.location = (-920, 40)
        group_out = nodes.new("NodeGroupOutput")
        group_out.location = (900, 40)

        # Cull inactive unborn/drained slots parked below domain floor (Z = -16 * spacing < 0).
        pos_in = nodes.new("GeometryNodeInputPosition")
        pos_in.location = (-920, -200)
        sep_xyz = nodes.new("ShaderNodeSeparateXYZ")
        sep_xyz.location = (-740, -200)
        links.new(pos_in.outputs["Position"], sep_xyz.inputs["Vector"])
        cmp_lt = nodes.new("FunctionNodeCompare")
        cmp_lt.location = (-560, -200)
        cmp_lt.data_type = "FLOAT"
        cmp_lt.operation = "LESS_THAN"
        cmp_lt.inputs[1].default_value = -1e-4
        links.new(sep_xyz.outputs["Z"], cmp_lt.inputs[0])

        cull = nodes.new("GeometryNodeDeleteGeometry")
        cull.location = (-560, 40)
        cull.domain = "POINT"
        cull.mode = "ALL"
        links.new(group_in.outputs["Geometry"], cull.inputs["Geometry"])
        links.new(cmp_lt.outputs["Result"], cull.inputs["Selection"])

        points = nodes.new("GeometryNodeMeshToPoints")
        points.location = (-340, 40)
        points.mode = "VERTICES"
        links.new(cull.outputs["Geometry"], points.inputs["Mesh"])
        links.new(group_in.outputs["Particle Radius"], points.inputs["Radius"])

        if surface:
            volume = nodes.new("GeometryNodePointsToVolume")
            volume.location = (-130, -140)
            volume.inputs["Resolution Mode"].default_value = "Size"
            volume.inputs["Density"].default_value = 1.0
            links.new(points.outputs["Points"], volume.inputs["Points"])
            links.new(group_in.outputs["Surface Radius"], volume.inputs["Radius"])
            links.new(group_in.outputs["Liquid Voxel Size"], volume.inputs["Voxel Size"])

            mesh = nodes.new("GeometryNodeVolumeToMesh")
            mesh.location = (70, -140)
            mesh.inputs["Threshold"].default_value = 0.28
            links.new(volume.outputs["Volume"], mesh.inputs["Volume"])

            surf_pos = nodes.new("GeometryNodeInputPosition")
            surf_pos.location = (70, -340)
            blur = nodes.new("GeometryNodeBlurAttribute")
            blur.location = (260, -340)
            blur.data_type = "FLOAT_VECTOR"
            links.new(surf_pos.outputs["Position"], blur.inputs["Value"])
            links.new(group_in.outputs["Surface Smooth"], blur.inputs["Iterations"])

            set_pos = nodes.new("GeometryNodeSetPosition")
            set_pos.location = (280, -140)
            links.new(mesh.outputs["Mesh"], set_pos.inputs["Geometry"])
            links.new(blur.outputs["Value"], set_pos.inputs["Position"])

            smooth = nodes.new("GeometryNodeSetShadeSmooth")
            smooth.location = (480, -140)
            links.new(set_pos.outputs["Geometry"], smooth.inputs[0])

            switch = nodes.new("GeometryNodeSwitch")
            switch.location = (690, 40)
            switch.input_type = "GEOMETRY"
            links.new(group_in.outputs["Liquid Surface"], switch.inputs["Switch"])
            links.new(points.outputs["Points"], switch.inputs["False"])
            links.new(smooth.outputs[0], switch.inputs["True"])
            links.new(switch.outputs["Output"], group_out.inputs["Geometry"])
        else:
            links.new(points.outputs["Points"], group_out.inputs["Geometry"])
        tree[_DISPLAY_TAG] = version
        return tree
    except Exception:
        bpy.data.node_groups.remove(tree)
        raise


def liquid_display_input(modifier, name: str):
    if modifier is None or modifier.type != "NODES" or modifier.node_group is None:
        return None
    if not modifier.node_group.get(_DISPLAY_TAG):
        return None
    sid = next(
        (s.identifier for s in modifier.node_group.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT" and s.name == name),
        None,
    )
    inputs = getattr(modifier.properties, "inputs", None)
    return getattr(inputs, sid, None) if sid is not None else None


def _build_baked_body_mesh(
    record: _BakeBodyRecord, depsgraph, lower: Vector, initial_com_local: tuple[float, float, float]
) -> bpy.types.Mesh:
    name = record.name
    if not record.is_mesh:
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        try:
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=record.radius)
            for face in bm.faces:
                face.smooth = True
            bm.to_mesh(mesh)
        finally:
            bm.free()
        return mesh

    ob_eval = record.source_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(ob_eval, preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.name = name
    com_world = lower + Vector(initial_com_local)
    mesh.transform(Matrix.Translation(-com_world) @ ob_eval.matrix_world)
    mesh.update()
    return mesh


def _publish_rigid_body(
    collection,
    parent,
    record: _BakeBodyRecord,
    depsgraph,
    lower: Vector,
    first: int,
    positions: np.ndarray,
    quaternions_xyzw: np.ndarray,
) -> bpy.types.Object:
    mesh = _build_baked_body_mesh(record, depsgraph, lower, tuple(positions[0]))
    obj = action = None
    try:
        quats = np.array(quaternions_xyzw, dtype=np.float32, copy=True)
        for f_idx in range(1, len(quats)):
            if float(np.dot(quats[f_idx], quats[f_idx - 1])) < 0.0:
                quats[f_idx] = -quats[f_idx]

        obj = bpy.data.objects.new(record.name, mesh)
        obj["gpuxpbd_liquid_sphere_result"] = True
        obj["gpuxpbd_liquid_body_result"] = True
        obj.parent = parent
        obj.matrix_parent_inverse.identity()
        obj.rotation_mode = "QUATERNION"
        obj.location = positions[0]
        q0 = quats[0]
        obj.rotation_quaternion = (float(q0[3]), float(q0[0]), float(q0[1]), float(q0[2]))

        action = bpy.data.actions.new(record.name)
        slot = action.slots.new("OBJECT", obj.name)
        channels = action_ensure_channelbag_for_slot(action, slot)
        n_frames = len(positions)
        coords = np.empty((n_frames, 2), dtype=np.float32)
        coords[:, 0] = np.arange(first, first + n_frames, dtype=np.float32)
        linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
        interpolation = np.full(n_frames, linear, dtype=np.int32)

        for axis in range(3):
            curve = channels.fcurves.new("location", index=axis)
            coords[:, 1] = positions[:, axis]
            curve.keyframe_points.add(n_frames)
            curve.keyframe_points.foreach_set("co", coords.ravel())
            curve.keyframe_points.foreach_set("interpolation", interpolation)
            curve.update()

        # Blender quaternion channel order is (w, x, y, z); solver pose rot is (x, y, z, w).
        blender_quat_cols = (3, 0, 1, 2)
        for ch_idx, src_col in enumerate(blender_quat_cols):
            curve = channels.fcurves.new("rotation_quaternion", index=ch_idx)
            coords[:, 1] = quats[:, src_col]
            curve.keyframe_points.add(n_frames)
            curve.keyframe_points.foreach_set("co", coords.ravel())
            curve.keyframe_points.foreach_set("interpolation", interpolation)
            curve.update()

        anim = obj.animation_data_create()
        anim.action, anim.action_slot = action, slot
        collection.objects.link(obj)
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if action is not None:
            bpy.data.actions.remove(action)
        bpy.data.meshes.remove(mesh)
        raise


class LiquidBake:
    """Own a synchronous GPU session plus a provisional cache until publishing its output."""

    def __init__(self, context, cfg) -> None:
        scene = context.scene
        if not bpy.data.is_saved:
            raise ValueError(f"Save the blend file before baking {FLUID_BACKEND_NAME} liquid")

        has_source = cfg.source is not None
        inflow_objs: list[bpy.types.Object] = []
        if cfg.inflow is not None:
            if cfg.inflow.type != "MESH" or scene.objects.get(cfg.inflow.name) != cfg.inflow or _is_generated_liquid_object(cfg.inflow):
                raise ValueError("Choose a mesh in this scene as the inflow emitter")
            inflow_objs.append(cfg.inflow)
        if getattr(cfg, "inflow_collection", None) is not None:
            for ob in cfg.inflow_collection.all_objects:
                if ob.type == "MESH" and ob not in inflow_objs and ob != cfg.source and not _is_generated_liquid_object(ob):
                    if scene.objects.get(ob.name) == ob:
                        inflow_objs.append(ob)
        has_inflow = len(inflow_objs) > 0
        if not has_source and not has_inflow:
            raise ValueError("Choose a liquid source mesh or an inflow emitter")
        if has_source and (cfg.source.type != "MESH" or scene.objects.get(cfg.source.name) != cfg.source):
            raise ValueError("Choose a mesh in this scene as the liquid source")
        if cfg.domain is None or scene.objects.get(cfg.domain.name) != cfg.domain:
            raise ValueError("Choose a liquid domain in this scene")

        self.scene = scene
        self.collection = context.collection or scene.collection
        self.source_name = cfg.source.name if has_source else inflow_objs[0].name
        self.first = scene.frame_start
        self.last = scene.frame_end
        self.frames = self.last - self.first + 1
        if self.frames < 1:
            raise ValueError("Liquid bake requires at least one scene frame")
        self.spacing = cfg.spacing

        # Validate rigid bodies (single picker: Sphere Empty OR Closed Mesh; plus optional collection)
        raw_body_objs: list[bpy.types.Object] = []
        if cfg.sphere is not None:
            sp = cfg.sphere
            if scene.objects.get(sp.name) != sp or _is_generated_liquid_object(sp):
                raise ValueError("Choose a sphere Empty or closed mesh in this scene as the liquid body")
            if sp.type == "EMPTY" and sp.empty_display_type == "SPHERE":
                raw_body_objs.append(sp)
            elif sp.type == "MESH":
                raw_body_objs.append(sp)
            else:
                raise ValueError("Choose a sphere Empty or closed mesh in this scene as the liquid body")

        if getattr(cfg, "rigid_collection", None) is not None:
            for ob in cfg.rigid_collection.all_objects:
                if ob in raw_body_objs or _is_generated_liquid_object(ob) or ob in (cfg.source, cfg.inflow, cfg.outflow) or ob in inflow_objs:
                    continue
                if scene.objects.get(ob.name) != ob:
                    continue
                if (ob.type == "EMPTY" and ob.empty_display_type == "SPHERE") or ob.type == "MESH":
                    raw_body_objs.append(ob)
        if len(raw_body_objs) > FLUID_MAX_BODIES:
            raise ValueError(f"At most {FLUID_MAX_BODIES} rigid bodies are supported per liquid bake")

        # Validate static obstacle objects (single mesh and/or collection)
        excluded_ids = {cfg.source, cfg.domain, cfg.inflow, cfg.outflow, *inflow_objs, *raw_body_objs}
        obstacle_objs: list[bpy.types.Object] = []
        if getattr(cfg, "obstacle", None) is not None:
            ob = cfg.obstacle
            if ob.type != "MESH" or scene.objects.get(ob.name) != ob or ob in excluded_ids or _is_generated_liquid_object(ob):
                raise ValueError("Choose a static mesh in this scene as the liquid obstacle")
            obstacle_objs.append(ob)
        if getattr(cfg, "obstacle_collection", None) is not None:
            for ob in cfg.obstacle_collection.all_objects:
                if ob.type == "MESH" and ob not in excluded_ids and ob not in obstacle_objs and not _is_generated_liquid_object(ob):
                    if scene.objects.get(ob.name) == ob:
                        obstacle_objs.append(ob)

        # Validate outflow objects (single Mesh/Empty and/or collection)
        outflow_objs: list[bpy.types.Object] = []
        if getattr(cfg, "outflow", None) is not None:
            ob = cfg.outflow
            if scene.objects.get(ob.name) != ob or ob.type not in ("MESH", "EMPTY") or _is_generated_liquid_object(ob):
                raise ValueError("Choose a Mesh or Empty in this scene as the liquid outflow")
            outflow_objs.append(ob)
        if getattr(cfg, "outflow_collection", None) is not None:
            for ob in cfg.outflow_collection.all_objects:
                if ob.type in ("MESH", "EMPTY") and ob not in outflow_objs and not _is_generated_liquid_object(ob):
                    if scene.objects.get(ob.name) == ob:
                        outflow_objs.append(ob)
        if len(outflow_objs) > FLUID_MAX_OUTFLOWS:
            raise ValueError(f"At most {FLUID_MAX_OUTFLOWS} outflow drains are supported")

        self.body_records: list[_BakeBodyRecord] = []
        saved_frame, saved_subframe = scene.frame_current, scene.frame_subframe
        try:
            scene.frame_set(self.first)
            depsgraph = context.evaluated_depsgraph_get()
            self.lower, size = domain_bounds(cfg.domain, depsgraph)
            if has_source:
                self.initial = sample_liquid_volume(cfg.source, depsgraph, self.lower, size, self.spacing)
            else:
                self.initial = np.empty((0, 3), dtype=np.float32)

            # Collect static obstacle triangle soup
            obs_verts_list: list[np.ndarray] = []
            obs_tris_list: list[np.ndarray] = []
            v_off = 0
            for ob in obstacle_objs:
                ov, ot = _evaluated_triangles_domain_local(ob, depsgraph, self.lower)
                if len(ot) > 0:
                    if len(self.initial) > 0:
                        self.initial = _carve_static_obstacle(self.initial, ov, ot, 0.42 * self.spacing)
                    obs_verts_list.append(ov)
                    obs_tris_list.append(ot + v_off)
                    v_off += len(ov)
            obs_verts = np.concatenate(obs_verts_list, axis=0) if obs_verts_list else None
            obs_tris = np.concatenate(obs_tris_list, axis=0) if obs_tris_list else None

            # Collect 6-DOF rigid bodies and carve submerged initial water
            body_friction = float(getattr(cfg, "body_friction", 0.08))
            for ob in raw_body_objs:
                if ob.type == "EMPTY":
                    sp_desc = _sphere_input(ob, depsgraph, self.lower, self.spacing, cfg.sphere_density, body_friction)
                    if len(self.initial) > 0:
                        offset = self.initial - np.asarray(sp_desc.center, dtype=np.float32)
                        edge = sp_desc.radius + FLUID_SPHERE_CLEARANCE * self.spacing
                        self.initial = self.initial[np.einsum("ij,ij->i", offset, offset) >= edge * edge]
                    self.body_records.append(
                        _BakeBodyRecord(ob, f"{ob.name} - XPBD Baked", False, sp_desc.radius, sp_desc)
                    )
                else:
                    mesh_desc = _mesh_body_input(ob, depsgraph, self.lower, cfg.sphere_density, body_friction)
                    if len(self.initial) > 0:
                        self.initial = _carve_mesh_body(
                            self.initial, mesh_desc, FLUID_SPHERE_CLEARANCE * self.spacing
                        )
                    self.body_records.append(
                        _BakeBodyRecord(ob, f"{ob.name} - XPBD Baked", True, 0.0, mesh_desc)
                    )

            if has_source and not has_inflow and len(self.initial) == 0:
                raise ValueError("The liquid sphere leaves no room for liquid particles in the source")

            # Collect inflow emitter nozzle samples & outflow boxes
            emit_samples: list[FluidEmitterSample] = []
            jet_speed = 0.0
            inflow_end = self.last
            if has_inflow:
                cfg_end = int(getattr(cfg, "inflow_end_frame", 0))
                default_end = self.last if cfg_end <= 0 else min(self.last, max(self.first, cfg_end))
                default_vel = tuple(getattr(cfg, "inflow_velocity", (0.0, 0.0, -2.0)))
                default_local = bool(getattr(cfg, "inflow_local_space", True))
                inflow_end = self.first
                for em_ob in inflow_objs:
                    ob_vel = tuple(float(x) for x in em_ob.get("gpuxpbd_inflow_velocity", default_vel))
                    ob_local = bool(em_ob.get("gpuxpbd_inflow_local_space", default_local))
                    ob_start = max(self.first, int(em_ob.get("gpuxpbd_inflow_start", self.first)))
                    raw_end = int(em_ob.get("gpuxpbd_inflow_end", default_end))
                    ob_end = self.last if raw_end <= 0 else min(self.last, max(ob_start, raw_end))
                    inflow_end = max(inflow_end, ob_end)
                    sub_samples, sub_speed = sample_inflow_emitter(
                        em_ob,
                        depsgraph,
                        self.lower,
                        size,
                        self.spacing,
                        ob_vel,
                        ob_local,
                        ob_start,
                        ob_end,
                    )
                    emit_samples.extend(sub_samples)
                    jet_speed = max(jet_speed, sub_speed)

            outflow_boxes = [
                extract_outflow_box(ob, depsgraph, self.lower, self.first, self.last)
                for ob in outflow_objs
            ]
            gravity = tuple(scene.gravity) if scene.use_gravity else (0.0, 0.0, 0.0)
        finally:
            scene.frame_set(saved_frame, subframe=saved_subframe)

        fps_dt = scene.render.fps_base / scene.render.fps
        self.dynamic_topology = bool(emit_samples or outflow_boxes)
        max_cap = min(FLUID_MAX_PARTICLES, int(getattr(cfg, "max_particles", 120_000)))
        if emit_samples:
            active_emit_frames = max(1, inflow_end - self.first + 1)
            layers_per_frame = max(0.5, (jet_speed * fps_dt) / self.spacing)
            est_emitted = int(math.ceil(len(emit_samples) * layers_per_frame * active_emit_frames * 1.15))
            self.capacity = min(max_cap, max(len(self.initial) + est_emitted, len(self.initial) + len(emit_samples) * 4))
            if self.capacity < max(1, len(self.initial)):
                raise ValueError("Increase Max Particles to fit the initial liquid source and emitter")
        else:
            self.capacity = len(self.initial)

        frame_bytes = self.capacity * 12
        if 32 + frame_bytes * self.frames > _MAX_CACHE_BYTES:
            raise ValueError("Liquid cache would exceed 2 GiB; shorten the frame range or increase particle spacing")

        params = FluidParams(
            self.spacing,
            fps_dt,
            (0.0, 0.0, 0.0),
            size[:],
            gravity,
            cfg.initial_velocity[:],
            cfg.compliance,
            cfg.viscosity,
            cfg.substeps,
            cfg.iterations,
            vorticity=float(getattr(cfg, "vorticity", 0.15)),
            surface_tension=float(getattr(cfg, "surface_tension", 0.08)),
            obstacle_friction=float(getattr(cfg, "obstacle_friction", 0.12)),
            obstacle_margin=float(getattr(cfg, "obstacle_margin", 0.0)),
        )

        # Build frame-0 particle buffer (active initial particles + inactive parked slots)
        self.frame0_buffer = np.empty((self.capacity, 3), dtype=np.float32)
        self.frame0_buffer[:, 0] = 0.0
        self.frame0_buffer[:, 1] = 0.0
        self.frame0_buffer[:, 2] = np.float32(FLUID_INACTIVE_Z * self.spacing)
        if len(self.initial) > 0:
            self.frame0_buffer[: len(self.initial)] = self.initial
        self.output = np.empty_like(self.frame0_buffer)

        blend = Path(bpy.data.filepath)
        directory = blend.parent / f"blendcache_{blend.stem}_gpuxpbd_liquid"
        directory.mkdir(exist_ok=True)
        self.path = None
        self.writer = None
        self.solver = None
        self.published = False
        self.done = 0
        self.body_positions: np.ndarray | None = None
        self.body_quats: np.ndarray | None = None

        try:
            self.solver = GpuFluidSolver(
                self.initial,
                params,
                capacity=self.capacity,
                obstacle_verts=obs_verts,
                obstacle_tris=obs_tris,
                bodies=[rec.descriptor for rec in self.body_records],
                emitters=emit_samples,
                outflows=outflow_boxes,
            )
            if self.body_records:
                n_b = len(self.body_records)
                self.body_positions = np.empty((n_b, self.frames, 3), dtype=np.float32)
                self.body_quats = np.empty((n_b, self.frames, 4), dtype=np.float32)
                for b_idx, (pos0, rot0) in enumerate(self.solver.initial_body_poses):
                    self.body_positions[b_idx, 0] = pos0
                    self.body_quats[b_idx, 0] = rot0

            fd, path = tempfile.mkstemp(prefix="liquid-", suffix=".pc2", dir=directory)
            self.path = Path(path)
            os.close(fd)
            self.writer = Pc2StreamWriter(self.path, self.capacity, self.first)
            self._seeded_frame0 = bool(len(self.initial) == 0 and emit_samples)
            if self._seeded_frame0:
                # Seed frame 0 directly through one solver step so pure-inflow bakes start emitting immediately.
                self.writer.append_frame(self.solver.step(self.output, frame_index=self.first))
                if self.body_records and self.body_positions is not None and self.body_quats is not None:
                    for b_idx, (pos_f, rot_f) in enumerate(self.solver.body_poses):
                        self.body_positions[b_idx, 0] = pos_f
                        self.body_quats[b_idx, 0] = rot_f
            else:
                self.writer.append_frame(self.frame0_buffer)
            self.done = 1
        except Exception:
            self.close()
            raise

    @property
    def particle_summary_count(self) -> int:
        if self.solver is not None:
            return max(len(self.initial), self.solver.active_count)
        return len(self.initial)

    def step(self) -> None:
        if self.done < self.frames:
            cur_frame = (self.first + self.done) if self._seeded_frame0 else (self.first + self.done - 1)
            self.writer.append_frame(self.solver.step(self.output, frame_index=cur_frame))
            if self.body_records and self.body_positions is not None and self.body_quats is not None:
                for b_idx, (pos_f, rot_f) in enumerate(self.solver.body_poses):
                    self.body_positions[b_idx, self.done] = pos_f
                    self.body_quats[b_idx, self.done] = rot_f
            self.done += 1

    def publish(self):
        if self.done != self.frames or self.published:
            raise RuntimeError("Liquid cache is not ready to publish")
        self.writer.close()
        name = f"{self.source_name} - XPBD Liquid"
        mesh = bpy.data.meshes.new(name)
        obj = None
        published_children: list[bpy.types.Object] = []
        saved_frame, saved_subframe = self.scene.frame_current, self.scene.frame_subframe
        try:
            mesh.vertices.add(self.capacity)
            mesh.vertices.foreach_set("co", self.frame0_buffer.ravel())
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            obj["gpuxpbd_liquid_result"] = True
            obj.location = self.lower
            cache = ensure_mesh_cache_modifier(obj, self.path, self.first)
            cache.filepath = bpy.path.relpath(str(self.path))
            cache.interpolation = "NONE" if self.dynamic_topology else "LINEAR"

            mod = obj.modifiers.new(DISPLAY_MODIFIER, "NODES")
            mod.node_group = _display_group()
            for sock_name, multiplier in (
                ("Particle Radius", 0.36),
                ("Surface Radius", 1.05),
                ("Liquid Voxel Size", 0.58),
            ):
                slot = liquid_display_input(mod, sock_name)
                if slot is not None:
                    slot.value = self.spacing * multiplier
            self.collection.objects.link(obj)

            if self.body_records and self.body_positions is not None and self.body_quats is not None:
                self.scene.frame_set(self.first)
                depsgraph = bpy.context.evaluated_depsgraph_get()
                for b_idx, rec in enumerate(self.body_records):
                    child = _publish_rigid_body(
                        self.collection,
                        obj,
                        rec,
                        depsgraph,
                        self.lower,
                        self.first,
                        self.body_positions[b_idx],
                        self.body_quats[b_idx],
                    )
                    published_children.append(child)
        except Exception:
            for child in published_children:
                child_mesh = child.data
                bpy.data.objects.remove(child, do_unlink=True)
                if child_mesh is not None:
                    bpy.data.meshes.remove(child_mesh)
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
            raise
        finally:
            self.scene.frame_set(saved_frame, subframe=saved_subframe)
        self.published = True
        return obj

    def close(self) -> None:
        if self.solver is not None:
            self.solver.close()
            self.solver = None
        try:
            if self.writer is not None:
                writer, self.writer = self.writer, None
                writer.close()
        finally:
            if not self.published and self.path is not None:
                self.path.unlink(missing_ok=True)
                self.path = None
