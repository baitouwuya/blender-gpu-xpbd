# SPDX-License-Identifier: GPL-2.0-or-later
"""Pure Blender fluid volume/inflow/outflow sampling and OpenVDB surface display for Unified XPBD v1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

DISPLAY_MODIFIER = "XPBD Liquid Display"
_DISPLAY_TAG = "gpuxpbd_liquid_display_version"
_MAX_SAMPLE_CELLS = 2_000_000
FLUID_INACTIVE_Z = -16.0
FLUID_MAX_CELLS = 4_194_304
FLUID_MAX_PARTICLES = 5_000_000


@dataclass(frozen=True)
class FluidEmitterSample:
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    frame_start: int
    frame_end: int


@dataclass(frozen=True)
class FluidOutflow:
    center: tuple[float, float, float]
    inv_basis: tuple[float, ...]
    frame_start: int
    frame_end: int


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


def fluid_obstacle_keep_mask(
    points: np.ndarray, vertices: np.ndarray, triangles: np.ndarray, clearance: float,
) -> np.ndarray:
    """Carve the clearance band and the interiors of closed collider components."""
    keep = np.ones(len(points), dtype=bool)
    if len(points) == 0 or len(triangles) == 0:
        return keep
    lo = vertices.min(axis=0) - clearance
    hi = vertices.max(axis=0) + clearance
    candidates = np.flatnonzero(np.all((points >= lo) & (points <= hi), axis=1))
    if candidates.size == 0:
        return keep

    # Use the same evaluated triangle connectivity as the shared BVH. An open
    # component must not disable the inside test for a separate closed solid.
    bm = bmesh.new()
    closed_components = []
    try:
        verts = [bm.verts.new(tuple(float(x) for x in v)) for v in vertices]
        for tri in triangles:
            i, j, k = (int(x) for x in tri)
            if i == j or j == k or k == i:
                continue
            try:
                bm.faces.new((verts[i], verts[j], verts[k]))
            except ValueError:
                continue  # BMesh already contains this face.
        remaining = set(bm.faces)
        while remaining:
            stack = [remaining.pop()]
            component = []
            closed = True
            while stack:
                face = stack.pop()
                component.append(face)
                for edge in face.edges:
                    if not edge.is_manifold:
                        closed = False
                    for neighbor in edge.link_faces:
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            stack.append(neighbor)
            if closed:
                closed_components.append(component)
        bm.verts.index_update()
        closed_trees = []
        for component in closed_components:
            faces = np.asarray([tuple(v.index for v in f.verts) for f in component])
            indices, remapped = np.unique(faces.ravel(), return_inverse=True)
            component_verts = vertices[indices]
            closed_trees.append((
                BVHTree.FromPolygons(component_verts.tolist(), remapped.reshape((-1, 3)).tolist(), all_triangles=True),
                component_verts.min(axis=0), component_verts.max(axis=0),
            ))
        surface = BVHTree.FromBMesh(bm) if bm.faces else None
    finally:
        bm.free()

    if surface is not None:
        for i in candidates:
            hit, _, _, _ = surface.find_nearest(Vector(points[i]), clearance)
            if hit is not None:
                keep[i] = False
    for bvh, cmin, cmax in closed_trees:
        indices = candidates[keep[candidates]]
        pts = points[indices]
        indices = indices[np.all((pts >= cmin) & (pts <= cmax), axis=1)]
        for i in indices:
            x, y, z = (float(v) for v in points[i])
            # A slight Y/Z offset avoids casting exactly along triangulation seams.
            hits = _ray_crossings(bvh, x, float(cmax[0]) + 1.0, y + 1.3e-4, z + 1.7e-4)
            if len(hits) % 2:
                keep[i] = False
    return keep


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
        basis = np.asarray(xform.to_3x3(), dtype=np.float32)
        trans = np.asarray(xform.translation, dtype=np.float32)
        verts_local = verts @ basis.T + trans
        if not np.all(np.isfinite(verts_local)):
            raise ValueError(f"Object '{obj.name}' has non-finite evaluated coordinates")
        return np.ascontiguousarray(verts_local), tris
    finally:
        ob.to_mesh_clear()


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
