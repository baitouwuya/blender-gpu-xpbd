# SPDX-License-Identifier: GPL-2.0-or-later
"""Deterministic Blender-side extraction helpers for Unified XPBD Phase 3.

The soft-body fallback deliberately uses a regular Kuhn decomposition of an
inside/outside voxelization.  It is conservative and deterministic; it does
not use a centroid fan, which would create overlapping or inverted tets on
concave meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence

import numpy as np
from mathutils import Matrix, Quaternion, Vector


@dataclass
class SoftBodyMeshData:
    positions_world: np.ndarray
    velocities_world: np.ndarray
    inverse_masses: np.ndarray
    tet_indices: np.ndarray
    surface_triangles: np.ndarray
    pin_weights: np.ndarray
    source_vertex_to_sim: np.ndarray
    source_vertex_positions_world: np.ndarray


@dataclass
class CosseratInitialState:
    orientations_xyzw: np.ndarray
    rest_darboux_xyz: np.ndarray
    segment_count: int


def _mesh_world_arrays(obj, depsgraph) -> tuple[np.ndarray, np.ndarray]:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        raw_v = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        raw_t = np.empty(len(mesh.loop_triangles) * 3, dtype=np.uint32)
        mesh.vertices.foreach_get("co", raw_v)
        mesh.loop_triangles.foreach_get("vertices", raw_t)
        local = raw_v.reshape((-1, 3))
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float32)
        world = np.empty_like(local)
        world[:, 0] = local[:, 0] * matrix[0, 0] + local[:, 1] * matrix[0, 1] + local[:, 2] * matrix[0, 2] + matrix[0, 3]
        world[:, 1] = local[:, 0] * matrix[1, 0] + local[:, 1] * matrix[1, 1] + local[:, 2] * matrix[1, 2] + matrix[1, 3]
        world[:, 2] = local[:, 0] * matrix[2, 0] + local[:, 1] * matrix[2, 1] + local[:, 2] * matrix[2, 2] + matrix[2, 3]
        return world, raw_t.reshape((-1, 3)).astype(np.uint32, copy=False)
    finally:
        evaluated.to_mesh_clear()


def _read_pin_weights(obj, count: int, group_name: str) -> np.ndarray:
    weights = np.zeros(count, dtype=np.float32)
    if not group_name or obj.vertex_groups.get(group_name) is None:
        return weights
    group = obj.vertex_groups[group_name]
    for vertex in obj.data.vertices:
        if vertex.index >= count:
            continue
        try:
            weights[vertex.index] = float(group.weight(vertex.index))
        except RuntimeError:
            pass
    return np.clip(weights, 0.0, 1.0)


def _validate_closed_surface(triangles: np.ndarray) -> None:
    edge_counts: dict[tuple[int, int], int] = {}
    for tri in triangles.tolist():
        a, b, c = (int(x) for x in tri)
        if len({a, b, c}) != 3:
            raise ValueError("Soft-body source mesh contains a degenerate surface triangle")
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    bad = [edge for edge, count in edge_counts.items() if count != 2]
    if bad:
        raise ValueError("Soft-body fallback tetrahedralization requires a closed manifold mesh")


def _validated_tets(positions: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tets = np.asarray(tets, dtype=np.uint32).reshape((-1, 4)).copy()
    if tets.size == 0:
        raise ValueError("Soft body requires at least one tetrahedron")
    if int(tets.max()) >= positions.shape[0]:
        raise ValueError("Soft-body tetrahedron index is outside the vertex buffer")
    if np.any((tets[:, 0] == tets[:, 1]) | (tets[:, 0] == tets[:, 2]) | (tets[:, 0] == tets[:, 3]) |
              (tets[:, 1] == tets[:, 2]) | (tets[:, 1] == tets[:, 3]) | (tets[:, 2] == tets[:, 3])):
        raise ValueError("Soft-body tetrahedron contains duplicate vertices")
    p0 = positions[tets[:, 0]]
    p1 = positions[tets[:, 1]]
    p2 = positions[tets[:, 2]]
    p3 = positions[tets[:, 3]]
    signed6 = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
    scale = max(1.0, float(np.max(np.ptp(positions, axis=0))))
    eps = np.float32(1e-10 * scale * scale * scale)
    if np.any(np.abs(signed6) <= eps):
        raise ValueError("Soft-body tetrahedron is degenerate")
    negative = signed6 < 0.0
    tets[negative, 2], tets[negative, 3] = tets[negative, 3].copy(), tets[negative, 2].copy()
    volumes = np.abs(signed6) / 6.0
    return tets, volumes.astype(np.float32)


def _boundary_triangles(tets: np.ndarray) -> np.ndarray:
    faces: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for a, b, c, d in tets.tolist():
        oriented = ((a, c, b), (a, b, d), (a, d, c), (b, c, d))
        for face in oriented:
            key = tuple(sorted(int(x) for x in face))
            counts[key] = counts.get(key, 0) + 1
            faces.setdefault(key, tuple(int(x) for x in face))
    if any(count != 1 for count in counts.values()):
        return np.asarray([faces[k] for k, count in counts.items() if count == 1], dtype=np.uint32)
    return np.asarray(list(faces.values()), dtype=np.uint32)


def _point_inside_closed_mesh(point: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> bool:
    # Moller-Trumbore ray test along +X.  The deterministic half-open rules
    # avoid double counting when a ray passes exactly through a shared edge.
    origin = point.astype(np.float64, copy=False)
    direction = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    hits = 0
    eps = 1e-10
    for tri in triangles:
        a, b, c = vertices[tri].astype(np.float64, copy=False)
        edge1 = b - a
        edge2 = c - a
        h = np.cross(direction, edge2)
        det = float(np.dot(edge1, h))
        if abs(det) <= eps:
            continue
        inv_det = 1.0 / det
        s = origin - a
        u = float(np.dot(s, h) * inv_det)
        if u < -eps or u > 1.0 + eps:
            continue
        q = np.cross(s, edge1)
        v = float(np.dot(direction, q) * inv_det)
        if v < -eps or u + v > 1.0 + eps:
            continue
        t = float(np.dot(edge2, q) * inv_det)
        if t > eps:
            hits += 1
    return (hits & 1) == 1


def _voxel_kuhn_tetrahedralize(vertices: np.ndarray, triangles: np.ndarray, resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _validate_closed_surface(triangles)
    resolution = max(2, min(int(resolution), 64))
    bounds_min = vertices.min(axis=0).astype(np.float64)
    bounds_max = vertices.max(axis=0).astype(np.float64)
    extent = np.maximum(bounds_max - bounds_min, 1e-6)
    cell = float(np.max(extent) / resolution)
    dims = np.maximum(1, np.ceil(extent / cell).astype(np.int32))
    origin = bounds_min
    node_ids: dict[tuple[int, int, int], int] = {}
    nodes: list[np.ndarray] = []
    tets: list[tuple[int, int, int, int]] = []
    local = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))
    # Parity-alternating 5-tet Kuhn splits so adjacent voxel cells share identical
    # face diagonals (100% conforming tetrahedral mesh with zero crossing faces).
    split_even = ((0, 1, 2, 3), (1, 4, 2, 7), (1, 2, 3, 7), (2, 3, 6, 7), (1, 3, 5, 7))
    split_odd = ((0, 1, 4, 5), (0, 2, 4, 6), (0, 3, 5, 6), (4, 5, 6, 7), (0, 4, 5, 6))
    for iz in range(int(dims[2])):
        for iy in range(int(dims[1])):
            for ix in range(int(dims[0])):
                center = origin + cell * np.asarray((ix + 0.5, iy + 0.5, iz + 0.5), dtype=np.float64)
                if not _point_inside_closed_mesh(center, vertices, triangles):
                    continue
                ids = []
                for dx, dy, dz in local:
                    key = (ix + dx, iy + dy, iz + dz)
                    idx = node_ids.get(key)
                    if idx is None:
                        idx = len(nodes)
                        node_ids[key] = idx
                        nodes.append(origin + cell * np.asarray(key, dtype=np.float64))
                    ids.append(idx)
                split = split_odd if ((ix + iy + iz) & 1) else split_even
                for a, b, c, d in split:
                    tets.append((ids[a], ids[b], ids[c], ids[d]))
    if not tets:
        raise ValueError("Soft-body voxelization found no interior cells; source must be closed and volumetric")
    pos = np.asarray(nodes, dtype=np.float32)
    tet, _ = _validated_tets(pos, np.asarray(tets, dtype=np.uint32))
    surface = _boundary_triangles(tet)
    source_to_sim = np.argmin(((vertices[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2), axis=1).astype(np.uint32)
    return pos, tet, surface, source_to_sim


def extract_soft_body_data(obj, depsgraph, *, pin_group_name: str = "", tet_resolution: int = 8) -> SoftBodyMeshData:
    positions, source_triangles = _mesh_world_arrays(obj, depsgraph)
    if positions.shape[0] < 4:
        raise ValueError(f"Soft-body mesh '{obj.name}' has fewer than four vertices")

    raw_tets = obj.get("xpbd_tet_indices")
    direct = raw_tets is not None
    if raw_tets is not None:
        flat = np.asarray(list(raw_tets), dtype=np.int64).reshape(-1)
        if flat.size == 0 or flat.size % 4:
            raise ValueError("xpbd_tet_indices must contain exactly 4*tet_count integers")
        tets, _ = _validated_tets(positions, flat.astype(np.uint32))
        boundary = _boundary_triangles(tets)
        surface = boundary
        source_to_sim = np.arange(positions.shape[0], dtype=np.uint32)
    elif positions.shape[0] == 4 and source_triangles.shape[0] == 4:
        tets, _ = _validated_tets(positions, np.asarray([[0, 1, 2, 3]], dtype=np.uint32))
        surface = _boundary_triangles(tets)
        source_to_sim = np.arange(4, dtype=np.uint32)
    else:
        positions, tets, surface, source_to_sim = _voxel_kuhn_tetrahedralize(
            positions, source_triangles, tet_resolution
        )

    source_pins = _read_pin_weights(obj, int(source_to_sim.shape[0]), pin_group_name)
    if direct:
        pin_weights = source_pins.astype(np.float32, copy=False)
    else:
        pin_weights = source_pins[source_to_sim].astype(np.float32, copy=False)
    inverse_masses = np.ones(positions.shape[0], dtype=np.float32)
    custom_inv = obj.get("xpbd_inverse_masses")
    if custom_inv is not None:
        values = np.asarray(list(custom_inv), dtype=np.float32).reshape(-1)
        if values.size != positions.shape[0]:
            raise ValueError("xpbd_inverse_masses length must match the simulation vertex count")
        inverse_masses[:] = values
    inverse_masses[pin_weights >= 0.999] = 0.0
    return SoftBodyMeshData(
        positions_world=np.ascontiguousarray(positions, dtype=np.float32),
        velocities_world=np.zeros_like(positions, dtype=np.float32),
        inverse_masses=np.ascontiguousarray(inverse_masses, dtype=np.float32),
        tet_indices=np.ascontiguousarray(tets, dtype=np.uint32),
        surface_triangles=np.ascontiguousarray(surface, dtype=np.uint32),
        pin_weights=np.ascontiguousarray(pin_weights, dtype=np.float32),
        source_vertex_to_sim=np.ascontiguousarray(source_to_sim, dtype=np.uint32),
        source_vertex_positions_world=np.ascontiguousarray(
            _mesh_world_arrays(obj, depsgraph)[0] if direct else positions[source_to_sim], dtype=np.float32
        ),
    )


def _frame_quaternion(tangent: np.ndarray, previous: Optional[Quaternion]) -> Quaternion:
    z = Vector((float(tangent[0]), float(tangent[1]), float(tangent[2])))
    z.normalize()
    reference = Vector((0.0, 0.0, 1.0)) if abs(z.z) < 0.9 else Vector((0.0, 1.0, 0.0))
    x = reference - z * reference.dot(z)
    x.normalize()
    y = z.cross(x)
    y.normalize()
    matrix = Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))
    q = matrix.to_quaternion()
    if previous is not None and q.dot(previous) < 0.0:
        q = Quaternion((-q.w, -q.x, -q.y, -q.z))
    return q


def compute_cosserat_initial_state(points: np.ndarray, strand_offsets: Sequence[int]) -> CosseratInitialState:
    points = np.asarray(points, dtype=np.float32).reshape((-1, 3))
    offsets = np.asarray(strand_offsets, dtype=np.uint32).reshape(-1)
    if offsets.size < 2 or int(offsets[0]) != 0 or int(offsets[-1]) > points.shape[0]:
        raise ValueError("Hair strand offsets are invalid")
    orientations: list[float] = []
    segment_quats: list[Quaternion] = []
    segment_lengths: list[float] = []
    for strand in range(offsets.size - 1):
        begin, end = int(offsets[strand]), int(offsets[strand + 1])
        if end - begin < 2:
            continue
        previous: Optional[Quaternion] = None
        for index in range(begin, end - 1):
            delta = points[index + 1] - points[index]
            length = float(np.linalg.norm(delta))
            if length <= 1e-8:
                raise ValueError("Hair strand contains a zero-length segment")
            q = _frame_quaternion(delta / length, previous)
            segment_quats.append(q)
            segment_lengths.append(length)
            orientations.extend((q.x, q.y, q.z, q.w))
            previous = q
    rest = np.zeros((len(segment_quats), 3), dtype=np.float32)
    cursor = 0
    for strand in range(offsets.size - 1):
        count = max(0, int(offsets[strand + 1]) - int(offsets[strand]) - 1)
        for local in range(max(0, count - 1)):
            q0 = segment_quats[cursor + local]
            q1 = segment_quats[cursor + local + 1]
            rel = q0.inverted() @ q1
            rel.normalize()
            if rel.w < 0.0:
                rel = Quaternion((-rel.w, -rel.x, -rel.y, -rel.z))
            angle = 2.0 * math.atan2(math.sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z), max(1e-8, rel.w))
            axis = Vector((rel.x, rel.y, rel.z))
            if axis.length > 1e-8:
                axis.normalize()
                rest[cursor + local] = np.asarray((axis.x, axis.y, axis.z), dtype=np.float32) * np.float32(angle / max(segment_lengths[cursor + local], 1e-8))
        cursor += count
    return CosseratInitialState(
        orientations_xyzw=np.asarray(orientations, dtype=np.float32).reshape((-1, 4)),
        rest_darboux_xyz=rest,
        segment_count=len(segment_quats),
    )


__all__ = [
    "CosseratInitialState",
    "SoftBodyMeshData",
    "compute_cosserat_initial_state",
    "extract_soft_body_data",
]
