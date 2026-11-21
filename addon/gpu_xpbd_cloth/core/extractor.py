# SPDX-License-Identifier: GPL-2.0-or-later
"""
Fast zero-loop NumPy mesh, sewing-edge, single-pass vertex-group batch, and
animated-collider extraction for Blender 5.3 evaluated dependency graphs.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import bpy
import numpy as np

from .hair_guides import (
    LOCK_ATTRIBUTES,
    HairGuideBinding,
    build_hair_guide_binding,
    downsample_point_attr_to_guides,
    sample_guide_local_from_curves_points,
)
from .pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME, POST_CLOTH_MODIFIER_TYPES


class HairGuideTopologyError(ValueError):
    """The evaluated groom no longer matches the guide binding."""


def is_rna_alive(rna_obj: object) -> bool:
    """Safely verifies that a Blender StructRNA object has not been invalidated by Undo or file reload."""
    if rna_obj is None:
        return False
    try:
        _ = rna_obj.as_pointer()  # type: ignore[attr-defined]
        return True
    except (ReferenceError, AttributeError, TypeError):
        return False


def transform_points(
    points: np.ndarray,
    matrix_4x4,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Applies a Blender 4x4 Matrix to an (N, 3) float32 array in vectorized C speed (zero-alloc when `out` given)."""
    m = np.asarray(matrix_4x4, dtype=np.float32)
    rot_t = np.ascontiguousarray(m[:3, :3].T, dtype=np.float32)
    trans = m[:3, 3]
    if (
        out is not None
        and out.shape == points.shape
        and out.dtype == np.float32
        and out.flags.c_contiguous
        and not np.shares_memory(points, out)
    ):
        np.matmul(points, rot_t, out=out)
        out += trans
        return out
    res = np.empty(points.shape, dtype=np.float32)
    np.matmul(points, rot_t, out=res)
    res += trans
    return res


def world_to_local_points(
    world_points: np.ndarray,
    matrix_world,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    inv_m = matrix_world.inverted_safe()
    return transform_points(world_points, inv_m, out=out)


def find_unparented_armature_target(obj: bpy.types.Object) -> Optional[bpy.types.Object]:
    """
    Detect if `obj` has an active ARMATURE modifier while `obj.parent` is None.
    In Blender, object-level animation on an Armature (e.g. a 360-degree turntable on
    `armature.rotation_euler`) does NOT rigidly rotate an unparented mesh (`M_arm @ I @ M_arm^-1 == I`),
    leaving collar/bodice pins frozen in world space while parented body colliders spin.
    """
    if obj.parent is not None:
        return None
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.show_viewport and getattr(mod, "object", None) is not None:
            return mod.object
    return None


@contextmanager
def suspend_post_cloth_state(
    obj: bpy.types.Object,
    mute_armature: bool = False,
    auto_parent_armature: bool = False,
) -> Iterator[Optional[bpy.types.Object]]:
    """Temporarily disables post-cloth modifiers, live drape shapekey, and optionally binds unparented Armature."""
    from ..geonodes import (
        NATIVE_BLENDER_HAIR_GROUP_NAMES,
        _get_mod_socket_val,
        ensure_curves_cache_modifier,
        find_gn_cloth_binding,
        is_hair_cache_bridge_tree,
        set_curves_cache_active,
    )

    saved_mods: List[Tuple[str, bool, bool]] = []
    saved_curves_cache_active: Optional[bool] = None

    if obj.type == "CURVES":
        cfg_c = getattr(obj, "gpuxpbd", None)
        if find_gn_cloth_binding(obj) is None and cfg_c is not None and cfg_c.role == "HAIR":
            existing_cm = obj.modifiers.get(CACHE_MODIFIER_NAME)
            if (
                existing_cm is not None
                and existing_cm.type == "NODES"
                and is_hair_cache_bridge_tree(getattr(existing_cm, "node_group", None))
            ):
                saved_curves_cache_active = bool(
                    _get_mod_socket_val(existing_cm, existing_cm.node_group, "_Cache Active", False)
                )
            ensure_curves_cache_modifier(
                obj,
                active=False,
                deform_on_surface=bool(getattr(cfg_c, "hair_deform_on_surface", True)),
            )
        for mod in obj.modifiers:
            ng_m = getattr(mod, "node_group", None) if mod.type == "NODES" else None
            if is_hair_cache_bridge_tree(ng_m):
                continue
            should_mute_c = ng_m is not None and ng_m.name in NATIVE_BLENDER_HAIR_GROUP_NAMES
            if should_mute_c and (mod.show_viewport or mod.show_render):
                saved_mods.append((mod.name, mod.show_viewport, mod.show_render))
                mod.show_viewport = False
                mod.show_render = False
    else:
        for mod in obj.modifiers:
            should_mute = (
                mod.name == CACHE_MODIFIER_NAME
                or mod.type in POST_CLOTH_MODIFIER_TYPES
                or mod.type in ("CLOTH", "COLLISION")
                or (mute_armature and mod.type == "ARMATURE")
            )
            if should_mute and (mod.show_viewport or mod.show_render):
                saved_mods.append((mod.name, mod.show_viewport, mod.show_render))
                mod.show_viewport = False
                mod.show_render = False

    saved_sk_mute: Optional[bool] = None
    me = obj.data
    if isinstance(me, bpy.types.Mesh) and me.shape_keys and me.shape_keys.key_blocks:
        kb = me.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
        if kb is not None and not kb.mute:
            saved_sk_mute = kb.mute
            kb.mute = True

    temp_arm: Optional[bpy.types.Object] = None
    saved_mw = None
    saved_mpi = None
    if auto_parent_armature and not mute_armature and obj.type == "MESH":
        temp_arm = find_unparented_armature_target(obj)
        if temp_arm is not None:
            bpy.context.view_layer.update()
            saved_mw = obj.matrix_world.copy()
            saved_mpi = obj.matrix_parent_inverse.copy()
            obj.parent = temp_arm
            obj.parent_type = "OBJECT"
            obj.matrix_parent_inverse = temp_arm.matrix_world.inverted_safe()
            bpy.context.view_layer.update()

    try:
        yield temp_arm
    finally:
        if is_rna_alive(obj):
            if temp_arm is not None:
                try:
                    obj.parent = None
                    if saved_mpi is not None:
                        obj.matrix_parent_inverse = saved_mpi
                    if saved_mw is not None:
                        obj.matrix_world = saved_mw
                except ReferenceError:
                    pass
            if saved_curves_cache_active:
                try:
                    set_curves_cache_active(obj, True)
                except ReferenceError:
                    pass
            if saved_sk_mute is not None:
                try:
                    me_cur = obj.data
                    if isinstance(me_cur, bpy.types.Mesh) and me_cur.shape_keys and me_cur.shape_keys.key_blocks:
                        kb_cur = me_cur.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
                        if kb_cur is not None:
                            kb_cur.mute = saved_sk_mute
                except ReferenceError:
                    pass
            for mod_name, sv, sr in saved_mods:
                try:
                    mod_cur = obj.modifiers.get(mod_name)
                    if mod_cur is not None:
                        mod_cur.show_viewport = sv
                        mod_cur.show_render = sr
                except ReferenceError:
                    pass


@dataclass
class ClothMeshData:
    rest_world_pos: np.ndarray       # (V, 3) float32
    base_local_pos: np.ndarray       # (V, 3) float32
    triangles: np.ndarray            # (T, 3) int32
    sewing_edges: np.ndarray         # (S, 2) int32
    pin_weights: np.ndarray          # (V,) float32
    has_pre_deformers: bool
    stretch_comp_mult: Optional[np.ndarray] = None  # (V,) float32
    bend_comp_mult: Optional[np.ndarray] = None     # (V,) float32
    thickness_mult: Optional[np.ndarray] = None     # (V,) float32
    friction_mult: Optional[np.ndarray] = None      # (V,) float32
    shrink_mult: Optional[np.ndarray] = None        # (V,) float32
    mass_mult: Optional[np.ndarray] = None          # (V,) float32
    missing_vertex_groups: List[Tuple[str, str]] = field(default_factory=list)
    is_gn_cloth: bool = False
    is_hair_curves: bool = False
    guide_binding: Optional[HairGuideBinding] = None
    gn_raw_stretch: Optional[np.ndarray] = None
    gn_raw_bend: Optional[np.ndarray] = None
    gn_raw_friction: Optional[np.ndarray] = None
    gn_raw_radius: Optional[np.ndarray] = None
    gn_raw_mass: Optional[np.ndarray] = None
    gn_raw_shrink: Optional[np.ndarray] = None

    @property
    def sample_point_count(self) -> int:
        return self.guide_binding.num_render_points if self.guide_binding is not None else self.base_local_pos.shape[0]


def extract_vertex_groups_batch(
    obj: bpy.types.Object,
    num_verts: int,
    specs: List[Tuple[str, str, bool]],
) -> Tuple[Dict[str, Optional[np.ndarray]], List[Tuple[str, str]]]:
    """
    Extracts multiple vertex groups in a SINGLE pass over `obj.data.vertices`.
    Each spec is `(slot_label, group_name, invert)`.
    Safety guarantees:
      1. Empty `group_name` -> returns `None` (never inverted to 1.0).
      2. Non-empty `group_name` missing from `obj.vertex_groups` -> recorded in `missing`
         and returns `None` (never silently inverted to 1.0!).
    """
    results: Dict[str, Optional[np.ndarray]] = {}
    missing: List[Tuple[str, str]] = []
    idx_to_targets: Dict[int, List[np.ndarray]] = {}
    invert_targets: List[Tuple[str, np.ndarray]] = []

    for label, raw_name, invert in specs:
        gname = raw_name.strip() if raw_name else ""
        if not gname:
            results[label] = None
            continue
        vg = obj.vertex_groups.get(gname)
        if vg is None:
            missing.append((label, gname))
            results[label] = None
            continue
        arr = np.zeros(num_verts, dtype=np.float32)
        results[label] = arr
        idx_to_targets.setdefault(vg.index, []).append(arr)
        if invert:
            invert_targets.append((label, arr))

    if idx_to_targets:
        verts_seq = obj.data.vertices
        if len(idx_to_targets) == 1:
            target_idx, target_arrs = next(iter(idx_to_targets.items()))
            t0 = target_arrs[0]
            for vi in range(num_verts):
                for g in verts_seq[vi].groups:
                    if g.group == target_idx:
                        t0[vi] = g.weight
                        break
            for extra in target_arrs[1:]:
                extra[:] = t0
        else:
            for vi in range(num_verts):
                for g in verts_seq[vi].groups:
                    arrs = idx_to_targets.get(g.group)
                    if arrs is not None:
                        w = g.weight
                        for a in arrs:
                            a[vi] = w

        for arrs in idx_to_targets.values():
            for a in arrs:
                np.clip(a, 0.0, 1.0, out=a)

        for label, arr in invert_targets:
            results[label] = (1.0 - arr).astype(np.float32)

    return results, missing


def extract_vertex_group_weights(
    obj: bpy.types.Object,
    num_verts: int,
    group_name: str,
    invert: bool = False,
) -> Optional[np.ndarray]:
    """Single-group convenience wrapper with safe missing-group handling."""
    res, _ = extract_vertex_groups_batch(obj, num_verts, [("Group", group_name, invert)])
    return res["Group"]


def _read_point_float_attr(geo_data, attr_name: str, num_verts: int) -> Optional[np.ndarray]:
    attr = geo_data.attributes.get(attr_name)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT" or len(attr.data) != num_verts:
        return None
    out = np.empty(num_verts, dtype=np.float32)
    attr.data.foreach_get("value", out)
    return out


def _read_hair_locks(curves: bpy.types.Curves) -> Optional[np.ndarray]:
    labels = []
    for name in LOCK_ATTRIBUTES:
        attr = curves.attributes.get(name)
        if attr is not None and attr.domain == "CURVE" and attr.data_type == "INT":
            values = np.empty(len(curves.curves), dtype=np.int32)
            attr.data.foreach_get("value", values)
            labels.append(values)
    return np.column_stack(labels) if labels else None


def _curves_has_dynamic_pre_deformers(obj: bpy.types.Object, up_to_mod, deform_on_surface: bool) -> bool:
    """Use the rigid update only when the modifier stack has no local time dependency."""
    if obj.animation_data is not None or obj.data.animation_data is not None:
        return True  # Includes keyed modifier inputs and drivers on the groom datablock.

    def static_world(target):
        while target is not None:
            if target.animation_data is not None or len(target.constraints) or (target.parent and target.parent_type != "OBJECT"):
                return False
            target = target.parent
        return True

    def static_reference(target, relative):
        data = target.data
        if data is not None and (data.animation_data is not None or getattr(data, "shape_keys", None) is not None):
            return False
        if any(mod.show_viewport for mod in target.modifiers):
            return False
        co_parented = relative and obj.parent == target and obj.parent_type == "OBJECT" and not len(obj.constraints)
        return co_parented or (static_world(target) and (not relative or static_world(obj)))

    surface = obj.data.surface
    dynamic_surface = surface is not None and not static_reference(surface, relative=True)
    if deform_on_surface and dynamic_surface:
        return True

    visited = set()

    def dynamic_tree(tree):
        if tree in visited:
            return False
        visited.add(tree)
        if tree.animation_data is not None:
            return True
        for node in tree.nodes:
            if node.mute:
                continue
            kind = node.bl_idname
            if kind in {
                "GeometryNodeInputSceneTime", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput",
                "GeometryNodeBake", "GeometryNodeCollectionInfo", "GeometryNodeInputActiveCamera",
                "GeometryNodeImageInfo", "GeometryNodeImageTexture",
            } or kind.startswith("GeometryNodeImport"):
                return True
            if kind == "GeometryNodeObjectInfo":
                sock = node.inputs["Object"]
                if sock.is_linked or (sock.default_value is not None and not static_reference(sock.default_value, node.transform_space == "RELATIVE")):
                    return True
            if kind == "GeometryNodeDeformCurvesOnSurface" and dynamic_surface:
                return True
            if node.type == "GROUP" and node.node_tree is not None and dynamic_tree(node.node_tree):
                return True
        return False

    for mod in obj.modifiers:
        if mod == up_to_mod:
            break
        if mod.show_viewport and (mod.type != "NODES" or (mod.node_group is not None and dynamic_tree(mod.node_group))):
            return True
    return False


def _build_hair_strand_profile(
    offsets: np.ndarray,
    num_verts: int,
    root_pin_points: int,
    root_stiffness: float,
    shape_retention: float,
    tip_taper: float,
    user_pins: Optional[np.ndarray] = None,
    base_bend_mult: Optional[np.ndarray] = None,
    base_mass_mult: Optional[np.ndarray] = None,
    base_thick_mult: Optional[np.ndarray] = None,
    seg_tris: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Vectorized zero-loop 1D hair strand segment & per-point physical profile builder."""
    lengths = np.maximum(offsets[1:] - offsets[:-1], 0)
    num_curves = int(lengths.shape[0])
    if num_curves == 0 or int(np.sum(lengths)) != num_verts:
        raise ValueError("Invalid Curves offset table.")

    curve_id = np.repeat(np.arange(num_curves, dtype=np.int32), lengths)
    k_along = np.arange(num_verts, dtype=np.int32) - offsets[:-1][curve_id]
    l_per_pt = lengths[curve_id]
    s_param = k_along.astype(np.float32) / np.maximum(l_per_pt - 1, 1).astype(np.float32)

    if seg_tris is None:
        same_curve = curve_id[:-1] == curve_id[1:]
        u_idx = np.nonzero(same_curve)[0].astype(np.int32)
        seg_tris = np.ascontiguousarray(np.stack([u_idx, u_idx + 1, u_idx + 1], axis=1), dtype=np.int32)

    if seg_tris.shape[0] == 0:
        raise ValueError("Hair Curves evaluated to 0 strand segments (curves require >= 2 control points).")

    r_pins = max(1, int(root_pin_points))
    r_stiff = float(np.clip(root_stiffness, 0.0, 1.0))
    sh_ret = float(np.clip(shape_retention, 0.0, 1.0))
    taper = float(np.clip(tip_taper, 0.0, 0.95))

    pin_w = np.zeros(num_verts, dtype=np.float32)
    if user_pins is not None and user_pins.shape == (num_verts,):
        np.clip(user_pins, 0.0, 1.0, out=pin_w)

    if sh_ret > 1e-4:
        w_shape = (0.35 * (sh_ret ** 1.85)) * (1.0 - 0.45 * s_param)
        np.maximum(pin_w, np.minimum(w_shape, 0.98).astype(np.float32), out=pin_w)

    if r_stiff > 1e-4:
        w_r1 = float(min(0.94, 0.94 * (r_stiff ** 1.8)))
        mask_r1 = (k_along == r_pins) & (l_per_pt > r_pins)
        pin_w[mask_r1] = np.maximum(pin_w[mask_r1], w_r1)
        if r_stiff > 0.25:
            w_r2 = float(min(0.65, 0.28 * (r_stiff ** 2.6)))
            mask_r2 = (k_along == (r_pins + 1)) & (l_per_pt > (r_pins + 2))
            pin_w[mask_r2] = np.maximum(pin_w[mask_r2], w_r2)

    kin_mask = (k_along < r_pins) | (l_per_pt <= 1)
    pin_w[kin_mask] = 1.0

    bend_mult = base_bend_mult
    if r_stiff > 1e-3:
        root_falloff = np.maximum(0.0, 1.0 - s_param / 0.35)
        boost = 1.0 + 12.0 * (r_stiff ** 2.0) * (root_falloff * root_falloff)
        h_bmult = (1.0 / boost).astype(np.float32)
        bend_mult = np.ascontiguousarray(bend_mult * h_bmult, dtype=np.float32) if bend_mult is not None else h_bmult

    mass_mult = base_mass_mult
    thick_mult = base_thick_mult
    if taper > 1e-4:
        # The endpoint already has half a segment's line mass. Apply taper
        # only to its radius, leaving the artist's mass field independent.
        t_arr = np.maximum(0.05, 1.0 - taper * s_param).astype(np.float32)
        thick_mult = (
            np.ascontiguousarray(thick_mult * t_arr, dtype=np.float32) if thick_mult is not None else t_arr.copy()
        )

    return seg_tris, pin_w, bend_mult, mass_mult, thick_mult


def _cap_guide_radii(
    rest: np.ndarray,
    segments: np.ndarray,
    points_per_guide: int,
    base_radius: float,
    multipliers: Optional[np.ndarray],
    pin_weights: np.ndarray,
) -> np.ndarray:
    """Fit proxy capsules to their actual rest centerline clearance."""
    authored = (np.ones(len(rest), dtype=np.float32) if multipliers is None
                else np.clip(multipliers, 0.05, 10.0))
    radii = authored * np.float32(max(1e-4, base_radius))
    u, v = segments[:, :2].T
    starts, ends = rest[u], rest[v]
    edge = ends - starts
    length_sq = np.einsum('ij,ij->i', edge, edge)
    valid = length_sq >= 1e-16  # Coincident rod edges are not collision primitives.
    u, v, starts, ends, edge, length_sq = (x[valid] for x in (u, v, starts, ends, edge, length_sq))
    if len(u) < 2:
        return authored
    pad = np.maximum(radii[u], radii[v])[:, None]
    lo, hi = np.minimum(starts, ends) - pad, np.maximum(starts, ends) + pad
    axis = int(np.argmax(np.ptp(starts, axis=0)))
    order = np.argsort(lo[:, axis], kind='stable')
    stop = np.searchsorted(lo[order, axis], hi[order, axis], side='right')
    other_axes = [i for i in range(3) if i != axis]
    mobile = pin_weights < 0.999
    moving_edge = mobile[u] | mobile[v]
    guide = u // points_per_guide
    scale = np.ones(len(u), dtype=np.float32)

    def dot(x, y):
        return np.einsum('ij,ij->i', x, y)

    # Sweep padded bounds in bounded batches, then solve for the closest
    # points on the segments, including the four boundary minima.
    for first in range(0, len(u), 32):
        rows = np.arange(first, min(first + 32, len(u)))
        counts = np.maximum(0, stop[rows] - rows - 1)
        if not np.any(counts):
            continue
        i = order[np.repeat(rows, counts)]
        offsets = rows + 1 - (counts.cumsum() - counts)
        j = order[np.arange(counts.sum()) + np.repeat(offsets, counts)]
        keep = (guide[i] != guide[j]) & (moving_edge[i] | moving_edge[j])
        for ax in other_axes:
            keep &= (lo[i, ax] <= hi[j, ax]) & (lo[j, ax] <= hi[i, ax])
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        ei, ej = edge[i], edge[j]
        d = starts[i] - starts[j]
        a, b, c = length_sq[i], dot(ei, ej), length_sq[j]
        f, g = dot(ei, d), dot(ej, d)
        cross = np.cross(ei, ej)
        det = dot(cross, cross)
        nonparallel = det > 1e-8 * a * c
        denom = np.where(nonparallel, det, 1.0)
        s, t = (b * g - c * f) / denom, (a * g - b * f) / denom
        interior = nonparallel & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        s, t = np.where(interior, s, 0.0), np.where(interior, t, 0.0)
        delta = d + s[:, None] * ei - t[:, None] * ej
        best = np.where(interior, dot(delta, delta), np.inf)
        for sc, tc in ((0.0, np.clip(g / c, 0.0, 1.0)), (1.0, np.clip((g + b) / c, 0.0, 1.0)),
                       (np.clip(-f / a, 0.0, 1.0), 0.0), (np.clip((b - f) / a, 0.0, 1.0), 1.0)):
            delta = d + np.asarray(sc, np.float32)[..., None] * ei - np.asarray(tc, np.float32)[..., None] * ej
            dist = dot(delta, delta)
            closer = dist < best
            s, t = np.where(closer, sc, s), np.where(closer, tc, t)
            best = np.minimum(best, dist)
        ri = radii[u[i]] * (1.0 - s) + radii[v[i]] * s
        rj = radii[u[j]] * (1.0 - t) + radii[v[j]] * t
        active = (((s < 1.0) & mobile[u[i]]) | ((s > 0.0) & mobile[v[i]]) |
                  ((t < 1.0) & mobile[u[j]]) | ((t > 0.0) & mobile[v[j]]))
        overlap = active & (best < (ri + rj) ** 2)
        reduction = np.sqrt(best[overlap]) / (ri[overlap] + rj[overlap])
        np.minimum.at(scale, i[overlap], reduction)
        np.minimum.at(scale, j[overlap], reduction)

    limit = np.ones_like(authored)
    np.minimum.at(limit, u, scale)
    np.minimum.at(limit, v, scale)
    # Intersecting centerlines cannot have positive clearance. Retain at
    # least half the authored radius so those locks still interact in motion.
    return np.maximum(np.float32(0.05), authored * np.maximum(np.float32(0.5), limit))


def extract_cloth_topology(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    pin_group_name: str = "",
    invert_pin: bool = False,
    enable_sewing: bool = True,
) -> ClothMeshData:
    from ..geonodes import (
        ATTR_BEND,
        ATTR_FRICTION,
        ATTR_MASS,
        ATTR_PIN,
        ATTR_RADIUS,
        ATTR_SHRINK,
        ATTR_STRETCH,
        ensure_curves_cache_modifier,
        find_gn_cloth_binding,
        has_active_gn_collider,
        is_internal_carrier,
        resolve_gn_cloth_settings,
        suspend_gn_post_cloth_for_sample,
    )
    _ = has_active_gn_collider, is_internal_carrier

    if obj.type == "CURVES" and isinstance(obj.data, bpy.types.Curves):
        from ..geonodes import (
            GN_SCHEMA_VERSION,
            NG_HAIR_DYNAMICS,
            _get_mod_socket_val,
            ensure_gpu_hair_dynamics_group,
        )

        gn_binding = find_gn_cloth_binding(obj)
        cfg = obj.gpuxpbd
        if gn_binding is not None:
            if gn_binding.cloth_group.name == NG_HAIR_DYNAMICS and gn_binding.cloth_group.get("gpuxpbd_schema") != GN_SCHEMA_VERSION:
                ensure_gpu_hair_dynamics_group()
            scope = suspend_gn_post_cloth_for_sample(gn_binding)
            use_proxy, max_guides, guide_points = gn_binding.hair_guide_options()
            before_mod = gn_binding.modifier
            deform_surf = bool(gn_binding.get_value("Deform on Surface", True))
        else:
            scope = nullcontext()
            use_proxy = cfg.role == "HAIR" and cfg.hair_use_guide_proxy
            max_guides, guide_points = cfg.hair_max_guide_curves, cfg.hair_guide_points
            before_mod = ensure_curves_cache_modifier(obj, active=False)
            deform_surf = bool(_get_mod_socket_val(before_mod, before_mod.node_group, "_Deform on Surface", False))

        with scope:
            ev_obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            ev_curves = ev_obj.data
            if not isinstance(ev_curves, bpy.types.Curves):
                raise ValueError(f"Curves '{obj.name}' did not evaluate to Curves.")
            num_verts, num_curves = len(ev_curves.points), len(ev_curves.curves)
            if not num_verts or not num_curves:
                raise ValueError(f"Curves '{obj.name}' evaluated to 0 points or curves.")
            base_local = np.empty((num_verts, 3), dtype=np.float32)
            ev_curves.points.foreach_get("position", base_local.ravel())
            offsets = np.empty(num_curves + 1, dtype=np.int32)
            ev_curves.curve_offset_data.foreach_get("value", offsets)
            mw = ev_obj.matrix_world.copy()
            proxy = use_proxy and num_curves > max_guides
            locks = _read_hair_locks(ev_curves) if proxy else None

            missing_groups = []
            raw = (None,) * 6
            if gn_binding is not None:
                user_pin = _read_point_float_attr(ev_curves, ATTR_PIN, num_verts)
                if gn_binding.is_top_level_modifier:
                    bound_attr = gn_binding.get_attribute_binding("Pin Group")
                    if bound_attr is not None:
                        pname = bound_attr.strip()
                        if not pname or (pname not in obj.data.attributes and pname not in ev_curves.attributes):
                            user_pin = None
                            if pname:
                                missing_groups.append(("Pin", pname))
                raw = tuple(_read_point_float_attr(ev_curves, name, num_verts) for name in (
                    ATTR_STRETCH, ATTR_BEND, ATTR_FRICTION, ATTR_RADIUS, ATTR_MASS, ATTR_SHRINK,
                ))
            else:
                user_pin = None
                if pname := pin_group_name.strip():
                    user_pin = _read_point_float_attr(ev_curves, pname, num_verts)
                    if user_pin is None:
                        missing_groups.append(("Pin", pname))
                    elif invert_pin:
                        user_pin = 1.0 - user_pin

        gb = None
        if proxy:
            gb = build_hair_guide_binding(base_local, offsets, mw, max_guides, guide_points, locks)
            mapping = (gb.src_i0, gb.src_i1, gb.src_alpha)
            user_pin = downsample_point_attr_to_guides(user_pin, *mapping)
            raw = tuple(downsample_point_attr_to_guides(field, *mapping) for field in raw)
            base_local, eval_world = gb.guide_base_local, gb.guide_rest_world
            num_verts = gb.num_guides * gb.guide_points
            offsets = np.arange(0, num_verts + gb.guide_points, gb.guide_points, dtype=np.int32)
        else:
            eval_world = transform_points(base_local, mw)

        rs = resolve_gn_cloth_settings(gn_binding, *raw) if gn_binding is not None else None
        profile = rs if rs is not None else cfg
        seg_tris, pin_weights, b_mult, m_mult, t_mult = _build_hair_strand_profile(
            offsets=offsets,
            num_verts=num_verts,
            root_pin_points=profile.hair_root_pin_points,
            root_stiffness=profile.hair_root_stiffness,
            shape_retention=profile.hair_shape_retention,
            tip_taper=profile.hair_tip_taper,
            user_pins=user_pin,
            base_bend_mult=rs.bend_comp_mult if rs is not None else None,
            base_mass_mult=rs.mass_mult if rs is not None else None,
            base_thick_mult=rs.thickness_mult if rs is not None else None,
            seg_tris=gb.guide_seg_tris if gb is not None else None,
        )
        if gb is not None and gb.num_guides > 1 and profile.enable_self_collision:
            t_mult = _cap_guide_radii(eval_world, seg_tris, gb.guide_points, profile.cloth_thickness, t_mult, pin_weights)
        return ClothMeshData(
            rest_world_pos=eval_world,
            base_local_pos=base_local,
            triangles=seg_tris,
            sewing_edges=np.empty((0, 2), dtype=np.int32),
            pin_weights=pin_weights,
            has_pre_deformers=(
                (gn_binding is not None and not gn_binding.is_top_level_modifier)
                or _curves_has_dynamic_pre_deformers(obj, before_mod, deform_surf)
            ),
            stretch_comp_mult=rs.stretch_comp_mult if rs is not None else None,
            bend_comp_mult=b_mult,
            thickness_mult=t_mult,
            friction_mult=rs.friction_mult if rs is not None else None,
            shrink_mult=rs.shrink_mult if rs is not None else None,
            mass_mult=m_mult,
            missing_vertex_groups=missing_groups,
            is_gn_cloth=gn_binding is not None,
            is_hair_curves=True,
            guide_binding=gb,
            gn_raw_stretch=raw[0],
            gn_raw_bend=raw[1],
            gn_raw_friction=raw[2],
            gn_raw_radius=raw[3],
            gn_raw_mass=raw[4],
            gn_raw_shrink=raw[5],
        )

    if obj.type != "MESH" or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"Object '{obj.name}' is neither a Mesh nor a Curves object.")

    gn_binding = find_gn_cloth_binding(obj)
    if gn_binding is not None:
        with suspend_gn_post_cloth_for_sample(gn_binding):
            dg_gn = bpy.context.evaluated_depsgraph_get()
            ev_obj = obj.evaluated_get(dg_gn)
            ev_mesh = ev_obj.to_mesh()
            try:
                num_verts = len(ev_mesh.vertices)
                if num_verts == 0:
                    raise ValueError(f"Geometry Nodes cloth '{obj.name}' evaluated to 0 vertices.")

                base_local = np.empty(num_verts * 3, dtype=np.float32)
                ev_mesh.vertices.foreach_get("co", base_local)
                base_local = base_local.reshape((num_verts, 3))
                eval_world = transform_points(base_local, ev_obj.matrix_world)

                ev_mesh.calc_loop_triangles()
                num_tris = len(ev_mesh.loop_triangles)
                if num_tris == 0:
                    raise ValueError(f"Geometry Nodes cloth '{obj.name}' has 0 triangles.")
                tris = np.empty(num_tris * 3, dtype=np.int32)
                ev_mesh.loop_triangles.foreach_get("vertices", tris)
                tris = tris.reshape((num_tris, 3))

                gn_sew_enabled = bool(gn_binding.get_value("Sewing Springs", True))
                if gn_sew_enabled and len(ev_mesh.edges) > 0:
                    num_edges = len(ev_mesh.edges)
                    loose_flags = np.empty(num_edges, dtype=bool)
                    ev_mesh.edges.foreach_get("is_loose", loose_flags)
                    if np.any(loose_flags):
                        all_edges = np.empty(num_edges * 2, dtype=np.int32)
                        ev_mesh.edges.foreach_get("vertices", all_edges)
                        sew_edges = np.ascontiguousarray(all_edges.reshape((num_edges, 2))[loose_flags], dtype=np.int32)
                    else:
                        sew_edges = np.empty((0, 2), dtype=np.int32)
                else:
                    sew_edges = np.empty((0, 2), dtype=np.int32)

                pin_arr = _read_point_float_attr(ev_mesh, ATTR_PIN, num_verts)
                pin_weights = (
                    np.clip(pin_arr, 0.0, 1.0).astype(np.float32)
                    if pin_arr is not None
                    else np.zeros(num_verts, dtype=np.float32)
                )

                missing_groups: List[Tuple[str, str]] = []
                if gn_binding.is_top_level_modifier:
                    bound_attr = gn_binding.get_attribute_binding("Pin Group")
                    if bound_attr is not None:
                        pname = bound_attr.strip()
                        if not pname:
                            pin_weights.fill(0.0)
                        elif pname not in obj.vertex_groups and pname not in obj.data.attributes:
                            missing_groups.append(("Pin", pname))
                            pin_weights.fill(0.0)

                raw_stretch = _read_point_float_attr(ev_mesh, ATTR_STRETCH, num_verts)
                raw_bend = _read_point_float_attr(ev_mesh, ATTR_BEND, num_verts)
                raw_fric = _read_point_float_attr(ev_mesh, ATTR_FRICTION, num_verts)
                raw_rad = _read_point_float_attr(ev_mesh, ATTR_RADIUS, num_verts)
                raw_mass = _read_point_float_attr(ev_mesh, ATTR_MASS, num_verts)
                raw_shrink = _read_point_float_attr(ev_mesh, ATTR_SHRINK, num_verts)
            finally:
                ev_obj.to_mesh_clear()

        rs = resolve_gn_cloth_settings(
            gn_binding,
            field_stretch=raw_stretch,
            field_bend=raw_bend,
            field_friction=raw_fric,
            field_radius=raw_rad,
            field_mass=raw_mass,
            field_shrink=raw_shrink,
        )
        mods = list(obj.modifiers)
        gn_idx = mods.index(gn_binding.modifier)
        has_deformers = (
            (not gn_binding.is_top_level_modifier)
            or any(m.show_viewport and m.type not in ("CLOTH", "COLLISION") for m in mods[:gn_idx])
            or bool(obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 1)
        )

        return ClothMeshData(
            rest_world_pos=eval_world,
            base_local_pos=base_local,
            triangles=tris,
            sewing_edges=sew_edges,
            pin_weights=pin_weights,
            has_pre_deformers=has_deformers,
            stretch_comp_mult=rs.stretch_comp_mult,
            bend_comp_mult=rs.bend_comp_mult,
            thickness_mult=rs.thickness_mult,
            friction_mult=rs.friction_mult,
            shrink_mult=rs.shrink_mult,
            mass_mult=rs.mass_mult,
            missing_vertex_groups=missing_groups,
            is_gn_cloth=True,
            gn_raw_stretch=raw_stretch,
            gn_raw_bend=raw_bend,
            gn_raw_friction=raw_fric,
            gn_raw_radius=raw_rad,
            gn_raw_mass=raw_mass,
            gn_raw_shrink=raw_shrink,
        )

    base_mesh: bpy.types.Mesh = obj.data
    num_verts = len(base_mesh.vertices)
    if num_verts == 0:
        raise ValueError(f"Mesh '{obj.name}' has 0 vertices.")

    base_local = np.empty(num_verts * 3, dtype=np.float32)
    base_mesh.vertices.foreach_get("co", base_local)
    base_local = base_local.reshape((num_verts, 3))

    base_mesh.calc_loop_triangles()
    num_tris = len(base_mesh.loop_triangles)
    if num_tris == 0:
        raise ValueError(f"Mesh '{obj.name}' has 0 triangles (only loose verts/edges).")

    tris = np.empty(num_tris * 3, dtype=np.int32)
    base_mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape((num_tris, 3))

    if enable_sewing and len(base_mesh.edges) > 0:
        num_edges = len(base_mesh.edges)
        loose_flags = np.empty(num_edges, dtype=bool)
        base_mesh.edges.foreach_get("is_loose", loose_flags)
        if np.any(loose_flags):
            all_edges = np.empty(num_edges * 2, dtype=np.int32)
            base_mesh.edges.foreach_get("vertices", all_edges)
            sew_edges = np.ascontiguousarray(all_edges.reshape((num_edges, 2))[loose_flags], dtype=np.int32)
        else:
            sew_edges = np.empty((0, 2), dtype=np.int32)
    else:
        sew_edges = np.empty((0, 2), dtype=np.int32)

    cfg = getattr(obj, "gpuxpbd", None)
    specs: List[Tuple[str, str, bool]] = [("Pin", pin_group_name, invert_pin)]
    if cfg is not None:
        specs.extend([
            ("Stretch", cfg.stretch_stiffness_group, cfg.invert_stretch_stiffness),
            ("Bend", cfg.bend_stiffness_group, cfg.invert_bend_stiffness),
            ("Thickness", cfg.thickness_group, cfg.invert_thickness),
            ("Friction", cfg.friction_group, cfg.invert_friction),
            ("Shrink", cfg.shrink_group, cfg.invert_shrink),
            ("Mass", cfg.mass_group, cfg.invert_mass),
        ])

    vg_maps, missing_groups = extract_vertex_groups_batch(obj, num_verts, specs)
    pin_w_opt = vg_maps.get("Pin")
    pin_weights = pin_w_opt if pin_w_opt is not None else np.zeros(num_verts, dtype=np.float32)

    stretch_comp_mult: Optional[np.ndarray] = None
    bend_comp_mult: Optional[np.ndarray] = None
    thickness_mult: Optional[np.ndarray] = None
    friction_mult: Optional[np.ndarray] = None
    shrink_mult: Optional[np.ndarray] = None
    mass_mult: Optional[np.ndarray] = None

    if cfg is not None:
        w_st = vg_maps.get("Stretch")
        if w_st is not None:
            s_scale = max(1e-4, float(cfg.stretch_stiffness_scale))
            stretch_comp_mult = np.power(s_scale, -w_st).astype(np.float32)

        w_bd = vg_maps.get("Bend")
        if w_bd is not None:
            b_scale = max(1e-4, float(cfg.bend_stiffness_scale))
            bend_comp_mult = np.power(b_scale, -w_bd).astype(np.float32)

        w_th = vg_maps.get("Thickness")
        if w_th is not None:
            t_scale = max(0.05, float(cfg.thickness_scale))
            thickness_mult = ((1.0 - w_th) + w_th * t_scale).astype(np.float32)

        w_fr = vg_maps.get("Friction")
        if w_fr is not None:
            f_scale = max(0.0, float(cfg.friction_scale))
            friction_mult = ((1.0 - w_fr) + w_fr * f_scale).astype(np.float32)

        w_sh = vg_maps.get("Shrink")
        if w_sh is not None:
            sh_scale = float(np.clip(float(cfg.shrink_scale), 0.1, 2.5))
            shrink_mult = ((1.0 - w_sh) + w_sh * sh_scale).astype(np.float32)

        w_ms = vg_maps.get("Mass")
        if w_ms is not None:
            m_scale = float(np.clip(float(cfg.mass_scale), 0.05, 20.0))
            mass_mult = ((1.0 - w_ms) + w_ms * m_scale).astype(np.float32)

    has_deformers = any(
        m.show_viewport
        and m.name != CACHE_MODIFIER_NAME
        and m.type not in POST_CLOTH_MODIFIER_TYPES
        and m.type not in ("CLOTH", "COLLISION")
        for m in obj.modifiers
    ) or bool(base_mesh.shape_keys and len(base_mesh.shape_keys.key_blocks) > 1)

    if has_deformers:
        eval_world = sample_cloth_skinned_world_positions(obj, depsgraph, base_local, True)
    else:
        eval_world = transform_points(base_local, obj.matrix_world)

    return ClothMeshData(
        rest_world_pos=eval_world,
        base_local_pos=base_local,
        triangles=tris,
        sewing_edges=sew_edges,
        pin_weights=pin_weights,
        has_pre_deformers=has_deformers,
        stretch_comp_mult=stretch_comp_mult,
        bend_comp_mult=bend_comp_mult,
        thickness_mult=thickness_mult,
        friction_mult=friction_mult,
        shrink_mult=shrink_mult,
        mass_mult=mass_mult,
        missing_vertex_groups=missing_groups,
    )


def sample_cloth_skinned_world_positions_ex(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    base_local_pos: np.ndarray,
    has_pre_deformers: bool,
    out: Optional[np.ndarray] = None,
    scratch_1d: Optional[np.ndarray] = None,
    ignore_gn_carrier: bool = False,
    last_mw: Optional[np.ndarray] = None,
    guide_binding: Optional[HairGuideBinding] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Evaluates pre-cloth world positions and returns `(positions, moved)`.
    When `not has_pre_deformers` and `matrix_world` matches `last_mw`, skips `np.matmul` completely.
    """
    if not has_pre_deformers:
        ev_mw = obj.evaluated_get(depsgraph).matrix_world
        cur_mw = np.asarray(ev_mw, dtype=np.float32)
        if (
            out is not None
            and out.shape == base_local_pos.shape
            and last_mw is not None
            and last_mw.shape == (4, 4)
            and np.array_equal(cur_mw, last_mw)
        ):
            return out, False
        if last_mw is not None and last_mw.shape == (4, 4):
            last_mw[:] = cur_mw
        return transform_points(base_local_pos, cur_mw, out=out), True

    if not ignore_gn_carrier:
        from ..geonodes import (
            _get_mod_socket_val,
            find_gn_cloth_binding,
            is_hair_cache_bridge_tree,
            set_curves_cache_active,
            suspend_gn_post_cloth_for_sample,
        )

        gn_binding = find_gn_cloth_binding(obj)
        if gn_binding is not None:
            with suspend_gn_post_cloth_for_sample(gn_binding):
                dg_gn = bpy.context.evaluated_depsgraph_get()
                return sample_cloth_skinned_world_positions_ex(
                    obj,
                    dg_gn,
                    base_local_pos,
                    True,
                    out=out,
                    scratch_1d=scratch_1d,
                    ignore_gn_carrier=True,
                    last_mw=None,
                    guide_binding=guide_binding,
                )
        if obj.type == "CURVES":
            cm = obj.modifiers.get(CACHE_MODIFIER_NAME)
            if cm is not None and cm.type == "NODES" and is_hair_cache_bridge_tree(getattr(cm, "node_group", None)):
                was_active = bool(_get_mod_socket_val(cm, cm.node_group, "_Cache Active", False))
                if was_active:
                    set_curves_cache_active(obj, False)
                    try:
                        dg_c = bpy.context.evaluated_depsgraph_get()
                        return sample_cloth_skinned_world_positions_ex(
                            obj,
                            dg_c,
                            base_local_pos,
                            True,
                            out=out,
                            scratch_1d=scratch_1d,
                            ignore_gn_carrier=True,
                            last_mw=None,
                            guide_binding=guide_binding,
                        )
                    finally:
                        set_curves_cache_active(obj, True)

    ev_obj = obj.evaluated_get(depsgraph)
    if obj.type == "CURVES":
        ev_curves = ev_obj.data
        expected = base_local_pos.shape[0]
        if guide_binding is not None:
            expected = guide_binding.num_render_points
            if not isinstance(ev_curves, bpy.types.Curves) or len(ev_curves.points) != expected or len(ev_curves.curves) != guide_binding.num_render_curves:
                raise HairGuideTopologyError(f"Guide Proxy topology changed on '{obj.name}'; reset or rebake the groom.")
            offsets = np.empty_like(guide_binding.render_curve_offsets)
            ev_curves.curve_offset_data.foreach_get("value", offsets)
            if not np.array_equal(offsets, guide_binding.render_curve_offsets):
                raise HairGuideTopologyError(f"Guide Proxy curve offsets changed on '{obj.name}'; reset or rebake the groom.")
        if isinstance(ev_curves, bpy.types.Curves):
            nv = len(ev_curves.points)
            if nv == expected:
                need = nv * 3
                if scratch_1d is not None and scratch_1d.dtype == np.float32 and scratch_1d.size >= need:
                    buf = scratch_1d[:need]
                else:
                    buf = np.empty(need, dtype=np.float32)
                ev_curves.points.foreach_get("position", buf)
                local = buf.reshape((nv, 3))
                if guide_binding is not None:
                    local = sample_guide_local_from_curves_points(
                        local, guide_binding.src_i0, guide_binding.src_i1, guide_binding.src_alpha,
                    )
                return transform_points(local, ev_obj.matrix_world, out=out), True
        return transform_points(base_local_pos, obj.matrix_world, out=out), True

    ev_mesh = ev_obj.to_mesh()
    try:
        nv = len(ev_mesh.vertices)
        if nv == base_local_pos.shape[0]:
            need = nv * 3
            if scratch_1d is not None and scratch_1d.dtype == np.float32 and scratch_1d.size >= need:
                buf = scratch_1d[:need]
            else:
                buf = np.empty(need, dtype=np.float32)
            ev_mesh.vertices.foreach_get("co", buf)
            return transform_points(buf.reshape((nv, 3)), ev_obj.matrix_world, out=out), True
    finally:
        ev_obj.to_mesh_clear()

    return transform_points(base_local_pos, obj.matrix_world, out=out), True


def sample_cloth_skinned_world_positions(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    base_local_pos: np.ndarray,
    has_pre_deformers: bool,
    out: Optional[np.ndarray] = None,
    scratch_1d: Optional[np.ndarray] = None,
    ignore_gn_carrier: bool = False,
    guide_binding: Optional[HairGuideBinding] = None,
) -> np.ndarray:
    """Evaluates pre-cloth deformed positions (e.g. Armature skinning or upstream GN) in World Space."""
    res, _ = sample_cloth_skinned_world_positions_ex(
        obj,
        depsgraph,
        base_local_pos,
        has_pre_deformers,
        out=out,
        scratch_1d=scratch_1d,
        ignore_gn_carrier=ignore_gn_carrier,
        last_mw=None,
        guide_binding=guide_binding,
    )
    return res


def _is_rigid_collider_object(obj: bpy.types.Object) -> bool:
    """Returns True if `obj` has no deforming modifiers or shape keys (rigid transform only)."""
    from ..geonodes import NATIVE_BLENDER_COLLIDER_GROUP_NAMES, _is_gpu_collider_tree

    me = getattr(obj, "data", None)
    if not isinstance(me, bpy.types.Mesh):
        return False
    if me.shape_keys is not None and me.shape_keys.key_blocks and len(me.shape_keys.key_blocks) > 1:
        return False
    for mod in obj.modifiers:
        if not mod.show_viewport:
            continue
        if mod.type == "NODES":
            ng = getattr(mod, "node_group", None)
            if ng is None or _is_gpu_collider_tree(ng) or ng.name in NATIVE_BLENDER_COLLIDER_GROUP_NAMES:
                continue
        return False
    return True


@dataclass
class ColliderSet:
    objects: List[bpy.types.Object]
    vert_counts: List[int]
    world_verts: np.ndarray  # (Vc, 3) float32
    triangles: np.ndarray    # (Tc, 3) int32
    tri_props: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))  # (Tc, 2) float32 [margin, friction]
    base_locals: List[Optional[np.ndarray]] = field(default_factory=list)
    last_matrices: List[Optional[np.ndarray]] = field(default_factory=list)
    is_rigid_flags: List[bool] = field(default_factory=list)


def gather_collider_objects(scene: bpy.types.Scene, cloth_obj: bpy.types.Object) -> List[bpy.types.Object]:
    """Collects unique mesh collider objects from GN sockets, object settings, collection, and scene role."""
    from ..geonodes import find_gn_cloth_binding, has_active_gn_collider, is_internal_carrier

    cfg = cloth_obj.gpuxpbd
    seen = set()
    result: List[bpy.types.Object] = []

    def add_candidate(o: Optional[bpy.types.Object]) -> None:
        if o is None or o == cloth_obj or o.type != "MESH" or is_internal_carrier(o):
            return
        if o.as_pointer() in seen:
            return
        seen.add(o.as_pointer())
        result.append(o)

    gn_binding = find_gn_cloth_binding(cloth_obj)
    if cloth_obj.type == "CURVES":
        surf_coll_on = (
            bool(gn_binding.get_value("Surface Collision", True))
            if gn_binding is not None
            else bool(cfg.enable_body_collision)
        )
        if not surf_coll_on:
            return []
        surf_obj = getattr(cloth_obj.data, "surface", None)
        if surf_obj is not None and is_rna_alive(surf_obj):
            add_candidate(surf_obj)

    if gn_binding is not None:
        b_obj = gn_binding.get_value("Body Collider", None)
        if b_obj is not None:
            add_candidate(b_obj)
        eff_col = gn_binding.get_value("Effectors Collection", None)
        if eff_col is not None and is_rna_alive(eff_col):
            for o in eff_col.all_objects:
                if not o.hide_get():
                    add_candidate(o)

    if cfg.collider_object is not None:
        add_candidate(cfg.collider_object)

    if cfg.collider_collection is not None:
        for o in cfg.collider_collection.all_objects:
            add_candidate(o)

    for o in scene.objects:
        if o.hide_get() or is_internal_carrier(o):
            continue
        if (getattr(o, "gpuxpbd", None) is not None and o.gpuxpbd.role == "COLLIDER" and o.gpuxpbd.collider_enabled) or has_active_gn_collider(o):
            add_candidate(o)

    return result


def build_collider_set(
    collider_objects: List[bpy.types.Object],
    depsgraph: bpy.types.Depsgraph,
) -> ColliderSet:
    from ..geonodes import extract_collider_props_for_object

    if not collider_objects:
        return ColliderSet(
            objects=[],
            vert_counts=[],
            world_verts=np.empty((0, 3), dtype=np.float32),
            triangles=np.empty((0, 3), dtype=np.int32),
            tri_props=np.empty((0, 2), dtype=np.float32),
        )

    vert_chunks: List[np.ndarray] = []
    tri_chunks: List[np.ndarray] = []
    tri_prop_chunks: List[np.ndarray] = []
    valid_objs: List[bpy.types.Object] = []
    vert_counts: List[int] = []
    base_locals: List[Optional[np.ndarray]] = []
    last_matrices: List[Optional[np.ndarray]] = []
    is_rigid_flags: List[bool] = []
    v_offset = 0

    for ob in collider_objects:
        ev_ob = ob.evaluated_get(depsgraph)
        ev_me = ev_ob.to_mesh()
        try:
            nv = len(ev_me.vertices)
            ev_me.calc_loop_triangles()
            nt = len(ev_me.loop_triangles)
            if nv == 0 or nt == 0:
                continue

            v_buf = np.empty(nv * 3, dtype=np.float32)
            ev_me.vertices.foreach_get("co", v_buf)
            local_pts = v_buf.reshape((nv, 3))
            mw_arr = np.asarray(ev_ob.matrix_world, dtype=np.float32).copy()
            w_verts = transform_points(local_pts, mw_arr)

            t_buf = np.empty(nt * 3, dtype=np.int32)
            ev_me.loop_triangles.foreach_get("vertices", t_buf)
            tris = t_buf.reshape((nt, 3)) + v_offset

            c_margin, c_fric = extract_collider_props_for_object(ob)
            tp = np.empty((nt, 2), dtype=np.float32)
            tp[:, 0] = c_margin
            tp[:, 1] = c_fric

            is_rigid = _is_rigid_collider_object(ob) and len(ob.data.vertices) == nv
            vert_chunks.append(w_verts)
            tri_chunks.append(tris)
            tri_prop_chunks.append(tp)
            valid_objs.append(ob)
            vert_counts.append(nv)
            base_locals.append(local_pts.copy() if is_rigid else None)
            last_matrices.append(mw_arr if is_rigid else None)
            is_rigid_flags.append(is_rigid)
            v_offset += nv
        finally:
            ev_ob.to_mesh_clear()

    if not valid_objs:
        return ColliderSet(
            objects=[],
            vert_counts=[],
            world_verts=np.empty((0, 3), dtype=np.float32),
            triangles=np.empty((0, 3), dtype=np.int32),
            tri_props=np.empty((0, 2), dtype=np.float32),
        )

    all_tp = np.ascontiguousarray(np.vstack(tri_prop_chunks), dtype=np.float32)
    has_custom_tp = bool(np.any(all_tp >= 0.0))
    return ColliderSet(
        objects=valid_objs,
        vert_counts=vert_counts,
        world_verts=np.ascontiguousarray(np.vstack(vert_chunks), dtype=np.float32),
        triangles=np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.int32),
        tri_props=all_tp if has_custom_tp else np.empty((0, 2), dtype=np.float32),
        base_locals=base_locals,
        last_matrices=last_matrices,
        is_rigid_flags=is_rigid_flags,
    )


def update_collider_world_verts_ex(
    cset: ColliderSet,
    depsgraph: bpy.types.Depsgraph,
    out_buf: Optional[np.ndarray] = None,
    scratch_1d: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Fast per-frame update of collider world-space vertex positions.
    Returns `(out_buf, any_moved)`:
      - Rigid stationary colliders bypass `to_mesh()`, `foreach_get`, and `np.matmul` (`0.00 ms`).
      - Rigid moving colliders bypass `to_mesh()` and `foreach_get` via cached local coordinates.
      - Deforming/skinned colliders use zero-alloc `scratch_1d` `foreach_get`.
    """
    total_v = sum(cset.vert_counts)
    if total_v == 0:
        return np.empty((0, 3), dtype=np.float32), False

    fresh_alloc = out_buf is None or out_buf.shape != (total_v, 3)
    if fresh_alloc:
        out_buf = np.empty((total_v, 3), dtype=np.float32)

    has_fast_meta = (
        len(cset.is_rigid_flags) == len(cset.objects)
        and len(cset.base_locals) == len(cset.objects)
        and len(cset.last_matrices) == len(cset.objects)
    )

    any_moved = fresh_alloc
    offset = 0
    for idx, (ob, expected_nv) in enumerate(zip(cset.objects, cset.vert_counts)):
        if is_rna_alive(ob):
            ev_ob = ob.evaluated_get(depsgraph)
            if has_fast_meta and cset.is_rigid_flags[idx] and cset.base_locals[idx] is not None:
                cur_mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
                last_mw = cset.last_matrices[idx]
                if not fresh_alloc and last_mw is not None and np.array_equal(cur_mw, last_mw):
                    offset += expected_nv
                    continue
                transform_points(
                    cset.base_locals[idx],  # type: ignore[arg-type]
                    cur_mw,
                    out=out_buf[offset : offset + expected_nv],
                )
                if last_mw is not None:
                    last_mw[:] = cur_mw
                else:
                    cset.last_matrices[idx] = cur_mw.copy()
                any_moved = True
                offset += expected_nv
                continue

            ev_me = ev_ob.to_mesh()
            try:
                nv = len(ev_me.vertices)
                if nv == expected_nv:
                    need = nv * 3
                    if scratch_1d is not None and scratch_1d.dtype == np.float32 and scratch_1d.size >= need:
                        raw = scratch_1d[:need]
                    else:
                        raw = np.empty(need, dtype=np.float32)
                    ev_me.vertices.foreach_get("co", raw)
                    transform_points(
                        raw.reshape((nv, 3)),
                        ev_ob.matrix_world,
                        out=out_buf[offset : offset + nv],
                    )
                    any_moved = True
            finally:
                ev_ob.to_mesh_clear()
        offset += expected_nv

    return out_buf, any_moved


def update_collider_world_verts(
    cset: ColliderSet,
    depsgraph: bpy.types.Depsgraph,
    out_buf: Optional[np.ndarray] = None,
    scratch_1d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast per-frame update of animated/skinned collider world-space vertex positions."""
    buf, _ = update_collider_world_verts_ex(cset, depsgraph, out_buf=out_buf, scratch_1d=scratch_1d)
    return buf
