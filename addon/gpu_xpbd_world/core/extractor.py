# SPDX-License-Identifier: GPL-2.0-or-later
"""
Fast zero-loop NumPy mesh, sewing-edge, single-pass vertex-group batch, and
animated-collider extraction for Blender 5.3 evaluated dependency graphs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import sys
from typing import Dict, Iterator, List, Optional, Tuple

import bpy
import numpy as np

from .hair_guides import (
    ATTR_HAIR_BIND_U,
    ATTR_COHERENT_GROUP,
    ATTR_TIE_GROUP,
    ATTR_TIE_INDEX,
    ATTR_TAIL_BIND_U,
    ATTR_MOTION_LOCK,
    ATTR_STRUCTURE_ID,
    ATTR_STRUCTURE_MOUNT,
    GUIDE_MASK_ATTRIBUTES,
    LOCK_ATTRIBUTES,
    HairGuideBinding,
    HairGuideSource,
    build_hair_guide_binding,
    downsample_point_attr_to_guides,
)
from .pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME, POST_CLOTH_MODIFIER_TYPES
from .phase3_extractor import (
    CosseratInitialState,
    SoftBodyMeshData,
    compute_cosserat_initial_state,
    extract_soft_body_data,
)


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
        out is None
        or out.shape != points.shape
        or out.dtype != np.float32
        or not out.flags.c_contiguous
        or np.shares_memory(points, out)
    ):
        out = np.empty(points.shape, dtype=np.float32)
    np.matmul(points, rot_t, out=out)
    if sys.platform == "darwin" and len(out) >= 2048:
        # Large packed XYZ buffers: scalar adds avoid NumPy's (N,3) broadcast loop.
        for column, offset in zip(out.T, trans):
            column += offset
    else:
        out += trans
    return out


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
    if obj.type == "CURVES":
        # Hair acquires an exact modifier boundary during each sample, not for the entire bake.
        yield None
        return
    else:
        saved_mods: List[Tuple[str, bool, bool]] = []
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
    hair_stage: Optional[HairStageContract] = None
    gn_raw_stretch: Optional[np.ndarray] = None
    gn_raw_bend: Optional[np.ndarray] = None
    gn_raw_friction: Optional[np.ndarray] = None
    gn_raw_radius: Optional[np.ndarray] = None
    gn_raw_mass: Optional[np.ndarray] = None
    gn_raw_shrink: Optional[np.ndarray] = None

    @property
    def sample_point_count(self) -> int:
        if self.hair_stage is not None:
            return self.hair_stage.source.point_ids.size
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


def _read_station_attr(curves, name, label):
    if name not in curves.attributes:
        return None
    stations = _read_point_float_attr(curves, name, len(curves.points))
    if stations is None:
        raise HairGuideTopologyError(f"'{label}': {name} must be a POINT FLOAT attribute.")
    return stations


def _read_hair_station_fields(curves, label):
    return (_read_station_attr(curves, ATTR_HAIR_BIND_U, label),
            _read_station_attr(curves, ATTR_TAIL_BIND_U, label))


def _read_hair_cyclic(curves):
    cyclic = curves.attributes.get("cyclic")  # Blender's built-in CURVE BOOLEAN.
    if cyclic is None:
        return None
    flags = np.empty(len(curves.curves), dtype=bool)
    cyclic.data.foreach_get("value", flags)
    return flags


def _sample_hair_spline_factors(obj, scene, point_count):
    """Evaluate Spline Parameter on a separate object without editing the donor stack."""
    from ..geonodes import ATTR_RENDER_BIND_U, _store_hair_bind_stations

    tree = bpy.data.node_groups.new(".GPU XPBD Spline Factor Probe", "GeometryNodeTree")
    curves = probe = None
    try:
        tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        source = tree.nodes.new("GeometryNodeObjectInfo")
        source.transform_space = "ORIGINAL"
        source.inputs["Object"].default_value = obj
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(_store_hair_bind_stations(tree, source.outputs["Geometry"]), output.inputs["Geometry"])
        curves = bpy.data.hair_curves.new(tree.name)
        probe = bpy.data.objects.new(tree.name, curves)
        scene.collection.objects.link(probe)
        probe.modifiers.new(tree.name, "NODES").node_group = tree
        dg = bpy.context.evaluated_depsgraph_get()
        posed = probe.evaluated_get(dg).data
        stations = _read_point_float_attr(posed, ATTR_RENDER_BIND_U, point_count)
        if stations is None:
            raise HairGuideTopologyError(f"'{obj.name}': could not evaluate Spline Parameter at the guide input.")
        return stations
    finally:
        if probe is not None:
            bpy.data.objects.remove(probe, do_unlink=True)
        if curves is not None:
            bpy.data.hair_curves.remove(curves)
        bpy.data.node_groups.remove(tree)


def _read_curve_int_attr(curves: bpy.types.Curves, name: str) -> Optional[np.ndarray]:
    attr = curves.attributes.get(name)
    if attr is None or attr.domain != "CURVE" or attr.data_type != "INT":
        return None
    values = np.empty(len(curves.curves), dtype=np.int32)
    attr.data.foreach_get("value", values)
    return values


def _read_motion_labels(curves, name):
    values = _read_curve_int_attr(curves, name)
    if values is None and name in curves.attributes:
        raise HairGuideTopologyError(f"'{curves.name}': '{name}' must be a CURVE INT attribute.")
    return values


def _read_tie_fields(curves, offsets):
    groups = _read_motion_labels(curves, ATTR_TIE_GROUP)
    index = _read_motion_labels(curves, ATTR_TIE_INDEX)
    tail = _read_station_attr(curves, ATTR_TAIL_BIND_U, curves.name)
    if groups is None and index is None and tail is None:
        return None, None, (None, None)
    if groups is None or index is None:
        raise HairGuideTopologyError(f"'{curves.name}': '{ATTR_TIE_GROUP}' and '{ATTR_TIE_INDEX}' are required together.")
    tied = groups > 0
    if (np.any(groups < 0) or np.any(index[~tied] != -1) or np.any(index[tied] <= 0) or
            np.any(index[tied] >= np.diff(offsets)[tied] - 1)):
        raise HairGuideTopologyError(f"'{curves.name}': invalid gathered-throat labels or collar indices.")
    if not np.any(tied):
        if tail is not None:
            raise HairGuideTopologyError(f"'{curves.name}': {ATTR_TAIL_BIND_U} requires a tied fiber.")
        return groups, None, (None, None)
    base = _read_station_attr(curves, ATTR_HAIR_BIND_U, curves.name)
    hold = _read_point_float_attr(curves, "xpbd_surface_hold", len(curves.points))
    error = (f"'{curves.name}': {ATTR_TAIL_BIND_U} must match loose stations and be zero up to each tied "
             "collar with unit xpbd_surface_hold.")
    if tail is None or base is None or hold is None:
        raise HairGuideTopologyError(error)
    # Keep the expanded masks and station comparisons bounded on high-resolution
    # grooms. The absolute collar index serves loose rows too (root - 1).
    collars = offsets[:-1] + index
    start = 0
    while start < len(groups):
        stop = max(start + 1, np.searchsorted(offsets, offsets[start] + 1_000_000, side="right") - 1)
        a, b = offsets[start], offsets[stop]
        count = np.diff(offsets[start:stop + 1])
        all_tied = np.repeat(tied[start:stop], count)
        prefix = np.arange(a, b, dtype=np.int32) <= np.repeat(collars[start:stop], count)
        if (np.any(all_tied & ~np.isfinite(hold[a:b])) or np.any(~all_tied & (tail[a:b] != base[a:b])) or
                np.any(all_tied & ((tail[a:b] == 0) != prefix)) or np.any(prefix & (hold[a:b] != 1.0))):
            raise HairGuideTopologyError(error)
        start = stop
    return groups, hold, (base, tail)


def _read_hair_locks(curves: bpy.types.Curves) -> Optional[np.ndarray]:
    motion = _read_motion_labels(curves, ATTR_MOTION_LOCK)
    if motion is not None:
        return motion[:, None]
    # Only discrete authored labels define locks. Continuous surface UVs are not group IDs.
    labels = [values for name in LOCK_ATTRIBUTES if (values := _read_curve_int_attr(curves, name)) is not None]
    return np.column_stack(labels) if labels else None


def _read_external_hair_locks(target, source):
    motion = _read_motion_labels(target, ATTR_MOTION_LOCK)
    donor_motion = _read_motion_labels(source, ATTR_MOTION_LOCK)
    if motion is not None or donor_motion is not None:
        if motion is None or donor_motion is None:
            raise HairGuideTopologyError(f"External Guide Curves must share '{ATTR_MOTION_LOCK}' labels.")
        return motion[:, None], donor_motion[:, None]
    # Equal column counts do not mean equal namespaces (e.g. clump_id vs groom_id).
    target_labels, source_labels = [], []
    for name in LOCK_ATTRIBUTES:
        labels = _read_curve_int_attr(target, name)
        if labels is None:
            continue
        donor_labels = _read_curve_int_attr(source, name)
        if donor_labels is None:
            raise HairGuideTopologyError(f"External Guide Curves requires a CURVE INT '{name}' to match the groom locks.")
        target_labels.append(labels)
        source_labels.append(donor_labels)
    return (np.column_stack(target_labels), np.column_stack(source_labels)) if target_labels else (None, None)


def _read_authored_hair_guides(curves: bpy.types.Curves) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    mask = None
    for name in GUIDE_MASK_ATTRIBUTES:
        attr = curves.attributes.get(name)
        if attr is None or attr.domain != "CURVE" or attr.data_type not in {"BOOLEAN", "INT"}:
            continue
        values = np.empty(len(curves.curves), dtype=bool if attr.data_type == "BOOLEAN" else np.int32)
        attr.data.foreach_get("value", values)
        if values.dtype.kind == "b" or np.all((values == 0) | (values == 1)):
            mask = values.astype(bool, copy=False) if mask is None else mask | values.astype(bool, copy=False)
    return mask, _read_curve_int_attr(curves, "guide_curve_index")


def hair_binding_fields_digest(curves, label, *, stations=None):
    """Ordered inputs to proxy selection and station assignment, independent of pose."""
    h = hashlib.blake2b(digest_size=16)
    base, tail = (_read_hair_station_fields(curves, label) if stations is None else stations)
    fields = [(ATTR_HAIR_BIND_U, base), (ATTR_TAIL_BIND_U, tail)]
    if base is None and tail is None:
        fields.append(("cyclic", _read_hair_cyclic(curves)))
    fields.extend((name, _read_curve_int_attr(curves, name)) for name in (*LOCK_ATTRIBUTES, ATTR_COHERENT_GROUP, ATTR_TIE_GROUP, ATTR_TIE_INDEX, ATTR_MOTION_LOCK, ATTR_STRUCTURE_ID, ATTR_STRUCTURE_MOUNT))
    mask, indices = _read_authored_hair_guides(curves)
    fields.extend((("mask", mask), ("indices", indices)))
    for name, values in fields:
        if values is not None:
            h.update(name.encode() + b"\0")
            h.update(np.ascontiguousarray(values))
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class HairCurveTopology:
    offsets: np.ndarray
    point_ids: np.ndarray
    id_attr: str
    lineage: Optional[np.ndarray] = None

    def digest(self) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(self.id_attr.encode())
        h.update(self.offsets.astype('<i4', copy=False))
        h.update(self.point_ids.astype('<i4', copy=False))
        if self.lineage is not None:
            h.update(self.lineage.astype('<i4', copy=False))
        return h.digest()


@dataclass(frozen=True, slots=True)
class HairStageContract:
    key: str
    target: HairCurveTopology
    source: HairCurveTopology
    donor: Optional[bpy.types.Object]
    target_data: bpy.types.Curves
    source_data: bpy.types.Curves
    # Guide and target bind poses form a matched snapshot in world XYZ.
    target_bind_world: Optional[np.ndarray] = None
    bind_local_is_world: bool = False
    target_fields: Optional[str] = None
    source_fields: Optional[str] = None
    rigid_local_ok: bool = False
    upstream_inputs_sig: Optional[Tuple] = None
    rest_surf_to_groom_mw: Optional[np.ndarray] = None
    donor_upstream_sig: Optional[Tuple] = None
    rest_donor_to_groom_mw: Optional[np.ndarray] = None

    def revision(self, guides: Optional[HairGuideBinding]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(self.key.encode())
        h.update(self.target.digest())
        h.update(self.source.digest())
        if guides is not None:
            h.update(guides.signature.encode())
        if self.target_bind_world is not None:
            h.update(self.target_bind_world.astype('<f4', copy=False))
            h.update(bytes([self.bind_local_is_world]))
            h.update(self.target_fields.encode())
            h.update(self.source_fields.encode())
        return h.hexdigest()


def _hair_point_ids(curves, name):
    attr = curves.attributes.get(name)
    if attr is None or attr.domain != "POINT" or attr.data_type != "INT":
        return None
    ids = np.empty(len(curves.points), dtype=np.int32)
    attr.data.foreach_get("value", ids)
    return ids


def _has_unique_hair_ids(ids):
    # Seeded IDs usually stay in order. For arbitrary IDs, use a packed int32
    # sort instead of inserting millions of integers into np.unique's hash table.
    if np.all(ids[1:] > ids[:-1]):
        return True
    ordered = np.sort(ids)
    return not np.any(ordered[1:] == ordered[:-1])


def _seed_hair_point_ids(curves):
    from ..geonodes import HAIR_POINT_ID

    if not curves.is_editable or not len(curves.points):
        return
    ids = _hair_point_ids(curves, HAIR_POINT_ID)
    if ids is not None and _has_unique_hair_ids(ids):
        return
    attr = curves.attributes.get(HAIR_POINT_ID)
    if ids is None and attr is not None:
        raise HairGuideTopologyError(f"'{curves.name}': reserved attribute '{HAIR_POINT_ID}' must be a POINT INT.")
    if attr is None:
        attr = curves.attributes.new(HAIR_POINT_ID, 'INT', 'POINT')
    # Never reissue the old IDs after a topology edit: other objects can share this datablock.
    first = 1 if ids is None else int(ids.max()) + 1
    if first + len(curves.points) - 1 > np.iinfo(np.int32).max:
        raise HairGuideTopologyError(f"'{curves.name}': exhausted hair point IDs.")
    attr.data.foreach_set('value', np.arange(first, first + len(curves.points), dtype=np.int32))
    curves.update_tag()


def _read_hair_topology(curves, label, expected=None, *, id_attr=None):
    from ..geonodes import HAIR_POINT_ID

    if not isinstance(curves, bpy.types.Curves) or not len(curves.curves) or not len(curves.points):
        raise HairGuideTopologyError(f"'{label}' evaluated to no Hair Curves at the simulation input.")
    ncurves, npoints = len(curves.curves), len(curves.points)
    offsets = np.empty(ncurves + 1, dtype=np.int32)
    curves.curve_offset_data.foreach_get('value', offsets)
    # Duplicate Hair Curves can regenerate unique native IDs from input order. Keep
    # the copied authored IDs as lineage even when duplicate children share them.
    def read_contract_ids(name):
        return _hair_point_ids(curves, name), _hair_point_ids(curves, HAIR_POINT_ID) if name == 'id' else None

    if expected is not None:
        ids, lineage = read_contract_ids(expected.id_attr)
        if (not np.array_equal(offsets, expected.offsets) or not np.array_equal(ids, expected.point_ids)
                or not np.array_equal(lineage, expected.lineage)):
            raise HairGuideTopologyError(f"'{label}': hair curve order or topology changed; reset or rebake the groom.")
        return expected
    if offsets[0] != 0 or offsets[-1] != npoints or np.any(np.diff(offsets) <= 0):
        raise HairGuideTopologyError(f"'{label}' has invalid hair curve offsets.")
    if id_attr is not None:
        ids, lineage = read_contract_ids(id_attr)
        if ids is None:
            raise HairGuideTopologyError(f"'{label}': hair point IDs were removed; reset or rebake the groom.")
        return HairCurveTopology(offsets, ids, id_attr, lineage)
    lineage = _hair_point_ids(curves, HAIR_POINT_ID)
    if lineage is not None:
        # Repeated roots prove that some seeded IDs were copied by a curve
        # duplicator. Skip sorting the full point domain in that common case.
        if _has_unique_hair_ids(lineage[offsets[:-1]]) and _has_unique_hair_ids(lineage):
            return HairCurveTopology(offsets, lineage, HAIR_POINT_ID)
    ids = _hair_point_ids(curves, 'id')
    if ids is not None and _has_unique_hair_ids(ids):
        return HairCurveTopology(offsets, ids, 'id', lineage)
    # Custom GN modifiers can propagate seeded HAIR_POINT_ID across sibling clones
    # without generating 'id'. Preserve that ordered lineage for validation.
    if lineage is not None and np.any(lineage != 0):
        return HairCurveTopology(offsets, lineage, HAIR_POINT_ID)
    raise HairGuideTopologyError(
        f"'{label}' has no unique POINT IDs at the simulation input. Place dynamics before topology generation "
        "or provide a stable, unique POINT INT 'id' on the evaluated curves."
    )


def _read_hair_positions(curves, scratch=None):
    size = len(curves.points) * 3
    buf = scratch[:size] if scratch is not None and scratch.size >= size else np.empty(size, dtype=np.float32)
    curves.position_data.foreach_get('vector', buf)
    return buf.reshape(-1, 3)


def validate_hair_stage(binding, expected: HairStageContract):
    from ..geonodes import hair_stage_key, validate_hair_source

    if binding is None:
        raise HairGuideTopologyError('GPU Hair Dynamics modifier boundary was removed or disabled.')
    donor = validate_hair_source(binding)
    if (donor != expected.donor or hair_stage_key(binding, donor) != expected.key
            or binding.obj.data != expected.target_data or (donor or binding.obj).data != expected.source_data):
        raise HairGuideTopologyError(f"'{binding.obj.name}': hair stage or guide source changed; reset or rebake the groom.")


def evaluated_hair_source(donor, depsgraph):
    obj = donor.evaluated_get(depsgraph)
    if not obj.is_evaluated:
        raise HairGuideTopologyError(f"External Guide Curves '{donor.name}' is not evaluated in the active view layer.")
    return obj


def _upstream_hair_inputs_sig(obj, boundary) -> Tuple:
    sig = []
    for mod in obj.modifiers:
        if mod == boundary:
            break
        vals = []
        ins = getattr(mod, "properties", None)
        ins = getattr(ins, "inputs", None) if ins is not None else None
        if ins is not None:
            for p in ins.bl_rna.properties:
                if p.identifier == "rna_type":
                    continue
                slot = getattr(ins, p.identifier, None)
                v = getattr(slot, "value", None) if slot is not None else None
                if isinstance(v, (bool, int, float, str)):
                    vals.append((p.identifier, round(v, 7) if isinstance(v, float) else v))
                elif hasattr(v, "__len__") and not isinstance(v, bpy.types.ID):
                    vals.append((p.identifier, tuple(round(float(x), 7) for x in v)))
        sig.append((mod.persistent_uid, mod.show_viewport, tuple(vals)))
    return tuple(sig)


def _anim_touches_modifiers(anim) -> bool:
    if anim is None:
        return False
    if getattr(anim, "drivers", None) and len(anim.drivers) > 0:
        return True
    act = getattr(anim, "action", None)
    if act is None:
        return False
    for fc in getattr(act, "fcurves", ()):
        if fc.data_path.startswith("modifiers["):
            return True
    for layer in getattr(act, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                for fc in getattr(bag, "fcurves", ()):
                    if fc.data_path.startswith("modifiers["):
                        return True
    return False


def _is_static_curve_stack(target_obj, stop_mod=None) -> bool:
    if getattr(target_obj.data, "animation_data", None) is not None or _anim_touches_modifiers(target_obj.animation_data):
        return False
    seen_trees = set()
    pending_trees = []
    for mod in target_obj.modifiers:
        if mod == stop_mod:
            break
        if not (mod.show_viewport or mod.show_render):
            continue
        if mod.type != "NODES" or mod.node_group is None:
            return False
        pending_trees.append(mod.node_group)
    while pending_trees:
        tree = pending_trees.pop()
        if tree in seen_trees:
            continue
        seen_trees.add(tree)
        if getattr(tree, "animation_data", None) is not None:
            return False
        for nd in tree.nodes:
            if nd.mute:
                continue
            if nd.bl_idname in (
                "GeometryNodeInputSceneTime",
                "GeometryNodeSimulationOutput",
                "GeometryNodeObjectInfo",
                "GeometryNodeCollectionInfo",
            ):
                return False
            if nd.type == "GROUP" and nd.node_tree is not None:
                pending_trees.append(nd.node_tree)
    surf = getattr(target_obj.data, "surface", None)
    if surf is not None:
        if surf.type != "MESH" or getattr(surf.data, "animation_data", None) is not None:
            return False
        if any(sm.show_viewport or sm.show_render for sm in surf.modifiers):
            return False
        if surf.data.shape_keys and len(surf.data.shape_keys.key_blocks) > 1:
            return False
    return True


def _can_reuse_rigid_hair_local(obj, binding, donor) -> bool:
    if not binding.is_top_level_modifier:
        return False
    if not _is_static_curve_stack(obj, binding.modifier):
        return False
    if donor is not None and not _is_static_curve_stack(donor, None):
        return False
    return True


def _rigid_proxy_collider(obj, binding, depsgraph):
    """Find the co-moving rigid collider in the already evaluated rest graph."""
    if not binding.get_value("Surface Collision", True):
        return None
    body = binding.get_value("Body Collider") or obj.gpuxpbd.collider_object
    if (body is None or body.parent is None or body.parent != obj.parent
            or body.parent_type != 'OBJECT' or obj.parent_type != 'OBJECT'
            or body.animation_data is not None or obj.animation_data is not None
            or body.constraints or obj.constraints or not _is_rigid_collider_object(body)):
        return None
    return body, body.evaluated_get(depsgraph)


def _fit_rigid_proxy_clearance(collider, profile, gb, matrix):
    """Match retained guide rest lengths and targets to a co-moving closed body.

    A captured guide chord can cut a closed body even when the source spline
    clears it. Resolve that conflict at bind time. The render strands still
    use their own rest coordinates and UV anchors.
    """
    if collider is None or not profile.enable_body_collision:
        return gb
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    body, evaluated = collider
    mesh = evaluated.data
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', tri)
    tri = tri.reshape(-1, 3)
    # Open or inconsistently oriented surfaces do not define a bind interior.
    if not len(tri):
        return gb
    u, v = tri.ravel(), tri[:, [1, 2, 0]].ravel()
    edge_keys = np.minimum(u, v).astype(np.int64) * len(mesh.vertices) + np.maximum(u, v)
    order = np.argsort(edge_keys)
    keys = edge_keys[order]
    orientation = (u < v)[order]
    if (len(keys) % 2 or np.any(keys[::2] != keys[1::2]) or np.any(keys[1:-1:2] == keys[2::2])
            or np.any(orientation[::2] == orientation[1::2])):
        return gb
    local = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", local.ravel())
    vertices = transform_points(local, evaluated.matrix_world)
    a, b, c = vertices[tri].astype(np.float64).transpose(1, 0, 2)
    if np.einsum("ij,ij->", a, np.cross(b, c)) <= 0:
        return gb
    tree = BVHTree.FromPolygons(vertices.tolist(), tri.tolist(), all_triangles=True)
    cfg = body.gpuxpbd
    body_margin = float(cfg.collider_margin) if cfg.use_collider_override else 0.008
    clearance = float(profile.cloth_thickness) + max(0.001, body_margin)
    points = gb.guide_rest_world.copy()

    def closest(point):
        co, normal, _, distance = tree.find_nearest(Vector(point))
        return normal, distance if (Vector(point) - co).dot(normal) >= 0.0 else -distance

    # The guide proxy is a collision cage. Its root controls can be fitted
    # along with the free controls because the render roots have their own UV
    # pins. Commit the same corrected positions to rest and the rigid targets.
    moved = False
    for i, point in enumerate(points):
        p = Vector(point)
        for _ in range(8):
            normal, distance = closest(p)
            if distance >= clearance - 1e-6:
                break
            p += normal * (clearance - distance + 2e-6)
            moved = True
        else:
            raise ValueError(f"Cannot fit hair guide knot {i} outside collider {body.name!r}")
        points[i] = p

    # A chord with two clear knots can still cross a convex cap. Lift both
    # ends along the closest supporting normal of its penetrating section.
    for _ in range(8):
        failures = 0
        for i, j, _ in gb.guide_seg_tris:
            p, q = Vector(points[i]), Vector(points[j])
            d = q - p
            hit, _, _, t = tree.ray_cast(p, d, d.length)
            if hit is None:
                continue
            failures += 1
            # Advance to the inside of the first crossing to select the
            # exit normal on the same side of the body as the entry.
            t = min(d.length, t + max(1e-6, .5 * clearance))
            normal, distance = closest(p + d.normalized() * t)
            shift = normal * (clearance - distance + 2e-6)
            points[i] = p + shift
            points[j] = q + shift
            moved = True
        if failures == 0:
            break
    else:
        raise ValueError(f"Cannot fit hair guide segments outside collider {body.name!r}")
    if not moved:
        return gb
    for i, point in enumerate(points):
        if closest(point)[1] < -1e-6:
            raise ValueError(f"Hair guide knot {i} overlaps collider {body.name!r} after fitting")
    local = world_to_local_points(points, matrix)
    return gb.with_bind_clearance(local, points)


def _sample_hair_pins(
    obj,
    stage,
    guide_binding,
    out,
    scratch,
    *,
    depsgraph_cur=None,
    base_local_pos=None,
    last_mw=None,
    force_eval: bool = False,
):
    from ..geonodes import HAIR_INVALIDATED, HAIR_STATUS, find_hair_stage, invalidate_hair_binding, suspend_gn_post_cloth_for_sample

    binding = find_hair_stage(obj)
    try:
        if obj.get(HAIR_INVALIDATED):
            raise HairGuideTopologyError(obj[HAIR_STATUS])
        validate_hair_stage(binding, stage)
        if (
            not force_eval
            and stage.rigid_local_ok
            and base_local_pos is not None
            and _upstream_hair_inputs_sig(obj, binding.modifier) == stage.upstream_inputs_sig
            and (stage.donor is None or _upstream_hair_inputs_sig(stage.donor, None) == stage.donor_upstream_sig)
        ):
            dg_fast = depsgraph_cur if depsgraph_cur is not None else bpy.context.evaluated_depsgraph_get()
            cur_mw = np.asarray(obj.evaluated_get(dg_fast).matrix_world, dtype=np.float32)
            surf = getattr(obj.data, "surface", None)
            surf_ok = True
            if surf is not None and stage.rest_surf_to_groom_mw is not None:
                surf_mw = np.asarray(surf.evaluated_get(dg_fast).matrix_world, dtype=np.float32)
                surf_ok = np.allclose(cur_mw, surf_mw @ stage.rest_surf_to_groom_mw, rtol=1e-5, atol=1e-5)
            if surf_ok and stage.donor is not None and stage.rest_donor_to_groom_mw is not None:
                donor_mw = np.asarray(stage.donor.evaluated_get(dg_fast).matrix_world, dtype=np.float32)
                surf_ok = np.allclose(donor_mw, cur_mw @ stage.rest_donor_to_groom_mw, rtol=1e-5, atol=1e-5)
            if surf_ok:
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
        with suspend_gn_post_cloth_for_sample(binding):
            depsgraph = bpy.context.evaluated_depsgraph_get()
            target = obj.evaluated_get(depsgraph)
            _read_hair_topology(target.data, obj.name, stage.target)
            source = target
            if stage.donor is not None:
                source = evaluated_hair_source(stage.donor, depsgraph)
                _read_hair_topology(source.data, stage.donor.name, stage.source)
            local = _read_hair_positions(source.data, scratch)
            if guide_binding is not None:
                if (hair_binding_fields_digest(target.data, obj.name) != stage.target_fields
                        or (source != target and hair_binding_fields_digest(source.data, stage.donor.name) != stage.source_fields)):
                    raise HairGuideTopologyError(f"'{obj.name}': hair bind stations or guide labels changed; reset or rebake the groom.")
                # Use the same transforms and affine filter as the bind pass, including the
                # donor-to-groom conversion. At the bind pose this also agrees in float32.
                if source != target:
                    local = transform_points(local, target.matrix_world.inverted() @ source.matrix_world)
                local = guide_binding.sample_spines(local)
                if guide_binding.clearance_offset_local is not None:
                    local += guide_binding.clearance_offset_local
            return transform_points(local, target.matrix_world, out=out), True
    except ValueError as exc:
        invalidate_hair_binding(obj, binding, str(exc))
        raise HairGuideTopologyError(str(exc)) from exc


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
    tie_groups: Optional[np.ndarray] = None,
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
        taper_profile = (1.0 - 0.72 * s_param) ** 1.15
        w_shape = (0.35 * (sh_ret ** 1.85)) * taper_profile
        np.maximum(pin_w, np.minimum(w_shape, 0.98).astype(np.float32), out=pin_w)

    ties = (tie_groups[curve_id] > 0) if tie_groups is not None else False
    if r_stiff > 1e-4:
        w_r1 = float(min(0.94, 0.94 * (r_stiff ** 1.8)))
        mask_r1 = (k_along == r_pins) & (l_per_pt > r_pins) & np.logical_not(ties)
        pin_w[mask_r1] = np.maximum(pin_w[mask_r1], w_r1)
        if r_stiff > 0.25:
            w_r2 = float(min(0.65, 0.28 * (r_stiff ** 2.6)))
            mask_r2 = (k_along == (r_pins + 1)) & (l_per_pt > (r_pins + 2)) & np.logical_not(ties)
            pin_w[mask_r2] = np.maximum(pin_w[mask_r2], w_r2)

    kin_mask = (k_along < np.where(ties, 2, r_pins)) | (l_per_pt <= 1)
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


def _guide_clearance_pairs(lo, hi, guide, moving, axis):
    """Emit conservative padded AABB candidates once, in the old sweep's endpoint order."""
    extent = hi - lo
    spread3 = hi.max(axis=0) - lo.min(axis=0)
    # Sweep the projection with the least expected interval overlap.
    sweep = int(np.argmin(np.divide(extent.mean(axis=0), spread3, out=np.ones(3), where=spread3 > 0)))
    a, b = (x for x in range(3) if x != sweep)
    low_side, high_side = lo[:, (a, b)], hi[:, (a, b)]
    origin = low_side.min(axis=0)
    span = extent[:, (a, b)]
    spread = high_side.max(axis=0) - origin
    cell_size = np.maximum(np.maximum(2.0 * np.median(span, axis=0), span.max(axis=0) * 0.25),
                           spread / 1024.0)
    cell_size[spread == 0] = 1.0  # A flat dimension occupies exactly one cell.
    cells0 = np.floor((low_side - origin) / cell_size).astype(np.int32)
    cells1 = np.floor((high_side - origin) / cell_size).astype(np.int32)
    widths = cells1 - cells0 + 1
    cells_per_box = widths[:, 0] * widths[:, 1]
    entries = np.repeat(np.arange(len(lo), dtype=np.int32), cells_per_box)
    ordinal = np.arange(len(entries), dtype=np.int32) - np.repeat(cells_per_box.cumsum(dtype=np.int32) - cells_per_box, cells_per_box)
    x, y = np.divmod(ordinal, widths[entries, 1])
    ny = int(cells1[:, 1].max()) + 1
    cell = (cells0[entries, 0] + x) * ny + cells0[entries, 1] + y
    flags = (x == 0).astype(np.uint8) | ((y == 0).astype(np.uint8) << 1) | (moving[entries].astype(np.uint8) << 2)

    # Pack both transverse intervals into guarded 16-bit lanes. Quantization is
    # monotone, so it can admit an extra pair but cannot hide a true overlap.
    unit = np.where(spread > 0, spread, 1.0)
    qlo = ((low_side - origin) / unit * 32767.0).astype(np.uint32)
    qhi = ((high_side - origin) / unit * 32767.0).astype(np.uint32)
    guard = np.uint32(0x80008000)
    packed_lo = qlo[:, 0] | (qlo[:, 1] << 16)
    packed_hi = qhi[:, 0] | (qhi[:, 1] << 16) | guard

    # Within each two-dimensional cell, an exact interval sweep on the third axis
    # avoids enumerating disjoint boxes, even when many strands are nearly parallel.
    order = np.argsort(lo[:, sweep], kind="stable")
    rank = np.empty(len(lo), dtype=np.int32)
    rank[order] = np.arange(len(lo), dtype=np.int32)
    stop = np.searchsorted(lo[order, sweep], hi[:, sweep], side="right")
    stride = len(lo) + 1
    key = cell.astype(np.int64) * stride + rank[entries]
    by_cell = np.argsort(key, kind="stable")
    key, entries, cell, flags = key[by_cell], entries[by_cell], cell[by_cell], flags[by_cell]
    rows = np.arange(len(key), dtype=np.int32)
    count = np.searchsorted(key, cell.astype(np.int64) * stride + stop[entries]) - rows - 1
    prefix = np.r_[0, count.cumsum()]
    first = 0
    while first < len(rows):
        end = min(len(rows), max(first + 1, int(np.searchsorted(prefix, prefix[first] + 262144, side="right")) - 1))
        r = np.repeat(rows[first:end], count[first:end])
        s = r + 1 + np.arange(len(r), dtype=np.int32) - (prefix[r] - prefix[first]).astype(np.int32)
        # Each axis needs one box whose first cell is this cell, and at least
        # one edge must move. This removes duplicate candidates before gathering.
        owned = (flags[r] | flags[s]) == 7
        i, j = entries[r[owned]], entries[s[owned]]
        keep = ((packed_hi[i] - packed_lo[j]) & (packed_hi[j] - packed_lo[i]) & guard) == guard
        keep &= guide[i] != guide[j]
        i, j = i[keep], j[keep]
        swap = (lo[i, axis] > lo[j, axis]) | ((lo[i, axis] == lo[j, axis]) & (i > j))
        yield np.where(swap, j, i), np.where(swap, i, j)
        first = end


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
    pad = np.maximum(radii[u], radii[v])
    lo, hi = np.minimum(starts, ends) - pad[:, None], np.maximum(starts, ends) + pad[:, None]
    axis = int(np.argmax(np.ptp(starts, axis=0)))
    mobile = pin_weights < 0.999
    moving_edge = mobile[u] | mobile[v]
    guide = u // points_per_guide
    scale = np.ones(len(u), dtype=np.float32)

    def dot(x, y):
        return np.einsum('ij,ij->i', x, y)

    for i, j in _guide_clearance_pairs(lo, hi, guide, moving_edge, axis):
        if not len(i):
            continue
        ei, ej = edge[i], edge[j]
        d = starts[i] - starts[j]
        cross = np.cross(ei, ej)
        det = dot(cross, cross)
        a, c = length_sq[i], length_sq[j]
        stable = det > 1e-4 * a * c
        # The separation along the common normal lower-bounds segment distance.
        # Retain poorly conditioned normals and roundoff-near contacts for the solve.
        normal_gap = dot(cross, d)
        limit = pad[i] + pad[j] + 2e-5 * np.sqrt(a + c + dot(d, d))
        close = ~stable | (normal_gap * normal_gap <= limit * limit * det)
        if not close.any():
            continue
        i, j, ei, ej, d, a, c, det, stable = (data[close] for data in (i, j, ei, ej, d, a, c, det, stable))
        b, f, g = dot(ei, ej), dot(ei, d), dot(ej, d)
        s = np.divide(b * g - c * f, det, out=np.zeros_like(det), where=stable)
        parallel = np.empty(0, dtype=np.intp)
        if not stable.all():
            # Near parallelism makes the dot-product numerator cancel in float32.
            near = np.flatnonzero(~stable)
            x, y, q = (arr[near].astype(np.float64) for arr in (ei, ej, d))
            n = np.cross(x, y)
            dd = dot(n, n)
            s[near] = np.divide(dot(np.cross(y, q), n), dd, out=np.zeros_like(dd), where=dd > 0.0)
            parallel = near[dd == 0.0]

        # Minimize over t(s) after clamping s. If t hits its bounds the
        # minimizer lies on that boundary, so recompute s on it.
        np.clip(s, 0.0, 1.0, out=s)
        t = (b * s + g) / c
        outside = (t < 0.0) | (t > 1.0)
        np.clip(t, 0.0, 1.0, out=t)
        s[outside] = np.clip(((b * t - f) / a)[outside], 0.0, 1.0)
        if parallel.size:
            # Parallel overlap can have many minimizers. Prefer the legacy
            # boundary order so taper and pin interpolation have a unique result.
            p = parallel
            t0, t1, s0 = g[p] / c[p], (g[p] + b[p]) / c[p], -f[p] / a[p]
            on_a0, on_a1, on_b0 = ((v >= 0.0) & (v <= 1.0) for v in (t0, t1, s0))
            s[p] = np.where(on_a0, 0.0, np.where(on_a1, 1.0, np.where(on_b0, s0, s[p])))
            t[p] = np.where(on_a0, t0, np.where(on_a1, t1, np.where(on_b0, 0.0, t[p])))
        delta = d + s[:, None] * ei - t[:, None] * ej
        best = dot(delta, delta)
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


@contextmanager
def _evaluated_hair_rest(binding, need_stations):
    from ..geonodes import suspend_gn_post_cloth_for_sample

    obj = binding.obj
    station_names = (ATTR_TAIL_BIND_U, ATTR_HAIR_BIND_U)
    authored = any(name in obj.data.attributes for name in station_names)
    capture = need_stations and not authored
    if not capture and binding.is_top_level_modifier and not binding.get_value("_Cache Active", False):
        mods = list(obj.modifiers)
        downstream = mods[mods.index(binding.modifier) + 1:]
        if not any(mod.show_viewport or mod.show_render for mod in downstream) and not binding.has_baked_pc2_modifier():
            # An inactive last-stage boundary already exposes the input groom.
            # Retagging it just to enter/exit suspension forces density and UV
            # deform to run again, even though nothing in the stack changed.
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = obj.evaluated_get(depsgraph)
            if (not need_stations or not isinstance(evaluated.data, bpy.types.Curves)
                    or any(name in evaluated.data.attributes for name in station_names)):
                yield depsgraph, evaluated
                return
            capture = True

    while True:
        with suspend_gn_post_cloth_for_sample(binding, capture_bind_stations=capture):
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = obj.evaluated_get(depsgraph)
            # An upstream GN modifier can drop an authored attribute. In that
            # case evaluate again with capture enabled for the implicit arc.
            if (not need_stations or capture or not isinstance(evaluated.data, bpy.types.Curves)
                    or any(name in evaluated.data.attributes for name in station_names)):
                yield depsgraph, evaluated
                return
        capture = True


def extract_cloth_topology(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    pin_group_name: str = "",
    invert_pin: bool = False,
    enable_sewing: bool = True,
    *,
    spine_smoothing: Optional[float] = None,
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
            ATTR_RENDER_BIND_U,
            HAIR_GN_SCHEMA_VERSION,
            _migrate_saved_hair_dynamics,
            find_hair_stage,
            hair_stage_key,
            is_hair_cache_bridge_tree,
            validate_hair_source,
        )

        _migrate_saved_hair_dynamics()
        cfg = obj.gpuxpbd
        binding = find_hair_stage(obj, include_disabled=True)
        if binding is None:
            ensure_curves_cache_modifier(obj, active=False)
            binding = find_hair_stage(obj)
        elif not binding.modifier.show_viewport:
            raise HairGuideTopologyError(f"'{obj.name}': enable the Hair Dynamics boundary to simulate it.")
        elif is_hair_cache_bridge_tree(binding.cloth_group) and cfg.role == "HAIR":
            ensure_curves_cache_modifier(obj, active=bool(binding.get_value("_Cache Active")))
        gn_binding = binding if binding.is_hair else None
        use_proxy, max_guides, guide_points, configured_smoothing = binding.hair_guide_options()
        if spine_smoothing is None:
            spine_smoothing = configured_smoothing
        donor = validate_hair_source(binding)
        key = hair_stage_key(binding, donor)
        _seed_hair_point_ids(obj.data)
        if donor is not None:
            _seed_hair_point_ids(donor.data)

        with _evaluated_hair_rest(binding, need_stations=use_proxy or donor is not None) as (dg, ev_obj):
            ev_curves = ev_obj.data
            target_topology = _read_hair_topology(ev_curves, obj.name)
            num_verts, num_curves = target_topology.point_ids.size, target_topology.offsets.size - 1
            base_local = _read_hair_positions(ev_curves)
            offsets = target_topology.offsets
            mw = ev_obj.matrix_world.copy()
            ties, donor_hold, target_stations = _read_tie_fields(ev_curves, offsets)
            has_ties = ties is not None and np.any(ties > 0)
            structures = _read_motion_labels(ev_curves, ATTR_STRUCTURE_ID)
            has_structures = structures is not None and np.any(structures > 0)
            if (has_ties or has_structures) and not use_proxy and donor is None:
                raise HairGuideTopologyError(f"'{obj.name}': structured or tied hair requires Guide Proxy.")
            proxy = donor is not None or (use_proxy and (num_curves > max_guides or has_ties or has_structures))
            source_topology = target_topology
            bind_u = arc_u = arc_cyclic = donor_arc_cyclic = None
            target_fields = source_fields = None
            if proxy:
                if binding.cloth_group.get("gpuxpbd_schema") != HAIR_GN_SCHEMA_VERSION:
                    raise HairGuideTopologyError(f"'{obj.name}': upgrade the Hair Dynamics node group before rebinding guide proxies.")
                if not has_ties:
                    target_stations = (_read_station_attr(ev_curves, ATTR_HAIR_BIND_U, obj.name), None)
                bind_u = target_stations[1] if has_ties else target_stations[0]
                if bind_u is None:
                    arc_cyclic = _read_hair_cyclic(ev_curves)
                    arc_u = _read_point_float_attr(ev_curves, ATTR_RENDER_BIND_U, num_verts)
                    if arc_u is None:
                        raise HairGuideTopologyError(f"'{obj.name}': Hair Dynamics did not capture Spline Parameter on its rest groom.")
                target_fields = source_fields = hair_binding_fields_digest(ev_curves, obj.name, stations=target_stations)
            donor_plan = None
            field_curves = ev_curves
            guide_mask = guide_index = None
            groups = _read_curve_int_attr(ev_curves, ATTR_COHERENT_GROUP) if proxy else None
            if donor is not None:
                ev_donor = evaluated_hair_source(donor, dg)
                field_curves = ev_donor.data
                source_topology = _read_hair_topology(field_curves, donor.name)
                donor_ties, donor_hold, donor_stations = _read_tie_fields(field_curves, source_topology.offsets)
                if donor_hold is None:
                    donor_stations = (_read_station_attr(field_curves, ATTR_HAIR_BIND_U, donor.name), None)
                locks, donor_locks = _read_external_hair_locks(ev_curves, field_curves)
                donor_mask, _ = _read_authored_hair_guides(field_curves)
                donor_bind_u = donor_stations[1] if donor_stations[1] is not None else donor_stations[0]
                if donor_bind_u is None:
                    donor_arc_cyclic = _read_hair_cyclic(field_curves)
                source_fields = hair_binding_fields_digest(field_curves, donor.name, stations=donor_stations)
                try:
                    relative = mw.inverted() @ ev_donor.matrix_world
                except ValueError as exc:
                    raise HairGuideTopologyError(f"'{obj.name}': External Guide Curves requires an invertible groom transform.") from exc
                donor_points = _read_hair_positions(field_curves)
                if not np.array_equal(np.asarray(relative), np.eye(4)):
                    donor_points = transform_points(donor_points, relative)
                donor_plan = HairGuideSource(
                    donor_points,
                    source_topology.offsets, donor_locks, donor_mask, bind_u=donor_bind_u,
                    coherent_groups=_read_curve_int_attr(field_curves, ATTR_COHERENT_GROUP),
                    tie_groups=donor_ties, structure_ids=_read_motion_labels(field_curves, ATTR_STRUCTURE_ID),
                )
            elif proxy:
                locks = _read_hair_locks(ev_curves)
                guide_mask, guide_index = _read_authored_hair_guides(ev_curves)
            rigid_ok = _can_reuse_rigid_hair_local(obj, binding, donor)
            surf = getattr(obj.data, "surface", None)
            rest_s2g = rest_d2g = None
            if rigid_ok and surf is not None:
                try:
                    rest_s2g = np.asarray(surf.evaluated_get(dg).matrix_world.inverted() @ mw, dtype=np.float32)
                except ValueError:
                    rigid_ok = False
            if rigid_ok and donor is not None:
                try:
                    rest_d2g = np.asarray(mw.inverted() @ donor.evaluated_get(dg).matrix_world, dtype=np.float32)
                except ValueError:
                    rigid_ok = False
            world_is_local = np.array_equal(np.asarray(mw), np.eye(4))
            bind_world = (base_local if world_is_local else transform_points(base_local, mw)) if proxy else None
            hair_stage = HairStageContract(
                key, target_topology, source_topology, donor, obj.data, (donor or obj).data,
                bind_world,
                bind_local_is_world=donor is None and world_is_local,
                target_fields=target_fields, source_fields=source_fields,
                rigid_local_ok=rigid_ok,
                upstream_inputs_sig=_upstream_hair_inputs_sig(obj, binding.modifier) if rigid_ok else None,
                rest_surf_to_groom_mw=rest_s2g,
                donor_upstream_sig=_upstream_hair_inputs_sig(donor, None) if (rigid_ok and donor is not None) else None,
                rest_donor_to_groom_mw=rest_d2g,
            )

            missing_groups = []
            raw = (None,) * 6
            field_count = source_topology.point_ids.size
            if gn_binding is not None:
                user_pin = _read_point_float_attr(field_curves, ATTR_PIN, field_count)
                if gn_binding.is_top_level_modifier:
                    bound_attr = gn_binding.get_attribute_binding("Pin Group")
                    if bound_attr is not None:
                        pname = bound_attr.strip()
                        if donor is not None:
                            user_pin = _read_point_float_attr(field_curves, pname, field_count) if pname else None
                        if pname and pname not in field_curves.attributes:
                            user_pin = None
                            missing_groups.append(("Pin", pname))
                raw = tuple(_read_point_float_attr(field_curves, name, field_count) for name in (
                    ATTR_STRETCH, ATTR_BEND, ATTR_FRICTION, ATTR_RADIUS, ATTR_MASS, ATTR_SHRINK,
                ))
            else:
                user_pin = None
                if pname := pin_group_name.strip():
                    user_pin = _read_point_float_attr(field_curves, pname, field_count)
                    if user_pin is None:
                        missing_groups.append(("Pin", pname))
                    elif invert_pin:
                        user_pin = 1.0 - user_pin

            # The probe changes the depsgraph. All evaluated RNA reads must finish first.
            if donor_plan is not None and donor_plan.bind_u is None:
                donor_plan = HairGuideSource(
                    donor_plan.points, donor_plan.offsets, donor_plan.lock_ids, donor_plan.guide_mask,
                    arc_u=_sample_hair_spline_factors(donor, bpy.context.scene, field_count), arc_cyclic=donor_arc_cyclic,
                    coherent_groups=donor_plan.coherent_groups, tie_groups=donor_plan.tie_groups,
                    structure_ids=donor_plan.structure_ids,
                )
            # A spline-factor probe may free evaluated RNA. Capture the body
            # afterwards and reuse it without evaluating the restored groom.
            collider = _rigid_proxy_collider(obj, gn_binding, dg) if proxy and rigid_ok and gn_binding else None

        gb = None
        if proxy:
            root_pins = gn_binding.get_value("Pinned Root Points", 1) if gn_binding is not None else cfg.hair_root_pin_points
            gb = build_hair_guide_binding(
                base_local, offsets, mw, max_guides, guide_points, locks,
                guide_mask=guide_mask, guide_curve_index=guide_index, root_pin_points=int(root_pins), donors=donor_plan,
                bind_u=bind_u, spine_smoothing=spine_smoothing, arc_u=arc_u, arc_cyclic=arc_cyclic,
                coherent_groups=groups, tie_groups=ties, structure_ids=structures,
            )
            mapping = (gb.src_i0, gb.src_i1, gb.src_alpha)
            user_pin = downsample_point_attr_to_guides(user_pin, *mapping)
            if has_ties:
                tied = np.repeat(gb.guide_tie_groups > 0, gb.guide_points)
                nozzle = downsample_point_attr_to_guides(donor_hold, *mapping)
                if user_pin is None:
                    user_pin = np.zeros_like(nozzle)
                user_pin[tied] = np.maximum(user_pin[tied], nozzle[tied])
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
            tie_groups=(np.where(gb.guide_structure_ids > 0, 0, gb.guide_tie_groups)
                        if gb is not None else None),
        )
        if collider is not None:
            gb = _fit_rigid_proxy_clearance(collider, profile, gb, mw)
            base_local, eval_world = gb.guide_base_local, gb.guide_rest_world
        if gb is not None and gb.num_guides > 1 and profile.enable_self_collision:
            t_mult = _cap_guide_radii(eval_world, seg_tris, gb.guide_points, profile.cloth_thickness, t_mult, pin_weights)
        return ClothMeshData(
            rest_world_pos=eval_world,
            base_local_pos=base_local,
            triangles=seg_tris,
            sewing_edges=np.empty((0, 2), dtype=np.int32),
            pin_weights=pin_weights,
            has_pre_deformers=True,  # Even rigid grooms must verify ordered stage topology on every solve.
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
            hair_stage=hair_stage,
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
    hair_stage: Optional[HairStageContract] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Evaluates pre-cloth world positions and returns `(positions, moved)`.
    When `not has_pre_deformers` and `matrix_world` matches `last_mw`, skips `np.matmul` completely.
    """
    if obj.type == "CURVES":
        if hair_stage is None:
            raise HairGuideTopologyError(f"'{obj.name}': missing Hair Dynamics stage contract.")
        return _sample_hair_pins(
            obj,
            hair_stage,
            guide_binding,
            out,
            scratch_1d,
            depsgraph_cur=depsgraph,
            base_local_pos=base_local_pos,
            last_mw=last_mw,
            force_eval=ignore_gn_carrier,
        )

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
            find_gn_cloth_binding,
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
    ev_obj = obj.evaluated_get(depsgraph)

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
    hair_stage: Optional[HairStageContract] = None,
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
        hair_stage=hair_stage,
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
