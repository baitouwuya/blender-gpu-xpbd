# SPDX-License-Identifier: GPL-2.0-or-later
"""Unified XPBD Multi-Physics World Session for Blender 5.3+ (Cloth, Hair, Fluid, 6-DOF Rigid, Colliders)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import ctypes as C
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import warnings
import weakref

import bpy
from bpy_extras.anim_utils import action_ensure_channelbag_for_slot
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from .diagnostics import (
    BakeStabilityReport,
    ColliderTopologyReport,
    StabilityMonitor,
    analyze_collider_topology,
)
from .extractor import (
    ClothMeshData,
    CosseratInitialState,
    SoftBodyMeshData,
    compute_cosserat_initial_state,
    extract_cloth_topology,
    extract_soft_body_data,
    extract_vertex_group_weights,
    is_rna_alive,
    sample_cloth_skinned_world_positions,
    sample_cloth_skinned_world_positions_ex,
    suspend_post_cloth_state,
    transform_points,
    world_to_local_points,
)
from .hair_guides import HairBundleStabilizer, hair_cohesion_links
from .fluid_scene import (
    DISPLAY_MODIFIER,
    FLUID_INACTIVE_Z,
    _display_group,
    domain_bounds,
    extract_outflow_box,
    fluid_obstacle_keep_mask,
    liquid_display_input,
    sample_inflow_emitter,
    sample_liquid_volume,
)
from .pc2_io import (
    CACHE_MODIFIER_NAME,
    Pc2StreamWriter,
    default_cache_path_for_object,
    ensure_mesh_cache_modifier,
    remove_mesh_cache_modifier,
)
from .world_binding import (
    HAIR_COHESION_DTYPE,
    XPBD_CAP_HAIR_COHESION,
    XPBD_CAP_HAIR_REST_CHORDS,
    BACKEND_ENUM_TO_NAME,
    XPBD_CAP_CLOTH_PLASTICITY,
    XPBD_CAP_CLOTH_TEARING,
    XPBD_CAP_COSSERAT_HAIR,
    XPBD_CAP_RIGID_JOINTS,
    XPBD_CAP_SOFT_BODY,
    XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION,
    XPBD_CLOTH_FLAG_ENABLE_GROUND,
    XPBD_CLOTH_FLAG_ENABLE_PRESSURE,
    XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION,
    XPBD_CLOTH_FLAG_ENABLE_TETHER,
    XPBD_CLOTH_FLAG_HARD_PINS,
    XPBD_COLLIDER_FLAG_RIGID,
    XPBD_COLLIDER_FLAG_STATIC,
    XPBD_COUPLING_ENABLE_CLOTH_RIGID,
    XPBD_COUPLING_ENABLE_FLUID_CLOTH,
    XPBD_COUPLING_ENABLE_FLUID_HAIR,
    XPBD_COUPLING_ENABLE_HAIR_RIGID,
    XPBD_FORCE_DIRECTIONAL,
    XPBD_FORCE_HARMONIC,
    XPBD_FORCE_MASK_ALL,
    XPBD_FORCE_POINT,
    XPBD_FORCE_TURBULENCE,
    XPBD_FORCE_VORTEX,
    XPBD_HAIR_FLAG_ENABLE_BODY_COLLISION,
    XPBD_HAIR_FLAG_ENABLE_GROUND,
    XPBD_HAIR_FLAG_ENABLE_SELF_COLLISION,
    XPBD_HAIR_FLAG_ENABLE_TETHER,
    XPBD_HAIR_FLAG_COMPLIANT_PINS,
    XPBD_HAIR_FLAG_AUTHORED_REST,
    XPBD_HAIR_FLAG_REST_CHORDS,
    XPBD_HAIR_COSSERAT_FLAG_ENABLE,
    XPBD_HAIR_COSSERAT_FLAG_USE_INITIAL_ORIENTATIONS,
    XPBD_HAIR_COSSERAT_FLAG_USE_REST_DARBOUX,
    XPBD_JOINT_LIMIT_FREE,
    XPBD_JOINT_LIMIT_LIMITED,
    XPBD_JOINT_LIMIT_LOCKED,
    XPBD_RIGID_JOINT_FLAG_BREAKABLE,
    XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR,
    XPBD_RIGID_JOINT_BALL,
    XPBD_RIGID_JOINT_DISTANCE,
    XPBD_RIGID_JOINT_FIXED,
    XPBD_RIGID_JOINT_GENERIC_6DOF,
    XPBD_RIGID_JOINT_HINGE,
    XPBD_RIGID_JOINT_SLIDER,
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_PLASTICITY,
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING,
    XPBD_CLOTH_PHASE3_FLAG_ENABLE_TOPOLOGY_SPLIT,
    XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION,
    XPBD_SOFT_BODY_FLAG_ENABLE_GROUND,
    XPBD_SOFT_BODY_FLAG_ENABLE_PINS,
    XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT,
    XPBD_RIGID_FLAG_DYNAMIC,
    XPBD_RIGID_SHAPE_MESH,
    XPBD_RIGID_SHAPE_SPHERE,
    XpbdCouplingConfig,
    XpbdFluidEmitterSample,
    XpbdFluidOutflow,
    XpbdForceField,
    append_wind_field,
    XpbdClothPhase3Config,
    XpbdHairCosseratConfig,
    XpbdRigidJointDesc,
    XpbdWorldClient,
)

WETNESS_ATTR_NAME = "xpbd_wetness"
RESIDUAL_ATTR_NAME = "xpbd_residual_error"
WORLD_LIQUID_OBJ_NAME = "XPBD World Liquid"

_ACTIVE_WORLD_SESSIONS: "weakref.WeakSet[XPBDWorldSession]" = weakref.WeakSet()
_LIVE_SESSIONS_BY_SCENE: Dict[int, "XPBDWorldSession"] = {}


def active_world_session_count() -> int:
    return len(_ACTIVE_WORLD_SESSIONS)


def has_active_world_sessions() -> bool:
    return len(_ACTIVE_WORLD_SESSIONS) > 0


def get_live_world_session(scene: Optional[bpy.types.Scene]) -> Optional["XPBDWorldSession"]:
    if scene is None or not is_rna_alive(scene):
        return None
    sess = _LIVE_SESSIONS_BY_SCENE.get(scene.as_pointer())
    if sess is not None and not sess.is_open:
        _LIVE_SESSIONS_BY_SCENE.pop(scene.as_pointer(), None)
        return None
    return sess


def set_live_world_session(scene: bpy.types.Scene, session: Optional["XPBDWorldSession"]) -> None:
    key = scene.as_pointer()
    old = _LIVE_SESSIONS_BY_SCENE.pop(key, None)
    if old is not None and old is not session:
        old.close(restore_live=True)
    if session is not None:
        _LIVE_SESSIONS_BY_SCENE[key] = session


def close_all_world_sessions(restore_live: bool = False) -> int:
    closed = 0
    _LIVE_SESSIONS_BY_SCENE.clear()
    for sess in list(_ACTIVE_WORLD_SESSIONS):
        try:
            sess.close(restore_live=restore_live)
            closed += 1
        except Exception:
            pass
    return closed


def _is_world_generated_object(obj: Optional[bpy.types.Object]) -> bool:
    return bool(obj is None or obj.get("gpuxpbd_world_liquid_result", False))


def _set_point_float_attribute(data_block, attr_name: str, values: np.ndarray) -> None:
    n = int(values.size)
    if n == 0:
        return
    attr = data_block.attributes.get(attr_name)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT" or len(attr.data) != n:
        if attr is not None:
            data_block.attributes.remove(attr)
        attr = data_block.attributes.new(name=attr_name, type="FLOAT", domain="POINT")
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if len(attr.data) == n:
        attr.data.foreach_set("value", arr)


def _scene_fps(scene: bpy.types.Scene) -> float:
    return float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))


def discover_world_entities(scene: bpy.types.Scene) -> dict[str, list[bpy.types.Object]]:
    from ..geonodes import is_internal_carrier

    roster: dict[str, list[bpy.types.Object]] = {
        "CLOTH": [],
        "HAIR": [],
        "FLUID_SOURCE": [],
        "FLUID_INFLOW": [],
        "FLUID_OUTFLOW": [],
        "RIGID_DYNAMIC": [],
        "SOFT_BODY": [],
        "RIGID_JOINT": [],
        "COLLIDER": [],
        "FORCE_FIELD": [],
    }
    for obj in scene.objects:
        if not is_rna_alive(obj) or obj.hide_get() or _is_world_generated_object(obj) or is_internal_carrier(obj):
            continue
        field_cfg = getattr(obj, "field", None)
        if field_cfg is not None and getattr(field_cfg, "type", "NONE") in (
            "WIND",
            "FORCE",
            "VORTEX",
            "TURBULENCE",
            "HARMONIC",
        ):
            roster["FORCE_FIELD"].append(obj)
        cfg = getattr(obj, "gpuxpbd", None)
        if cfg is None:
            continue
        role = getattr(cfg, "role", "NONE")
        if role == "CLOTH" and obj.type == "MESH":
            roster["CLOTH"].append(obj)
        elif role == "HAIR" and obj.type == "CURVES":
            roster["HAIR"].append(obj)
        elif role == "FLUID_SOURCE" and obj.type == "MESH":
            roster["FLUID_SOURCE"].append(obj)
        elif role == "FLUID_INFLOW" and obj.type == "MESH":
            roster["FLUID_INFLOW"].append(obj)
        elif role == "FLUID_OUTFLOW" and obj.type in ("MESH", "EMPTY"):
            roster["FLUID_OUTFLOW"].append(obj)
        elif role == "RIGID_DYNAMIC" and (
            obj.type == "MESH" or (obj.type == "EMPTY" and obj.empty_display_type == "SPHERE")
        ):
            roster["RIGID_DYNAMIC"].append(obj)
        elif role == "SOFT_BODY" and obj.type == "MESH":
            roster["SOFT_BODY"].append(obj)
        elif role == "RIGID_JOINT" and obj.type in ("EMPTY", "MESH"):
            roster["RIGID_JOINT"].append(obj)
        elif role == "COLLIDER" and obj.type == "MESH" and cfg.collider_enabled:
            roster["COLLIDER"].append(obj)
    return roster


def _extract_force_fields(
    scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph, *, include_hair: bool = True,
) -> list[XpbdForceField]:
    out: list[XpbdForceField] = []
    for obj in scene.objects:
        if not is_rna_alive(obj) or obj.hide_get():
            continue
        f = getattr(obj, "field", None)
        if f is None or f.type == "NONE":
            continue
        strength = float(getattr(f, "strength", 0.0))
        if abs(strength) <= 1e-8:
            continue
        ev = obj.evaluated_get(depsgraph)
        mw = ev.matrix_world
        pos = mw.translation
        axis = (mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        radius = float(getattr(f, "distance_max", 0.0)) if getattr(f, "use_max_distance", False) else 0.0
        freq = float(getattr(f, "size", 1.0)) if f.type == "TURBULENCE" else float(getattr(f, "harmonic_damping", 1.0))
        phase = float(getattr(f, "seed", 0.0))

        item = XpbdForceField()
        item.struct_size = int(np.dtype(np.uint8).itemsize)  # overwritten below
        import ctypes as C
        item.struct_size = C.sizeof(XpbdForceField)
        item.flags = int(obj.get("gpuxpbd_force_mask", XPBD_FORCE_MASK_ALL))
        item.position[:] = (float(pos.x), float(pos.y), float(pos.z))
        item.direction[:] = (float(axis.x), float(axis.y), float(axis.z))
        item.radius = max(0.0, radius)
        item.frequency = max(0.01, freq)
        item.phase = phase

        if f.type == "WIND":
            item.type = XPBD_FORCE_DIRECTIONAL
            # Blender WIND drives the evaluated local +Z, including negative strength.
            speed = min(15.0, abs(strength))
            sign = 1.0 if strength >= 0.0 else -1.0
            item.direction[:] = (float(axis.x * speed * sign), float(axis.y * speed * sign), float(axis.z * speed * sign))
            item.strength = 0.0025
            append_wind_field(out, item, include_hair=include_hair)
            continue
        elif f.type == "FORCE":
            item.type = XPBD_FORCE_POINT
            item.strength = strength * 0.02
        elif f.type == "VORTEX":
            item.type = XPBD_FORCE_VORTEX
            item.strength = strength * 0.02
        elif f.type == "TURBULENCE":
            item.type = XPBD_FORCE_TURBULENCE
            item.strength = strength * 0.02
        elif f.type == "HARMONIC":
            item.type = XPBD_FORCE_HARMONIC
            item.strength = strength * 0.02
        else:
            continue
        out.append(item)
    return out


def _compute_world_fluid_bounds(
    wcfg,
    sources: list[bpy.types.Object],
    inflows: list[bpy.types.Object],
    cloths: list[bpy.types.Object],
    rigids: list[bpy.types.Object],
    depsgraph: bpy.types.Depsgraph,
    spacing: float,
) -> Tuple[Vector, Vector]:
    if wcfg.fluid_domain is not None and is_rna_alive(wcfg.fluid_domain):
        return domain_bounds(wcfg.fluid_domain, depsgraph)
    pts: list[Vector] = []
    for ob in (*sources, *inflows, *cloths, *rigids):
        ev = ob.evaluated_get(depsgraph)
        pts.extend(ev.matrix_world @ Vector(c) for c in ev.bound_box)
    if not pts:
        return Vector((-1.0, -1.0, 0.0)), Vector((2.0, 2.0, 2.0))
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    pad = max(0.5, spacing * 8.0)
    lo -= Vector((pad, pad, pad))
    hi += Vector((pad, pad, pad))
    size = Vector((max(hi.x - lo.x, spacing * 4.0), max(hi.y - lo.y, spacing * 4.0), max(hi.z - lo.z, spacing * 4.0)))
    return lo, size


def _extract_collider_mesh_world(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    if me is None:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), np.empty((0, 3), dtype=np.float32)
    try:
        me.calc_loop_triangles()
        nv = len(me.vertices)
        nt = len(me.loop_triangles)
        if nv == 0 or nt == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), np.empty((0, 3), dtype=np.float32)
        vbuf = np.empty(nv * 3, dtype=np.float32)
        tbuf = np.empty(nt * 3, dtype=np.uint32)
        me.vertices.foreach_get("co", vbuf)
        me.loop_triangles.foreach_get("vertices", tbuf)
        local_v = vbuf.reshape((nv, 3))
        world_v = transform_points(local_v, ev.matrix_world)
        return world_v, tbuf.reshape((nt, 3)), local_v.copy()
    finally:
        ev.to_mesh_clear()


_JOINT_TYPE_IDS = {
    "FIXED": XPBD_RIGID_JOINT_FIXED,
    "BALL": XPBD_RIGID_JOINT_BALL,
    "HINGE": XPBD_RIGID_JOINT_HINGE,
    "SLIDER": XPBD_RIGID_JOINT_SLIDER,
    "DISTANCE": XPBD_RIGID_JOINT_DISTANCE,
    "GENERIC_6DOF": XPBD_RIGID_JOINT_GENERIC_6DOF,
}
_JOINT_LIMIT_IDS = {
    "FREE": XPBD_JOINT_LIMIT_FREE,
    "LIMITED": XPBD_JOINT_LIMIT_LIMITED,
    "LOCKED": XPBD_JOINT_LIMIT_LOCKED,
}


def _write_ctypes_array(dst, values) -> None:
    for index, value in enumerate(values):
        dst[index] = value


def _joint_limit_modes(cfg, angular: bool, joint_type: str) -> tuple[int, int, int]:
    if joint_type == "FIXED":
        return (XPBD_JOINT_LIMIT_LOCKED,) * 3
    if joint_type == "BALL":
        return (XPBD_JOINT_LIMIT_FREE,) * 3 if angular else (XPBD_JOINT_LIMIT_LOCKED,) * 3
    if joint_type == "HINGE":
        return (XPBD_JOINT_LIMIT_FREE, XPBD_JOINT_LIMIT_LOCKED, XPBD_JOINT_LIMIT_LOCKED) if angular else (XPBD_JOINT_LIMIT_LOCKED,) * 3
    if joint_type == "SLIDER":
        return (XPBD_JOINT_LIMIT_LOCKED,) * 3 if angular else (XPBD_JOINT_LIMIT_FREE, XPBD_JOINT_LIMIT_LOCKED, XPBD_JOINT_LIMIT_LOCKED)
    if joint_type == "DISTANCE":
        return (XPBD_JOINT_LIMIT_LOCKED,) * 3 if angular else (XPBD_JOINT_LIMIT_FREE,) * 3
    names = (
        ("joint_angular_limit_mode_x", "joint_angular_limit_mode_y", "joint_angular_limit_mode_z")
        if angular else
        ("joint_linear_limit_mode_x", "joint_linear_limit_mode_y", "joint_linear_limit_mode_z")
    )
    return tuple(_JOINT_LIMIT_IDS.get(getattr(cfg, name, "LOCKED"), XPBD_JOINT_LIMIT_LOCKED) for name in names)


def _pack_cloth_pins(targets: np.ndarray, render_to_sim: Optional[np.ndarray]) -> np.ndarray:
    if render_to_sim is None:
        return targets
    count = int(render_to_sim.max(initial=0)) + 1
    if count == len(targets) and np.array_equal(render_to_sim, np.arange(count)):
        return targets
    # Native upload indexes simulation particles. For welded render copies,
    # take the strongest pin and use the first render vertex to break ties.
    weights = np.zeros(count, dtype=np.float32)
    np.maximum.at(weights, render_to_sim, targets[:, 3])
    rows = np.flatnonzero(targets[:, 3] == weights[render_to_sim])
    chosen = np.full(count, len(targets), dtype=np.intp)
    np.minimum.at(chosen, render_to_sim[rows], rows)
    return targets[chosen]


def _cloth_split_parents(old_triangles: np.ndarray, triangles: np.ndarray, old_count: int, count: int) -> np.ndarray:
    if old_triangles.shape != triangles.shape or count < old_count or np.any(triangles >= count):
        raise RuntimeError("Cloth tear changed the face order or published an out-of-range vertex")
    old = old_triangles.ravel()
    new = triangles.ravel()
    kept = new < old_count
    if np.any(old[kept] != new[kept]):
        raise RuntimeError("Cloth tear changed an existing render vertex ID")
    parents = np.full(count, old_count, dtype=np.intp)
    parents[:old_count] = np.arange(old_count)
    np.minimum.at(parents, new[~kept], old[~kept])
    if np.any(parents >= old_count) or np.any(parents[new] != old):
        raise RuntimeError("Cloth tear did not publish one parent per new render vertex")
    return parents


_MESH_ATTRIBUTE_LAYOUTS = {
    "BOOLEAN": ("value", 1, np.bool_),
    "INT": ("value", 1, np.int32),
    "INT8": ("value", 1, np.int32),
    "FLOAT": ("value", 1, np.float32),
    "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_VECTOR": ("vector", 3, np.float32),
    "FLOAT_COLOR": ("color", 4, np.float32),
    "BYTE_COLOR": ("color_srgb", 4, np.float32),
}


def _copy_torn_mesh_attributes(source, target, parents, faces, corners) -> None:
    for material in source.materials:
        target.materials.append(material)
    material_indices = np.empty(len(source.polygons), dtype=np.int32)
    smooth = np.empty(len(source.polygons), dtype=np.bool_)
    source.polygons.foreach_get("material_index", material_indices)
    source.polygons.foreach_get("use_smooth", smooth)
    target.polygons.foreach_set("material_index", material_indices[faces])
    target.polygons.foreach_set("use_smooth", smooth[faces])

    # New diagonals from triangulating an authored polygon have no parent
    # edge, and keep the new mesh's attribute defaults.
    source_edges = {tuple(sorted(e.vertices)): e.index for e in source.edges}
    edges = np.fromiter(
        (source_edges.get(tuple(sorted(parents[list(e.vertices)])), -1) for e in target.edges),
        dtype=np.intp, count=len(target.edges),
    )
    domains = {"POINT": parents, "EDGE": edges, "FACE": faces, "CORNER": corners}
    for attr in source.attributes:
        layout = _MESH_ATTRIBUTE_LAYOUTS.get(attr.data_type)
        if layout is None or attr.is_required or attr.name in ("material_index", "sharp_face") or not len(attr.data):
            continue
        ids = domains[attr.domain]
        prop, width, dtype = layout
        src = np.empty((len(attr.data), width), dtype=dtype)
        attr.data.foreach_get(prop, src.ravel())
        dst_attr = target.attributes.get(attr.name)
        if dst_attr is None:
            dst_attr = target.attributes.new(attr.name, attr.data_type, attr.domain)
        if attr.domain == "EDGE" and np.any(ids < 0):
            result = np.empty((len(ids), width), dtype=dtype)
            dst_attr.data.foreach_get(prop, result.ravel())
            valid = ids >= 0
            result[valid] = src[ids[valid]]
        else:
            result = src[ids]
        dst_attr.data.foreach_set(prop, np.ascontiguousarray(result).ravel())
    if source.uv_layers.active is not None:
        target.uv_layers.active_index = target.uv_layers.find(source.uv_layers.active.name)
    for uv in source.uv_layers:
        if uv.active_render and target.uv_layers.get(uv.name) is not None:
            target.uv_layers[uv.name].active_render = True
    for prop in ("active_color_name", "default_color_name"):
        name = getattr(source.color_attributes, prop)
        if name and target.color_attributes.get(name) is not None:
            setattr(target.color_attributes, prop, name)
    if source.has_custom_normals:
        normals = np.empty((len(source.loops), 3), dtype=np.float32)
        source.corner_normals.foreach_get("vector", normals.ravel())
        target.normals_split_custom_set(normals[corners].tolist())


def _set_joint_options(desc: XpbdRigidJointDesc, cfg) -> None:
    joint_type = str(getattr(cfg, "joint_type", "FIXED"))
    desc.type = _JOINT_TYPE_IDS.get(joint_type, XPBD_RIGID_JOINT_FIXED)
    _write_ctypes_array(desc.linear_limit_mode, _joint_limit_modes(cfg, False, joint_type))
    _write_ctypes_array(desc.angular_limit_mode, _joint_limit_modes(cfg, True, joint_type))
    _write_ctypes_array(desc.linear_lower, getattr(cfg, "joint_linear_lower", (0.0, 0.0, 0.0)))
    _write_ctypes_array(desc.linear_upper, getattr(cfg, "joint_linear_upper", (0.0, 0.0, 0.0)))
    _write_ctypes_array(desc.angular_lower, getattr(cfg, "joint_angular_lower", (0.0, 0.0, 0.0)))
    _write_ctypes_array(desc.angular_upper, getattr(cfg, "joint_angular_upper", (0.0, 0.0, 0.0)))
    linear_compliance = getattr(cfg, "joint_linear_compliance", (0.0, 0.0, 0.0))
    angular_compliance = getattr(cfg, "joint_angular_compliance", (0.0, 0.0, 0.0))
    _write_ctypes_array(desc.compliance, tuple(linear_compliance) + tuple(angular_compliance))
    _write_ctypes_array(desc.damping, getattr(cfg, "joint_damping", (0.0,) * 6))
    _write_ctypes_array(desc.drive_target, getattr(cfg, "joint_motor_target_position", (0.0,) * 6))
    _write_ctypes_array(desc.drive_velocity, getattr(cfg, "joint_motor_target_velocity", (0.0,) * 6))
    _write_ctypes_array(desc.drive_stiffness, getattr(cfg, "joint_motor_stiffness", (0.0,) * 6))
    desc.flags = 0
    if bool(getattr(cfg, "joint_enable_motor", False)):
        desc.flags |= XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR
    if bool(getattr(cfg, "joint_breakable", False)):
        desc.flags |= XPBD_RIGID_JOINT_FLAG_BREAKABLE
    desc.break_force = float(getattr(cfg, "joint_break_force", 0.0))
    desc.break_torque = float(getattr(cfg, "joint_break_torque", 0.0))


def _set_joint_frame(desc: XpbdRigidJointDesc, endpoint: str, anchor, frame) -> None:
    _write_ctypes_array(getattr(desc, "local_anchor_" + endpoint), anchor)
    _write_ctypes_array(getattr(desc, "local_frame_" + endpoint + "_xyzw"), (frame.x, frame.y, frame.z, frame.w))


def _make_rigid_joint_desc(obj: bpy.types.Object, depsgraph, rigid_by_obj_ptr: Dict[int, "_RigidRecord"]):
    cfg = obj.gpuxpbd
    desc = XpbdRigidJointDesc()
    joint_mw = obj.evaluated_get(depsgraph).matrix_world
    joint_origin = joint_mw.translation
    joint_q = joint_mw.to_quaternion()
    for endpoint in ("a", "b"):
        body_obj = getattr(cfg, "joint_body_" + endpoint, None)
        body = rigid_by_obj_ptr.get(body_obj.as_pointer()) if is_rna_alive(body_obj) else None
        if body is None:
            if endpoint == "a" or body_obj is not None:
                return None
            _set_joint_frame(desc, endpoint, joint_origin, joint_q)
            continue
        setattr(desc, "body_" + endpoint, body.entity_id)
        body_mw = body_obj.evaluated_get(depsgraph).matrix_world
        body_origin, body_rotation, _ = body_mw.decompose()
        inv_rotation = body_rotation.inverted()
        # The native body frame is COM-local in physical units. Mesh scale
        # was baked into the body geometry at registration.
        anchor = inv_rotation @ (joint_origin - body_origin) - body.com_local_offset
        _set_joint_frame(desc, endpoint, anchor, inv_rotation @ joint_q)
    _set_joint_options(desc, obj.evaluated_get(depsgraph).gpuxpbd)
    return desc


@dataclass
class _ClothRecord:
    obj: bpy.types.Object
    entity_id: int
    mesh_data: ClothMeshData
    rest_local_pos: np.ndarray
    writer: Optional[Pc2StreamWriter] = None
    pc2_path: Optional[Path] = None
    peak_wetness: Optional[np.ndarray] = None
    last_residual: Optional[np.ndarray] = None
    last_world_pos: Optional[np.ndarray] = None
    stability: Optional[StabilityMonitor] = None
    stability_report: Optional[BakeStabilityReport] = None
    gn_binding: Optional[object] = None
    gn_carrier: Optional[bpy.types.Object] = None
    topology_epoch: int = 0
    tearing: bool = False
    render_to_sim: Optional[np.ndarray] = None
    render_triangles: Optional[np.ndarray] = None
    face_sources: Optional[np.ndarray] = None
    corner_sources: Optional[np.ndarray] = None
    untorn_mesh: Optional[bpy.types.Mesh] = None
    source_data: Optional[ClothMeshData] = None
    source_vertices: Optional[np.ndarray] = None
    last_pins: Optional[np.ndarray] = None


@dataclass
class _HairRecord:
    obj: bpy.types.Object
    entity_id: int
    mesh_data: ClothMeshData
    gn_binding: object
    gn_carrier: bpy.types.Object
    pin_targets: np.ndarray
    last_mw: np.ndarray
    writer: Optional[Pc2StreamWriter] = None
    pc2_path: Optional[Path] = None
    bake_fast_suspended: bool = False
    bake_driver_obj: Optional[bpy.types.Object] = None
    bake_driver_to_obj_mw: Optional[np.ndarray] = None
    bake_static_mw: Optional[np.ndarray] = None
    stabilizer: Optional[HairBundleStabilizer] = None


@dataclass
class _RigidRecord:
    obj: bpy.types.Object
    entity_id: int
    is_mesh: bool
    com_local_offset: Vector
    rest_location: Vector
    rest_rotation_mode: str
    rest_rotation_quat: Quaternion
    rest_rotation_euler: Vector
    baked_locations: list[Tuple[float, float, float]] = field(default_factory=list)
    baked_quats_wxyz: list[Tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class _ColliderRecord:
    obj: bpy.types.Object
    entity_id: int
    expected_verts: int
    last_mw: Optional[np.ndarray] = None


@dataclass
class _FluidRecord:
    entity_id: int
    lower: Vector
    size: Vector
    spacing: float
    particle_radius: float
    initial_count: int
    capacity: int
    dynamic_topology: bool
    frame0_local: np.ndarray
    live_obj: Optional[bpy.types.Object] = None
    writer: Optional[Pc2StreamWriter] = None
    pc2_path: Optional[Path] = None


@dataclass
class _SoftBodyRecord:
    obj: bpy.types.Object
    entity_id: int
    mesh_data: SoftBodyMeshData
    rest_local_pos: np.ndarray
    source_vertex_to_sim: np.ndarray
    last_world_pos: Optional[np.ndarray] = None


@dataclass
class _RigidJointRecord:
    obj: bpy.types.Object
    entity_id: int
    desc: XpbdRigidJointDesc  # Authored controls with the original body-local frames.
    broken: bool = False


@dataclass
class _CosseratRecord:
    entity_id: int
    state: CosseratInitialState


class XPBDWorldSession:
    """Drives all Unified XPBD World physics entities under one clock & substep orchestrator."""

    def __init__(
        self,
        context: bpy.types.Context,
        *,
        mode: str = "LIVE",
        frame_start: Optional[int] = None,
        frame_end: Optional[int] = None,
    ) -> None:
        self.scene = context.scene
        self.collection = context.collection or self.scene.collection
        self.wcfg = self.scene.xpbd_world
        self.mode = mode.upper()
        self.first = int(frame_start if frame_start is not None else (self.wcfg.bake_frame_start if self.wcfg.use_custom_frame_range else self.scene.frame_start))
        self.last = int(frame_end if frame_end is not None else (self.wcfg.bake_frame_end if self.wcfg.use_custom_frame_range else self.scene.frame_end))
        self.frames = max(1, self.last - self.first + 1)
        self.done = 0
        self.last_frame = self.first
        self.published = False
        self.fps = _scene_fps(self.scene)
        self.dt = 1.0 / max(1.0, self.fps)

        self.client: Optional[XpbdWorldClient] = None
        self.cloths: list[_ClothRecord] = []
        self.hairs: list[_HairRecord] = []
        self.rigids: list[_RigidRecord] = []
        self.soft_bodies: list[_SoftBodyRecord] = []
        self.rigid_joints: list[_RigidJointRecord] = []
        self._joint_sim_time = 0.0
        self._cosserat: list[_CosseratRecord] = []
        self.colliders: list[_ColliderRecord] = []
        self.fluid: Optional[_FluidRecord] = None
        self._rigid_by_obj_ptr: Dict[int, _RigidRecord] = {}
        self._cloth_by_obj_ptr: Dict[int, _ClothRecord] = {}
        self._pin_overrides: Dict[int, np.ndarray] = {}
        self.collider_report: Optional[ColliderTopologyReport] = None
        self._max_wetness_seen: float = 0.0
        self._last_step_ms: float = 0.0
        self.phase3_caps: int = 0

        self._build_world(context)
        _ACTIVE_WORLD_SESSIONS.add(self)

    @property
    def is_open(self) -> bool:
        return self.client is not None and self.client.is_open

    def get_cloth_record(self, obj: bpy.types.Object) -> Optional[_ClothRecord]:
        if obj is None or not is_rna_alive(obj):
            return None
        return self._cloth_by_obj_ptr.get(obj.as_pointer())

    def get_cloth_world_positions(self, obj: bpy.types.Object) -> Optional[np.ndarray]:
        rec = self.get_cloth_record(obj)
        if rec is None:
            return None
        if rec.last_world_pos is not None:
            return rec.last_world_pos
        return rec.mesh_data.rest_world_pos

    def set_cloth_pin_override(self, obj: bpy.types.Object, pin_targets_xyzw: Optional[np.ndarray]) -> None:
        rec = self.get_cloth_record(obj)
        if rec is None:
            return
        if pin_targets_xyzw is None:
            self._pin_overrides.pop(rec.entity_id, None)
        else:
            targets = np.ascontiguousarray(pin_targets_xyzw, dtype=np.float32)
            if targets.shape != (len(rec.mesh_data.pin_weights), 4):
                raise ValueError("Cloth pin overrides require one XYZW target per render vertex")
            self._pin_overrides[rec.entity_id] = targets

    def clear_cloth_pin_overrides(self) -> None:
        self._pin_overrides.clear()

    def _build_coupling_config(self) -> XpbdCouplingConfig:
        w = self.wcfg
        flags = 0
        if w.enable_fluid_cloth:
            flags |= XPBD_COUPLING_ENABLE_FLUID_CLOTH
        if w.enable_fluid_hair:
            flags |= XPBD_COUPLING_ENABLE_FLUID_HAIR
        if w.enable_cloth_rigid:
            flags |= XPBD_COUPLING_ENABLE_CLOTH_RIGID
        if w.enable_hair_rigid:
            flags |= XPBD_COUPLING_ENABLE_HAIR_RIGID
        cfg = XpbdCouplingConfig()
        cfg.flags = flags
        cfg.compliance = float(w.fluid_cloth_compliance)
        cfg.damping = float(w.cloth_rigid_friction)
        cfg.max_position_correction = float(w.max_position_correction)
        cfg.wetness_mass_gain = float(w.wetness_mass_scale)
        cfg.fluid_cloth_compliance = float(w.fluid_cloth_compliance)
        cfg.fluid_cloth_drag = float(w.fluid_cloth_drag)
        cfg.fluid_buoyancy = float(w.fluid_buoyancy)
        cfg.wetness_accumulation_rate = float(w.wetness_rate)
        cfg.wetness_mass_multiplier = float(w.wetness_mass_scale)
        cfg.max_effective_mass_ratio = float(w.max_effective_mass_ratio)
        cfg.cloth_rigid_compliance = float(w.cloth_rigid_compliance)
        cfg.cloth_rigid_friction = float(w.cloth_rigid_friction)
        cfg.max_rigid_mass_ratio = float(w.max_rigid_mass_ratio)
        return cfg

    def _ensure_liquid_display_object(self, fluid_rec: _FluidRecord, frame0_local: np.ndarray) -> bpy.types.Object:
        obj = self.wcfg.liquid_result
        if obj is None or not is_rna_alive(obj) or self.scene.objects.get(obj.name) != obj:
            mesh = bpy.data.meshes.new(WORLD_LIQUID_OBJ_NAME)
            mesh.vertices.add(fluid_rec.capacity)
            mesh.vertices.foreach_set("co", frame0_local.ravel())
            mesh.update()
            obj = bpy.data.objects.new(WORLD_LIQUID_OBJ_NAME, mesh)
            obj["gpuxpbd_world_liquid_result"] = True
            self.collection.objects.link(obj)
            self.wcfg.liquid_result = obj
        else:
            me = obj.data
            if len(me.vertices) != fluid_rec.capacity:
                new_me = bpy.data.meshes.new(WORLD_LIQUID_OBJ_NAME)
                new_me.vertices.add(fluid_rec.capacity)
                new_me.vertices.foreach_set("co", frame0_local.ravel())
                new_me.update()
                old_me = obj.data
                obj.data = new_me
                if old_me.users == 0:
                    bpy.data.meshes.remove(old_me)
            else:
                me.vertices.foreach_set("co", frame0_local.ravel())
                me.update()

        obj.location = fluid_rec.lower
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
        mod = obj.modifiers.get(DISPLAY_MODIFIER)
        if mod is None or mod.type != "NODES":
            if mod is not None:
                obj.modifiers.remove(mod)
            mod = obj.modifiers.new(DISPLAY_MODIFIER, "NODES")
        mod.node_group = _display_group()
        for sock_name, mult in (
            ("Particle Radius", 0.38),
            ("Surface Radius", 1.15),
            ("Liquid Voxel Size", 0.62),
        ):
            slot = liquid_display_input(mod, sock_name)
            if slot is not None:
                slot.value = fluid_rec.spacing * mult
        return obj

    def _build_world(self, context: bpy.types.Context) -> None:
        roster = discover_world_entities(self.scene)
        has_any = any(roster[k] for k in ("CLOTH", "HAIR", "FLUID_SOURCE", "FLUID_INFLOW", "RIGID_DYNAMIC", "SOFT_BODY", "RIGID_JOINT"))
        if not has_any:
            raise ValueError(
                "No Unified XPBD World entities found. Assign Physics Role (Cloth, Hair, Fluid Source/Inflow, Soft Body, Rigid Body, or Rigid Joint) to at least one object."
            )

        depsgraph = context.evaluated_depsgraph_get()
        gravity = tuple(self.scene.gravity) if (self.wcfg.use_scene_gravity and self.scene.use_gravity) else tuple(self.wcfg.gravity)

        has_fluid = bool(roster["FLUID_SOURCE"] or roster["FLUID_INFLOW"])
        fluid_rest_density = float(self.wcfg.fluid_rest_density)
        spacing = max(0.002, float(self.wcfg.fluid_spacing))

        # Pre-sample fluid particles so we know initial pool capacity
        fluid_pts_world: Optional[np.ndarray] = None
        fluid_vels_world: Optional[np.ndarray] = None
        fluid_emitters: list[XpbdFluidEmitterSample] = []
        fluid_outflows: list[XpbdFluidOutflow] = []
        fluid_lower = Vector((-1.0, -1.0, 0.0))
        fluid_size = Vector((2.0, 2.0, 2.0))
        fluid_capacity = 0
        fluid_collider_meshes = {}
        if has_fluid:
            fluid_obstacle_margin = max(0.0, float(self.scene.get("gpuxpbd_fluid_obstacle_margin", 0.0))) * spacing
            fluid_lower, fluid_size = _compute_world_fluid_bounds(
                self.wcfg,
                roster["FLUID_SOURCE"],
                roster["FLUID_INFLOW"],
                roster["CLOTH"],
                roster["RIGID_DYNAMIC"],
                depsgraph,
                spacing,
            )
            fluid_origin = np.asarray(tuple(fluid_lower), dtype=np.float32)
            pts_chunks: list[np.ndarray] = []
            vel_chunks: list[np.ndarray] = []
            default_vel = tuple(float(v) for v in self.wcfg.fluid_initial_velocity)
            for src in roster["FLUID_SOURCE"]:
                local_pts = sample_liquid_volume(src, depsgraph, fluid_lower, fluid_size, spacing)
                world_pts = local_pts + fluid_origin
                pts_chunks.append(world_pts)
                v_obj = tuple(float(x) for x in src.get("gpuxpbd_initial_velocity", default_vel))
                v_arr = np.empty_like(world_pts)
                v_arr[:, 0] = v_obj[0]
                v_arr[:, 1] = v_obj[1]
                v_arr[:, 2] = v_obj[2]
                vel_chunks.append(v_arr)

            fluid_pts_world = np.concatenate(pts_chunks) if pts_chunks else np.empty((0, 3), dtype=np.float32)
            fluid_vels_world = np.concatenate(vel_chunks) if vel_chunks else np.empty((0, 3), dtype=np.float32)
            # Source meshes can overlap walls and rocks. Seed only the free
            # volume, using the same evaluated triangles and clearance as the GPU.
            static_fluid_obstacles = []
            for collider in roster["COLLIDER"]:
                mesh = _extract_collider_mesh_world(collider, depsgraph)
                fluid_collider_meshes[collider] = mesh
                wverts, tris, _ = mesh
                cfg = collider.gpuxpbd
                margin = float(cfg.collider_margin) if cfg.use_collider_override else 0.008
                if not tris.size:
                    continue
                clearance = 0.5 * spacing + fluid_obstacle_margin + max(0.0, margin)
                if (collider.animation_data is None and collider.parent is None and not collider.constraints
                        and not collider.modifiers and collider.data.shape_keys is None):
                    static_fluid_obstacles.append((wverts, tris, clearance))
                keep = fluid_obstacle_keep_mask(fluid_pts_world, wverts, tris, clearance)
                fluid_pts_world = fluid_pts_world[keep]
                fluid_vels_world = fluid_vels_world[keep]

            jet_speed = 0.0
            for inf in roster["FLUID_INFLOW"]:
                ob_vel = tuple(float(x) for x in inf.get("gpuxpbd_inflow_velocity", (0.0, 0.0, -2.0)))
                ob_local = bool(inf.get("gpuxpbd_inflow_local_space", True))
                ob_start = max(0, int(inf.get("gpuxpbd_inflow_start", 0)))
                ob_end = int(inf.get("gpuxpbd_inflow_end", self.frames))
                samples, spd = sample_inflow_emitter(
                    inf, depsgraph, fluid_lower, fluid_size, spacing, ob_vel, ob_local, ob_start, ob_end
                )
                # Reject samples buried in static solids, including points
                # too deep for the GPU's narrow-band contact query.
                emitter_points = np.asarray([s.pos for s in samples], dtype=np.float32) + fluid_origin
                emitter_indices = np.arange(len(samples))
                for wverts, tris, clearance in static_fluid_obstacles:
                    keep = fluid_obstacle_keep_mask(emitter_points[emitter_indices], wverts, tris, clearance)
                    emitter_indices = emitter_indices[keep]
                if emitter_indices.size == 0:
                    warnings.warn(f"Fluid inflow '{inf.name}' is blocked by static colliders. Move its nozzle into free space.",
                                  RuntimeWarning, stacklevel=2)
                    continue
                jet_speed = max(jet_speed, spd)
                for i in emitter_indices:
                    s = samples[i]
                    em = XpbdFluidEmitterSample()
                    em.position[:] = tuple(emitter_points[i])
                    em.velocity[:] = (float(s.vel[0]), float(s.vel[1]), float(s.vel[2]))
                    em.frame_start = int(s.frame_start)
                    em.frame_end = int(s.frame_end)
                    fluid_emitters.append(em)

            for outf in roster["FLUID_OUTFLOW"]:
                box = extract_outflow_box(outf, depsgraph, fluid_lower, 0, max(self.frames, 10000))
                of = XpbdFluidOutflow()
                of.center[:] = (
                    float(box.center[0] + fluid_lower.x),
                    float(box.center[1] + fluid_lower.y),
                    float(box.center[2] + fluid_lower.z),
                )
                of.inverse_basis[:] = tuple(float(x) for x in box.inv_basis)
                of.frame_start = int(box.frame_start)
                of.frame_end = int(box.frame_end)
                fluid_outflows.append(of)

            init_n = len(fluid_pts_world)
            max_particles = int(self.wcfg.fluid_max_particles)
            if init_n > max_particles:
                raise ValueError(f"Max Fluid Particles ({max_particles:,}) is below the carved source count ({init_n:,})")
            if init_n == 0 and not fluid_emitters:
                raise ValueError("No fluid source or inflow samples remain outside the colliders")
            if fluid_emitters:
                layers_per_frame = max(0.5, (jet_speed * self.dt) / spacing)
                est = int(math.ceil(len(fluid_emitters) * layers_per_frame * max(self.frames, 30) * 1.2))
                fluid_capacity = min(max_particles, max(init_n + est, init_n + len(fluid_emitters) * 4))
            else:
                fluid_capacity = init_n

        est_cloth_pts = sum(len(o.data.vertices) for o in roster["CLOTH"])
        from ..geonodes import (
            ensure_curves_cache_modifier, ensure_gn_carrier_object, find_hair_stage,
            resolve_gn_cloth_settings, retire_hair_cache, update_gn_carrier_frame,
        )

        # Extract the same post-modifier guide proxy used by GN timeline
        # playback, before sizing the world buffers or publishing carriers.
        hair_inputs = []
        for obj in roster["HAIR"]:
            binding = find_hair_stage(obj)
            if binding is None:
                ensure_curves_cache_modifier(obj)
                binding = find_hair_stage(obj)
            if binding is None:
                raise RuntimeError(f"Could not create a Hair Dynamics boundary for '{obj.name}'")
            hair_inputs.append((obj, binding, extract_cloth_topology(obj, depsgraph)))
        est_hair_pts = sum(len(data.rest_world_pos) for _, _, data in hair_inputs)
        est_soft_pts = sum(len(o.data.vertices) for o in roster["SOFT_BODY"])
        est_cloth_pts += est_hair_pts + est_soft_pts
        init_cap = max(256, est_cloth_pts + fluid_capacity)

        self.client = XpbdWorldClient(
            backend=self.wcfg.backend,
            gravity=gravity,
            fixed_dt=self.dt,
            initial_particle_capacity=init_cap,
            initial_rigid_capacity=max(16, len(roster["RIGID_DYNAMIC"])),
            initial_constraint_capacity=max(1024, est_cloth_pts * 8),
        )
        self.phase3_caps = int(self.client.phase3_capabilities())
        info = self.client.get_info()
        bname = BACKEND_ENUM_TO_NAME.get(int(info.backend), str(info.backend))
        dev_name = info.device_name.decode("utf-8", errors="replace")
        self.wcfg.stat_backend_summary = f"{dev_name} | {bname} (ABI v10000)"

        # 1. Register 6-DOF Rigid Bodies first (so cloth/hair attachments can reference them)
        for obj in roster["RIGID_DYNAMIC"]:
            cfg = obj.gpuxpbd
            ev = obj.evaluated_get(depsgraph)
            mw = ev.matrix_world
            loc, rot_q, scale = mw.decompose()
            rest_rot_mode = obj.rotation_mode
            rest_rot_quat = obj.rotation_quaternion.copy()
            rest_rot_euler = obj.rotation_euler.copy()
            density = max(0.05, float(cfg.rigid_density_ratio) * (fluid_rest_density if has_fluid else 10.0))
            friction = float(cfg.rigid_friction)
            init_vel = tuple(float(x) for x in obj.get("gpuxpbd_initial_velocity", (0.0, 0.0, 0.0)))
            init_omega = tuple(float(x) for x in obj.get("gpuxpbd_initial_omega", (0.0, 0.0, 0.0)))

            if obj.type == "EMPTY":
                radius = max(0.005, float(ev.empty_display_size) * float(max(abs(scale.x), abs(scale.y), abs(scale.z))))
                rid = self.client.add_rigid_body(
                    position=(loc.x, loc.y, loc.z),
                    orientation_xyzw=(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                    linear_velocity=init_vel,
                    angular_velocity=init_omega,
                    shape_type=XPBD_RIGID_SHAPE_SPHERE,
                    radius=radius,
                    density=density,
                    friction=friction,
                    flags=XPBD_RIGID_FLAG_DYNAMIC,
                )
                rec = _RigidRecord(
                    obj=obj,
                    entity_id=rid,
                    is_mesh=False,
                    com_local_offset=Vector((0.0, 0.0, 0.0)),
                    rest_location=obj.location.copy(),
                    rest_rotation_mode=rest_rot_mode,
                    rest_rotation_quat=rest_rot_quat,
                    rest_rotation_euler=rest_rot_euler,
                )
            else:
                me = ev.to_mesh()
                if me is None:
                    continue
                try:
                    me.calc_loop_triangles()
                    nv = len(me.vertices)
                    nt = len(me.loop_triangles)
                    if nv < 4 or nt < 4:
                        raise ValueError(f"Rigid body mesh '{obj.name}' must be a closed manifold mesh")
                    vbuf = np.empty(nv * 3, dtype=np.float32)
                    tbuf = np.empty(nt * 3, dtype=np.uint32)
                    me.vertices.foreach_get("co", vbuf)
                    me.loop_triangles.foreach_get("vertices", tbuf)
                    local_scaled = vbuf.reshape((nv, 3)) * np.asarray((scale.x, scale.y, scale.z), dtype=np.float32)
                finally:
                    ev.to_mesh_clear()

                rid = self.client.add_rigid_body(
                    position=(loc.x, loc.y, loc.z),
                    orientation_xyzw=(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
                    linear_velocity=init_vel,
                    angular_velocity=init_omega,
                    shape_type=XPBD_RIGID_SHAPE_MESH,
                    vertices_xyz=local_scaled,
                    triangles=tbuf.reshape((nt, 3)),
                    density=density,
                    friction=friction,
                    flags=XPBD_RIGID_FLAG_DYNAMIC,
                )
                # Read back exact COM computed by sdf_inertia so Blender origin stays locked to mesh!
                st0 = self.client.read_rigid_state(rid)
                com0 = Vector((st0.com_inv_mass[0], st0.com_inv_mass[1], st0.com_inv_mass[2]))
                com_local = rot_q.inverted() @ (com0 - loc)
                rec = _RigidRecord(
                    obj=obj,
                    entity_id=rid,
                    is_mesh=True,
                    com_local_offset=com_local,
                    rest_location=obj.location.copy(),
                    rest_rotation_mode=rest_rot_mode,
                    rest_rotation_quat=rest_rot_quat,
                    rest_rotation_euler=rest_rot_euler,
                )

            rec.baked_locations.append((float(loc.x), float(loc.y), float(loc.z)))
            rec.baked_quats_wxyz.append((float(rot_q.w), float(rot_q.x), float(rot_q.y), float(rot_q.z)))
            self.rigids.append(rec)
            self._rigid_by_obj_ptr[obj.as_pointer()] = rec

        # 2. Register Phase 3 tetrahedral soft bodies.  Older DLLs simply
        # omit this optional role while the v1.0 world remains usable.
        if self.phase3_caps & XPBD_CAP_SOFT_BODY:
            for obj in roster["SOFT_BODY"]:
                cfg = obj.gpuxpbd
                soft_data = extract_soft_body_data(
                    obj,
                    depsgraph,
                    pin_group_name=str(getattr(cfg, "soft_pin_group", "")),
                    tet_resolution=int(getattr(cfg, "soft_tet_resolution", 8)),
                )
                soft_flags = 0
                if bool(getattr(cfg, "soft_enable_collision", True)):
                    soft_flags |= XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION
                if bool(getattr(cfg, "soft_enable_ground", True)):
                    soft_flags |= XPBD_SOFT_BODY_FLAG_ENABLE_GROUND
                if float(soft_data.pin_weights.max(initial=0.0)) > 0.0:
                    soft_flags |= XPBD_SOFT_BODY_FLAG_ENABLE_PINS
                eid = self.client.add_soft_body(
                    positions_xyz=soft_data.positions_world,
                    velocities_xyz=soft_data.velocities_world,
                    inverse_masses=soft_data.inverse_masses,
                    tet_indices=soft_data.tet_indices,
                    surface_triangles=soft_data.surface_triangles,
                    pin_weights=soft_data.pin_weights,
                    flags=soft_flags,
                    young_modulus=float(cfg.soft_young_modulus),
                    poisson_ratio=float(cfg.soft_poisson_ratio),
                    hydrostatic_compliance=float(cfg.soft_hydro_compliance),
                    deviatoric_compliance=float(cfg.soft_dev_compliance),
                    volume_scale=float(cfg.soft_volume_scale),
                    damping=float(cfg.soft_damping),
                    friction=float(cfg.soft_friction),
                    thickness=float(cfg.soft_thickness),
                )
                local_rest = world_to_local_points(soft_data.source_vertex_positions_world, obj.matrix_world)
                self.soft_bodies.append(
                    _SoftBodyRecord(
                        obj=obj,
                        entity_id=eid,
                        mesh_data=soft_data,
                        rest_local_pos=local_rest,
                        source_vertex_to_sim=soft_data.source_vertex_to_sim,
                        last_world_pos=soft_data.positions_world.copy(),
                    )
                )

        # 3. Register rigid joints only after every dynamic rigid body exists.
        if self.phase3_caps & XPBD_CAP_RIGID_JOINTS:
            for obj in roster["RIGID_JOINT"]:
                desc = _make_rigid_joint_desc(obj, depsgraph, self._rigid_by_obj_ptr)
                if desc is None:
                    continue
                jid = self.client.add_rigid_joint(desc)
                self.rigid_joints.append(_RigidJointRecord(obj=obj, entity_id=jid, desc=desc))
                obj["gpuxpbd_joint_id"] = int(jid)

        # 4. Register Cloth meshes
        for mat_idx, obj in enumerate(roster["CLOTH"]):
            cfg = obj.gpuxpbd
            with suspend_post_cloth_state(obj, mute_armature=False, auto_parent_armature=False):
                mdata = extract_cloth_topology(
                    obj,
                    depsgraph,
                    pin_group_name=cfg.pin_group,
                    invert_pin=bool(cfg.invert_pin),
                    enable_sewing=bool(cfg.enable_sewing),
                )
            flags = 0
            if cfg.enable_self_collision:
                flags |= XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION
            if cfg.enable_body_collision:
                flags |= XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION
            if cfg.enable_ground:
                flags |= XPBD_CLOTH_FLAG_ENABLE_GROUND
            if cfg.enable_pressure:
                flags |= XPBD_CLOTH_FLAG_ENABLE_PRESSURE
            if cfg.enable_tether:
                flags |= XPBD_CLOTH_FLAG_ENABLE_TETHER
            if cfg.hard_pin_mode:
                flags |= XPBD_CLOTH_FLAG_HARD_PINS

            eid = self.client.add_cloth(
                positions_xyz=mdata.rest_world_pos,
                triangles=mdata.triangles,
                sewing_edges=mdata.sewing_edges if (cfg.enable_sewing and mdata.sewing_edges.size > 0) else None,
                pin_weights=mdata.pin_weights,
                stretch_weights=mdata.stretch_comp_mult,
                bend_weights=mdata.bend_comp_mult,
                friction_weights=mdata.friction_mult,
                thickness_weights=mdata.thickness_mult,
                mass_weights=mdata.mass_mult,
                shrink_weights=mdata.shrink_mult,
                flags=flags,
                material_id=mat_idx,
                weld_tolerance=float(cfg.weld_distance) if cfg.weld_uv_seams else 0.0,
                stretch_compliance=float(cfg.stretch_compliance),
                bend_compliance=float(cfg.bend_compliance),
                sew_compliance=float(cfg.sew_compliance),
                pin_compliance=float(cfg.pin_compliance),
                constraint_damping=float(cfg.constraint_damping),
                thickness=float(cfg.cloth_thickness),
                friction=float(cfg.body_friction),
                tether_max_scale=float(cfg.tether_max_scale),
                tether_stiffness=float(cfg.tether_stiffness),
                volume_compliance=float(cfg.volume_compliance) if cfg.enable_pressure else -1.0,
                volume_scale=float(cfg.volume_scale),
                pressure=float(cfg.pressure) if cfg.enable_pressure else 0.0,
                air_drag=float(cfg.air_drag) if cfg.enable_wind else 0.0,
                air_lift=float(cfg.air_lift) if cfg.enable_wind else 0.0,
            )

            phase3_flags = 0
            if bool(getattr(cfg, "cloth_enable_plasticity", False)) and (self.phase3_caps & XPBD_CAP_CLOTH_PLASTICITY):
                phase3_flags |= XPBD_CLOTH_PHASE3_FLAG_ENABLE_PLASTICITY
            if bool(getattr(cfg, "cloth_enable_tearing", False)) and (self.phase3_caps & XPBD_CAP_CLOTH_TEARING):
                phase3_flags |= XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING
            if bool(getattr(cfg, "cloth_enable_tearing", False)) and bool(getattr(cfg, "cloth_enable_topology_split", False)) and (self.phase3_caps & XPBD_CAP_CLOTH_TEARING):
                phase3_flags |= XPBD_CLOTH_PHASE3_FLAG_ENABLE_TOPOLOGY_SPLIT
            if phase3_flags and (self.phase3_caps & (XPBD_CAP_CLOTH_PLASTICITY | XPBD_CAP_CLOTH_TEARING)):
                phase3_cfg = XpbdClothPhase3Config()
                phase3_cfg.flags = int(phase3_flags)
                phase3_cfg.stretch_yield_strain = float(cfg.cloth_stretch_yield)
                phase3_cfg.stretch_plastic_rate = float(cfg.cloth_stretch_plastic_rate)
                phase3_cfg.stretch_plastic_max = float(cfg.cloth_stretch_plastic_max)
                phase3_cfg.bend_yield_angle = float(cfg.cloth_bend_yield)
                phase3_cfg.bend_plastic_rate = float(cfg.cloth_bend_plastic_rate)
                phase3_cfg.bend_plastic_max = float(cfg.cloth_bend_plastic_max)
                # UI stores L/L0. The native threshold is tensile strain and
                # reserves zero for disabled. The minimum ratio means any extension.
                phase3_cfg.tear_stretch_threshold = max(
                    float(cfg.cloth_tear_stretch_threshold) - 1.0, float(np.finfo(np.float32).tiny)
                )
                phase3_cfg.tear_bend_threshold = float(cfg.cloth_tear_bend_threshold)
                phase3_cfg.max_tears_per_frame = int(cfg.cloth_max_tears_per_frame)
                phase3_cfg.enable_topology_split = int(bool(cfg.cloth_enable_topology_split))
                self.client.configure_cloth_phase3(eid, phase3_cfg)

            tearing = bool(phase3_flags & XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING)
            render_triangles, render_to_sim = (None, None)
            if self.phase3_caps & XPBD_CAP_CLOTH_TEARING:
                render_triangles, render_to_sim = self.client.copy_entity_topology(eid)

            # Optional cloth -> 6-DOF rigid body vertex attachment
            target_rb = getattr(cfg, "rigid_attach_target", None)
            if target_rb is not None and is_rna_alive(target_rb) and target_rb.as_pointer() in self._rigid_by_obj_ptr:
                rrec = self._rigid_by_obj_ptr[target_rb.as_pointer()]
                att_group = getattr(cfg, "rigid_attach_group", "").strip()
                att_w = extract_vertex_group_weights(obj, mdata.rest_world_pos.shape[0], att_group) if att_group else None
                if att_w is not None:
                    idx = np.flatnonzero(att_w >= 0.5).astype(np.uint32)
                    if idx.size > 0:
                        render_ids = idx
                        if render_to_sim is not None:
                            idx, first = np.unique(render_to_sim[render_ids], return_index=True)
                            render_ids = render_ids[first]
                        st0 = self.client.read_rigid_state(rrec.entity_id)
                        com0 = Vector((st0.com_inv_mass[0], st0.com_inv_mass[1], st0.com_inv_mass[2]))
                        rot0 = Quaternion((st0.rot_xyzw[3], st0.rot_xyzw[0], st0.rot_xyzw[1], st0.rot_xyzw[2]))
                        inv_rot0 = rot0.inverted()
                        offsets = np.empty((idx.size, 3), dtype=np.float32)
                        for k, vi in enumerate(render_ids):
                            wp = Vector(mdata.rest_world_pos[int(vi)])
                            lo_v = inv_rot0 @ (wp - com0)
                            offsets[k] = (lo_v.x, lo_v.y, lo_v.z)
                        self.client.attach_particles_to_rigid(
                            eid,
                            rrec.entity_id,
                            idx,
                            offsets,
                            compliance=float(getattr(cfg, "rigid_attach_compliance", 1e-6)),
                        )

            from ..geonodes import ensure_gn_carrier_object, find_gn_cloth_binding, update_gn_carrier_frame

            gn_bind = find_gn_cloth_binding(obj)
            gn_car = None
            if gn_bind is not None:
                gn_car = ensure_gn_carrier_object(
                    self.scene, obj, mdata.rest_world_pos, mdata.triangles, binding=gn_bind
                )
                update_gn_carrier_frame(gn_car, mdata.rest_world_pos, np.ones(mdata.rest_world_pos.shape[0], dtype=np.float32))
                gn_bind.ensure_cache_active(True)

            stab_mon = StabilityMonitor(
                mdata.rest_world_pos,
                mdata.triangles,
                start_frame=self.first,
                pin_weights=mdata.pin_weights,
            )
            stab_mon.update(self.first, mdata.rest_world_pos)
            cfg.stat_sim_verts = int(mdata.rest_world_pos.shape[0])

            rec = _ClothRecord(
                obj=obj,
                entity_id=eid,
                mesh_data=mdata,
                rest_local_pos=mdata.base_local_pos.copy(),
                peak_wetness=np.zeros(mdata.rest_world_pos.shape[0], dtype=np.float32),
                last_world_pos=mdata.rest_world_pos.copy(),
                stability=stab_mon,
                gn_binding=gn_bind,
                gn_carrier=gn_car,
                tearing=tearing,
                render_to_sim=render_to_sim,
                render_triangles=render_triangles,
            )
            if tearing and gn_car is None:
                # Native topology omits triangles collapsed by welding. Keep
                # the original polygon and loop rows of each surviving triangle.
                sim_triangles = render_to_sim[mdata.triangles]
                valid = (sim_triangles[:, 0] != sim_triangles[:, 1]) & (sim_triangles[:, 1] != sim_triangles[:, 2]) & (
                    sim_triangles[:, 2] != sim_triangles[:, 0]
                )
                loops = obj.data.loop_triangles
                faces = np.empty(len(loops), dtype=np.int32)
                corners = np.empty(len(loops) * 3, dtype=np.int32)
                loops.foreach_get("polygon_index", faces)
                loops.foreach_get("loops", corners)
                rec.face_sources = faces[valid]
                rec.corner_sources = corners.reshape(-1, 3)[valid].ravel()
            if self.mode == "BAKE":
                pc2_path = Path(bpy.path.abspath(cfg.custom_cache_path)) if cfg.custom_cache_path.strip() else default_cache_path_for_object(obj)
                rec.pc2_path = pc2_path
                rec.writer = Pc2StreamWriter(pc2_path, mdata.rest_world_pos.shape[0], self.first)
                rec.writer.append_frame(mdata.rest_world_pos if gn_car is not None else mdata.base_local_pos)
            self.cloths.append(rec)
            self._cloth_by_obj_ptr[obj.as_pointer()] = rec

        # 3. Register Hair Curves, using the guide proxy when requested.
        for h_idx, (obj, binding, data) in enumerate(hair_inputs):
            cfg = obj.gpuxpbd
            settings = resolve_gn_cloth_settings(binding, data.gn_raw_stretch, data.gn_raw_bend,
                data.gn_raw_friction, data.gn_raw_radius, data.gn_raw_mass, data.gn_raw_shrink)
            world_pts = data.rest_world_pos
            pin_w = data.pin_weights
            gb = data.guide_binding
            offsets = np.arange(0, len(world_pts) + gb.guide_points, gb.guide_points,
                                dtype=np.uint32) if gb is not None else None
            pendulum_mode = bool(gb is not None and float(settings.hair_shape_retention) >= 0.55)
            if pendulum_mode:
                # Real-gravity pendulum hair regime (proven on 5M XPBD baseline):
                # - Keeps real downward gravity active at all times (never cancels to 0G on upright spins)
                # - Uses standalone XPBD_HAIR_FLAG_REST_CHORDS + native dihedral bending to preserve curls/plaits
                # - Avoids frame_velocity centrifugal tip-speed injection so hair swings tangentially & hangs down.
                hflags = XPBD_HAIR_FLAG_REST_CHORDS if (self.phase3_caps & XPBD_CAP_HAIR_REST_CHORDS) else 0
                m_g, k_g = int(gb.num_guides), int(gb.guide_points)
                pin_gk = np.asarray(pin_w, dtype=np.float32).reshape(m_g, k_g)
                pts_gk = np.asarray(world_pts, dtype=np.float32).reshape(m_g, k_g, 3)
                out_pin = np.zeros_like(pin_gk)
                ties_arr = gb.guide_tie_groups if gb.guide_tie_groups is not None else np.zeros(m_g, dtype=np.int32)
                r_pins_base = max(2, int(gb.root_pin_points))
                for gi in range(m_g):
                    k_min = 2 if ties_arr[gi] > 0 else r_pins_base
                    k_cap = min(k_g - 1, k_min - 1)
                    while k_cap + 1 < k_g and float(pin_gk[gi, k_cap + 1]) >= 0.85:
                        k_cap += 1
                    if k_cap >= k_g - 3:
                        out_pin[gi, :] = 1.0
                        continue
                    out_pin[gi, :k_cap + 1] = 1.0
                    l_arc = max(float(np.linalg.norm(np.diff(pts_gk[gi, k_cap:], axis=0), axis=1).sum()), 1e-4)
                    bang_keep = float(np.clip(0.18 / max(l_arc, 0.09), 1.0, 1.85))
                    n_free = k_g - (k_cap + 1)
                    if n_free >= 1:
                        out_pin[gi, k_cap + 1] = min(0.090, 0.030 * bang_keep)
                    if n_free >= 2:
                        out_pin[gi, k_cap + 2] = min(0.028, 0.0088 * bang_keep)
                    if n_free >= 3:
                        out_pin[gi, k_cap + 3:] = np.linspace(0.0017, 0.00060, n_free - 2, dtype=np.float32) * bang_keep
                pin_w = np.ascontiguousarray(out_pin.ravel(), dtype=np.float32)
            else:
                hflags = XPBD_HAIR_FLAG_COMPLIANT_PINS
                if "scalp_gather_end" in obj.data.attributes and settings.hair_shape_retention > 0:
                    hflags |= XPBD_HAIR_FLAG_AUTHORED_REST
                if gb is not None and ("scalp_gather_end" in obj.data.attributes or gb.structure_gather is not None):
                    if not self.phase3_caps & XPBD_CAP_HAIR_REST_CHORDS:
                        raise RuntimeError("The native XPBD library must be rebuilt for sculpted hair spines.")
                    hflags |= XPBD_HAIR_FLAG_REST_CHORDS
            if settings.enable_self_collision:
                hflags |= XPBD_HAIR_FLAG_ENABLE_SELF_COLLISION
            if settings.enable_body_collision:
                hflags |= XPBD_HAIR_FLAG_ENABLE_BODY_COLLISION
            if settings.enable_ground:
                hflags |= XPBD_HAIR_FLAG_ENABLE_GROUND
            if settings.enable_tether:
                hflags |= XPBD_HAIR_FLAG_ENABLE_TETHER
            segments = np.ascontiguousarray(data.triangles[:, :2], dtype=np.uint32) if offsets is None else None
            cohesion = None
            links = hair_cohesion_links(gb) if gb is not None else None
            if links is not None:
                if not self.phase3_caps & XPBD_CAP_HAIR_COHESION:
                    raise RuntimeError("The native XPBD library must be rebuilt for tied hair.")
                pairs, compliance, slack = links
                cohesion = np.empty(len(pairs), dtype=HAIR_COHESION_DTYPE)
                cohesion["first"], cohesion["second"] = pairs.T
                cohesion["compliance"], cohesion["slack"] = compliance, slack
            eff_tether_max = 1.06 if pendulum_mode else float(settings.tether_max_scale)
            eff_tether_stiff = 0.90 if pendulum_mode else float(settings.tether_stiffness)
            eff_air_drag = max(0.28, float(settings.air_drag)) if pendulum_mode else (float(settings.air_drag) if settings.enable_wind else 0.0)
            eff_air_lift = 0.03 if pendulum_mode else (float(settings.air_lift) if settings.enable_wind else 0.0)
            eff_root_stiff = min(0.58, float(settings.hair_root_stiffness)) if pendulum_mode else float(settings.hair_root_stiffness)
            eid = self.client.add_hair(
                positions_xyz=world_pts, strand_offsets=offsets, segment_indices=segments, cohesion=cohesion,
                pin_weights=pin_w, flags=hflags, material_id=100 + h_idx,
                root_stiffness=eff_root_stiff,
                shape_retention=float(settings.hair_shape_retention),
                tip_taper=float(settings.hair_tip_taper),
                self_collision_radius=float(settings.cloth_thickness),
                friction=float(settings.friction), thickness=float(settings.cloth_thickness),
                linear_damping=float(settings.damping),
                constraint_damping=float(settings.constraint_damping),
                tether_max_scale=eff_tether_max,
                tether_stiffness=eff_tether_stiff,
                air_drag=eff_air_drag,
                air_lift=eff_air_lift,
            )
            if bool(getattr(cfg, "hair_enable_cosserat", False)) and (self.phase3_caps & XPBD_CAP_COSSERAT_HAIR):
                if offsets is None:
                    breaks = np.flatnonzero(np.diff(segments[:, 0]) != 1) + 1
                    offsets = np.concatenate(([0], segments[breaks, 0], [len(world_pts)])).astype(np.uint32)
                cos_state = compute_cosserat_initial_state(world_pts, offsets)
                cos_cfg = XpbdHairCosseratConfig()
                cos_cfg.flags = (
                    XPBD_HAIR_COSSERAT_FLAG_ENABLE
                    | XPBD_HAIR_COSSERAT_FLAG_USE_INITIAL_ORIENTATIONS
                    | XPBD_HAIR_COSSERAT_FLAG_USE_REST_DARBOUX
                )
                cos_cfg.segment_count = int(cos_state.segment_count)
                cos_cfg.stretch_shear_compliance = float(cfg.hair_cosserat_stretch_shear_compliance)
                cos_cfg.bend_compliance = float(cfg.hair_cosserat_bend_compliance)
                cos_cfg.twist_compliance = float(cfg.hair_cosserat_twist_compliance)
                cos_cfg.angular_damping = float(cfg.hair_cosserat_angular_damping)
                cos_cfg.frame_inertia_scale = float(cfg.hair_cosserat_frame_inertia_scale)
                cos_cfg.rest_twist_rate = float(cfg.hair_cosserat_rest_twist_rate)
                orient_flat = np.ascontiguousarray(cos_state.orientations_xyzw.reshape(-1), dtype=np.float32)
                rest_flat = np.ascontiguousarray(cos_state.rest_darboux_xyz.reshape(-1), dtype=np.float32)
                cos_cfg.initial_orientations_xyzw = orient_flat.ctypes.data_as(C.POINTER(C.c_float))
                cos_cfg.rest_darboux_xyz = rest_flat.ctypes.data_as(C.POINTER(C.c_float))
                self.client.configure_hair_cosserat(eid, cos_cfg)
                cos_state.orientations_xyzw = orient_flat.reshape((-1, 4))
                cos_state.rest_darboux_xyz = rest_flat.reshape((-1, 3))
                self._cosserat.append(_CosseratRecord(entity_id=eid, state=cos_state))
            retire_hair_cache(binding)
            carrier = ensure_gn_carrier_object(self.scene, obj, world_pts, data.triangles,
                                               binding, gb, data.hair_stage)
            update_gn_carrier_frame(carrier, world_pts)
            binding.ensure_cache_active(True)
            pins = np.empty((len(world_pts), 4), dtype=np.float32)
            pins[:, :3] = world_pts
            pins[:, 3] = pin_w
            cfg.stat_sim_verts = len(world_pts)
            stabilizer = HairBundleStabilizer.from_binding(gb, data.base_local_pos, pin_w) if gb is not None else None
            record = _HairRecord(obj, eid, data, binding, carrier, pins,
                                 np.asarray(obj.matrix_world, dtype=np.float32).copy(),
                                 stabilizer=stabilizer)
            self.hairs.append(record)
            if self.mode == "BAKE":
                path = cfg.custom_cache_path.strip()
                record.pc2_path = Path(bpy.path.abspath(path)) if path else default_cache_path_for_object(obj)
                record.writer = Pc2StreamWriter(record.pc2_path, len(world_pts), self.first)

        # 4. Register Fluid Domain
        if has_fluid and fluid_pts_world is not None:
            particle_radius = 0.5 * spacing
            fid = self.client.add_fluid_domain(
                positions_xyz=fluid_pts_world,
                velocities_xyz=fluid_vels_world,
                particle_radius=particle_radius,
                rest_density=fluid_rest_density,
                compliance=float(self.wcfg.fluid_compliance),
                viscosity=float(self.wcfg.fluid_viscosity),
                vorticity=float(self.wcfg.fluid_vorticity),
                pair_separation=float(self.wcfg.fluid_pair_separation) * spacing,
                xsph_blend=float(self.wcfg.fluid_viscosity),
                surface_tension=float(self.scene.get("gpuxpbd_fluid_surface_tension", 0.0)),
                obstacle_margin=fluid_obstacle_margin,
                obstacle_friction=float(self.scene.get("gpuxpbd_fluid_obstacle_friction", 0.05)),
                domain_lower=(fluid_lower.x, fluid_lower.y, fluid_lower.z),
                domain_upper=(fluid_lower.x + fluid_size.x, fluid_lower.y + fluid_size.y, fluid_lower.z + fluid_size.z),
                initial_velocity=tuple(float(x) for x in self.wcfg.fluid_initial_velocity),
                emitters=fluid_emitters or None,
                outflows=fluid_outflows or None,
                capacity=fluid_capacity,
            )
            frame0_local = np.empty((fluid_capacity, 3), dtype=np.float32)
            frame0_local[:, 0] = 0.0
            frame0_local[:, 1] = 0.0
            frame0_local[:, 2] = np.float32(FLUID_INACTIVE_Z * spacing)
            init_n = int(fluid_pts_world.shape[0])
            if init_n > 0:
                frame0_local[:init_n] = fluid_pts_world - np.asarray((fluid_lower.x, fluid_lower.y, fluid_lower.z), dtype=np.float32)

            frec = _FluidRecord(
                entity_id=fid,
                lower=fluid_lower.copy(),
                size=fluid_size.copy(),
                spacing=spacing,
                particle_radius=particle_radius,
                initial_count=init_n,
                capacity=fluid_capacity,
                dynamic_topology=bool(fluid_emitters or fluid_outflows),
                frame0_local=frame0_local,
            )
            if self.mode == "BAKE":
                if bpy.data.is_saved and bpy.data.filepath:
                    blend = Path(bpy.data.filepath)
                    fdir = blend.parent / f"blendcache_{blend.stem}_gpuxpbd_world"
                else:
                    fdir = Path(bpy.app.tempdir) / "gpu_xpbd_world_cache"
                fdir.mkdir(parents=True, exist_ok=True)
                frec.pc2_path = fdir / "xpbd_world_liquid.pc2"
                frec.writer = Pc2StreamWriter(frec.pc2_path, fluid_capacity, self.first)
                frec.writer.append_frame(frame0_local)
            else:
                frec.live_obj = self._ensure_liquid_display_object(frec, frame0_local)
            self.fluid = frec

        # 5. Register Colliders & Run Collider Topology Diagnostics
        diag_verts_chunks: list[np.ndarray] = []
        diag_tris_chunks: list[np.ndarray] = []
        diag_v_off = 0
        for obj in roster["COLLIDER"]:
            mesh = fluid_collider_meshes.get(obj)
            wverts, tris, _ = mesh if mesh is not None else _extract_collider_mesh_world(obj, depsgraph)
            if wverts.shape[0] == 0 or tris.shape[0] == 0:
                continue
            cfg = obj.gpuxpbd
            margin = float(cfg.collider_margin) if cfg.use_collider_override else 0.008
            friction = float(cfg.collider_friction) if cfg.use_collider_override else 0.35
            cid = self.client.add_collider(
                vertices_xyz=wverts,
                triangles=tris,
                flags=XPBD_COLLIDER_FLAG_RIGID if obj.animation_data is not None else XPBD_COLLIDER_FLAG_STATIC,
                margin=margin,
                friction=friction,
            )
            ev = obj.evaluated_get(depsgraph)
            self.colliders.append(
                _ColliderRecord(
                    obj=obj,
                    entity_id=cid,
                    expected_verts=int(wverts.shape[0]),
                    last_mw=np.asarray(ev.matrix_world, dtype=np.float32).copy(),
                )
            )
            diag_verts_chunks.append(wverts)
            diag_tris_chunks.append(tris.astype(np.int64) + diag_v_off)
            diag_v_off += int(wverts.shape[0])

        comb_cv = np.vstack(diag_verts_chunks) if diag_verts_chunks else None
        comb_ct = np.vstack(diag_tris_chunks) if diag_tris_chunks else None
        self.collider_report = analyze_collider_topology(comb_cv, comb_ct)
        for rec in self.cloths:
            if is_rna_alive(rec.obj):
                rec.obj.gpuxpbd.stat_collider_warning = bool(self.collider_report.has_warning)
                rec.obj.gpuxpbd.stat_collider_summary = self.collider_report.summary
        for hrec in self.hairs:
            if is_rna_alive(hrec.obj):
                hrec.obj.gpuxpbd.stat_collider_warning = bool(self.collider_report.has_warning)
                hrec.obj.gpuxpbd.stat_collider_summary = self.collider_report.summary

        # 6. Upload Force Fields & Coupling Matrix
        fields = _extract_force_fields(self.scene, depsgraph, include_hair=bool(self.hairs))
        self.client.set_force_fields(fields)
        self.client.set_coupling_matrix(self._build_coupling_config())
        self._initialize_hair_rest(fields)
        self.done = 1

    def _restore_bake_hair_viewport(self) -> None:
        saved = getattr(self, "_bake_saved_hair_hide_vp", None)
        if not saved:
            return
        self._bake_saved_hair_hide_vp = []
        from .. import geonodes as _gn
        try:
            for rec in self.hairs:
                rec.bake_fast_suspended = False
            for ob, orig_hv in saved:
                if is_rna_alive(ob):
                    ob.hide_viewport = orig_hv
        finally:
            if getattr(self, "_bake_hair_depth_held", False):
                self._bake_hair_depth_held = False
                _gn._HAIR_SAMPLE_DEPTH = max(0, _gn._HAIR_SAMPLE_DEPTH - 1)

    def _initialize_hair_rest(self, fields) -> None:
        # Co-rotating rest-equilibrium preload R_pins(t) * (-g_world) holds the
        # authored groom in exact 0 m/s^2 equilibrium at upright rest without
        # distorting short side locks via a blind multi-second pre-roll.
        for rec in self.hairs:
            if rec.writer is not None:
                rec.writer.append_frame(rec.mesh_data.rest_world_pos)

        if self.mode == "BAKE" and self.hairs:
            from .. import geonodes as _gn
            dg = bpy.context.evaluated_depsgraph_get()
            saved: list[Tuple[bpy.types.Object, bool]] = []
            seen_ptrs: set[int] = set()

            def _save_hv(ob: bpy.types.Object, new_hv: bool) -> None:
                ptr = ob.as_pointer()
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    saved.append((ob, bool(ob.hide_viewport)))
                ob.hide_viewport = new_hv

            any_suspended = False
            _gn._HAIR_SAMPLE_DEPTH += 1
            self._bake_hair_depth_held = True
            try:
                for rec in self.hairs:
                    st = rec.mesh_data.hair_stage
                    if (
                        st is None
                        or not st.rigid_local_ok
                        or rec.obj.animation_data is not None
                        or len(rec.obj.constraints) > 0
                        or (st.donor is not None and (st.donor.animation_data is not None or len(st.donor.constraints) > 0))
                    ):
                        continue
                    if rec.obj.parent is None:
                        rec.bake_static_mw = np.asarray(rec.obj.evaluated_get(dg).matrix_world, dtype=np.float32).copy()
                    elif rec.obj.parent_type == "OBJECT" and rec.obj.parent.type != "CURVES":
                        drv = rec.obj.parent
                        _save_hv(drv, False)
                        dg_drv = bpy.context.evaluated_depsgraph_get()
                        drv_mw = drv.evaluated_get(dg_drv).matrix_world
                        obj_mw = rec.obj.evaluated_get(dg_drv).matrix_world
                        rec.bake_driver_obj = drv
                        rec.bake_driver_to_obj_mw = np.asarray(drv_mw.inverted() @ obj_mw, dtype=np.float32)
                    else:
                        continue
                    _save_hv(rec.obj, True)
                    if st.donor is not None and st.donor.type == "CURVES":
                        _save_hv(st.donor, True)
                    rec.bake_fast_suspended = True
                    any_suspended = True
                self._bake_saved_hair_hide_vp = saved
                if not any_suspended:
                    self._restore_bake_hair_viewport()
            except Exception:
                self._bake_saved_hair_hide_vp = saved
                self._restore_bake_hair_viewport()
                raise

    def _sync_inputs_for_frame(self, depsgraph: bpy.types.Depsgraph) -> None:
        assert self.client is not None
        # Update animated colliders
        for crec in self.colliders:
            if not is_rna_alive(crec.obj):
                continue
            ev = crec.obj.evaluated_get(depsgraph)
            cur_mw = np.asarray(ev.matrix_world, dtype=np.float32)
            has_mods = any(m.show_viewport for m in crec.obj.modifiers)
            if not has_mods and crec.last_mw is not None and np.array_equal(cur_mw, crec.last_mw):
                continue
            wverts, _, _ = _extract_collider_mesh_world(crec.obj, depsgraph)
            if wverts.shape[0] == crec.expected_verts:
                self.client.update_collider_mesh(crec.entity_id, wverts)
                crec.last_mw = cur_mw.copy()

        # Blender authoring and grab targets are in render order. The native
        # pin upload is in simulation order, even on welded or split cloth.
        for rec in self.cloths:
            if not is_rna_alive(rec.obj):
                continue
            override = self._pin_overrides.get(rec.entity_id)
            if override is not None:
                targets = override
            else:
                weights = rec.mesh_data.pin_weights
                if not np.any(weights) and rec.last_pins is None:
                    continue
                positions = self._sample_cloth_frame_pins(rec, depsgraph)
                targets = np.column_stack((positions, weights)).astype(np.float32, copy=False)
            pins = _pack_cloth_pins(targets, rec.render_to_sim)
            if rec.last_pins is None or not np.array_equal(pins, rec.last_pins):
                self.client.update_pins(rec.entity_id, pins)
                rec.last_pins = pins.copy()

        for rec in self.hairs:
            if not is_rna_alive(rec.obj):
                continue
            data = rec.mesh_data
            if rec.bake_fast_suspended:
                if rec.bake_driver_obj is not None and is_rna_alive(rec.bake_driver_obj) and rec.bake_driver_to_obj_mw is not None:
                    drv_mw = np.asarray(rec.bake_driver_obj.evaluated_get(depsgraph).matrix_world, dtype=np.float32)
                    cur_mw = drv_mw @ rec.bake_driver_to_obj_mw
                else:
                    cur_mw = rec.bake_static_mw
                if cur_mw is not None and not np.array_equal(cur_mw, rec.last_mw):
                    rec.last_mw[:] = cur_mw
                    pin_positions = transform_points(data.base_local_pos, cur_mw, out=np.ascontiguousarray(rec.pin_targets[:, :3]))
                    rec.pin_targets[:, :3] = pin_positions
                    self.client.update_pins(rec.entity_id, rec.pin_targets)
                continue
            pin_positions, moved = sample_cloth_skinned_world_positions_ex(
                rec.obj, depsgraph, data.base_local_pos, data.has_pre_deformers,
                out=np.ascontiguousarray(rec.pin_targets[:, :3]), last_mw=rec.last_mw,
                guide_binding=data.guide_binding, hair_stage=data.hair_stage,
            )
            if moved:
                rec.pin_targets[:, :3] = pin_positions
                self.client.update_pins(rec.entity_id, rec.pin_targets)

        # Update soft-body pin targets from the evaluated mesh when a pin
        # group is present.  Re-extraction is intentional: animated modifiers
        # must not silently pin against stale object-space coordinates.
        for srec in self.soft_bodies:
            if not is_rna_alive(srec.obj) or float(srec.mesh_data.pin_weights.max(initial=0.0)) <= 0.0:
                continue
            cfg = srec.obj.gpuxpbd
            current = extract_soft_body_data(
                srec.obj,
                depsgraph,
                pin_group_name=str(getattr(cfg, "soft_pin_group", "")),
                tet_resolution=int(getattr(cfg, "soft_tet_resolution", 8)),
            )
            if current.positions_world.shape[0] != srec.mesh_data.positions_world.shape[0]:
                raise RuntimeError(f"Soft-body topology changed during a frame for '{srec.obj.name}'")
            targets = np.empty((current.positions_world.shape[0], 4), dtype=np.float32)
            targets[:, :3] = current.positions_world
            targets[:, 3] = current.pin_weights
            self.client.update_pins(srec.entity_id, targets)

        for jrec in self.rigid_joints:
            if jrec.broken or not is_rna_alive(jrec.obj):
                continue
            authored = XpbdRigidJointDesc.from_buffer_copy(jrec.desc)
            joint = jrec.obj.evaluated_get(depsgraph)
            _set_joint_options(authored, joint.gpuxpbd)
            if authored.body_b == 0:
                # Only the world endpoint follows the empty after binding.
                mw = joint.matrix_world
                frame = mw.to_quaternion()
                old_frame = jrec.desc.local_frame_b_xyzw
                if sum(a * b for a, b in zip((frame.x, frame.y, frame.z, frame.w), old_frame)) < 0.0:
                    frame.negate()
                _set_joint_frame(authored, "b", mw.translation, frame)
            if bytes(authored) == bytes(jrec.desc):
                continue
            update = XpbdRigidJointDesc.from_buffer_copy(authored)
            # The native update starts a new drive epoch. Supply the target at
            # the current simulated time to preserve the motor's time origin.
            if update.flags & XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR:
                for axis in range(6):
                    update.drive_target[axis] += authored.drive_velocity[axis] * self._joint_sim_time
            self.client.update_rigid_joint(jrec.entity_id, update)
            jrec.desc = authored

        # Update dynamic force fields & coupling settings live
        self.client.set_force_fields(_extract_force_fields(self.scene, depsgraph, include_hair=bool(self.hairs)))
        self.client.set_coupling_matrix(self._build_coupling_config())

    def _sync_soft_body_output(self, rec: _SoftBodyRecord) -> None:
        if not is_rna_alive(rec.obj):
            return
        world_pos = np.asarray(self.client.read_positions(rec.entity_id), dtype=np.float32)
        if world_pos.ndim != 2 or world_pos.shape[1] < 3:
            raise RuntimeError(f"Soft body '{rec.obj.name}' returned an invalid position buffer")
        world_pos = world_pos[:, :3]
        source_count = len(rec.obj.data.vertices)
        if world_pos.shape[0] == source_count:
            source_world = world_pos
        elif world_pos.shape[0] == rec.mesh_data.positions_world.shape[0]:
            source_world = world_pos[rec.source_vertex_to_sim]
        else:
            raise RuntimeError(
                f"Soft body '{rec.obj.name}' render buffer has {world_pos.shape[0]} vertices; "
                f"expected source count {source_count} or simulation count {rec.mesh_data.positions_world.shape[0]}"
            )
        local = world_to_local_points(source_world, rec.obj.matrix_world)
        if len(rec.obj.data.vertices) == local.shape[0]:
            rec.obj.data.vertices.foreach_set("co", local.ravel())
            rec.obj.data.update()
            rec.obj.update_tag()
        rec.last_world_pos = world_pos.copy()
        rec.obj.gpuxpbd.stat_sim_verts = int(rec.mesh_data.positions_world.shape[0])

    def _sample_cloth_frame_pins(self, rec: _ClothRecord, depsgraph) -> np.ndarray:
        data = rec.source_data or rec.mesh_data
        if not data.has_pre_deformers:
            return transform_points(rec.mesh_data.base_local_pos, rec.obj.evaluated_get(depsgraph).matrix_world)
        obj = rec.obj
        if rec.untorn_mesh is not None:
            display = obj.data
            obj.data = rec.untorn_mesh
            try:
                depsgraph.update()
                source_pins = sample_cloth_skinned_world_positions(obj, depsgraph, data.base_local_pos, True)
            finally:
                obj.data = display
            return source_pins[rec.source_vertices]
        # Direct LIVE writeback has already deformed the base mesh. Sample
        # pre-deformers on the authored coordinates to avoid feeding back the
        # previous frame's simulation as a pin input.
        if self.mode == "LIVE" and rec.tearing and rec.gn_binding is None:
            mesh = obj.data
            saved = np.empty(data.base_local_pos.size, dtype=np.float32)
            mesh.vertices.foreach_get("co", saved)
            try:
                mesh.vertices.foreach_set("co", data.base_local_pos.ravel())
                mesh.update()
                depsgraph.update()
                return sample_cloth_skinned_world_positions(obj, depsgraph, data.base_local_pos, True)
            finally:
                mesh.vertices.foreach_set("co", saved)
                mesh.update()
        source_pins = sample_cloth_skinned_world_positions(obj, depsgraph, data.base_local_pos, True)
        return source_pins if rec.source_vertices is None else source_pins[rec.source_vertices]

    def _replace_torn_mesh(self, rec: _ClothRecord, local, triangles, parents, sewing_edges) -> None:
        obj = rec.obj
        old = obj.data
        mesh = bpy.data.meshes.new(f"{obj.name} Torn Cloth")
        try:
            mesh.from_pydata(local.tolist(), sewing_edges.tolist(), triangles.tolist())
            mesh.update()
            _copy_torn_mesh_attributes(old, mesh, parents, rec.face_sources, rec.corner_sources)
            definitions = [(group.name, group.lock_weight) for group in obj.vertex_groups]
            active_index = obj.vertex_groups.active_index
            active_material_index = obj.active_material_index
            materials = [(slot.link, slot.material) for slot in obj.material_slots]
            assignments = {}
            for vertex, parent in enumerate(parents):
                for g in old.vertices[int(parent)].groups:
                    assignments.setdefault((g.group, g.weight), []).append(vertex)
            obj.data = mesh
            groups = []
            for name, lock in definitions:
                vg = obj.vertex_groups.get(name)
                if vg is None:
                    vg = obj.vertex_groups.new(name=name)
                vg.lock_weight = lock
                groups.append(vg)
            for (group, weight), vertices in assignments.items():
                groups[group].add(vertices, weight, "REPLACE")
            if groups:
                obj.vertex_groups.active_index = active_index
            for slot, (link, material) in zip(obj.material_slots, materials):
                if link == "OBJECT":
                    slot.link = link
                    slot.material = material
            obj.active_material_index = active_material_index
        except Exception:
            if obj.data == mesh:
                obj.data = old
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
            raise
        if rec.untorn_mesh is None:
            rec.untorn_mesh = old
            old.vertices.foreach_set("co", rec.rest_local_pos.ravel())
            old.update()
        elif old.users == 0:
            bpy.data.meshes.remove(old)
        rec.face_sources = np.arange(len(triangles), dtype=np.intp)
        rec.corner_sources = np.arange(triangles.size, dtype=np.intp)
        obj.update_tag()

    def _sync_cloth_topology(self, rec: _ClothRecord, world_pos: np.ndarray, local_pos: np.ndarray) -> None:
        if not rec.tearing:
            return
        info = self.client.get_entity_topology_info(rec.entity_id)
        epoch = int(info.topology_epoch)
        if epoch <= rec.topology_epoch:
            return
        triangles, render_to_sim = self.client.copy_entity_topology(rec.entity_id)
        count = int(info.render_vertex_count)
        if len(world_pos) != count or len(render_to_sim) != count:
            raise RuntimeError(f"Cloth '{rec.obj.name}' topology and render positions have different vertex counts")
        old_count = len(rec.rest_local_pos)
        data = rec.mesh_data
        sewing = data.sewing_edges
        if sewing.size and not np.array_equal(render_to_sim, rec.render_to_sim):
            events = self.client.copy_entity_topology_events(rec.entity_id)
            split_sources = [event.vertex_a for event in events if event.type == XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT]
            sewing = sewing[~np.any(np.isin(rec.render_to_sim[sewing], split_sources), axis=1)]
        changed = count != old_count or not np.array_equal(triangles, rec.render_triangles)
        if changed or len(sewing) != len(data.sewing_edges):
            parents = _cloth_split_parents(rec.render_triangles, triangles, old_count, count)
            if rec.gn_binding is not None:
                from ..geonodes import ensure_gn_carrier_object

                rec.gn_carrier = ensure_gn_carrier_object(self.scene, rec.obj, world_pos, triangles, binding=rec.gn_binding)
            else:
                self._replace_torn_mesh(rec, local_pos, triangles, parents, sewing)
            if rec.source_data is None:
                rec.source_data = data
                rec.source_vertices = parents
            else:
                rec.source_vertices = rec.source_vertices[parents]
            per_vertex = ("rest_world_pos", "base_local_pos", "pin_weights", "stretch_comp_mult", "bend_comp_mult",
                          "thickness_mult", "friction_mult", "shrink_mult", "mass_mult", "gn_raw_stretch", "gn_raw_bend",
                          "gn_raw_friction", "gn_raw_radius", "gn_raw_mass", "gn_raw_shrink")
            remapped = {name: getattr(data, name)[parents] for name in per_vertex if getattr(data, name) is not None}
            rec.mesh_data = replace(data, **remapped, triangles=triangles, sewing_edges=sewing)
            rec.rest_local_pos = rec.rest_local_pos[parents]
            if rec.peak_wetness is not None:
                rec.peak_wetness = rec.peak_wetness[parents]
            override = self._pin_overrides.get(rec.entity_id)
            if override is not None:
                self._pin_overrides[rec.entity_id] = override[parents]
            if changed:
                if rec.writer is not None:
                    # A fixed-width PC2 cannot hold the new face topology.
                    rec.writer.close()
                    rec.writer = None
                    rec.pc2_path = None
                previous = rec.stability
                rec.stability = StabilityMonitor(rec.mesh_data.rest_world_pos, triangles, start_frame=self.first,
                                                 pin_weights=rec.mesh_data.pin_weights)
                if previous is not None:
                    rec.stability.max_edge_ratio = previous.max_edge_ratio
                    rec.stability.max_edge_frame = previous.max_edge_frame
        rec.render_to_sim = render_to_sim
        rec.render_triangles = triangles
        rec.topology_epoch = epoch
        rec.obj.gpuxpbd.stat_sim_verts = int(render_to_sim.max(initial=0)) + 1
        rec.obj["gpuxpbd_topology_epoch"] = epoch
        rec.obj["gpuxpbd_split_vertices"] = int(info.split_vertex_count)

    def step_frame(
        self,
        depsgraph: bpy.types.Depsgraph,
        frame: Optional[int] = None,
        *,
        substeps_override: Optional[int] = None,
        iters_override: Optional[int] = None,
    ) -> None:
        if self.client is None or not self.client.is_open:
            return
        self._sync_inputs_for_frame(depsgraph)

        t0 = time.perf_counter()
        substeps = max(1, int(substeps_override if substeps_override is not None else self.wcfg.substeps))
        stats = self.client.step(
            dt=self.dt,
            substeps=substeps,
            solver_iterations=int(iters_override if iters_override is not None else self.wcfg.solver_iterations),
            self_collision_interval=1,
        )
        self._last_step_ms = (time.perf_counter() - t0) * 1000.0
        if self.rigid_joints:
            self._joint_sim_time += C.c_float(C.c_float(self.dt).value / substeps).value * substeps

        max_wet = self._max_wetness_seen
        cur_frame = int(frame if frame is not None else (self.first + self.done))

        # 1. Sync Cloth outputs
        from ..geonodes import update_gn_carrier_frame

        for rec in self.cloths:
            if not is_rna_alive(rec.obj):
                continue
            world_pos = self.client.read_render_positions(rec.entity_id)
            local_pos = world_to_local_points(world_pos, rec.obj.evaluated_get(depsgraph).matrix_world)
            self._sync_cloth_topology(rec, world_pos, local_pos)
            rec.last_world_pos = world_pos
            wet = self.client.read_wetness(rec.entity_id)
            res = self.client.read_residual_error(rec.entity_id)
            mesh = rec.gn_carrier.data if is_rna_alive(rec.gn_carrier) else rec.obj.data

            if rec.stability is not None:
                rec.stability.update(cur_frame, world_pos)
            rec.obj.gpuxpbd.stat_last_ms = float(self._last_step_ms)

            if wet is not None and rec.render_to_sim is not None:
                wet = wet[rec.render_to_sim]
            if wet is not None and wet.size == len(mesh.vertices):
                if rec.peak_wetness is None:
                    rec.peak_wetness = wet.copy()
                else:
                    np.maximum(rec.peak_wetness, wet, out=rec.peak_wetness)
                max_wet = max(max_wet, float(wet.max(initial=0.0)))
                _set_point_float_attribute(mesh, WETNESS_ATTR_NAME, wet)
            rec.last_residual = res
            if res is not None and res.size == len(mesh.vertices):
                _set_point_float_attribute(mesh, RESIDUAL_ATTR_NAME, res)

            if self.mode == "BAKE" and rec.writer is not None:
                rec.writer.append_frame(world_pos if rec.gn_carrier is not None else local_pos)
            elif rec.gn_carrier is not None and is_rna_alive(rec.gn_carrier):
                update_gn_carrier_frame(rec.gn_carrier, world_pos, res)
                if rec.gn_binding is not None:
                    rec.gn_binding.ensure_cache_active(True)
            else:
                me = rec.obj.data
                if len(me.vertices) == local_pos.shape[0]:
                    me.vertices.foreach_set("co", local_pos.ravel())
                    me.update()
                    rec.obj.update_tag()

        # Phase 3 soft-body render positions may represent either the source
        # surface or the internal tet vertices; the record owns the explicit
        # source-to-simulation mapping for both cases.
        for srec in self.soft_bodies:
            self._sync_soft_body_output(srec)

        # 2. Stream the native hair guide output to its GN carrier.
        from ..geonodes import update_gn_carrier_frame

        for rec in self.hairs:
            if not is_rna_alive(rec.obj):
                continue
            world_pos = self.client.read_render_positions(rec.entity_id)
            if rec.stabilizer is not None:
                world_pos = rec.stabilizer.stabilize(world_pos, rec.pin_targets[:, :3], rec.last_mw)
            if rec.writer is not None:
                rec.writer.append_frame(world_pos)
            else:
                update_gn_carrier_frame(rec.gn_carrier, world_pos)
            wet = self.client.read_wetness(rec.entity_id)
            if wet is not None and wet.size:
                max_wet = max(max_wet, float(wet.max(initial=0.0)))
                # The proxy wetness belongs to the carrier, with the same
                # ordering as the native guide positions.
                if wet.size == len(rec.gn_carrier.data.vertices):
                    _set_point_float_attribute(rec.gn_carrier.data, WETNESS_ATTR_NAME, wet)

        # 3. Sync Fluid outputs
        if self.fluid is not None:
            frec = self.fluid
            positions = self.client.read_positions(frec.entity_id)
            if len(positions) != frec.capacity:
                raise RuntimeError("The native fluid slot count does not match the liquid display capacity")
            local_pts = positions - np.asarray(tuple(frec.lower), dtype=np.float32)
            if frec.dynamic_topology:
                active = self.client.read_active(frec.entity_id)
                if len(active) != frec.capacity:
                    raise RuntimeError("The native fluid active mask does not match its position buffer")
                local_pts[active == 0] = (0.0, 0.0, FLUID_INACTIVE_Z * frec.spacing)

            if self.mode == "BAKE" and frec.writer is not None:
                frec.writer.append_frame(local_pts)
            elif frec.live_obj is not None and is_rna_alive(frec.live_obj):
                me = frec.live_obj.data
                if len(me.vertices) == frec.capacity:
                    me.vertices.foreach_set("co", local_pts.ravel())
                    me.update()
                    frec.live_obj.update_tag()

        # 4. Sync 6-DOF Rigid Bodies
        for rrec in self.rigids:
            if not is_rna_alive(rrec.obj):
                continue
            st = self.client.read_rigid_state(rrec.entity_id)
            com = Vector((float(st.com_inv_mass[0]), float(st.com_inv_mass[1]), float(st.com_inv_mass[2])))
            rot_q = Quaternion((float(st.rot_xyzw[3]), float(st.rot_xyzw[0]), float(st.rot_xyzw[1]), float(st.rot_xyzw[2])))
            rot_q.normalize()
            origin_loc = com - (rot_q @ rrec.com_local_offset)

            if self.mode == "BAKE":
                rrec.baked_locations.append((float(origin_loc.x), float(origin_loc.y), float(origin_loc.z)))
                rrec.baked_quats_wxyz.append((float(rot_q.w), float(rot_q.x), float(rot_q.y), float(rot_q.z)))
            else:
                rrec.obj.rotation_mode = "QUATERNION"
                rrec.obj.location = origin_loc
                rrec.obj.rotation_quaternion = rot_q
                rrec.obj.update_tag()

        for jrec in self.rigid_joints:
            if not is_rna_alive(jrec.obj):
                continue
            state = self.client.read_rigid_joint_state(jrec.entity_id)
            jrec.broken = bool(state.broken)
            jrec.obj["gpuxpbd_joint_broken"] = jrec.broken
            jrec.obj["gpuxpbd_joint_force"] = float(max(abs(float(v)) for v in state.applied_impulse[:3]))
            jrec.obj["gpuxpbd_joint_torque"] = float(max(abs(float(v)) for v in state.applied_impulse[3:]))

        self._max_wetness_seen = max_wet
        self.wcfg.stat_last_ms = float(self._last_step_ms)
        self.wcfg.stat_particles = int(stats.particle_count)
        self.wcfg.stat_rigids = int(stats.rigid_body_count)
        self.wcfg.stat_max_wetness = float(max_wet)
        if frame is not None:
            self.last_frame = int(frame)
        self.done += 1

    def publish_bake(self) -> None:
        self._restore_bake_hair_viewport()
        if self.mode != "BAKE" or self.published:
            return

        # 1. Finalize Cloth .pc2 caches + peak wetness attributes + stability report
        for rec in self.cloths:
            if rec.writer is not None:
                rec.writer.close()
                rec.writer = None
            if rec.stability is not None:
                rec.stability_report = rec.stability.finalize()
                if is_rna_alive(rec.obj):
                    cfg = rec.obj.gpuxpbd
                    cfg.stat_baked_frames = int(self.done)
                    cfg.stat_max_stretch = float(rec.stability_report.max_edge_ratio)
                    cfg.stat_max_stretch_frame = int(rec.stability_report.max_edge_frame)
                    cfg.stat_jitter_verts = int(rec.stability_report.jitter_verts)
                    cfg.stat_max_jitter_mm = float(rec.stability_report.max_jitter_mm)
                    cfg.stat_stability_passed = bool(rec.stability_report.passed)
                    cfg.stat_stability_summary = rec.stability_report.summary
            if is_rna_alive(rec.obj) and rec.pc2_path is not None:
                target_obj = rec.gn_carrier if (rec.gn_carrier is not None and is_rna_alive(rec.gn_carrier)) else rec.obj
                mod = ensure_mesh_cache_modifier(target_obj, rec.pc2_path, self.first)
                if bpy.data.is_saved and bpy.data.filepath:
                    try:
                        mod.filepath = bpy.path.relpath(str(rec.pc2_path))
                    except ValueError:
                        mod.filepath = str(rec.pc2_path)
                if rec.gn_binding is not None:
                    rec.gn_binding.ensure_cache_active(True)
                if rec.peak_wetness is not None:
                    _set_point_float_attribute(target_obj.data, WETNESS_ATTR_NAME, rec.peak_wetness)

        for rec in self.hairs:
            if rec.writer is None or rec.pc2_path is None:
                continue
            rec.writer.close()
            rec.writer = None
            mod = ensure_mesh_cache_modifier(rec.gn_carrier, rec.pc2_path, self.first)
            if bpy.data.is_saved and bpy.data.filepath and rec.pc2_path.drive == Path(bpy.data.filepath).drive:
                mod.filepath = bpy.path.relpath(str(rec.pc2_path))
            rec.gn_binding.ensure_cache_active(True)
            rec.obj.gpuxpbd.stat_baked_frames = int(self.done)

        # 2. Finalize Fluid .pc2 cache + OpenVDB Liquid Display modifier
        if self.fluid is not None:
            frec = self.fluid
            if frec.writer is not None:
                frec.writer.close()
                frec.writer = None
            obj = self._ensure_liquid_display_object(frec, frec.frame0_local)
            if frec.pc2_path is not None:
                cache_mod = ensure_mesh_cache_modifier(obj, frec.pc2_path, self.first)
                if bpy.data.is_saved and bpy.data.filepath:
                    try:
                        cache_mod.filepath = bpy.path.relpath(str(frec.pc2_path))
                    except ValueError:
                        cache_mod.filepath = str(frec.pc2_path)
                cache_mod.interpolation = "NONE" if frec.dynamic_topology else "LINEAR"
                # Ensure MESH_CACHE evaluates BEFORE OpenVDB Liquid Display Geometry Nodes modifier
                mods = list(obj.modifiers)
                disp = obj.modifiers.get(DISPLAY_MODIFIER)
                if disp is not None and mods.index(cache_mod) > mods.index(disp):
                    obj.modifiers.move(mods.index(cache_mod), mods.index(disp))
            frec.live_obj = obj

        # 3. Keyframe 6-DOF Rigid Bodies using Blender 5.3 Action/Channelbag API
        for rrec in self.rigids:
            if not is_rna_alive(rrec.obj) or not rrec.baked_locations:
                continue
            obj = rrec.obj
            obj.rotation_mode = "QUATERNION"
            n_f = len(rrec.baked_locations)
            locs = np.asarray(rrec.baked_locations, dtype=np.float32)
            quats = np.asarray(rrec.baked_quats_wxyz, dtype=np.float32)
            for i in range(1, n_f):
                if float(np.dot(quats[i], quats[i - 1])) < 0.0:
                    quats[i] = -quats[i]

            obj.location = tuple(locs[0])
            obj.rotation_quaternion = tuple(quats[0])

            action_name = f"{obj.name}_XPBDWorld"
            old_act = bpy.data.actions.get(action_name)
            if old_act is not None:
                bpy.data.actions.remove(old_act)
            action = bpy.data.actions.new(action_name)
            slot = action.slots.new("OBJECT", obj.name)
            channels = action_ensure_channelbag_for_slot(action, slot)

            coords = np.empty((n_f, 2), dtype=np.float32)
            coords[:, 0] = np.arange(self.first, self.first + n_f, dtype=np.float32)
            linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
            interp = np.full(n_f, linear, dtype=np.int32)

            for axis in range(3):
                fc = channels.fcurves.new("location", index=axis)
                coords[:, 1] = locs[:, axis]
                fc.keyframe_points.add(n_f)
                fc.keyframe_points.foreach_set("co", coords.ravel())
                fc.keyframe_points.foreach_set("interpolation", interp)
                fc.update()

            for ch in range(4):
                fc = channels.fcurves.new("rotation_quaternion", index=ch)
                coords[:, 1] = quats[:, ch]
                fc.keyframe_points.add(n_f)
                fc.keyframe_points.foreach_set("co", coords.ravel())
                fc.keyframe_points.foreach_set("interpolation", interp)
                fc.update()

            anim = obj.animation_data_create()
            anim.action = action
            anim.action_slot = slot

        self.published = True

    def close(self, restore_live: bool = False) -> None:
        self._restore_bake_hair_viewport()
        if restore_live and self.mode == "LIVE":
            for rec in self.cloths:
                if is_rna_alive(rec.obj):
                    me = rec.obj.data
                    if rec.untorn_mesh is not None:
                        rec.obj.data = rec.untorn_mesh
                        if me.users == 0:
                            bpy.data.meshes.remove(me)
                    elif len(me.vertices) == len(rec.rest_local_pos):
                        me.vertices.foreach_set("co", rec.rest_local_pos.ravel())
                        me.update()
            for srec in self.soft_bodies:
                if is_rna_alive(srec.obj) and len(srec.obj.data.vertices) == srec.rest_local_pos.shape[0]:
                    srec.obj.data.vertices.foreach_set("co", srec.rest_local_pos.ravel())
                    srec.obj.data.update()
            for rrec in self.rigids:
                if is_rna_alive(rrec.obj):
                    rrec.obj.location = rrec.rest_location
                    rrec.obj.rotation_mode = rrec.rest_rotation_mode
                    rrec.obj.rotation_quaternion = rrec.rest_rotation_quat
                    rrec.obj.rotation_euler = rrec.rest_rotation_euler

        for rec in self.cloths:
            if rec.writer is not None:
                try:
                    rec.writer.close()
                finally:
                    rec.writer = None
            if self.mode == "BAKE" and not self.published and rec.pc2_path is not None:
                rec.pc2_path.unlink(missing_ok=True)
        for rec in self.hairs:
            if rec.writer is not None:
                rec.writer.close()
                rec.writer = None
            if not self.published and (self.mode == "BAKE" or restore_live):
                if rec.pc2_path is not None:
                    rec.pc2_path.unlink(missing_ok=True)
                rec.gn_binding.ensure_cache_active(False)
        if self.fluid is not None:
            if self.fluid.writer is not None:
                try:
                    self.fluid.writer.close()
                finally:
                    self.fluid.writer = None
            if self.mode == "BAKE" and not self.published and self.fluid.pc2_path is not None:
                self.fluid.pc2_path.unlink(missing_ok=True)
        if self.client is not None:
            client, self.client = self.client, None
            client.close()
        _ACTIVE_WORLD_SESSIONS.discard(self)


def free_unified_world_bake(scene: bpy.types.Scene) -> int:
    removed = 0
    for obj in list(scene.objects):
        if not is_rna_alive(obj):
            continue
        if obj.get("gpuxpbd_world_liquid_result", False):
            remove_mesh_cache_modifier(obj, delete_file=True)
            me = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
            removed += 1
            continue
        cfg = getattr(obj, "gpuxpbd", None)
        if cfg is not None and cfg.role == "HAIR":
            from ..geonodes import find_hair_stage, retire_hair_cache

            binding = find_hair_stage(obj, include_disabled=True)
            if binding is not None and binding.has_baked_pc2_modifier():
                retire_hair_cache(binding, delete_file=True)
                cfg.stat_baked_frames = 0
                removed += 1
        if cfg is not None and cfg.role == "CLOTH":
            if obj.modifiers.get(CACHE_MODIFIER_NAME) is not None:
                remove_mesh_cache_modifier(obj, delete_file=True)
                removed += 1
    if getattr(scene, "xpbd_world", None) is not None:
        scene.xpbd_world.liquid_result = None
    return removed
