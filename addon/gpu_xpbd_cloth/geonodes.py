# SPDX-License-Identifier: GPL-2.0-or-later
"""
Blender 5.3+ Native-Style Geometry Nodes Integration for GPU XPBD Cloth.

Provides drop-in Geometry Node Group assets & Modifiers matching Blender's native XPBD UX:
  - `GPU Cloth Dynamics`: Modifier & Geometry Node (supports procedural upstream meshes,
    Field-driven Pin / Stretchiness / Bendiness / Friction / Collision Radius inputs,
    `Residual Error` per-vertex stretch ratio Field output, downstream procedural nodes,
    automatic real-time timeline playback via `Spacebar`, and `.pc2` GPU cache baking).
  - `GPU Collider`: Modifier & Geometry Node marking animated/deforming obstacle meshes.
  - `GPU Pin Positions`: Procedural Field helper node (selection + object proximity falloff).
  - 1-click conversion from Blender 5.3's native `Cloth Dynamics` modifier to GPU execution.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty
import numpy as np

from .core.binding import GpuClothSolver, GpuXpbdGarmentConfig, GpuXpbdParams
from .core.pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME, POST_CLOTH_MODIFIER_TYPES, remove_mesh_cache_modifier
from .core.realtime import AdaptiveStepController
from .i18n import get_ui_language, tr_iface, tr_rpt

NG_CLOTH_DYNAMICS = "GPU Cloth Dynamics"
NG_COLLIDER = "GPU Collider"
NG_PIN_POSITIONS = "GPU Pin Positions"
NATIVE_BLENDER_CLOTH_GROUP_NAMES = {"Cloth Dynamics", "Cloth Dynamics (Experimental)"}
NATIVE_BLENDER_COLLIDER_GROUP_NAMES = {"Collider"}

GN_SCHEMA_VERSION = 2

ATTR_PIN = "_gpuxpbd_pin"
ATTR_STRETCH = "_gpuxpbd_stretch"
ATTR_BEND = "_gpuxpbd_bend"
ATTR_FRICTION = "_gpuxpbd_friction"
ATTR_RADIUS = "_gpuxpbd_radius"
ATTR_STRETCH_RATIO = "_gpuxpbd_stretch_ratio"
ATTR_IS_COLLIDER = "_gpuxpbd_is_collider"

CARRIER_COLLECTION_NAME = ".gpuxpbd_gn_carriers"
CARRIER_OBJ_PREFIX = ".gpuxpbd_gn_cache_"


def _is_alive(rna_obj: object) -> bool:
    if rna_obj is None:
        return False
    try:
        _ = rna_obj.as_pointer()  # type: ignore[attr-defined]
        return True
    except (ReferenceError, AttributeError, TypeError):
        return False


def is_internal_carrier(obj: Optional[bpy.types.Object]) -> bool:
    if obj is None or not _is_alive(obj):
        return False
    if obj.name.startswith(CARRIER_OBJ_PREFIX):
        return True
    try:
        return bool(obj.get("gpuxpbd_internal_carrier", False))
    except Exception:
        return False


def _in_sock(node: bpy.types.Node, name: str) -> bpy.types.NodeSocket:
    for s in node.inputs:
        if s.enabled and s.name == name:
            return s
    return node.inputs[name]


def _out_sock(node: bpy.types.Node, name: str) -> bpy.types.NodeSocket:
    for s in node.outputs:
        if s.enabled and s.name == name:
            return s
    return node.outputs[name]


_SOCKET_ID_CACHE: Dict[Tuple[int, int, int], Dict[str, str]] = {}
_OUT_SOCKET_ID_CACHE: Dict[Tuple[int, int, int], Dict[str, str]] = {}


def _socket_id_map(ng: bpy.types.NodeTree) -> Dict[str, str]:
    """Maps input socket human name -> interface identifier (`Socket_N`) with O(1) schema cache."""
    items = ng.interface.items_tree
    key = (ng.as_pointer(), int(ng.get("gpuxpbd_schema", 0)), len(items))
    cached = _SOCKET_ID_CACHE.get(key)
    if cached is not None:
        return cached
    mapping: Dict[str, str] = {}
    for item in items:
        if getattr(item, "item_type", "") == "SOCKET" and getattr(item, "in_out", "") == "INPUT":
            mapping[item.name] = item.identifier
    if len(_SOCKET_ID_CACHE) > 64:
        _SOCKET_ID_CACHE.clear()
    _SOCKET_ID_CACHE[key] = mapping
    return mapping


def _out_socket_id_map(ng: bpy.types.NodeTree) -> Dict[str, str]:
    """Maps output socket human name -> interface identifier (`Socket_N`) with O(1) schema cache."""
    items = ng.interface.items_tree
    key = (ng.as_pointer(), int(ng.get("gpuxpbd_schema", 0)), len(items))
    cached = _OUT_SOCKET_ID_CACHE.get(key)
    if cached is not None:
        return cached
    mapping: Dict[str, str] = {}
    for item in items:
        if getattr(item, "item_type", "") == "SOCKET" and getattr(item, "in_out", "") == "OUTPUT":
            mapping[item.name] = item.identifier
    if len(_OUT_SOCKET_ID_CACHE) > 64:
        _OUT_SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE[key] = mapping
    return mapping


# ---------------------------------------------------------------------------
# Node Group Builders
# ---------------------------------------------------------------------------


def ensure_gpu_cloth_dynamics_group() -> bpy.types.NodeTree:
    """Creates or returns the shared `GPU Cloth Dynamics` GeometryNodeTree."""
    existing = bpy.data.node_groups.get(NG_CLOTH_DYNAMICS)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_CLOTH_DYNAMICS, "GeometryNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "CLOTH_DYNAMICS"
    ng.is_modifier = True
    if hasattr(ng, "is_type_mesh"):
        ng.is_type_mesh = True
    ng.description = "Simulate dynamic cloth & garments on GPU (CUDA / Metal / Vulkan) via XPBD"

    # Outputs (matching Blender 5.3 native Cloth Dynamics)
    ng.interface.new_socket(
        "Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry",
        description="The simulated cloth mesh",
    )
    s_out_err = ng.interface.new_socket(
        "Residual Error",
        in_out="OUTPUT",
        socket_type="NodeSocketFloat",
        description="Per-vertex maximum edge stretch ratio (1.0 = rest length, > 1.0 = stretched)",
    )
    s_out_err.default_value = 1.0
    s_out_err.attribute_domain = "POINT"

    # Top-level Inputs
    ng.interface.new_socket(
        "Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry",
        description="Static or procedurally generated input cloth mesh",
    )
    s_pin = ng.interface.new_socket(
        "Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="How strongly each vertex is pinned to its input/skinned position (0 = free, 1 = locked)",
    )
    s_pin.subtype = "FACTOR"
    s_pin.default_value = 0.0
    s_pin.min_value = 0.0
    s_pin.max_value = 1.0
    s_pin.attribute_domain = "POINT"

    s_inv_pin = ng.interface.new_socket(
        "Invert Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Invert which vertices are pinned and which are free",
    )
    s_inv_pin.default_value = False
    s_inv_pin.force_non_field = True

    s_stretch = ng.interface.new_socket(
        "Stretchiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="In-plane fabric elasticity (0 = inextensible woven cloth, higher = stretchy knit)",
    )
    s_stretch.default_value = 0.02
    s_stretch.min_value = 0.0
    s_stretch.max_value = 10.0
    s_stretch.attribute_domain = "POINT"

    s_bend = ng.interface.new_socket(
        "Bendiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Out-of-plane dihedral bending softness (0 = crisp stiff folds, higher = fluid silk drape)",
    )
    s_bend.default_value = 0.28
    s_bend.min_value = 0.0
    s_bend.max_value = 10.0
    s_bend.attribute_domain = "POINT"

    # [Panel] Solver
    p_solver = ng.interface.new_panel(
        "Solver",
        description="GPU XPBD solver quality and garment topology settings",
        default_closed=False,
    )
    s_substeps = ng.interface.new_socket(
        "Substeps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="GPU simulation substeps per frame",
        parent=p_solver,
    )
    s_substeps.default_value = 16
    s_substeps.min_value = 1
    s_substeps.max_value = 128
    s_substeps.force_non_field = True

    s_iters = ng.interface.new_socket(
        "Constraint Steps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Graph-colored Gauss-Seidel constraint iterations per substep",
        parent=p_solver,
    )
    s_iters.default_value = 3
    s_iters.min_value = 1
    s_iters.max_value = 32
    s_iters.force_non_field = True

    s_live = ng.interface.new_socket(
        "Live Timeline",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically simulate on GPU during timeline playback (Spacebar) when unbaked",
        parent=p_solver,
    )
    s_live.default_value = True
    s_live.force_non_field = True

    s_adapt = ng.interface.new_socket(
        "Realtime Adaptive",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically scale preview substeps during live playback to maintain Target FPS (offline .pc2 Bake always uses full quality)",
        parent=p_solver,
    )
    s_adapt.default_value = False
    s_adapt.force_non_field = True

    s_weld = ng.interface.new_socket(
        "Weld UV Seams",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically weld colocated split UV-seam vertices in physics while preserving UVs",
        parent=p_solver,
    )
    s_weld.default_value = True
    s_weld.force_non_field = True

    s_sew = ng.interface.new_socket(
        "Sewing Springs",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Pull loose 0-face sewing edges closed to stitch garment pattern panels",
        parent=p_solver,
    )
    s_sew.default_value = True
    s_sew.force_non_field = True

    # [Panel] Structure
    p_struct = ng.interface.new_panel(
        "Structure",
        description="Physical mass, friction, collision thickness, and fit",
        default_closed=False,
    )
    s_mass = ng.interface.new_socket(
        "Mass",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Fabric area mass density (kg/m²)",
        parent=p_struct,
    )
    s_mass.default_value = 0.18
    s_mass.min_value = 0.01
    s_mass.max_value = 5.0
    s_mass.force_non_field = True

    s_fric = ng.interface.new_socket(
        "Friction",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Coulomb friction coefficient (supports per-vertex Field)",
        parent=p_struct,
    )
    s_fric.default_value = 0.38
    s_fric.min_value = 0.0
    s_fric.max_value = 2.0
    s_fric.attribute_domain = "POINT"

    s_rad = ng.interface.new_socket(
        "Collision Radius",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Cloth collision half-thickness for self & garment-to-garment contacts (supports per-vertex Field)",
        parent=p_struct,
    )
    s_rad.subtype = "DISTANCE"
    s_rad.default_value = 0.0035
    s_rad.min_value = 0.0003
    s_rad.max_value = 0.05
    s_rad.attribute_domain = "POINT"

    s_shrink = ng.interface.new_socket(
        "Shrink",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Rest edge length multiplier (< 1.0 tightens/gathers, > 1.0 loosens)",
        parent=p_struct,
    )
    s_shrink.default_value = 1.0
    s_shrink.min_value = 0.5
    s_shrink.max_value = 1.5
    s_shrink.force_non_field = True

    # [Panel] Damping
    p_damp = ng.interface.new_panel(
        "Damping",
        description="Velocity damping for simulation stability",
        default_closed=True,
    )
    s_damp = ng.interface.new_socket(
        "Linear Damping",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Global velocity energy damping rate (1/s)",
        parent=p_damp,
    )
    s_damp.default_value = 1.4
    s_damp.min_value = 0.0
    s_damp.max_value = 20.0
    s_damp.force_non_field = True

    # [Panel] Gravity
    p_grav = ng.interface.new_panel(
        "Gravity",
        description="World-space gravity force",
        default_closed=True,
    )
    s_use_grav = ng.interface.new_socket(
        "Gravity",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable gravity acceleration",
        parent=p_grav,
    )
    s_use_grav.default_value = True
    s_use_grav.is_panel_toggle = True
    s_use_grav.force_non_field = True

    s_grav_vec = ng.interface.new_socket(
        "Gravity Vector",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space gravity vector (m/s²)",
        parent=p_grav,
    )
    s_grav_vec.default_value = (0.0, 0.0, -9.81)
    s_grav_vec.force_non_field = True

    # [Panel] Wind
    p_wind = ng.interface.new_panel(
        "Wind",
        description="Aerodynamic normal drag and tangential flutter forces",
        default_closed=True,
    )
    s_use_wind = ng.interface.new_socket(
        "Wind",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable aerodynamic wind forces",
        parent=p_wind,
    )
    s_use_wind.default_value = False
    s_use_wind.is_panel_toggle = True
    s_use_wind.force_non_field = True

    s_wind_vec = ng.interface.new_socket(
        "Wind Velocity",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space wind velocity vector (m/s)",
        parent=p_wind,
    )
    s_wind_vec.default_value = (2.5, 0.5, 0.2)
    s_wind_vec.force_non_field = True

    s_drag = ng.interface.new_socket(
        "Air Drag",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Aerodynamic normal pressure drag coefficient",
        parent=p_wind,
    )
    s_drag.default_value = 0.45
    s_drag.min_value = 0.0
    s_drag.max_value = 5.0
    s_drag.force_non_field = True

    # [Panel] Effectors
    p_eff = ng.interface.new_panel(
        "Effectors",
        description="Colliders, self-collision, effector collections, and ground plane",
        default_closed=False,
    )
    s_self_coll = ng.interface.new_socket(
        "Self Collision",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable GPU spatial-hash cloth self-collision and multi-garment co-simulation",
        parent=p_eff,
    )
    s_self_coll.default_value = True
    s_self_coll.force_non_field = True

    s_body_obj = ng.interface.new_socket(
        "Body Collider",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Optional primary collision body mesh",
        parent=p_eff,
    )
    s_body_obj.force_non_field = True

    s_eff_col = ng.interface.new_socket(
        "Effectors Collection",
        in_out="INPUT",
        socket_type="NodeSocketCollection",
        description="Collection containing collider meshes and/or Wind Force Field effectors",
        parent=p_eff,
    )
    s_eff_col.force_non_field = True

    s_margin = ng.interface.new_socket(
        "Body Margin",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer contact clearance distance from collider surfaces",
        parent=p_eff,
    )
    s_margin.subtype = "DISTANCE"
    s_margin.default_value = 0.008
    s_margin.min_value = 0.0002
    s_margin.max_value = 0.1
    s_margin.force_non_field = True

    s_ground = ng.interface.new_socket(
        "Ground Plane",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Collide with an infinite horizontal floor plane",
        parent=p_eff,
    )
    s_ground.default_value = False
    s_ground.force_non_field = True

    s_ground_z = ng.interface.new_socket(
        "Ground Z",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="World Z height of the infinite floor plane",
        parent=p_eff,
    )
    s_ground_z.subtype = "DISTANCE"
    s_ground_z.default_value = 0.0
    s_ground_z.force_non_field = True

    # [Panel] Internal GPU Cache Carrier (hidden in Modifier UI)
    p_internal = ng.interface.new_panel(
        "GPU Cache Carrier",
        description="Internal GPU solver cache bridge (managed automatically)",
        default_closed=True,
    )
    s_cache_act = ng.interface.new_socket(
        "_Cache Active",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Internal toggle set automatically when live GPU timeline or .pc2 cache is active",
        parent=p_internal,
    )
    s_cache_act.default_value = False
    s_cache_act.hide_in_modifier = True
    s_cache_act.force_non_field = True

    s_cache_obj = ng.interface.new_socket(
        "_Cache Carrier",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Internal hidden mesh object streaming GPU simulated positions into Geometry Nodes",
        parent=p_internal,
    )
    s_cache_obj.hide_in_modifier = True
    s_cache_obj.force_non_field = True

    # Build Internal Graph
    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-1100, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (950, 0)

    # Pin clamp + optional inversion
    clamp_pin = ng.nodes.new("ShaderNodeClamp")
    clamp_pin.location = (-850, -180)
    inv_math = ng.nodes.new("ShaderNodeMath")
    inv_math.operation = "SUBTRACT"
    inv_math.inputs[0].default_value = 1.0
    inv_math.location = (-680, -260)
    sw_pin = ng.nodes.new("GeometryNodeSwitch")
    sw_pin.input_type = "FLOAT"
    sw_pin.location = (-500, -180)

    ng.links.new(gin.outputs["Pin Group"], clamp_pin.inputs["Value"])
    ng.links.new(clamp_pin.outputs["Result"], inv_math.inputs[1])
    ng.links.new(gin.outputs["Invert Pin Group"], _in_sock(sw_pin, "Switch"))
    ng.links.new(clamp_pin.outputs["Result"], _in_sock(sw_pin, "False"))
    ng.links.new(inv_math.outputs["Value"], _in_sock(sw_pin, "True"))

    # Store 5 evaluated Field inputs onto Point domain for zero-copy C/NumPy extraction
    field_specs = [
        (ATTR_PIN, _out_sock(sw_pin, "Output")),
        (ATTR_STRETCH, gin.outputs["Stretchiness"]),
        (ATTR_BEND, gin.outputs["Bendiness"]),
        (ATTR_FRICTION, gin.outputs["Friction"]),
        (ATTR_RADIUS, gin.outputs["Collision Radius"]),
    ]
    prev_geo = gin.outputs["Geometry"]
    for idx, (attr_name, val_sock) in enumerate(field_specs):
        st_node = ng.nodes.new("GeometryNodeStoreNamedAttribute")
        st_node.domain = "POINT"
        st_node.data_type = "FLOAT"
        st_node.location = (-300 + idx * 160, 120)
        _in_sock(st_node, "Name").default_value = attr_name
        ng.links.new(prev_geo, _in_sock(st_node, "Geometry"))
        ng.links.new(val_sock, _in_sock(st_node, "Value"))
        prev_geo = _out_sock(st_node, "Geometry")

    # Read GPU Carrier Object in RELATIVE space (automatically converts World -> Self Local)
    oinfo = ng.nodes.new("GeometryNodeObjectInfo")
    oinfo.transform_space = "RELATIVE"
    oinfo.location = (-100, -340)
    ng.links.new(gin.outputs["_Cache Carrier"], _in_sock(oinfo, "Object"))

    dsize_in = ng.nodes.new("GeometryNodeAttributeDomainSize")
    dsize_in.component = "MESH"
    dsize_in.location = (120, -160)
    ng.links.new(gin.outputs["Geometry"], _in_sock(dsize_in, "Geometry"))

    dsize_car = ng.nodes.new("GeometryNodeAttributeDomainSize")
    dsize_car.component = "MESH"
    dsize_car.location = (120, -320)
    ng.links.new(_out_sock(oinfo, "Geometry"), _in_sock(dsize_car, "Geometry"))

    cmp_eq = ng.nodes.new("FunctionNodeCompare")
    cmp_eq.data_type = "INT"
    cmp_eq.operation = "EQUAL"
    cmp_eq.location = (310, -200)
    ng.links.new(_out_sock(dsize_in, "Point Count"), _in_sock(cmp_eq, "A"))
    ng.links.new(_out_sock(dsize_car, "Point Count"), _in_sock(cmp_eq, "B"))

    cmp_gt0 = ng.nodes.new("FunctionNodeCompare")
    cmp_gt0.data_type = "INT"
    cmp_gt0.operation = "GREATER_THAN"
    cmp_gt0.location = (310, -350)
    _in_sock(cmp_gt0, "B").default_value = 0
    ng.links.new(_out_sock(dsize_car, "Point Count"), _in_sock(cmp_gt0, "A"))

    and_1 = ng.nodes.new("FunctionNodeBooleanMath")
    and_1.operation = "AND"
    and_1.location = (480, -240)
    ng.links.new(gin.outputs["_Cache Active"], and_1.inputs[0])
    ng.links.new(_out_sock(cmp_eq, "Result"), and_1.inputs[1])

    and_2 = ng.nodes.new("FunctionNodeBooleanMath")
    and_2.operation = "AND"
    and_2.location = (630, -240)
    ng.links.new(and_1.outputs[0], and_2.inputs[0])
    ng.links.new(_out_sock(cmp_gt0, "Result"), and_2.inputs[1])

    # Sample simulated Position & Residual Error (Stretch Ratio) from Carrier
    in_pos = ng.nodes.new("GeometryNodeInputPosition")
    in_pos.location = (120, -480)
    in_idx = ng.nodes.new("GeometryNodeInputIndex")
    in_idx.location = (120, -560)

    samp_pos = ng.nodes.new("GeometryNodeSampleIndex")
    samp_pos.data_type = "FLOAT_VECTOR"
    samp_pos.domain = "POINT"
    samp_pos.location = (340, -500)
    ng.links.new(_out_sock(oinfo, "Geometry"), _in_sock(samp_pos, "Geometry"))
    ng.links.new(_out_sock(in_pos, "Position"), _in_sock(samp_pos, "Value"))
    ng.links.new(_out_sock(in_idx, "Index"), _in_sock(samp_pos, "Index"))

    in_err_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
    in_err_attr.data_type = "FLOAT"
    in_err_attr.location = (120, -660)
    _in_sock(in_err_attr, "Name").default_value = ATTR_STRETCH_RATIO

    samp_err = ng.nodes.new("GeometryNodeSampleIndex")
    samp_err.data_type = "FLOAT"
    samp_err.domain = "POINT"
    samp_err.location = (340, -680)
    ng.links.new(_out_sock(oinfo, "Geometry"), _in_sock(samp_err, "Geometry"))
    ng.links.new(_out_sock(in_err_attr, "Attribute"), _in_sock(samp_err, "Value"))
    ng.links.new(_out_sock(in_idx, "Index"), _in_sock(samp_err, "Index"))

    # Fast Live/Cache True-branch: bypasses all 5 `_gpuxpbd_*` StoreNamedAttribute nodes & wildcard RemoveAttribute!
    set_pos = ng.nodes.new("GeometryNodeSetPosition")
    set_pos.location = (580, 60)
    ng.links.new(gin.outputs["Geometry"], _in_sock(set_pos, "Geometry"))
    ng.links.new(_out_sock(samp_pos, "Value"), _in_sock(set_pos, "Position"))

    sw_geo = ng.nodes.new("GeometryNodeSwitch")
    sw_geo.input_type = "GEOMETRY"
    sw_geo.location = (810, 80)
    ng.links.new(and_2.outputs[0], _in_sock(sw_geo, "Switch"))
    ng.links.new(prev_geo, _in_sock(sw_geo, "False"))
    ng.links.new(_out_sock(set_pos, "Geometry"), _in_sock(sw_geo, "True"))
    ng.links.new(_out_sock(sw_geo, "Output"), gout.inputs["Geometry"])

    sw_err = ng.nodes.new("GeometryNodeSwitch")
    sw_err.input_type = "FLOAT"
    sw_err.location = (810, -480)
    _in_sock(sw_err, "False").default_value = 1.0
    ng.links.new(and_2.outputs[0], _in_sock(sw_err, "Switch"))
    ng.links.new(_out_sock(samp_err, "Value"), _in_sock(sw_err, "True"))
    ng.links.new(_out_sock(sw_err, "Output"), gout.inputs["Residual Error"])

    return ng


def ensure_gpu_collider_group() -> bpy.types.NodeTree:
    """Creates or returns the shared `GPU Collider` GeometryNodeTree."""
    existing = bpy.data.node_groups.get(NG_COLLIDER)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_COLLIDER, "GeometryNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "COLLIDER"
    ng.is_modifier = True
    if hasattr(ng, "is_type_mesh"):
        ng.is_type_mesh = True
    ng.description = "Mark mesh as an external collision obstacle for GPU Cloth Dynamics"

    ng.interface.new_socket(
        "Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry",
        description="Collider geometry",
    )
    ng.interface.new_socket(
        "Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry",
        description="Collider mesh geometry",
    )
    s_en = ng.interface.new_socket(
        "Enabled",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable this mesh as an active GPU cloth collider",
    )
    s_en.default_value = True
    s_en.force_non_field = True

    s_margin = ng.interface.new_socket(
        "Margin",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer collision clearance margin around this obstacle",
    )
    s_margin.subtype = "DISTANCE"
    s_margin.default_value = 0.008
    s_margin.min_value = 0.0002
    s_margin.max_value = 0.1
    s_margin.force_non_field = True

    s_fric = ng.interface.new_socket(
        "Friction",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Coulomb friction coefficient for this collider",
    )
    s_fric.default_value = 0.38
    s_fric.min_value = 0.0
    s_fric.max_value = 2.0
    s_fric.force_non_field = True

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-300, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (260, 0)

    st_tag = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st_tag.domain = "POINT"
    st_tag.data_type = "BOOLEAN"
    st_tag.location = (-20, 0)
    _in_sock(st_tag, "Name").default_value = ATTR_IS_COLLIDER
    ng.links.new(gin.outputs["Geometry"], _in_sock(st_tag, "Geometry"))
    ng.links.new(gin.outputs["Enabled"], _in_sock(st_tag, "Value"))
    ng.links.new(_out_sock(st_tag, "Geometry"), gout.inputs["Geometry"])

    return ng


def ensure_gpu_pin_positions_group() -> bpy.types.NodeTree:
    """Creates or returns the `GPU Pin Positions` Field helper node group."""
    existing = bpy.data.node_groups.get(NG_PIN_POSITIONS)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_PIN_POSITIONS, "GeometryNodeTree")
    ng.nodes.clear()
    ng.interface.clear()
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "PIN_POSITIONS"
    ng.is_modifier = False
    ng.description = "Build a Pin Group weight field from boolean selections or proximity to a target object"

    s_out = ng.interface.new_socket(
        "Pin Group",
        in_out="OUTPUT",
        socket_type="NodeSocketFloat",
        description="Computed per-vertex pin weight [0..1] to connect into GPU Cloth Dynamics",
    )
    s_out.attribute_domain = "POINT"

    s_sel = ng.interface.new_socket(
        "Selection",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Boolean vertex selection to pin",
    )
    s_sel.default_value = True

    s_str = ng.interface.new_socket(
        "Pin Strength",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Pin weight for selected vertices (1.0 = kinematic lock, 0 < w < 1 = soft pin)",
    )
    s_str.subtype = "FACTOR"
    s_str.default_value = 1.0
    s_str.min_value = 0.0
    s_str.max_value = 1.0

    s_use_prox = ng.interface.new_socket(
        "Use Proximity",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Compute smooth pin falloff by distance to Target Object surface",
    )
    s_use_prox.default_value = False
    s_use_prox.force_non_field = True

    s_target = ng.interface.new_socket(
        "Target Object",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Anchor mesh object (e.g. character body, belt, or collar helper) for proximity pinning",
    )
    s_target.force_non_field = True

    s_pdist = ng.interface.new_socket(
        "Pin Distance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Distance within which vertices are pinned at full Pin Strength",
    )
    s_pdist.subtype = "DISTANCE"
    s_pdist.default_value = 0.02
    s_pdist.min_value = 0.0
    s_pdist.max_value = 1.0

    s_fdist = ng.interface.new_socket(
        "Falloff Distance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer distance where proximity pin weight smoothly falls off to 0",
    )
    s_fdist.subtype = "DISTANCE"
    s_fdist.default_value = 0.06
    s_fdist.min_value = 0.0001
    s_fdist.max_value = 2.0

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-720, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (520, 0)

    clamp_str = ng.nodes.new("ShaderNodeClamp")
    clamp_str.location = (-480, 120)
    ng.links.new(gin.outputs["Pin Strength"], clamp_str.inputs["Value"])

    oinfo = ng.nodes.new("GeometryNodeObjectInfo")
    oinfo.transform_space = "RELATIVE"
    oinfo.location = (-480, -140)
    ng.links.new(gin.outputs["Target Object"], _in_sock(oinfo, "Object"))

    prox = ng.nodes.new("GeometryNodeProximity")
    prox.target_element = "FACES"
    prox.location = (-280, -140)
    ng.links.new(_out_sock(oinfo, "Geometry"), _in_sock(prox, "Geometry"))

    mrange = ng.nodes.new("ShaderNodeMapRange")
    mrange.clamp = True
    mrange.location = (-80, -140)
    mrange.inputs["To Min"].default_value = 1.0
    mrange.inputs["To Max"].default_value = 0.0
    ng.links.new(_out_sock(prox, "Distance"), mrange.inputs["Value"])
    ng.links.new(gin.outputs["Pin Distance"], mrange.inputs["From Min"])
    ng.links.new(gin.outputs["Falloff Distance"], mrange.inputs["From Max"])

    mul = ng.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.location = (120, -100)
    ng.links.new(mrange.outputs["Result"], mul.inputs[0])
    ng.links.new(clamp_str.outputs["Result"], mul.inputs[1])

    sw_prox = ng.nodes.new("GeometryNodeSwitch")
    sw_prox.input_type = "FLOAT"
    sw_prox.location = (260, 40)
    ng.links.new(gin.outputs["Use Proximity"], _in_sock(sw_prox, "Switch"))
    ng.links.new(clamp_str.outputs["Result"], _in_sock(sw_prox, "False"))
    ng.links.new(mul.outputs["Value"], _in_sock(sw_prox, "True"))

    sw_sel = ng.nodes.new("GeometryNodeSwitch")
    sw_sel.input_type = "FLOAT"
    sw_sel.location = (400, 40)
    _in_sock(sw_sel, "False").default_value = 0.0
    ng.links.new(gin.outputs["Selection"], _in_sock(sw_sel, "Switch"))
    ng.links.new(_out_sock(sw_prox, "Output"), _in_sock(sw_sel, "True"))
    ng.links.new(_out_sock(sw_sel, "Output"), gout.inputs["Pin Group"])

    return ng


# ---------------------------------------------------------------------------
# Modifier / Node Tree Inspection & Parameter Extraction
# ---------------------------------------------------------------------------


def _is_gpu_cloth_tree(ng: Optional[bpy.types.NodeTree]) -> bool:
    if ng is None or not _is_alive(ng) or ng.bl_idname != "GeometryNodeTree":
        return False
    return ng.name == NG_CLOTH_DYNAMICS or ng.get("gpuxpbd_kind") == "CLOTH_DYNAMICS"


def _is_gpu_collider_tree(ng: Optional[bpy.types.NodeTree]) -> bool:
    if ng is None or not _is_alive(ng) or ng.bl_idname != "GeometryNodeTree":
        return False
    return ng.name == NG_COLLIDER or ng.get("gpuxpbd_kind") == "COLLIDER"


@dataclass
class GnClothBinding:
    """Represents an active `GPU Cloth Dynamics` modifier or inner node on a Mesh object."""

    obj: bpy.types.Object
    modifier: bpy.types.NodesModifier
    cloth_group: bpy.types.NodeTree
    inner_node: Optional[bpy.types.Node] = None  # None when `modifier.node_group == cloth_group`

    @property
    def is_top_level_modifier(self) -> bool:
        return self.inner_node is None

    def get_value(self, socket_name: str, fallback=None):
        if self.is_top_level_modifier:
            sid = _socket_id_map(self.cloth_group).get(socket_name)
            if sid:
                ins = getattr(self.modifier.properties, "inputs", None)
                slot = getattr(ins, sid, None) if ins is not None else None
                if slot is not None and hasattr(slot, "value"):
                    return slot.value
        elif self.inner_node is not None and socket_name in self.inner_node.inputs:
            sock = self.inner_node.inputs[socket_name]
            if hasattr(sock, "default_value"):
                return sock.default_value
        return fallback

    def set_value(self, socket_name: str, value) -> None:
        if self.is_top_level_modifier:
            sid = _socket_id_map(self.cloth_group).get(socket_name)
            if sid:
                ins = getattr(self.modifier.properties, "inputs", None)
                slot = getattr(ins, sid, None) if ins is not None else None
                if slot is not None and hasattr(slot, "value"):
                    slot.value = value
        elif self.inner_node is not None and socket_name in self.inner_node.inputs:
            sock = self.inner_node.inputs[socket_name]
            if hasattr(sock, "default_value"):
                sock.default_value = value
                if self.modifier.node_group is not None:
                    self.modifier.node_group.update_tag()

    def get_attribute_binding(self, socket_name: str) -> Optional[str]:
        """Returns attribute name if a top-level modifier socket is switched to ATTRIBUTE mode."""
        if not self.is_top_level_modifier:
            return None
        sid = _socket_id_map(self.cloth_group).get(socket_name)
        if not sid:
            return None
        ins = getattr(self.modifier.properties, "inputs", None)
        slot = getattr(ins, sid, None) if ins is not None else None
        if slot is not None and getattr(slot, "type", "") == "ATTRIBUTE":
            return str(getattr(slot, "attribute_name", "") or "")
        return None

    def set_attribute_binding(self, socket_name: str, attr_name: str) -> None:
        if not self.is_top_level_modifier:
            return
        sid = _socket_id_map(self.cloth_group).get(socket_name)
        if not sid:
            return
        ins = getattr(self.modifier.properties, "inputs", None)
        slot = getattr(ins, sid, None) if ins is not None else None
        if slot is not None and hasattr(slot, "type") and hasattr(slot, "attribute_name"):
            slot.type = "ATTRIBUTE"
            slot.attribute_name = attr_name

    def ensure_cache_active(self, active: bool) -> None:
        if bool(self.get_value("_Cache Active", False)) != active:
            self.set_value("_Cache Active", active)

    def needs_residual_error(self) -> bool:
        """Returns True only when downstream nodes or modifier output attributes read `Residual Error`."""
        if not self.is_top_level_modifier:
            if self.inner_node is None:
                return False
            res_sock = self.inner_node.outputs.get("Residual Error")
            return bool(res_sock is not None and res_sock.is_linked)
        sid = _out_socket_id_map(self.cloth_group).get("Residual Error")
        if not sid:
            return False
        outs = getattr(self.modifier.properties, "outputs", None)
        slot = getattr(outs, sid, None) if outs is not None else None
        if slot is not None:
            return bool(str(getattr(slot, "attribute_name", "") or "").strip())
        return False

    def get_carrier_object(self) -> Optional[bpy.types.Object]:
        car = self.get_value("_Cache Carrier", None)
        return car if (car is not None and _is_alive(car) and car.type == "MESH") else None

    def is_baked_pc2_active(self) -> bool:
        car = self.get_carrier_object()
        if car is None:
            return False
        cmod = car.modifiers.get(CACHE_MODIFIER_NAME)
        return bool(
            cmod is not None
            and cmod.type == "MESH_CACHE"
            and cmod.show_viewport
            and bool(self.get_value("_Cache Active", False))
        )


def find_gn_cloth_binding(obj: Optional[bpy.types.Object]) -> Optional[GnClothBinding]:
    """Finds the active `GPU Cloth Dynamics` modifier or inner node on `obj`, if any."""
    if obj is None or not _is_alive(obj) or obj.type != "MESH" or is_internal_carrier(obj):
        return None
    for mod in obj.modifiers:
        if mod.type != "NODES" or not mod.show_viewport:
            continue
        ng = getattr(mod, "node_group", None)
        if ng is None:
            continue
        if _is_gpu_cloth_tree(ng):
            return GnClothBinding(obj=obj, modifier=mod, cloth_group=ng, inner_node=None)
        for node in ng.nodes:
            if (
                node.bl_idname == "GeometryNodeGroup"
                and not node.mute
                and _is_gpu_cloth_tree(getattr(node, "node_tree", None))
            ):
                return GnClothBinding(obj=obj, modifier=mod, cloth_group=node.node_tree, inner_node=node)
    return None


def has_active_gn_cloth(obj: Optional[bpy.types.Object]) -> bool:
    return find_gn_cloth_binding(obj) is not None


def has_active_gn_collider(obj: Optional[bpy.types.Object]) -> bool:
    """Returns True if `obj` has an enabled `GPU Collider` or native Blender `Collider` GN modifier."""
    if obj is None or not _is_alive(obj) or obj.type != "MESH" or is_internal_carrier(obj):
        return False
    for mod in obj.modifiers:
        if mod.type != "NODES" or not mod.show_viewport:
            continue
        ng = getattr(mod, "node_group", None)
        if ng is None:
            continue
        if _is_gpu_collider_tree(ng):
            sid = _socket_id_map(ng).get("Enabled")
            ins = getattr(mod.properties, "inputs", None)
            slot = getattr(ins, sid, None) if (ins is not None and sid) else None
            if slot is not None and hasattr(slot, "value"):
                if bool(slot.value):
                    return True
            else:
                return True
        if ng.name in NATIVE_BLENDER_COLLIDER_GROUP_NAMES:
            return True
        for node in ng.nodes:
            if node.bl_idname == "GeometryNodeGroup" and not node.mute:
                sub = getattr(node, "node_tree", None)
                if _is_gpu_collider_tree(sub):
                    en_sock = node.inputs.get("Enabled")
                    if en_sock is None or bool(en_sock.default_value):
                        return True
                elif sub is not None and sub.name in NATIVE_BLENDER_COLLIDER_GROUP_NAMES:
                    return True
    return False


def find_native_blender_cloth_gn_modifier(obj: Optional[bpy.types.Object]) -> Optional[bpy.types.NodesModifier]:
    """Detects Blender 5.2/5.3's built-in CPU `Cloth Dynamics` Geometry Nodes modifier."""
    if obj is None or not _is_alive(obj) or obj.type != "MESH":
        return None
    for mod in obj.modifiers:
        if mod.type == "NODES" and getattr(mod, "node_group", None) is not None:
            if mod.node_group.name in NATIVE_BLENDER_CLOTH_GROUP_NAMES:
                return mod
    return None


@contextmanager
def suspend_gn_post_cloth_for_sample(binding: GnClothBinding) -> Iterator[None]:
    """
    Temporarily disables `_Cache Active`, post-GN modifiers, and any downstream nodes inside an
    outer `GeometryNodeTree` so `evaluated_get(depsgraph).to_mesh()` yields the exact upstream
    cloth mesh + evaluated `_gpuxpbd_*` Field attributes entering `GPU Cloth Dynamics`.
    """
    obj = binding.obj
    mods = list(obj.modifiers)
    gn_idx = mods.index(binding.modifier)

    saved_mods: List[Tuple[str, bool, bool]] = []
    for idx, m in enumerate(mods):
        should_mute = (
            idx > gn_idx
            or m.name == CACHE_MODIFIER_NAME
            or m.type in ("CLOTH", "COLLISION")
        )
        if should_mute and (m.show_viewport or m.show_render):
            saved_mods.append((m.name, m.show_viewport, m.show_render))
            m.show_viewport = False
            m.show_render = False

    saved_sk_mute: Optional[bool] = None
    me = obj.data
    if isinstance(me, bpy.types.Mesh) and me.shape_keys and me.shape_keys.key_blocks:
        kb = me.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
        if kb is not None and not kb.mute:
            saved_sk_mute = kb.mute
            kb.mute = True

    prev_cache_active = bool(binding.get_value("_Cache Active", False))
    if prev_cache_active:
        binding.set_value("_Cache Active", False)

    outer_tree = binding.modifier.node_group if not binding.is_top_level_modifier else None
    gout_sock: Optional[bpy.types.NodeSocket] = None
    saved_from_sock: Optional[bpy.types.NodeSocket] = None
    rewired_outer = False

    if outer_tree is not None and binding.inner_node is not None:
        gout = next(
            (n for n in outer_tree.nodes if n.bl_idname == "NodeGroupOutput" and getattr(n, "is_active_output", True)),
            None,
        )
        if gout is None:
            gout = next((n for n in outer_tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
        if gout is not None and len(gout.inputs) > 0:
            cand_sock = next((s for s in gout.inputs if s.type == "GEOMETRY"), None)
            if cand_sock is not None:
                gout_sock = cand_sock
                cloth_out = binding.inner_node.outputs.get("Geometry")
                if cloth_out is not None:
                    cur_from = cand_sock.links[0].from_socket if cand_sock.links else None
                    if cur_from != cloth_out:
                        saved_from_sock = cur_from
                        outer_tree.links.new(cloth_out, cand_sock)
                        outer_tree.update_tag()
                        rewired_outer = True

    obj.update_tag()
    try:
        yield
    finally:
        if _is_alive(obj):
            if rewired_outer and outer_tree is not None and _is_alive(outer_tree) and gout_sock is not None:
                try:
                    for lk in list(gout_sock.links):
                        outer_tree.links.remove(lk)
                    if saved_from_sock is not None:
                        outer_tree.links.new(saved_from_sock, gout_sock)
                    outer_tree.update_tag()
                except Exception:
                    pass
            if prev_cache_active:
                try:
                    binding.set_value("_Cache Active", True)
                except Exception:
                    pass
            if saved_sk_mute is not None and isinstance(obj.data, bpy.types.Mesh) and obj.data.shape_keys:
                kb_cur = obj.data.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
                if kb_cur is not None:
                    kb_cur.mute = saved_sk_mute
            for mname, sv, sr in saved_mods:
                m_cur = obj.modifiers.get(mname)
                if m_cur is not None:
                    m_cur.show_viewport = sv
                    m_cur.show_render = sr
            obj.update_tag()


# ---------------------------------------------------------------------------
# Carrier Object Management & Per-Vertex Stretch Telemetry
# ---------------------------------------------------------------------------


def _ensure_carrier_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.get(CARRIER_COLLECTION_NAME)
    if col is None:
        col = bpy.data.collections.new(CARRIER_COLLECTION_NAME)
        col.hide_render = True
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def ensure_gn_carrier_object(
    scene: bpy.types.Scene,
    cloth_obj: bpy.types.Object,
    rest_world_pos: np.ndarray,
    triangles: np.ndarray,
    binding: Optional[GnClothBinding] = None,
) -> bpy.types.Object:
    """Creates or updates the hidden world-space carrier Mesh feeding `GPU Cloth Dynamics`."""
    if binding is None:
        binding = find_gn_cloth_binding(cloth_obj)
    nv = int(rest_world_pos.shape[0])
    carrier = binding.get_carrier_object() if binding is not None else None
    cname = f"{CARRIER_OBJ_PREFIX}{cloth_obj.name}"
    if carrier is None:
        existing = scene.objects.get(cname) or bpy.data.objects.get(cname)
        if existing is not None and existing.type == "MESH" and is_internal_carrier(existing):
            carrier = existing

    col = _ensure_carrier_collection(scene)

    need_rebuild = (
        carrier is None
        or not isinstance(carrier.data, bpy.types.Mesh)
        or len(carrier.data.vertices) != nv
    )
    if need_rebuild:
        new_mesh = bpy.data.meshes.new(f"{cname}_mesh")
        new_mesh.vertices.add(nv)
        new_mesh.vertices.foreach_set("co", np.ascontiguousarray(rest_world_pos, dtype=np.float32).ravel())
        nt = int(triangles.shape[0])
        if nt > 0:
            new_mesh.loops.add(nt * 3)
            new_mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(triangles, dtype=np.int32).ravel())
            new_mesh.polygons.add(nt)
            new_mesh.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
            new_mesh.polygons.foreach_set("loop_total", np.full(nt, 3, dtype=np.int32))
        if binding is not None and binding.needs_residual_error():
            attr = new_mesh.attributes.new(ATTR_STRETCH_RATIO, "FLOAT", "POINT")
            attr.data.foreach_set("value", np.ones(nv, dtype=np.float32))
        new_mesh.update()

        if carrier is None:
            carrier = bpy.data.objects.new(cname, new_mesh)
        else:
            old_mesh = carrier.data
            carrier.data = new_mesh
            if old_mesh is not None and old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
    else:
        me = carrier.data
        if binding is not None and binding.needs_residual_error() and ATTR_STRETCH_RATIO not in me.attributes:
            attr = me.attributes.new(ATTR_STRETCH_RATIO, "FLOAT", "POINT")
            attr.data.foreach_set("value", np.ones(nv, dtype=np.float32))

    carrier["gpuxpbd_internal_carrier"] = True
    carrier.matrix_world.identity()
    if carrier.name not in col.objects:
        col.objects.link(carrier)
    try:
        carrier.hide_set(True)
    except Exception:
        pass
    carrier.hide_render = True
    carrier.hide_select = True

    if binding is not None:
        binding.set_value("_Cache Carrier", carrier)

    return carrier


def update_gn_carrier_frame(
    carrier_obj: bpy.types.Object,
    world_pos: np.ndarray,
    stretch_ratios: Optional[np.ndarray] = None,
) -> None:
    """Zero-loop C upload of simulated world positions & per-vertex stretch ratio into carrier mesh."""
    me: bpy.types.Mesh = carrier_obj.data
    nv = len(me.vertices)
    if world_pos.shape[0] != nv:
        return
    me.vertices.foreach_set("co", np.ascontiguousarray(world_pos, dtype=np.float32).ravel())
    if stretch_ratios is not None and stretch_ratios.shape[0] == nv:
        attr = me.attributes.get(ATTR_STRETCH_RATIO)
        if attr is None:
            attr = me.attributes.new(ATTR_STRETCH_RATIO, "FLOAT", "POINT")
        attr.data.foreach_set("value", np.ascontiguousarray(stretch_ratios, dtype=np.float32))
    me.update()


def build_unique_mesh_edges(
    rest_world_pos: np.ndarray,
    triangles: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precomputes unique triangle edges `(E, 2)` and rest lengths `(E,)` for `Residual Error`."""
    if triangles.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)
    e01 = triangles[:, [0, 1]]
    e12 = triangles[:, [1, 2]]
    e20 = triangles[:, [2, 0]]
    raw = np.vstack([e01, e12, e20])
    lo = np.minimum(raw[:, 0], raw[:, 1])
    hi = np.maximum(raw[:, 0], raw[:, 1])
    valid = lo != hi
    pairs = np.stack([lo[valid], hi[valid]], axis=1)
    if pairs.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32)
    nv = max(1, int(rest_world_pos.shape[0]))
    keys = pairs[:, 0].astype(np.int64) * nv + pairs[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    edges = np.ascontiguousarray(pairs[uniq_idx], dtype=np.int32)
    diff = rest_world_pos[edges[:, 1]] - rest_world_pos[edges[:, 0]]
    rest_lens = np.maximum(np.linalg.norm(diff, axis=1).astype(np.float32), 1e-6)
    return edges, rest_lens


def compute_vertex_stretch_ratios(
    world_pos: np.ndarray,
    edges: Optional[np.ndarray],
    rest_lens: Optional[np.ndarray],
    out_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes per-vertex peak edge stretch ratio (`1.0` = rest) in vectorized NumPy."""
    nv = world_pos.shape[0]
    if out_buf is None or out_buf.shape != (nv,) or out_buf.dtype != np.float32:
        out_buf = np.ones(nv, dtype=np.float32)
    else:
        out_buf.fill(1.0)
    if edges is None or rest_lens is None or edges.shape[0] == 0:
        return out_buf
    diff = world_pos[edges[:, 1]] - world_pos[edges[:, 0]]
    cur_len = np.sqrt(np.einsum("ij,ij->i", diff, diff, dtype=np.float32))
    ratios = cur_len / rest_lens
    np.maximum.at(out_buf, edges[:, 0], ratios)
    np.maximum.at(out_buf, edges[:, 1], ratios)
    return out_buf


# ---------------------------------------------------------------------------
# Mapping `GPU Cloth Dynamics` Sockets & Fields -> Solver C Structs
# ---------------------------------------------------------------------------


def stretchiness_to_compliance(s: np.ndarray | float) -> np.ndarray | float:
    """Maps intuitive `[0, 1+]` Stretchiness to XPBD `stretch_compliance`."""
    if isinstance(s, np.ndarray):
        clamped = np.maximum(s, 0.0)
        return (0.25 * np.power(clamped, 2.75)).astype(np.float32)
    val = max(0.0, float(s))
    return 0.0 if val <= 0.0 else float(0.25 * (val ** 2.75))


def bendiness_to_compliance(b: np.ndarray | float) -> np.ndarray | float:
    """Maps intuitive `[0, 1+]` Bendiness to XPBD dihedral `bend_compliance`."""
    if isinstance(b, np.ndarray):
        clamped = np.maximum(b, 0.0)
        return (2.0 * np.power(clamped, 3.0)).astype(np.float32)
    val = max(0.0, float(b))
    return 0.0 if val <= 0.0 else float(2.0 * (val ** 3.0))


def split_field_to_base_and_mult(
    arr: np.ndarray,
    min_floor: float,
) -> Tuple[float, Optional[np.ndarray]]:
    """Splits a per-vertex physical array into `(scalar_base, optional_per_vert_mult)`."""
    if arr.size == 0:
        return 0.0, None
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax <= 1e-9:
        return 0.0, None
    if abs(vmax - vmin) <= max(1e-7, 1e-4 * vmax):
        return float(arr[0]), None
    base = max(float(np.median(arr)), min_floor)
    mult = np.ascontiguousarray(arr / base, dtype=np.float32)
    return base, mult


@dataclass
class GnClothResolvedSettings:
    substeps: int
    constraint_iters: int
    live_timeline: bool
    weld_uv_seams: bool
    enable_sewing: bool
    fabric_density: float
    stretch_compliance: float
    bend_compliance: float
    friction: float
    cloth_thickness: float
    shrink_factor: float
    damping: float
    enable_gravity: bool
    gravity: Tuple[float, float, float]
    enable_wind: bool
    wind_vel: Tuple[float, float, float]
    air_drag: float
    enable_self_collision: bool
    body_collider: Optional[bpy.types.Object]
    effectors_collection: Optional[bpy.types.Collection]
    collision_margin: float
    enable_ground: bool
    ground_z: float
    realtime_adaptive: bool = False
    stretch_comp_mult: Optional[np.ndarray] = None
    bend_comp_mult: Optional[np.ndarray] = None
    friction_mult: Optional[np.ndarray] = None
    thickness_mult: Optional[np.ndarray] = None

    def to_c_params(self, fps: float) -> GpuXpbdParams:
        p = GpuXpbdParams()
        p.substeps = self.substeps
        p.constraint_iters = self.constraint_iters
        p.frame_dt = 1.0 / max(1.0, float(fps))
        p.stretch_compliance = self.stretch_compliance
        p.bend_compliance = self.bend_compliance
        p.sew_compliance = 1e-5
        p.pin_compliance = 1e-5
        p.shrink_factor = self.shrink_factor
        p.sew_rest_scale = 0.0
        p.sor_omega = 1.05
        p.hard_pin_mode = 1
        p.enable_tether = 1
        p.tether_max_scale = 1.06
        p.tether_stiffness = 0.85
        p.gravity[:] = self.gravity if self.enable_gravity else (0.0, 0.0, 0.0)
        p.damping = self.damping
        p.max_speed = 25.0
        p.sleep_threshold = 0.006
        p.enable_wind = 1 if self.enable_wind else 0
        p.wind_vel[:] = self.wind_vel
        p.air_drag = self.air_drag
        p.air_lift = 0.10
        p.enable_self_collision = 1 if self.enable_self_collision else 0
        p.self_collision_interval = 1
        p.cloth_thickness = self.cloth_thickness
        p.self_friction = self.friction
        p.enable_body_collision = 1
        p.collision_margin = self.collision_margin
        p.body_friction = self.friction
        p.enable_ground = 1 if self.enable_ground else 0
        p.ground_z = self.ground_z
        p.ground_friction = self.friction
        return p

    def to_garment_config(self, sew_scale_override: Optional[float] = None) -> GpuXpbdGarmentConfig:
        gc = GpuXpbdGarmentConfig()
        gc.stretch_compliance = self.stretch_compliance
        gc.bend_compliance = self.bend_compliance
        gc.sew_compliance = 1e-5
        gc.pin_compliance = 1e-5
        gc.shrink_factor = self.shrink_factor
        gc.sew_rest_scale = 0.0 if sew_scale_override is None else float(sew_scale_override)
        gc.sor_omega = 1.05
        gc.hard_pin_mode = 1
        gc.enable_tether = 1
        gc.tether_max_scale = 1.06
        gc.tether_stiffness = 0.85
        gc.avg_edge_length = 0.015
        gc.gravity[:] = self.gravity if self.enable_gravity else (0.0, 0.0, 0.0)
        gc.damping = self.damping
        gc.max_speed = 25.0
        gc.sleep_threshold = 0.006
        gc.enable_wind = 1 if self.enable_wind else 0
        gc.wind_vel[:] = self.wind_vel
        gc.air_drag = self.air_drag
        gc.air_lift = 0.10
        gc.enable_self_collision = 1 if self.enable_self_collision else 0
        gc.collide_other_garments = 1 if self.enable_self_collision else 0
        gc.cloth_thickness = self.cloth_thickness
        gc.self_friction = self.friction
        gc.enable_body_collision = 1
        gc.collision_margin = self.collision_margin
        gc.body_friction = self.friction
        gc.enable_ground = 1 if self.enable_ground else 0
        gc.ground_z = self.ground_z
        gc.ground_friction = self.friction
        return gc


def resolve_gn_cloth_settings(
    binding: GnClothBinding,
    field_stretch: Optional[np.ndarray] = None,
    field_bend: Optional[np.ndarray] = None,
    field_friction: Optional[np.ndarray] = None,
    field_radius: Optional[np.ndarray] = None,
) -> GnClothResolvedSettings:
    """Reads all scalar & Field sockets (plus Force Field effectors) from a `GnClothBinding`."""
    substeps = max(1, int(binding.get_value("Substeps", 16)))
    iters = max(1, int(binding.get_value("Constraint Steps", 3)))
    live_tl = bool(binding.get_value("Live Timeline", True))
    rt_adapt = bool(binding.get_value("Realtime Adaptive", False))
    weld = bool(binding.get_value("Weld UV Seams", True))
    sew = bool(binding.get_value("Sewing Springs", True))
    mass = max(0.01, float(binding.get_value("Mass", 0.18)))
    shrink = float(np.clip(float(binding.get_value("Shrink", 1.0)), 0.5, 1.5))
    damping = max(0.0, float(binding.get_value("Linear Damping", 1.4)))

    use_grav = bool(binding.get_value("Gravity", True))
    gvec_raw = binding.get_value("Gravity Vector", (0.0, 0.0, -9.81))
    gvec = (float(gvec_raw[0]), float(gvec_raw[1]), float(gvec_raw[2]))

    use_wind = bool(binding.get_value("Wind", False))
    wvec_raw = binding.get_value("Wind Velocity", (2.5, 0.5, 0.2))
    wx, wy, wz = float(wvec_raw[0]), float(wvec_raw[1]), float(wvec_raw[2])
    air_drag = max(0.0, float(binding.get_value("Air Drag", 0.45)))

    self_coll = bool(binding.get_value("Self Collision", True))
    body_obj = binding.get_value("Body Collider", None)
    eff_col = binding.get_value("Effectors Collection", None)
    margin = max(0.0002, float(binding.get_value("Body Margin", 0.008)))
    use_ground = bool(binding.get_value("Ground Plane", False))
    ground_z = float(binding.get_value("Ground Z", 0.0))

    # Also accumulate any Blender WIND Force Field effectors placed in Effectors Collection
    if eff_col is not None and _is_alive(eff_col):
        ext_wx, ext_wy, ext_wz = 0.0, 0.0, 0.0
        found_wind_effector = False
        for eo in eff_col.all_objects:
            fld = getattr(eo, "field", None)
            if fld is not None and getattr(fld, "type", "") == "WIND" and not eo.hide_get():
                # Blender Wind Force Field blows along local +Z
                m3 = np.asarray(eo.matrix_world, dtype=np.float32)[:3, 2]
                nrm = float(np.linalg.norm(m3))
                if nrm > 1e-6:
                    d = m3 / nrm
                    strength = float(fld.strength)
                    ext_wx += float(d[0]) * strength
                    ext_wy += float(d[1]) * strength
                    ext_wz += float(d[2]) * strength
                    found_wind_effector = True
        if found_wind_effector:
            if not use_wind:
                wx, wy, wz = ext_wx, ext_wy, ext_wz
                use_wind = True
            else:
                wx += ext_wx
                wy += ext_wy
                wz += ext_wz

    # Scalar vs Per-Vertex Field resolution
    if field_stretch is not None and field_stretch.size > 0:
        comp_arr = stretchiness_to_compliance(field_stretch)
        assert isinstance(comp_arr, np.ndarray)
        s_base, s_mult = split_field_to_base_and_mult(comp_arr, 1e-6)
    else:
        s_base = float(stretchiness_to_compliance(float(binding.get_value("Stretchiness", 0.02))))
        s_mult = None

    if field_bend is not None and field_bend.size > 0:
        b_arr = bendiness_to_compliance(field_bend)
        assert isinstance(b_arr, np.ndarray)
        b_base, b_mult = split_field_to_base_and_mult(b_arr, 1e-5)
    else:
        b_base = float(bendiness_to_compliance(float(binding.get_value("Bendiness", 0.28))))
        b_mult = None

    if field_friction is not None and field_friction.size > 0:
        f_arr = np.maximum(field_friction, 0.0).astype(np.float32)
        f_base, f_mult = split_field_to_base_and_mult(f_arr, 1e-4)
    else:
        f_base = max(0.0, float(binding.get_value("Friction", 0.38)))
        f_mult = None

    if field_radius is not None and field_radius.size > 0:
        r_arr = np.maximum(field_radius, 0.0003).astype(np.float32)
        r_base, r_mult = split_field_to_base_and_mult(r_arr, 0.0003)
    else:
        r_base = max(0.0003, float(binding.get_value("Collision Radius", 0.0035)))
        r_mult = None

    return GnClothResolvedSettings(
        substeps=substeps,
        constraint_iters=iters,
        live_timeline=live_tl,
        weld_uv_seams=weld,
        enable_sewing=sew,
        fabric_density=mass,
        stretch_compliance=s_base,
        bend_compliance=b_base,
        friction=f_base,
        cloth_thickness=r_base,
        shrink_factor=shrink,
        damping=damping,
        enable_gravity=use_grav,
        gravity=gvec,
        enable_wind=use_wind,
        wind_vel=(wx, wy, wz),
        air_drag=air_drag,
        enable_self_collision=self_coll,
        body_collider=body_obj if (body_obj is not None and _is_alive(body_obj) and body_obj.type == "MESH") else None,
        effectors_collection=eff_col if (eff_col is not None and _is_alive(eff_col)) else None,
        collision_margin=margin,
        enable_ground=use_ground,
        ground_z=ground_z,
        realtime_adaptive=rt_adapt,
        stretch_comp_mult=s_mult,
        bend_comp_mult=b_mult,
        friction_mult=f_mult,
        thickness_mult=r_mult,
    )


# ---------------------------------------------------------------------------
# Automatic Real-Time Timeline Playback Engine (`Spacebar` Play)
# ---------------------------------------------------------------------------


@dataclass
class _GnTimelineRuntime:
    scene_ptr: int
    garment_ptrs: Tuple[int, ...]
    vert_counts: Tuple[int, ...]
    coll_ptrs: Tuple[int, ...]
    solver: GpuClothSolver
    garment_objs: List[bpy.types.Object]
    carriers: List[bpy.types.Object]
    slices: List[Tuple[int, int]]
    rest_comb: np.ndarray
    pin_buf: np.ndarray
    base_locals: List[np.ndarray]
    has_pre_deformers: List[bool]
    last_cloth_mws: List[Optional[np.ndarray]]
    initial_resolved: List[GnClothResolvedSettings]
    cset: object
    coll_objs: List[bpy.types.Object]
    coll_vcounts: List[int]
    coll_buf: Optional[np.ndarray]
    scratch_1d: Optional[np.ndarray]
    last_frame: int
    adaptive_ctrl: AdaptiveStepController = field(default_factory=AdaptiveStepController)

    def close(self) -> None:
        if self.solver is not None:
            self.solver.close()


_TIMELINE_RUNTIME: Optional[_GnTimelineRuntime] = None
_IN_TIMELINE_HANDLER: bool = False


def close_gn_timeline_session() -> None:
    """Safely closes any active real-time Geometry Nodes timeline GPU session."""
    global _TIMELINE_RUNTIME
    if _TIMELINE_RUNTIME is not None:
        try:
            _TIMELINE_RUNTIME.close()
        except Exception:
            pass
        _TIMELINE_RUNTIME = None


def _discover_live_gn_garments(scene: bpy.types.Scene) -> List[Tuple[bpy.types.Object, GnClothBinding]]:
    items: List[Tuple[bpy.types.Object, GnClothBinding]] = []
    for ob in scene.objects:
        if ob is None or ob.type != "MESH" or ob.hide_get() or is_internal_carrier(ob):
            continue
        b = find_gn_cloth_binding(ob)
        if b is None:
            continue
        if not bool(b.get_value("Live Timeline", True)):
            continue
        if b.is_baked_pc2_active():
            continue
        items.append((ob, b))
    items.sort(key=lambda pair: (pair[0].name, pair[0].as_pointer()))
    return items


def _build_timeline_runtime(
    scene: bpy.types.Scene,
    pairs: List[Tuple[bpy.types.Object, GnClothBinding]],
    cur_frame: int,
) -> Optional[_GnTimelineRuntime]:
    from .core.extractor import build_collider_set, extract_cloth_topology, gather_collider_objects

    depsgraph = bpy.context.evaluated_depsgraph_get()
    garments = [p[0] for p in pairs]
    bindings = [p[1] for p in pairs]

    cloth_datas = [extract_cloth_topology(g, depsgraph) for g in garments]
    resolved = [
        resolve_gn_cloth_settings(
            b,
            field_stretch=cd.gn_raw_stretch,
            field_bend=cd.gn_raw_bend,
            field_friction=cd.gn_raw_friction,
            field_radius=cd.gn_raw_radius,
        )
        for b, cd in zip(bindings, cloth_datas)
    ]

    garment_ptrs = {g.as_pointer() for g in garments}
    coll_seen = set()
    coll_objs: List[bpy.types.Object] = []
    for g in garments:
        for co in gather_collider_objects(scene, g):
            if co.as_pointer() not in garment_ptrs and co.as_pointer() not in coll_seen:
                coll_seen.add(co.as_pointer())
                coll_objs.append(co)
    coll_objs.sort(key=lambda o: (o.name, o.as_pointer()))
    cset = build_collider_set(coll_objs, depsgraph)

    rest_chunks: List[np.ndarray] = []
    tri_chunks: List[np.ndarray] = []
    sew_chunks: List[np.ndarray] = []
    pin_chunks: List[np.ndarray] = []
    gid_chunks: List[np.ndarray] = []
    densities: List[float] = []
    weld_tols: List[float] = []
    slices: List[Tuple[int, int]] = []
    carriers: List[bpy.types.Object] = []
    last_cloth_mws: List[Optional[np.ndarray]] = []

    v_off = 0
    for gi, (g, b, cd, rs) in enumerate(zip(garments, bindings, cloth_datas, resolved)):
        nv = cd.rest_world_pos.shape[0]
        rest_chunks.append(cd.rest_world_pos)
        tri_chunks.append(cd.triangles + v_off)
        if rs.enable_sewing and cd.sewing_edges.shape[0] > 0:
            sew_chunks.append(cd.sewing_edges + v_off)
        pin_chunks.append(cd.pin_weights)
        gid_chunks.append(np.full(nv, gi, dtype=np.int32))
        densities.append(rs.fabric_density)
        weld_tols.append(0.0002 if rs.weld_uv_seams else 0.0)
        slices.append((v_off, v_off + nv))
        v_off += nv

        car = ensure_gn_carrier_object(scene, g, cd.rest_world_pos, cd.triangles, binding=b)
        remove_mesh_cache_modifier(car, delete_file=False)
        init_ratios = np.ones(nv, dtype=np.float32) if b.needs_residual_error() else None
        update_gn_carrier_frame(car, cd.rest_world_pos, init_ratios)
        b.ensure_cache_active(True)
        carriers.append(car)
        if cd.has_pre_deformers:
            last_cloth_mws.append(None)
        else:
            last_cloth_mws.append(np.asarray(g.evaluated_get(depsgraph).matrix_world, dtype=np.float32).copy())

    comb_rest = np.ascontiguousarray(np.vstack(rest_chunks), dtype=np.float32)
    comb_tris = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.int32)
    comb_sew = (
        np.ascontiguousarray(np.vstack(sew_chunks), dtype=np.int32)
        if sew_chunks
        else np.empty((0, 2), dtype=np.int32)
    )
    comb_pin = np.ascontiguousarray(np.concatenate(pin_chunks), dtype=np.float32)
    comb_gids = np.ascontiguousarray(np.concatenate(gid_chunks), dtype=np.int32)

    def _concat_mult(attr_name: str) -> Optional[np.ndarray]:
        if not any(getattr(rs, attr_name) is not None for rs in resolved):
            return None
        out = np.ones(v_off, dtype=np.float32)
        for (r0, r1), rs in zip(slices, resolved):
            m = getattr(rs, attr_name)
            if m is not None and m.shape[0] == (r1 - r0):
                out[r0:r1] = m
        return out

    s_mult = _concat_mult("stretch_comp_mult")
    b_mult = _concat_mult("bend_comp_mult")
    t_mult = _concat_mult("thickness_mult")
    f_mult = _concat_mult("friction_mult")

    solver = GpuClothSolver(
        rest_positions=comb_rest,
        triangles=comb_tris,
        sewing_edges=comb_sew,
        pin_weights=comb_pin,
        collider_verts=cset.world_verts,
        collider_tris=cset.triangles,
        stretch_compliance_mult=s_mult,
        bend_compliance_mult=b_mult,
        thickness_mult=t_mult,
        friction_mult=f_mult,
        garment_ids=comb_gids,
        garment_densities=densities,
        garment_weld_tols=weld_tols,
        backend=scene.gpuxpbd.compute_backend,
    )

    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    gp = resolved[0].to_c_params(fps)
    gp.substeps = max(r.substeps for r in resolved)
    gp.constraint_iters = max(r.constraint_iters for r in resolved)
    solver.set_params(gp)
    solver.set_garment_configs([r.to_garment_config() for r in resolved])

    st = solver.get_stats()
    for (r0, r1), g in zip(slices, garments):
        g.gpuxpbd.stat_sim_verts = st.num_sim_verts if len(garments) == 1 else (r1 - r0)
        g.gpuxpbd.stat_constraints = (
            st.num_stretch_constraints + st.num_bend_constraints + st.num_sew_constraints
        )
        g.gpuxpbd.stat_colors = st.num_stretch_colors

    max_v = max(
        max((cd.base_local_pos.shape[0] for cd in cloth_datas), default=0),
        max(cset.vert_counts, default=0),
    )

    return _GnTimelineRuntime(
        scene_ptr=scene.as_pointer(),
        garment_ptrs=tuple(g.as_pointer() for g in garments),
        vert_counts=tuple(cd.base_local_pos.shape[0] for cd in cloth_datas),
        coll_ptrs=tuple(o.as_pointer() for o in cset.objects),
        solver=solver,
        garment_objs=garments,
        carriers=carriers,
        slices=slices,
        rest_comb=comb_rest,
        pin_buf=comb_rest.copy(),
        base_locals=[cd.base_local_pos for cd in cloth_datas],
        has_pre_deformers=[cd.has_pre_deformers for cd in cloth_datas],
        last_cloth_mws=last_cloth_mws,
        initial_resolved=resolved,
        cset=cset,
        coll_objs=cset.objects,
        coll_vcounts=cset.vert_counts,
        coll_buf=cset.world_verts.copy() if cset.world_verts.size > 0 else None,
        scratch_1d=np.empty(max_v * 3, dtype=np.float32) if max_v > 0 else None,
        last_frame=cur_frame,
    )


def _sync_live_gn_scalars(rt: _GnTimelineRuntime, scene: bpy.types.Scene, bindings: List[GnClothBinding]) -> bool:
    """Syncs live slider tweaks & optional adaptive frame budget; returns whether adaptive mode is active."""
    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    rs_list = [resolve_gn_cloth_settings(b) for b in bindings]
    # Preserve Field-derived base scalar compliances when per-vertex Field multipliers are present
    for rs, init_rs in zip(rs_list, rt.initial_resolved):
        if init_rs.stretch_comp_mult is not None:
            rs.stretch_compliance = init_rs.stretch_compliance
        if init_rs.bend_comp_mult is not None:
            rs.bend_compliance = init_rs.bend_compliance
        if init_rs.friction_mult is not None:
            rs.friction = init_rs.friction
        if init_rs.thickness_mult is not None:
            rs.cloth_thickness = init_rs.cloth_thickness

    scfg = getattr(scene, "gpuxpbd", None)
    adaptive_on = bool(getattr(scfg, "adaptive_realtime", False)) or any(r.realtime_adaptive for r in rs_list)
    base_sub = max(r.substeps for r in rs_list)
    base_it = max(r.constraint_iters for r in rs_list)
    eff_sub, eff_it, eff_sc = rt.adaptive_ctrl.resolve(base_sub, base_it, 1, adaptive_on)

    gp = rs_list[0].to_c_params(fps)
    gp.substeps = eff_sub
    gp.constraint_iters = eff_it
    gp.self_collision_interval = eff_sc
    rt.solver.set_params(gp)
    rt.solver.set_garment_configs([r.to_garment_config() for r in rs_list])
    return adaptive_on


@persistent
def on_gn_frame_change_post(scene: bpy.types.Scene, _depsgraph=None) -> None:
    """Drives real-time GPU simulation automatically when playing the timeline (`Spacebar`)."""
    global _TIMELINE_RUNTIME, _IN_TIMELINE_HANDLER
    if _IN_TIMELINE_HANDLER or not _is_alive(scene):
        return
    scfg = getattr(scene, "gpuxpbd", None)
    if scfg is None or scfg.bake_running or scfg.live_running:
        return

    pairs = _discover_live_gn_garments(scene)
    if not pairs:
        if _TIMELINE_RUNTIME is not None:
            close_gn_timeline_session()
        return

    _IN_TIMELINE_HANDLER = True
    try:
        from .core.extractor import (
            ColliderSet,
            sample_cloth_skinned_world_positions_ex,
            update_collider_world_verts_ex,
        )

        t_frame_start = time.perf_counter()
        cur_frame = int(scene.frame_current)
        f_start = int(scene.frame_start)
        garment_ptrs = tuple(p[0].as_pointer() for p in pairs)
        bindings = [p[1] for p in pairs]

        rt = _TIMELINE_RUNTIME
        rt_valid = (
            rt is not None
            and rt.scene_ptr == scene.as_pointer()
            and rt.garment_ptrs == garment_ptrs
            and all(_is_alive(g) for g in rt.garment_objs)
            and all(_is_alive(c) for c in rt.carriers)
            and all(_is_alive(co) for co in rt.coll_objs)
        )

        # At or before start frame: initialize or reset to rest pose
        if cur_frame <= f_start or not rt_valid:
            if cur_frame <= f_start and rt_valid and rt is not None:
                # Sample current frame rest/skinned positions & reset purely on GPU (zero alloc!)
                depsgraph = bpy.context.evaluated_depsgraph_get()
                with ExitStack() as st_stack:
                    for b, pre in zip(bindings, rt.has_pre_deformers):
                        if pre:
                            st_stack.enter_context(suspend_gn_post_cloth_for_sample(b))
                    if any(rt.has_pre_deformers):
                        depsgraph = bpy.context.evaluated_depsgraph_get()
                    for gi, ((r0, r1), g, bl, pre) in enumerate(
                        zip(rt.slices, rt.garment_objs, rt.base_locals, rt.has_pre_deformers)
                    ):
                        sample_cloth_skinned_world_positions_ex(
                            g,
                            depsgraph,
                            bl,
                            pre,
                            out=rt.pin_buf[r0:r1],
                            scratch_1d=rt.scratch_1d,
                            ignore_gn_carrier=True,
                            last_mw=None,
                        )
                        if not pre:
                            rt.last_cloth_mws[gi] = np.asarray(
                                g.evaluated_get(depsgraph).matrix_world, dtype=np.float32
                            ).copy()
                if rt.coll_objs and isinstance(rt.cset, ColliderSet):
                    rt.cset.last_matrices = [None] * len(rt.coll_objs)
                    rt.coll_buf, _ = update_collider_world_verts_ex(
                        rt.cset, depsgraph, rt.coll_buf, scratch_1d=rt.scratch_1d
                    )
                rt.solver.reset(rt.pin_buf, rt.coll_buf)
                rt.adaptive_ctrl.reset()
                for (r0, r1), car, b in zip(rt.slices, rt.carriers, bindings):
                    rst_ratios = np.ones(r1 - r0, dtype=np.float32) if b.needs_residual_error() else None
                    update_gn_carrier_frame(car, rt.pin_buf[r0:r1], rst_ratios)
                    b.ensure_cache_active(True)
                rt.last_frame = cur_frame
                return

            close_gn_timeline_session()
            _TIMELINE_RUNTIME = _build_timeline_runtime(scene, pairs, cur_frame)
            return

        assert rt is not None
        if cur_frame == rt.last_frame:
            return
        if cur_frame < rt.last_frame:
            # Backward scrub while > f_start: hold last simulated state until reset at f_start
            return

        steps_to_run = min(4, cur_frame - rt.last_frame)
        adaptive_on = _sync_live_gn_scalars(rt, scene, bindings)

        any_pins_moved = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        if any(rt.has_pre_deformers):
            with ExitStack() as st_stack:
                for b, pre in zip(bindings, rt.has_pre_deformers):
                    if pre:
                        st_stack.enter_context(suspend_gn_post_cloth_for_sample(b))
                depsgraph_up = bpy.context.evaluated_depsgraph_get()
                for gi, ((r0, r1), g, bl, pre) in enumerate(
                    zip(rt.slices, rt.garment_objs, rt.base_locals, rt.has_pre_deformers)
                ):
                    _, moved = sample_cloth_skinned_world_positions_ex(
                        g,
                        depsgraph_up,
                        bl,
                        pre,
                        out=rt.pin_buf[r0:r1],
                        scratch_1d=rt.scratch_1d,
                        ignore_gn_carrier=True,
                        last_mw=rt.last_cloth_mws[gi],
                    )
                    if moved:
                        any_pins_moved = True
            depsgraph = bpy.context.evaluated_depsgraph_get()
        else:
            for gi, ((r0, r1), g, bl) in enumerate(zip(rt.slices, rt.garment_objs, rt.base_locals)):
                _, moved = sample_cloth_skinned_world_positions_ex(
                    g,
                    depsgraph,
                    bl,
                    False,
                    out=rt.pin_buf[r0:r1],
                    scratch_1d=rt.scratch_1d,
                    ignore_gn_carrier=True,
                    last_mw=rt.last_cloth_mws[gi],
                )
                if moved:
                    any_pins_moved = True

        any_coll_moved = False
        if rt.coll_objs and isinstance(rt.cset, ColliderSet):
            rt.coll_buf, any_coll_moved = update_collider_world_verts_ex(
                rt.cset, depsgraph, rt.coll_buf, scratch_1d=rt.scratch_1d
            )

        pin_arg = rt.pin_buf if any_pins_moved else None
        coll_arg = rt.coll_buf if any_coll_moved else None
        sim_out = rt.pin_buf
        for s_idx in range(steps_to_run):
            # Only the first catch-up step carries new frame kinematics; subsequent catch-up steps settle at target
            sim_out = rt.solver.step_frame(pin_arg if s_idx == 0 else None, coll_arg if s_idx == 0 else None)

        want_err = [b.needs_residual_error() for b in bindings]
        gpu_vert_ratios = rt.solver.get_vertex_stretch_ratios() if any(want_err) else None

        step_ms = rt.solver.get_stats().last_step_ms
        for (r0, r1), g, car, b, w_err in zip(rt.slices, rt.garment_objs, rt.carriers, bindings, want_err):
            g_world = sim_out[r0:r1]
            v_ratios = gpu_vert_ratios[r0:r1] if (w_err and gpu_vert_ratios is not None) else None
            update_gn_carrier_frame(car, g_world, v_ratios)
            b.ensure_cache_active(True)
            g.gpuxpbd.stat_last_ms = step_ms

        total_frame_ms = (time.perf_counter() - t_frame_start) * 1000.0
        target_fps = int(getattr(scfg, "realtime_target_fps", 30))
        rt.adaptive_ctrl.record_frame_ms(total_frame_ms, adaptive_on, target_fps)
        rt.last_frame = cur_frame
    except Exception:
        close_gn_timeline_session()
    finally:
        _IN_TIMELINE_HANDLER = False


# ---------------------------------------------------------------------------
# Geometry Nodes Operators & Native Menus
# ---------------------------------------------------------------------------


NODE_TYPE_ITEMS = [
    ("CLOTH_DYNAMICS", "GPU Cloth Dynamics", "Add GPU XPBD Cloth Dynamics simulation node"),
    ("COLLIDER", "GPU Collider", "Add GPU Collider obstacle marker node"),
    ("PIN_POSITIONS", "GPU Pin Positions", "Add procedural Pin Group selection / proximity falloff node"),
]


class GPUXPBD_OT_add_gn_node(bpy.types.Operator):
    bl_idname = "gpuxpbd.add_gn_node"
    bl_label = "Add GPU Cloth Geometry Node"
    bl_description = "Insert a GPU XPBD Cloth node group into the active Geometry Nodes tree"
    bl_options = {"REGISTER", "UNDO"}

    node_type: EnumProperty(
        name="Node Type",
        items=NODE_TYPE_ITEMS,
        default="CLOTH_DYNAMICS",
    )

    @classmethod
    def poll(cls, context) -> bool:
        space = getattr(context, "space_data", None)
        return (
            space is not None
            and space.type == "NODE_EDITOR"
            and getattr(space, "tree_type", "") == "GeometryNodeTree"
            and getattr(space, "edit_tree", None) is not None
        )

    def _insert_node(self, context) -> Optional[bpy.types.Node]:
        tree: bpy.types.NodeTree = context.space_data.edit_tree
        if self.node_type == "COLLIDER":
            ng = ensure_gpu_collider_group()
        elif self.node_type == "PIN_POSITIONS":
            ng = ensure_gpu_pin_positions_group()
        else:
            ng = ensure_gpu_cloth_dynamics_group()

        for n in tree.nodes:
            n.select = False
        node = tree.nodes.new("GeometryNodeGroup")
        node.node_tree = ng
        node.name = ng.name
        node.label = ""
        node.width = 210
        cursor = getattr(context.space_data, "cursor_location", (0.0, 0.0))
        node.location = (float(cursor[0]), float(cursor[1]))
        node.select = True
        tree.nodes.active = node

        ob = context.active_object
        if ob is not None and ob.type == "MESH" and getattr(ob, "gpuxpbd", None) is not None:
            if self.node_type == "CLOTH_DYNAMICS" and ob.gpuxpbd.role == "NONE":
                ob.gpuxpbd.role = "CLOTH"
            elif self.node_type == "COLLIDER" and ob.gpuxpbd.role == "NONE":
                ob.gpuxpbd.role = "COLLIDER"
        return node

    def execute(self, context):
        self._insert_node(context)
        return {"FINISHED"}

    def invoke(self, context, _event):
        self._insert_node(context)
        try:
            return bpy.ops.node.translate_attach_remove_on_cancel("INVOKE_DEFAULT")
        except Exception:
            return {"FINISHED"}


class GPUXPBD_OT_add_gn_modifier(bpy.types.Operator):
    bl_idname = "gpuxpbd.add_gn_modifier"
    bl_label = "Add GPU Cloth Node Modifier"
    bl_description = "Attach a GPU Cloth Dynamics or GPU Collider Geometry Nodes modifier (like native XPBD)"
    bl_options = {"REGISTER", "UNDO"}

    modifier_kind: EnumProperty(
        name="Modifier Kind",
        items=[
            ("CLOTH", "GPU Cloth Dynamics", "Simulate this mesh on GPU with Geometry Nodes Field support"),
            ("COLLIDER", "GPU Collider", "Mark this mesh as a collision obstacle for GPU Cloth Dynamics"),
        ],
        default="CLOTH",
    )

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH"

    def execute(self, context):
        ob = context.active_object
        close_gn_timeline_session()

        if self.modifier_kind == "COLLIDER":
            ng = ensure_gpu_collider_group()
            mod = ob.modifiers.new(NG_COLLIDER, "NODES")
            mod.node_group = ng
            ob.gpuxpbd.role = "COLLIDER"
            ob.gpuxpbd.collider_enabled = True
            self.report({"INFO"}, tr_rpt("Added '{mod}' Geometry Nodes modifier to '{name}'").format(mod=mod.name, name=ob.name))
            return {"FINISHED"}

        ng = ensure_gpu_cloth_dynamics_group()
        mod = ob.modifiers.new(NG_CLOTH_DYNAMICS, "NODES")
        mod.node_group = ng
        ob.gpuxpbd.role = "CLOTH"

        # Place before post-cloth generative modifiers (Solidify / Subsurf) if present
        if len(ob.modifiers) > 1:
            target_idx = len(ob.modifiers) - 1
            for idx, m in enumerate(ob.modifiers):
                if m == mod:
                    continue
                if m.type in POST_CLOTH_MODIFIER_TYPES:
                    target_idx = idx
                    break
            cur_idx = list(ob.modifiers).index(mod)
            if cur_idx > target_idx:
                try:
                    ob.modifiers.move(cur_idx, target_idx)
                except Exception:
                    pass

        # Auto-bind existing Pin Group from object settings or first 'Pin' vertex group if available
        b = GnClothBinding(obj=ob, modifier=mod, cloth_group=ng, inner_node=None)
        pin_vg = ob.gpuxpbd.pin_group.strip()
        if not pin_vg:
            for cand in ("Pin", "pin", "Pins", "pins"):
                if cand in ob.vertex_groups:
                    pin_vg = cand
                    break
        if pin_vg and pin_vg in ob.vertex_groups:
            b.set_attribute_binding("Pin Group", pin_vg)
        if ob.gpuxpbd.collider_object is not None:
            b.set_value("Body Collider", ob.gpuxpbd.collider_object)
        if ob.gpuxpbd.collider_collection is not None:
            b.set_value("Effectors Collection", ob.gpuxpbd.collider_collection)

        self.report({"INFO"}, tr_rpt("Added '{mod}' Geometry Nodes modifier to '{name}'").format(mod=mod.name, name=ob.name))
        return {"FINISHED"}


class GPUXPBD_OT_reset_gn_timeline(bpy.types.Operator):
    bl_idname = "gpuxpbd.reset_gn_timeline"
    bl_label = "Reset GPU Node Simulation"
    bl_description = "Reset Geometry Nodes live timeline cloth simulation back to rest pose"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and has_active_gn_cloth(ob)

    def execute(self, context):
        close_gn_timeline_session()
        ob = context.active_object
        b = find_gn_cloth_binding(ob)
        if b is not None and not b.is_baked_pc2_active():
            b.set_value("_Cache Active", False)
        context.scene.frame_set(context.scene.frame_start)
        context.view_layer.update()
        return {"FINISHED"}


class GPUXPBD_OT_convert_native_cloth_gn(bpy.types.Operator):
    bl_idname = "gpuxpbd.convert_native_cloth_gn"
    bl_label = "Switch Native Cloth Dynamics to GPU"
    bl_description = "Upgrade Blender's native CPU Cloth Dynamics modifier on this object to GPU Cloth Dynamics while preserving parameters & Pin Group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return find_native_blender_cloth_gn_modifier(context.active_object) is not None

    def execute(self, context):
        ob = context.active_object
        src_mod = find_native_blender_cloth_gn_modifier(ob)
        if src_mod is None or src_mod.node_group is None:
            return {"CANCELLED"}

        close_gn_timeline_session()
        src_map = _socket_id_map(src_mod.node_group)
        src_ins = getattr(src_mod.properties, "inputs", None)

        copied_values: Dict[str, object] = {}
        copied_attrs: Dict[str, str] = {}
        shared_names = (
            "Pin Group",
            "Invert Pin Group",
            "Stretchiness",
            "Bendiness",
            "Substeps",
            "Constraint Steps",
            "Mass",
            "Friction",
            "Collision Radius",
            "Linear Damping",
            "Gravity",
            "Effectors Collection",
        )
        if src_ins is not None:
            for sname in shared_names:
                sid = src_map.get(sname)
                slot = getattr(src_ins, sid, None) if sid else None
                if slot is None:
                    continue
                if getattr(slot, "type", "") == "ATTRIBUTE":
                    aname = str(getattr(slot, "attribute_name", "") or "")
                    if aname:
                        copied_attrs[sname] = aname
                elif hasattr(slot, "value"):
                    val = slot.value
                    if isinstance(val, bpy.types.bpy_prop_array):
                        val = tuple(val)
                    copied_values[sname] = val

        dst_ng = ensure_gpu_cloth_dynamics_group()
        src_mod.node_group = dst_ng
        src_mod.name = NG_CLOTH_DYNAMICS
        ob.gpuxpbd.role = "CLOTH"

        b = GnClothBinding(obj=ob, modifier=src_mod, cloth_group=dst_ng, inner_node=None)
        for sname, val in copied_values.items():
            try:
                b.set_value(sname, val)
            except Exception:
                pass
        for sname, aname in copied_attrs.items():
            try:
                b.set_attribute_binding(sname, aname)
            except Exception:
                pass

        context.view_layer.update()
        self.report(
            {"INFO"},
            tr_rpt("Upgraded native Cloth Dynamics on '{name}' to GPU Cloth Dynamics").format(name=ob.name),
        )
        return {"FINISHED"}


def _draw_gn_simulation_menu(self, context) -> None:
    space = getattr(context, "space_data", None)
    if space is None or getattr(space, "tree_type", "") != "GeometryNodeTree":
        return
    layout = self.layout
    layout.separator()
    explicit = get_ui_language() != "AUTO"
    for code, label, _desc in NODE_TYPE_ITEMS:
        txt = tr_iface(label) if explicit else label
        op = layout.operator("gpuxpbd.add_gn_node", text=txt, translate=not explicit, icon="MOD_CLOTH" if code == "CLOTH_DYNAMICS" else "NONE")
        op.node_type = code


def _draw_modifier_physics_menu(self, context) -> None:
    ob = getattr(context, "object", None) or getattr(context, "active_object", None)
    if ob is None or ob.type != "MESH":
        return
    layout = self.layout
    layout.separator()
    explicit = get_ui_language() != "AUTO"
    txt_cloth = tr_iface("GPU Cloth Dynamics") if explicit else "GPU Cloth Dynamics"
    op_c = layout.operator("gpuxpbd.add_gn_modifier", text=txt_cloth, translate=not explicit, icon="GEOMETRY_NODES")
    op_c.modifier_kind = "CLOTH"

    txt_coll = tr_iface("GPU Collider") if explicit else "GPU Collider"
    op_o = layout.operator("gpuxpbd.add_gn_modifier", text=txt_coll, translate=not explicit, icon="MOD_PHYSICS")
    op_o.modifier_kind = "COLLIDER"


GEONODES_CLASSES = (
    GPUXPBD_OT_add_gn_node,
    GPUXPBD_OT_add_gn_modifier,
    GPUXPBD_OT_reset_gn_timeline,
    GPUXPBD_OT_convert_native_cloth_gn,
)


def register_geonodes() -> None:
    for cls in GEONODES_CLASSES:
        bpy.utils.register_class(cls)
    if hasattr(bpy.types, "NODE_MT_category_simulation"):
        bpy.types.NODE_MT_category_simulation.append(_draw_gn_simulation_menu)
    if hasattr(bpy.types, "NODE_MT_geometry_node_add_all"):
        bpy.types.NODE_MT_geometry_node_add_all.append(_draw_gn_simulation_menu)
    if hasattr(bpy.types, "OBJECT_MT_modifier_add_physics"):
        bpy.types.OBJECT_MT_modifier_add_physics.append(_draw_modifier_physics_menu)
    if on_gn_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(on_gn_frame_change_post)


def unregister_geonodes() -> None:
    if on_gn_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(on_gn_frame_change_post)
    close_gn_timeline_session()
    if hasattr(bpy.types, "OBJECT_MT_modifier_add_physics"):
        try:
            bpy.types.OBJECT_MT_modifier_add_physics.remove(_draw_modifier_physics_menu)
        except ValueError:
            pass
    if hasattr(bpy.types, "NODE_MT_geometry_node_add_all"):
        try:
            bpy.types.NODE_MT_geometry_node_add_all.remove(_draw_gn_simulation_menu)
        except ValueError:
            pass
    if hasattr(bpy.types, "NODE_MT_category_simulation"):
        try:
            bpy.types.NODE_MT_category_simulation.remove(_draw_gn_simulation_menu)
        except ValueError:
            pass
    for cls in reversed(GEONODES_CLASSES):
        bpy.utils.unregister_class(cls)
