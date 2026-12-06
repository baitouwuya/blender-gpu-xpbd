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
import json
import time
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty
import numpy as np

import ctypes as C
from .core.world_binding import (
    XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION,
    XPBD_CLOTH_FLAG_ENABLE_GROUND,
    XPBD_CLOTH_FLAG_ENABLE_PRESSURE,
    XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION,
    XPBD_CLOTH_FLAG_ENABLE_TETHER,
    XPBD_CLOTH_FLAG_HARD_PINS,
    XPBD_COLLIDER_FLAG_RIGID,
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
    XpbdForceField,
    XpbdWorldClient,
    append_wind_field,
)
from .core.hair_guides import ATTR_COHERENT_GROUP, ATTR_HAIR_BIND_U, ATTR_STRUCTURE_ID, ATTR_STRUCTURE_MOUNT, ATTR_TAIL_BIND_U, DEFAULT_GUIDE_POINTS, DEFAULT_MAX_GUIDES, HairGuideBinding
from .core.extractor import (
    HairGuideTopologyError, HairStageContract, _read_hair_topology, evaluated_hair_source, hair_binding_fields_digest,
)
from .core.pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME, POST_CLOTH_MODIFIER_TYPES, remove_mesh_cache_modifier
from .core.realtime import AdaptiveStepController
from .core.world_session import has_active_world_sessions
from .i18n import get_ui_language, tr_iface, tr_rpt

NG_CLOTH_DYNAMICS = "GPU Cloth Dynamics"
NG_HAIR_DYNAMICS = "GPU Hair Dynamics"
NG_HAIR_CACHE_BRIDGE = ".GPU_XPBD_Hair_Cache"
NG_HAIR_CARRIER_DEFORM = ".GPU_XPBD_Hair_Carrier_Deform"
NG_COLLIDER = "GPU Collider"
NG_PIN_POSITIONS = "GPU Pin Positions"
NATIVE_BLENDER_CLOTH_GROUP_NAMES = {"Cloth Dynamics", "Cloth Dynamics (Experimental)"}
NATIVE_BLENDER_HAIR_GROUP_NAMES = {"Hair Dynamics", "Hair Dynamics (Experimental)"}
NATIVE_BLENDER_COLLIDER_GROUP_NAMES = {"Collider"}

GN_SCHEMA_VERSION = 9
HAIR_GN_SCHEMA_VERSION = 11
HAIR_POINT_ID = "_gpuxpbd_input_point_id"
HAIR_STAGE_KEY = "_gpuxpbd_hair_stage"
HAIR_STATUS = "_gpuxpbd_hair_status"
HAIR_INVALIDATED = "_gpuxpbd_hair_invalidated"
HAIR_SOURCE = "External Guide Curves"
HAIR_SPINE_SMOOTHING = "Guide Spine Smoothing"
HAIR_SPINE_DESCRIPTION = "Fair the simulated guide spine while keeping the pinned roots, tip, and rendered strand detail"
HAIR_CAPTURE_STATIONS = "_Capture Bind Stations"
HAIR_BOUND_SOURCE = "_Validated Guide Curves"
HAIR_BIND_REFERENCE = "_Hair Bind Reference"
HAIR_REFERENCE_OBJECT = "gpuxpbd_hair_reference"
HAIR_CARRIER_OWNER = "gpuxpbd_hair_owner"
HAIR_BINDING_WARNING = "GPU Hair Dynamics binding changed; reset or rebake the groom."
HAIR_REST_SURFACE_WARNING = (
    "Interpolate Hair Curves uses Resting Surface after GPU Hair Dynamics. On an animated scalp, "
    "children can stay on the rest surface. Use a validated attachment setup or post-stack simulation."
)

ATTR_PIN = "_gpuxpbd_pin"
ATTR_STRETCH = "_gpuxpbd_stretch"
ATTR_BEND = "_gpuxpbd_bend"
ATTR_FRICTION = "_gpuxpbd_friction"
ATTR_RADIUS = "_gpuxpbd_radius"
ATTR_MASS = "_gpuxpbd_mass"
ATTR_SHRINK = "_gpuxpbd_shrink"
ATTR_GUIDE_BIND_SPACE = "_gpuxpbd_guide_bind_space"
ATTR_GUIDE_BIND_LOCAL = "_gpuxpbd_guide_bind_local"
ATTR_GUIDE_BIND_WORLD = "_gpuxpbd_guide_bind_world"
ATTR_RENDER_BIND_U = "_gpuxpbd_render_bind_u"
ATTR_RENDER_HAS_BIND_U = "_gpuxpbd_render_has_bind_u"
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
# Node Group Builders (Identifier-Preserving Schema Migration)
# ---------------------------------------------------------------------------

_UNSET = object()


class _NodeInterfaceMigrator:
    """
    Upgrades a shared `GeometryNodeTree` interface in place without calling `ng.interface.clear()`,
    preserving all existing `Socket_N` identifiers, modifier input values, vertex-group / attribute
    bindings, and outer `GeometryNodeTree` links across schema upgrades.
    """

    def __init__(self, ng: bpy.types.NodeTree) -> None:
        self.ng = ng
        self.iface = ng.interface
        self._panels: Dict[str, object] = {}
        self._sockets: Dict[Tuple[str, str], object] = {}
        self._child_counts: Dict[int, int] = {}

        for item in list(self.iface.items_tree):
            itype = getattr(item, "item_type", "")
            if itype == "PANEL":
                self._panels.setdefault(item.name, item)
            elif itype == "SOCKET":
                self._sockets.setdefault((str(getattr(item, "in_out", "")), item.name), item)

    def _next_index(self, parent) -> int:
        key = 0 if parent is None else int(parent.as_pointer())
        idx = self._child_counts.get(key, 0)
        self._child_counts[key] = idx + 1
        return idx

    def ensure_panel(self, name: str, *, description: str = "", default_closed: bool = False):
        panel = self._panels.get(name)
        if panel is None:
            panel = self.iface.new_panel(name, description=description, default_closed=default_closed)
            self._panels[name] = panel
        else:
            panel.description = description
            panel.default_closed = default_closed
        self.iface.move_to_parent(panel, None, self._next_index(None))
        return panel

    def ensure_socket(
        self,
        name: str,
        *,
        in_out: str,
        socket_type: str,
        description: str = "",
        parent=None,
        subtype: Optional[str] = None,
        default_value=_UNSET,
        min_value=_UNSET,
        max_value=_UNSET,
        attribute_domain: Optional[str] = None,
        force_non_field: bool = False,
        hide_in_modifier: bool = False,
        is_panel_toggle: bool = False,
    ):
        key = (in_out, name)
        sock = self._sockets.get(key)
        created = False
        if sock is None or getattr(sock, "socket_type", "") != socket_type:
            sock = self.iface.new_socket(
                name,
                in_out=in_out,
                socket_type=socket_type,
                description=description,
                parent=parent,
            )
            self._sockets[key] = sock
            created = True
        else:
            sock.description = description

        if subtype is not None and hasattr(sock, "subtype") and getattr(sock, "subtype", None) != subtype:
            try:
                sock.subtype = subtype
            except Exception:
                pass
        if min_value is not _UNSET and hasattr(sock, "min_value"):
            sock.min_value = min_value
        if max_value is not _UNSET and hasattr(sock, "max_value"):
            sock.max_value = max_value
        if created and default_value is not _UNSET and hasattr(sock, "default_value"):
            sock.default_value = default_value
        if attribute_domain is not None and hasattr(sock, "attribute_domain"):
            sock.attribute_domain = attribute_domain
        if hasattr(sock, "force_non_field"):
            sock.force_non_field = bool(force_non_field)
        if hasattr(sock, "hide_in_modifier"):
            sock.hide_in_modifier = bool(hide_in_modifier)
        if hasattr(sock, "is_panel_toggle"):
            sock.is_panel_toggle = bool(is_panel_toggle)

        self.iface.move_to_parent(sock, parent, self._next_index(parent))
        return sock


def ensure_gpu_cloth_dynamics_group() -> bpy.types.NodeTree:
    """Creates or migrates the shared `GPU Cloth Dynamics` GeometryNodeTree while preserving socket IDs."""
    existing = bpy.data.node_groups.get(NG_CLOTH_DYNAMICS)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_CLOTH_DYNAMICS, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "CLOTH_DYNAMICS"
    _SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE.clear()
    ng.is_modifier = True
    if hasattr(ng, "is_type_mesh"):
        ng.is_type_mesh = True
    ng.description = "Simulate dynamic cloth & garments on GPU (CUDA / Metal / Vulkan) via XPBD"

    # Outputs (matching Blender 5.3 native Cloth Dynamics)
    mig.ensure_socket(
        "Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry",
        description="The simulated cloth mesh",
    )
    mig.ensure_socket(
        "Residual Error",
        in_out="OUTPUT",
        socket_type="NodeSocketFloat",
        description="Per-vertex maximum edge stretch ratio (1.0 = rest length, > 1.0 = stretched)",
        default_value=1.0,
        attribute_domain="POINT",
    )

    # Top-level Inputs
    mig.ensure_socket(
        "Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry",
        description="Static or procedurally generated input cloth mesh",
    )
    mig.ensure_socket(
        "Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="How strongly each vertex is pinned to its input/skinned position (0 = free, 1 = locked)",
        subtype="FACTOR",
        default_value=0.0,
        min_value=0.0,
        max_value=1.0,
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Invert Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Invert which vertices are pinned and which are free",
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Stretchiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="In-plane fabric elasticity (0 = inextensible woven cloth, higher = stretchy knit)",
        default_value=0.02,
        min_value=0.0,
        max_value=10.0,
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Bendiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Out-of-plane dihedral bending softness (0 = crisp stiff folds, higher = fluid silk drape)",
        default_value=0.28,
        min_value=0.0,
        max_value=10.0,
        attribute_domain="POINT",
    )

    # [Panel] Solver
    p_solver = mig.ensure_panel(
        "Solver",
        description="GPU XPBD solver quality and garment topology settings",
        default_closed=False,
    )
    mig.ensure_socket(
        "Substeps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="GPU simulation substeps per frame",
        parent=p_solver,
        default_value=16,
        min_value=1,
        max_value=128,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Constraint Steps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Graph-colored Gauss-Seidel constraint iterations per substep",
        parent=p_solver,
        default_value=3,
        min_value=1,
        max_value=32,
        force_non_field=True,
    )
    mig.ensure_socket(
        "SOR Relaxation",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Successive Over-Relaxation factor for parallel Gauss-Seidel stretch solver",
        parent=p_solver,
        default_value=1.05,
        min_value=0.5,
        max_value=1.35,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Self-Coll Stride",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Run self-collision every N substeps (1 = highest quality, 2 = faster)",
        parent=p_solver,
        default_value=1,
        min_value=1,
        max_value=8,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Live Timeline",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically simulate on GPU during timeline playback (Spacebar) when unbaked",
        parent=p_solver,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Realtime Adaptive",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically scale preview substeps during live playback to maintain Target FPS (offline .pc2 Bake always uses full quality)",
        parent=p_solver,
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Weld UV Seams",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically weld colocated split UV-seam vertices in physics while preserving UVs",
        parent=p_solver,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Sewing Springs",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Pull loose 0-face sewing edges closed to stitch garment pattern panels",
        parent=p_solver,
        default_value=True,
        force_non_field=True,
    )

    # [Panel] Structure
    p_struct = mig.ensure_panel(
        "Structure",
        description="Physical mass, friction, collision thickness, and fit",
        default_closed=False,
    )
    mig.ensure_socket(
        "Mass",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Fabric area mass density in kg/m² (supports per-vertex Field)",
        parent=p_struct,
        default_value=0.18,
        min_value=0.01,
        max_value=5.0,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Friction",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Coulomb friction coefficient (supports per-vertex Field)",
        parent=p_struct,
        default_value=0.38,
        min_value=0.0,
        max_value=2.0,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Collision Radius",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Cloth collision half-thickness for self & garment-to-garment contacts (supports per-vertex Field)",
        parent=p_struct,
        subtype="DISTANCE",
        default_value=0.0035,
        min_value=0.0003,
        max_value=0.05,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Shrink",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Rest edge length multiplier (< 1.0 tightens/gathers, > 1.0 loosens; supports per-vertex Field)",
        parent=p_struct,
        default_value=1.0,
        min_value=0.25,
        max_value=2.0,
        attribute_domain="POINT",
        force_non_field=False,
    )

    # [Panel] Sewing & Tethers
    p_sew = mig.ensure_panel(
        "Sewing & Tethers",
        description="Pattern sewing spring compliance, seam gap, soft pins, and geodesic LRA tethers",
        default_closed=True,
    )
    mig.ensure_socket(
        "Sewing Compliance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Inverse stiffness of loose sewing springs",
        parent=p_sew,
        default_value=1e-5,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Seam Gap Scale",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Target fraction of initial sewing edge length (0.0 stitches panels flush together)",
        parent=p_sew,
        default_value=0.0,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Soft Pin Compliance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Compliance for partially-weighted (0 < w < 1) transition vertices",
        parent=p_sew,
        default_value=1e-5,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "LRA Tethers",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Geodesic Long-Range Attachment from pinned anchors",
        parent=p_sew,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Max Geodesic Stretch",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Maximum allowed geodesic distance ratio from nearest pinned anchor",
        parent=p_sew,
        default_value=1.06,
        min_value=1.0,
        max_value=2.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Tether Stiffness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Projection strength when geodesic tether limit is exceeded",
        parent=p_sew,
        default_value=0.85,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )

    # [Panel] Pressure
    p_press = mig.ensure_panel(
        "Pressure",
        description="Surface overpressure inflation and closed-mesh XPBD volume preservation",
        default_closed=True,
    )
    mig.ensure_socket(
        "Pressure",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable surface overpressure inflation and closed-mesh XPBD volume preservation",
        parent=p_press,
        default_value=False,
        is_panel_toggle=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Pressure Strength",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Uniform internal surface pressure along triangle normals in Pascals (works on open & closed meshes)",
        parent=p_press,
        default_value=0.0,
        min_value=-500.0,
        max_value=500.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Target Volume Scale",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Target enclosed volume multiplier relative to rest volume on closed meshes (1.0 = preserve rest volume)",
        parent=p_press,
        default_value=1.0,
        min_value=0.1,
        max_value=50.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Volume Compliance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Scale-invariant XPBD inverse stiffness of closed-mesh volume constraint",
        parent=p_press,
        default_value=1e-4,
        min_value=0.0,
        max_value=100.0,
        force_non_field=True,
    )

    # [Panel] Damping
    p_damp = mig.ensure_panel(
        "Damping",
        description="Velocity and constraint-space Rayleigh damping for simulation stability",
        default_closed=True,
    )
    mig.ensure_socket(
        "Linear Damping",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Global velocity energy damping rate (1/s)",
        parent=p_damp,
        default_value=1.4,
        min_value=0.0,
        max_value=20.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Constraint Damping",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="XPBD constraint-space Rayleigh damping (damps internal elastic & fold oscillations without slowing rigid free-fall)",
        parent=p_damp,
        default_value=0.0,
        min_value=0.0,
        max_value=10.0,
        force_non_field=True,
    )

    # [Panel] Gravity
    p_grav = mig.ensure_panel(
        "Gravity",
        description="World-space gravity force",
        default_closed=True,
    )
    mig.ensure_socket(
        "Gravity",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable gravity acceleration",
        parent=p_grav,
        default_value=True,
        is_panel_toggle=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Gravity Vector",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space gravity vector (m/s²)",
        parent=p_grav,
        default_value=(0.0, 0.0, -9.81),
        force_non_field=True,
    )

    # [Panel] Wind
    p_wind = mig.ensure_panel(
        "Wind",
        description="Aerodynamic normal drag and tangential flutter forces",
        default_closed=True,
    )
    mig.ensure_socket(
        "Wind",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable aerodynamic wind forces",
        parent=p_wind,
        default_value=False,
        is_panel_toggle=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Wind Velocity",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space wind velocity vector (m/s)",
        parent=p_wind,
        default_value=(2.5, 0.5, 0.2),
        force_non_field=True,
    )
    mig.ensure_socket(
        "Air Drag",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Aerodynamic normal pressure drag coefficient",
        parent=p_wind,
        default_value=0.45,
        min_value=0.0,
        max_value=5.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Air Lift",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Aerodynamic tangential flutter/lift coefficient",
        parent=p_wind,
        default_value=0.10,
        min_value=0.0,
        max_value=2.0,
        force_non_field=True,
    )

    # [Panel] Effectors
    p_eff = mig.ensure_panel(
        "Effectors",
        description="Colliders, self-collision, effector collections, and ground plane",
        default_closed=False,
    )
    mig.ensure_socket(
        "Self Collision",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable GPU spatial-hash cloth self-collision and multi-garment co-simulation",
        parent=p_eff,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Body Collider",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Optional primary collision body mesh",
        parent=p_eff,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Effectors Collection",
        in_out="INPUT",
        socket_type="NodeSocketCollection",
        description="Collection containing collider meshes and/or Wind Force Field effectors",
        parent=p_eff,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Body Margin",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer contact clearance distance from collider surfaces",
        parent=p_eff,
        subtype="DISTANCE",
        default_value=0.008,
        min_value=0.0002,
        max_value=0.1,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Ground Plane",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Collide with an infinite horizontal floor plane",
        parent=p_eff,
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Ground Z",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="World Z height of the infinite floor plane",
        parent=p_eff,
        subtype="DISTANCE",
        default_value=0.0,
        force_non_field=True,
    )

    # [Panel] Internal GPU Cache Carrier (hidden in Modifier UI)
    p_internal = mig.ensure_panel(
        "GPU Cache Carrier",
        description="Internal GPU solver cache bridge (managed automatically)",
        default_closed=True,
    )
    mig.ensure_socket(
        "_Cache Active",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Internal toggle set automatically when live GPU timeline or .pc2 cache is active",
        parent=p_internal,
        default_value=False,
        hide_in_modifier=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "_Cache Carrier",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Internal hidden mesh object streaming GPU simulated positions into Geometry Nodes",
        parent=p_internal,
        hide_in_modifier=True,
        force_non_field=True,
    )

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

    # Store 7 evaluated Field inputs onto Point domain for zero-copy C/NumPy extraction
    field_specs = [
        (ATTR_PIN, _out_sock(sw_pin, "Output")),
        (ATTR_STRETCH, gin.outputs["Stretchiness"]),
        (ATTR_BEND, gin.outputs["Bendiness"]),
        (ATTR_FRICTION, gin.outputs["Friction"]),
        (ATTR_RADIUS, gin.outputs["Collision Radius"]),
        (ATTR_MASS, gin.outputs["Mass"]),
        (ATTR_SHRINK, gin.outputs["Shrink"]),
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

    # A valid live/cache carrier bypasses all seven solver field stores.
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


def _store_hair_bind_stations(tree, geometry, station=None):
    """Capture Blender's POINT spline factors before a world-bound pose changes them."""
    if station is None:
        station = tree.nodes.new("GeometryNodeSplineParameter").outputs["Factor"]
    store = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type = "FLOAT"
    store.domain = "POINT"
    store.inputs["Name"].default_value = ATTR_RENDER_BIND_U
    tree.links.new(geometry, store.inputs["Geometry"])
    tree.links.new(station, store.inputs["Value"])
    return store.outputs["Geometry"]


def _build_hair_carrier_deform_subgraph() -> bpy.types.NodeTree:
    """Shared direct-cache and guide-skinning graph for both Curves modifiers."""
    ng = bpy.data.node_groups.get((NG_HAIR_CARRIER_DEFORM, None))
    if (ng is not None and ng.get("gpuxpbd_schema") == HAIR_GN_SCHEMA_VERSION
            and ng.get("gpuxpbd_skin_revision") == 29):
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(NG_HAIR_CARRIER_DEFORM, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    mig.ensure_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mig.ensure_socket("Residual Error", in_out="OUTPUT", socket_type="NodeSocketFloat", attribute_domain="POINT")
    mig.ensure_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    mig.ensure_socket("Rest Groom", in_out="INPUT", socket_type="NodeSocketGeometry")
    mig.ensure_socket("Carrier", in_out="INPUT", socket_type="NodeSocketObject", force_non_field=True)
    mig.ensure_socket("Cache Active", in_out="INPUT", socket_type="NodeSocketBool", force_non_field=True)
    mig.ensure_socket(HAIR_CAPTURE_STATIONS, in_out="INPUT", socket_type="NodeSocketBool", force_non_field=True)
    for name in (HAIR_SOURCE, HAIR_BOUND_SOURCE, HAIR_BIND_REFERENCE):
        mig.ensure_socket(name, in_out="INPUT", socket_type="NodeSocketObject", force_non_field=True)

    frame = None
    cell = 0

    def stage(label, x):
        nonlocal frame, cell
        frame = ng.nodes.new("NodeFrame")
        frame.label = label
        frame.location = (x, 0)
        cell = 0

    def node(kind, **props):
        nonlocal cell
        nd = ng.nodes.new(kind)
        for key, value in props.items():
            setattr(nd, key, value)
        nd.parent = frame
        nd.location = ((cell // 6) * 185, -(cell % 6) * 235)
        cell += 1
        return nd

    def wire(dst, value):
        if isinstance(value, bpy.types.NodeSocket):
            ng.links.new(value, dst)
        elif value is not None:
            dst.default_value = value

    def math_node(operation, a, b):
        nd = node("ShaderNodeMath", operation=operation)
        wire(nd.inputs[0], a)
        wire(nd.inputs[1], b)
        return nd.outputs[0]

    def integer(operation, a, b=None):
        nd = node("FunctionNodeIntegerMath", operation=operation)
        wire(nd.inputs[0], a)
        if b is not None:
            wire(nd.inputs[1], b)
        return nd.outputs[0]

    def vector(operation, a, b=None):
        nd = node("ShaderNodeVectorMath", operation=operation)
        wire(nd.inputs[0], a)
        wire(nd.inputs["Scale"] if operation == "SCALE" else nd.inputs[1], b)
        return _out_sock(nd, "Value" if operation in {"LENGTH", "DISTANCE", "DOT_PRODUCT"} else "Vector")

    def compare(data_type, operation, a, b):
        nd = node("FunctionNodeCompare", data_type=data_type, operation=operation)
        wire(_in_sock(nd, "A"), a)
        wire(_in_sock(nd, "B"), b)
        return nd.outputs["Result"]

    def both(a, b):
        nd = node("FunctionNodeBooleanMath", operation="AND")
        wire(nd.inputs[0], a)
        wire(nd.inputs[1], b)
        return nd.outputs[0]

    def either(a, b):
        nd = node("FunctionNodeBooleanMath", operation="OR")
        wire(nd.inputs[0], a)
        wire(nd.inputs[1], b)
        return nd.outputs[0]

    def negate(a):
        nd = node("FunctionNodeBooleanMath", operation="NOT")
        wire(nd.inputs[0], a)
        return nd.outputs[0]

    def switch(socket_type, condition, off, on):
        nd = node("GeometryNodeSwitch", input_type=socket_type)
        for key, value in (("Switch", condition), ("False", off), ("True", on)):
            wire(_in_sock(nd, key), value)
        return nd.outputs[0]

    def named(data_type, name, *, exists=False):
        nd = node("GeometryNodeInputNamedAttribute", data_type=data_type)
        nd.inputs["Name"].default_value = name
        value = _out_sock(nd, "Attribute")
        return (value, nd.outputs["Exists"]) if exists else value

    def sample(geo, data_type, field, at, domain="POINT"):
        nd = node("GeometryNodeSampleIndex", data_type=data_type, domain=domain, clamp=False)
        for key, value in (("Geometry", geo), ("Value", field), ("Index", at)):
            wire(_in_sock(nd, key), value)
        return _out_sock(nd, "Value")

    def capture(geo, domain, *items):
        nd = node("GeometryNodeCaptureAttribute", domain=domain)
        wire(nd.inputs["Geometry"], geo)
        for data_type, label, _ in items:
            nd.capture_items.new(data_type, label)
        for _, label, field in items:
            wire(nd.inputs[label], field)
        return nd.outputs["Geometry"], tuple(nd.outputs[label] for _, label, _ in items)

    def lerp(a, b, f):
        # Same interpolation as the CPU gather, including the exactly equal case.
        return vector("ADD", a, vector("SCALE", vector("SUBTRACT", b, a), f))

    def axes(tangent, lateral):
        nd = node("FunctionNodeAxesToRotation", primary_axis="X", secondary_axis="Y")
        wire(nd.inputs["Primary Axis"], tangent)
        wire(nd.inputs["Secondary Axis"], lateral)
        return nd.outputs[0]

    def align(rotation, tangent, factor=None):
        nd = node("FunctionNodeAlignRotationToVector", axis="X", pivot_axis="AUTO")
        wire(nd.inputs["Rotation"], rotation)
        wire(nd.inputs["Vector"], tangent)
        wire(nd.inputs["Factor"], factor)
        return nd.outputs[0]

    def rotate(a, by):
        nd = node("FunctionNodeRotateRotation", rotation_space="GLOBAL")
        wire(nd.inputs["Rotation"], a)
        wire(nd.inputs["Rotate By"], by)
        return nd.outputs[0]

    def inverse(a):
        nd = node("FunctionNodeInvertRotation")
        wire(nd.inputs["Rotation"], a)
        return nd.outputs[0]

    def rotate_vector(v, r):
        nd = node("FunctionNodeRotateVector")
        wire(nd.inputs["Vector"], v)
        wire(nd.inputs["Rotation"], r)
        return nd.outputs[0]

    def axis_angle(axis, angle):
        nd = node("FunctionNodeAxisAngleToRotation")
        wire(nd.inputs["Axis"], vector("NORMALIZE", axis))
        wire(nd.inputs["Angle"], angle)
        return nd.outputs["Rotation"]

    def set_position(geo, socket, value):
        nd = node("GeometryNodeSetPosition")
        wire(nd.inputs["Geometry"], geo)
        wire(nd.inputs[socket], value)
        return nd.outputs["Geometry"]

    stage("Identify carrier mode", 0)
    gin = node("NodeGroupInput")
    rest_geo = gin.outputs["Rest Groom"]  # The exact pre-cache groom, including optional Surface deformation.
    oi = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    wire(oi.inputs["Object"], gin.outputs["Carrier"])
    car_geo = oi.outputs["Geometry"]
    rest_size = node("GeometryNodeAttributeDomainSize", component="CURVE")
    car_size = node("GeometryNodeAttributeDomainSize", component="MESH")
    wire(rest_size.inputs["Geometry"], rest_geo)
    wire(car_size.inputs["Geometry"], car_geo)
    faces, points = car_size.outputs["Face Count"], car_size.outputs["Point Count"]
    ready = both(gin.outputs["Cache Active"], compare("INT", "GREATER_THAN", points, 0))
    k = sample(car_geo, "INT", named("INT", "_gpuxpbd_guide_k"), 0)
    bound_points = sample(car_geo, "INT", named("INT", "_gpuxpbd_render_points"), 0)
    direct_layout = both(compare("INT", "EQUAL", faces, 0), compare("INT", "EQUAL", points, rest_size.outputs["Point Count"]))
    proxy_layout = both(compare("INT", "GREATER_EQUAL", k, 4),
                        both(compare("INT", "EQUAL", faces, rest_size.outputs["Spline Count"]),
                             compare("INT", "EQUAL", bound_points, rest_size.outputs["Point Count"])))
    idx = node("GeometryNodeInputIndex").outputs["Index"]
    pos = node("GeometryNodeInputPosition").outputs["Position"]
    src0 = named("INT", "_gpuxpbd_src_i0")
    src1 = named("INT", "_gpuxpbd_src_i1")
    external = sample(car_geo, "BOOLEAN", named("BOOLEAN", "_gpuxpbd_external_source"), 0)
    # Legacy carriers predate these layout attributes. A partial Schema 11 layout
    # must fail validation instead of silently evaluating as a legacy cache.
    bind_space, has_bind_space = named("INT", ATTR_GUIDE_BIND_SPACE, exists=True)
    bind_local, has_bind_local = named("FLOAT_VECTOR", ATTR_GUIDE_BIND_LOCAL, exists=True)
    bind_world, has_bind_world = named("FLOAT_VECTOR", ATTR_GUIDE_BIND_WORLD, exists=True)
    expected_bind_u, has_expected_bind_u = named("BOOLEAN", ATTR_RENDER_HAS_BIND_U, exists=True)
    render_u, has_render_u = named("FLOAT", ATTR_RENDER_BIND_U, exists=True)
    frozen = sample(car_geo, "BOOLEAN", either(has_bind_space, either(has_bind_local, has_expected_bind_u)), 0)
    bind_space = sample(car_geo, "INT", bind_space, 0)
    local_positions = compare("INT", "EQUAL", bind_space, 1)  # Local and world bind coordinates coincide.
    world_positions = compare("INT", "EQUAL", bind_space, 2)
    world_skin = either(frozen, external)
    reference_info = node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    wire(reference_info.inputs["Object"], gin.outputs[HAIR_BIND_REFERENCE])
    reference_geo = reference_info.outputs["Geometry"]
    frozen_u = sample(reference_geo, "FLOAT", render_u, idx)
    scalp_u, has_bind_u = named("FLOAT", ATTR_HAIR_BIND_U, exists=True)
    tail_u, has_tail_u = named("FLOAT", ATTR_TAIL_BIND_U, exists=True)
    bind_u = switch("FLOAT", has_tail_u, scalp_u, tail_u)
    expected_bind_u = sample(car_geo, "BOOLEAN", expected_bind_u, 0)
    spline_factor = node("GeometryNodeSplineParameter").outputs["Factor"]

    def clamp_station(value):
        return math_node("MINIMUM", math_node("MAXIMUM", value, 0.0), 1.0)

    authored_u = clamp_station(bind_u)
    rest_u = switch("FLOAT", has_bind_u, clamp_station(spline_factor), authored_u)

    def check_all(geo, domain, matches):
        stat = node("GeometryNodeAttributeStatistic", data_type="FLOAT", domain=domain)
        wire(stat.inputs["Geometry"], geo)
        wire(stat.inputs["Attribute"], negate(matches))
        return compare("FLOAT", "EQUAL", stat.outputs["Max"], 0.0)

    def point_id(kind):
        builtin = sample(car_geo, "BOOLEAN", named("BOOLEAN", f"_gpuxpbd_{kind}_builtin_id"), 0)
        return switch("INT", builtin, named("INT", HAIR_POINT_ID), named("INT", "id"))

    stage("Validate ordered guide and render topology", 700)
    checked = sample(car_geo, "BOOLEAN", named("BOOLEAN", "_gpuxpbd_checked"), 0)
    target_ids = point_id("target")
    lineage = named("INT", HAIR_POINT_ID)
    has_lineage = sample(car_geo, "BOOLEAN", named("BOOLEAN", "_gpuxpbd_target_has_lineage"), 0)
    curve_of_point = node("GeometryNodeCurveOfPoint")
    wire(curve_of_point.inputs["Point Index"], idx)
    def check_target_points(expected_geo):
        ids_match = both(
            compare("INT", "EQUAL", target_ids, sample(expected_geo, "INT", named("INT", "_gpuxpbd_target_point"), idx)),
            compare("INT", "EQUAL", curve_of_point.outputs["Curve Index"],
                    sample(expected_geo, "INT", named("INT", "_gpuxpbd_target_curve"), idx)))
        lineage_match = compare("INT", "EQUAL", lineage,
                                sample(expected_geo, "INT", named("INT", "_gpuxpbd_target_lineage"), idx))
        return check_all(rest_geo, "POINT", both(ids_match, switch("BOOLEAN", has_lineage, True, lineage_match)))

    target_ok_direct = both(
        compare("INT", "EQUAL", rest_size.outputs["Spline Count"], sample(car_geo, "INT", named("INT", "_gpuxpbd_target_curves"), 0)),
        check_target_points(car_geo))
    roots = node("GeometryNodePointsOfCurve")
    wire(roots.inputs["Curve Index"], idx)
    target_ok_proxy = check_all(rest_geo, "CURVE", both(
        both(compare("INT", "EQUAL", sample(rest_geo, "INT", target_ids, roots.outputs["Point Index"]),
                     sample(car_geo, "INT", named("INT", "_gpuxpbd_target_root"), idx, "FACE")),
             switch("BOOLEAN", has_lineage, True, compare(
                 "INT", "EQUAL", sample(rest_geo, "INT", lineage, roots.outputs["Point Index"]),
                 sample(car_geo, "INT", named("INT", "_gpuxpbd_target_root_lineage"), idx, "FACE")))),
        compare("INT", "EQUAL", roots.outputs["Total"],
                sample(car_geo, "INT", named("INT", "_gpuxpbd_target_count"), idx, "FACE"))))
    donor_ids = point_id("source")
    donor_ok = check_all(car_geo, "POINT", both(
        compare("INT", "EQUAL", sample(rest_geo, "INT", donor_ids, src0), named("INT", "_gpuxpbd_source_i0")),
        compare("INT", "EQUAL", sample(rest_geo, "INT", donor_ids, src1), named("INT", "_gpuxpbd_source_i1"))))
    reference_size = node("GeometryNodeAttributeDomainSize", component="MESH")
    wire(reference_size.inputs["Geometry"], reference_geo)
    external_ok = both(compare("INT", "EQUAL", reference_size.outputs["Point Count"], bound_points),
                       check_target_points(reference_geo))
    authored_matches = check_all(rest_geo, "POINT", both(
        compare("INT", "EQUAL", has_bind_u, expected_bind_u),
        switch("BOOLEAN", expected_bind_u, True,
               compare("FLOAT", "LESS_EQUAL", math_node("ABSOLUTE", math_node("SUBTRACT", bind_u, frozen_u), None), 0.0)),
    ))
    freeze_ok = both(external_ok, both(authored_matches, sample(reference_geo, "BOOLEAN", has_render_u, 0)))
    bind_coords_ok = both(sample(car_geo, "BOOLEAN", both(has_bind_local, has_expected_bind_u), 0),
                          switch("BOOLEAN", world_positions, both(local_positions, negate(external)),
                                 sample(car_geo, "BOOLEAN", has_bind_world, 0)))
    proxy_ok = switch("BOOLEAN", frozen,
                      switch("BOOLEAN", external, both(target_ok_proxy, donor_ok), external_ok),
                      both(freeze_ok, bind_coords_ok))
    topology_ok = switch("BOOLEAN", direct_layout, both(proxy_layout, proxy_ok), target_ok_direct)
    topology_ok = switch("BOOLEAN", either(checked, frozen), True, topology_ok)  # PC2 carriers from schemas 7-9.
    source_ok = both(
        compare("OBJECT", "EQUAL", gin.outputs[HAIR_SOURCE], gin.outputs[HAIR_BOUND_SOURCE]),
        switch("BOOLEAN", external, compare("OBJECT", "EQUAL", gin.outputs[HAIR_BOUND_SOURCE], None),
               compare("OBJECT", "NOT_EQUAL", gin.outputs[HAIR_BOUND_SOURCE], None)),
    )
    warning = node("GeometryNodeWarning")
    wire(warning.inputs["Show"], both(ready, negate(both(topology_ok, source_ok))))
    wire(warning.inputs["Message"], HAIR_BINDING_WARNING)
    ready = both(ready, negate(warning.outputs["Show"]))
    direct = both(ready, direct_layout)
    proxy = both(ready, proxy_layout)
    ratios = named("FLOAT", ATTR_STRETCH_RATIO)
    direct_geo = set_position(gin.outputs["Geometry"], "Position", sample(car_geo, "FLOAT_VECTOR", pos, idx))
    direct_ratio = sample(car_geo, "FLOAT", ratios, idx)

    stage("Guide positions and tangents", 1050)
    src_a = named("FLOAT", "_gpuxpbd_src_a")
    # Schema 11 stores both operands of the deformation in the same frozen Euclidean
    # frame. Deform on Surface already moved the pins before the solver writes p_live.
    carrier_world = node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    wire(carrier_world.inputs["Object"], gin.outputs["Carrier"])
    guide_geo = switch("GEOMETRY", world_skin, car_geo, carrier_world.outputs["Geometry"])
    legacy_p_in = switch("VECTOR", external,
                         lerp(sample(rest_geo, "FLOAT_VECTOR", pos, src0), sample(rest_geo, "FLOAT_VECTOR", pos, src1), src_a),
                         bind_world)
    p_in = switch("VECTOR", frozen, legacy_p_in, switch("VECTOR", world_positions, bind_local, bind_world))
    pos_geo, (p_in, p_live) = capture(guide_geo, "POINT", ("VECTOR", "Input Position", p_in), ("VECTOR", "Live Position", pos))
    j = integer("MODULO", idx, k)
    root = integer("SUBTRACT", idx, j)
    last = integer("SUBTRACT", k, 1)
    # Widen the terminal stencil without changing the root frame or guide positions.
    # Summing consecutive chords weights them by their lengths; both poses use the
    # same endpoints so the tangent commutes with any rigid motion.
    tip_base = integer("MAXIMUM", integer("SUBTRACT", last, 4), 1)
    prev_j = integer("MAXIMUM", integer("SUBTRACT", j, 1), 0)
    prev = integer("ADD", root, integer("MINIMUM", prev_j, tip_base))
    nxt = integer("ADD", root, integer("MINIMUM", integer("ADD", j, 1), last))

    def tangent(field):
        return vector("NORMALIZE", vector("SUBTRACT", sample(pos_geo, "FLOAT_VECTOR", field, nxt),
                                                       sample(pos_geo, "FLOAT_VECTOR", field, prev)))

    tan_geo, (t_in, t_live) = capture(pos_geo, "POINT", ("VECTOR", "Input Tangent", tangent(p_in)),
                                      ("VECTOR", "Live Tangent", tangent(p_live)))

    stage("Root twist and local swing", 2000)
    rt_in = sample(tan_geo, "FLOAT_VECTOR", t_in, root)
    rt_live = sample(tan_geo, "FLOAT_VECTOR", t_live, root)

    def lateral(field, ref):
        return vector("SUBTRACT", sample(pos_geo, "FLOAT_VECTOR", field, ref),
                                  sample(pos_geo, "FLOAT_VECTOR", field, root))

    def has_direction(v):
        return compare("FLOAT", "GREATER_THAN", vector("LENGTH", v), 0.0)

    def span(t, side):
        return vector("LENGTH", vector("CROSS_PRODUCT", t, side))

    def usable_side(t, side):
        return compare("FLOAT", "GREATER_THAN", span(t, vector("NORMALIZE", side)), 0.01)

    # Legacy carriers chose the nearest root. Preserve their playback fallback. Modern
    # references already maximize perpendicular leverage (or use an in-strand baseline).
    root_ref = named("INT", "_gpuxpbd_ref_root")
    half = integer("MULTIPLY", integer("DIVIDE", points, integer("MULTIPLY", k, 2)), k)
    wide_ref = integer("MODULO", integer("ADD", root, half), points)
    wide_in = lateral(p_in, wide_ref)
    use_wide = both(usable_side(rt_in, wide_in), compare(
        "FLOAT", "LESS_THAN", span(rt_in, lateral(p_in, root_ref)), math_node("MULTIPLY", span(rt_in, wide_in), 0.0625)
    ))
    use_wide.node.label = "Wide Root Reference Needed"
    use_wide = both(negate(frozen), use_wide)
    ref = switch("INT", use_wide, root_ref, wide_ref)
    side_in, side_live = lateral(p_in, ref), lateral(p_live, ref)
    frame_in, frame_live = axes(rt_in, side_in), axes(rt_live, side_live)
    root_has_twist = both(usable_side(rt_in, side_in), usable_side(rt_live, side_live))
    oriented = switch("ROTATION", root_has_twist, align(frame_in, rt_live), frame_live)
    rt_changed = compare("FLOAT", "GREATER_THAN", vector("DISTANCE", rt_in, rt_live), 0.0)
    side_changed = compare("FLOAT", "GREATER_THAN", vector("DISTANCE", side_in, side_live), 0.0)
    root_changed = switch("BOOLEAN", rt_changed, both(root_has_twist, side_changed), True)
    root_rot = switch("ROTATION", both(root_changed, both(has_direction(rt_in), has_direction(rt_live))),
                      None, rotate(inverse(frame_in), oriented))
    # The shortest swing has no stable axis at a half-turn. Fade over a wide
    # angular range so a fast fold cannot abruptly switch the donor's rotation.
    frame_j = align(frame_in, t_in)
    t_transport = rotate_vector(t_in, root_rot)
    confidence = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
    wire(confidence.inputs["Value"], vector("DOT_PRODUCT", t_transport, t_live))
    confidence.inputs["From Min"].default_value = -1.0
    confidence.inputs["From Max"].default_value = 1.0
    aligned = align(rotate(frame_j, root_rot), t_live, confidence.outputs["Result"])
    mismatch = vector("DISTANCE", t_transport, t_live)
    bend = both(both(has_direction(t_in), has_direction(t_live)), compare("FLOAT", "GREATER_THAN", mismatch, 1e-6))
    rotation = switch("ROTATION", bend, root_rot, rotate(inverse(frame_j), aligned))
    kin_geo, (delta, rotation) = capture(tan_geo, "POINT", ("VECTOR", "Guide Displacement", vector("SUBTRACT", p_live, p_in)),
                                         ("ROTATION", "Guide Rotation", rotation))

    stage("Guide rotation arcs", 3850)
    # Blender's rotation Mix recovers a tiny relative angle with acos(w); a rounded w can
    # create a much larger turn. Compute shortest arcs with atan2 once on the guide mesh.
    q_delta = rotate(inverse(rotation), sample(kin_geo, "QUATERNION", rotation, nxt))
    split = node("FunctionNodeRotationToQuaternion")
    wire(split.inputs["Rotation"], q_delta)
    imag = node("ShaderNodeCombineXYZ")
    for axis in "XYZ":
        wire(imag.inputs[axis], split.outputs[axis])
    w = split.outputs["W"]
    v = imag.outputs["Vector"]
    # Negate the quaternion vector only when W is negative so the shortest
    # arc preserves the actual guide twist direction.
    sign = switch("FLOAT", compare("FLOAT", "LESS_THAN", w, 0.0), 1.0, -1.0)
    theta = math_node("MULTIPLY", 2.0, math_node("ARCTAN2", vector("LENGTH", v), math_node("ABSOLUTE", w, None)))
    kin_geo, (arc_axis, arc_angle) = capture(kin_geo, "POINT", ("VECTOR", "Arc Axis", vector("SCALE", v, sign)),
                                            ("FLOAT", "Arc Angle", theta))

    stage("Measure the structure's macroscopic swing", 3900)
    # Estimate a director from the body of the spine. Averaging also defines
    # a usable director for a hook whose endpoint doubles back toward the root.
    def macro_axis(field):
        samples = [sample(pos_geo, "FLOAT_VECTOR", field,
                          integer("ADD", root, math_node("ROUND", math_node("MULTIPLY", last, fraction), None)))
                   for fraction in (0.5, 0.75, 1.0)]
        center = vector("SCALE", vector("ADD", vector("ADD", samples[0], samples[1]), samples[2]), 1.0 / 3.0)
        return vector("SUBTRACT", center, sample(pos_geo, "FLOAT_VECTOR", field, root))

    axis_in, axis_live = macro_axis(p_in), macro_axis(p_live)
    macro_in = align(frame_in, axis_in)
    macro_live = align(rotate(macro_in, root_rot), axis_live)
    macro_rotation = switch("ROTATION", both(has_direction(axis_in), has_direction(axis_live)),
                            root_rot, rotate(inverse(macro_in), macro_live))
    kin_geo, (macro_rotation,) = capture(kin_geo, "POINT", ("ROTATION", "Structure Rotation", macro_rotation))

    stage("Curve bindings and point parameter", 4450)
    bind_pos = switch("VECTOR", world_skin, pos, sample(reference_geo, "FLOAT_VECTOR", pos, idx))
    cp = node("GeometryNodePointsOfCurve")
    wire(cp.inputs["Curve Index"], idx)
    bindings = []
    for g in range(3):
        bindings.extend((("INT", f"Guide {g}", sample(car_geo, "INT", named("INT", f"_gpuxpbd_g{g}"), idx, "FACE")),
                         ("FLOAT", f"Weight {g}", sample(car_geo, "FLOAT", named("FLOAT", f"_gpuxpbd_w{g}"), idx, "FACE"))))
    skin_geo, (*donors, total) = capture(rest_geo, "CURVE", *bindings, ("INT", "Curve Point Count", cp.outputs["Total"]))
    point_of_curve = node("GeometryNodeCurveOfPoint")
    wire(point_of_curve.inputs["Point Index"], idx)
    legacy_u = math_node("DIVIDE", point_of_curve.outputs["Index in Curve"],
                         integer("MAXIMUM", integer("SUBTRACT", total, 1), 1))
    # Authored stations are invariant and checked above. Recomputing the implicit
    # factors from posed curves would slide the weights during upstream deformation.
    u = switch("FLOAT", frozen, legacy_u, switch("FLOAT", expected_bind_u, frozen_u, authored_u))
    s = math_node("MULTIPLY", u, last)
    j0 = integer("MAXIMUM", 0, integer("MINIMUM", math_node("FLOOR", s, None), integer("SUBTRACT", k, 2)))
    mix = math_node("SUBTRACT", s, j0)

    offset = None
    surface_hold, has_surface_hold = named("FLOAT", "xpbd_surface_hold", exists=True)
    coherent_group = named("INT", ATTR_COHERENT_GROUP)
    has_structure = compare("INT", "GREATER_THAN", named("INT", ATTR_STRUCTURE_ID), 0)
    has_coherent_group = either(has_structure, compare("INT", "GREATER_THAN", coherent_group, 0))
    # Use the same frozen partition that determined guide assignment in the bake.
    has_tie = sample(car_geo, "BOOLEAN", named("BOOLEAN", "_gpuxpbd_tied_fiber"),
                     point_of_curve.outputs["Curve Index"], "FACE")
    for g in range(3):
        stage(f"Interpolate guide {g + 1}", 5500 + g * 1050)
        base, weight = donors[g * 2:g * 2 + 2]
        a = integer("ADD", base, j0)
        b = integer("ADD", a, 1)
        if g == 0:
            proxy_ratio = sample(car_geo, "FLOAT", ratios, a)
        p0 = sample(kin_geo, "FLOAT_VECTOR", p_in, a)
        p1 = sample(kin_geo, "FLOAT_VECTOR", p_in, b)
        p = lerp(p0, p1, mix)
        d0 = sample(kin_geo, "FLOAT_VECTOR", delta, a)
        d1 = sample(kin_geo, "FLOAT_VECTOR", delta, b)
        # Use the same affine interpolation for rest and solved centers.
        # This preserves rigid motion exactly and cannot overshoot the solver knots.
        d = lerp(d0, d1, mix)
        r_interp = rotate(sample(kin_geo, "QUATERNION", rotation, a),
                          axis_angle(sample(kin_geo, "FLOAT_VECTOR", arc_axis, a),
                                     math_node("MULTIPLY", mix, sample(kin_geo, "FLOAT", arc_angle, a))))
        r = switch("ROTATION", has_structure, r_interp, sample(kin_geo, "QUATERNION", macro_rotation, base))
        rel = vector("SUBTRACT", bind_pos, p)
        # Blend displacements, not absolute positions: the rest state writes a zero offset.
        root_r = sample(kin_geo, "QUATERNION", rotation, base)
        span = math_node("MAXIMUM", 0.004, vector("LENGTH", vector("SUBTRACT", p1, p0)))
        leverage = math_node("DIVIDE", vector("LENGTH", rel), span)
        local_confidence = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
        wire(local_confidence.inputs["Value"], leverage)
        wire(local_confidence.inputs["From Min"], 3.8)
        wire(local_confidence.inputs["From Max"], 7.5)
        wire(local_confidence.inputs["To Min"], 1.0)
        wire(local_confidence.inputs["To Max"], 0.0)
        # Decompose rest offset into near ribbon cross-section (<= 3.2 cm, rotated by local guide r)
        # and excess outlier lever arm (> 3.2 cm, rotated by rigid skull root_r so distant children
        # neither shear outward on turns nor seesaw upward above the crown under gravity settle).
        rel_len = math_node("MAXIMUM", 1e-6, vector("LENGTH", rel))
        near_scale = math_node("MINIMUM", 1.0, math_node("DIVIDE", 0.028, rel_len))
        rel_near = vector("SCALE", rel, near_scale)
        rel_far = vector("SUBTRACT", rel, rel_near)
        rot_total = vector("ADD", rotate_vector(rel_near, r), rotate_vector(rel_far, root_r))
        rotated = vector("SUBTRACT", rot_total, rel)
        weighted = vector("SCALE", vector("ADD", d, rotated), weight)
        offset = weighted if offset is None else vector("ADD", offset, weighted)

    stage("Cache output", 8650)
    skin_pos = vector("ADD", bind_pos, offset)
    to_local = node("FunctionNodeTransformPoint")
    wire(to_local.inputs["Vector"], skin_pos)
    wire(to_local.inputs["Transform"], oi.outputs["Transform"])  # Identity carrier -> groom local.
    local_pos = switch("VECTOR", world_skin, skin_pos, to_local.outputs["Vector"])
    # The root belongs to the render spline's own surface pin. The transport
    # frame is shared by guides and can rotate a laterally offset fiber root.
    # Remove that displacement at the root and blend the correction along the
    # first guide interval so the correction does not kink the free strand.
    root_index = node("GeometryNodePointsOfCurve")
    wire(root_index.inputs["Curve Index"], point_of_curve.outputs["Curve Index"])
    root_index = root_index.outputs["Point Index"]
    root_displacement = sample(skin_geo, "FLOAT_VECTOR", vector("SUBTRACT", pos, local_pos), root_index)
    root_weight = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
    wire(root_weight.inputs["Value"], math_node("MULTIPLY", u, last))
    wire(root_weight.inputs["From Max"], 1.0)
    wire(root_weight.inputs["To Min"], 1.0)
    wire(root_weight.inputs["To Max"], 0.0)
    fixed = vector("ADD", local_pos, vector("SCALE", root_displacement, root_weight.outputs["Result"]))
    anchored = lerp(fixed, pos, clamp_station(surface_hold))
    stage("Length-preserving surface attachment", 9275)
    curve_of_point = point_of_curve.outputs["Curve Index"]
    prev = integer("MAXIMUM", root_index, integer("SUBTRACT", idx, 1))
    skin_geo, (candidate,) = capture(skin_geo, "POINT", ("VECTOR", "Anchored target", anchored))
    edge = vector("SUBTRACT", candidate, sample(skin_geo, "FLOAT_VECTOR", candidate, prev))
    rest_edge = vector("SUBTRACT", pos, sample(skin_geo, "FLOAT_VECTOR", pos, prev))
    rest_length = vector("LENGTH", rest_edge)
    direction = switch("VECTOR", compare("FLOAT", "GREATER_THAN", vector("LENGTH", edge), 1e-9),
                       vector("NORMALIZE", rest_edge), vector("NORMALIZE", edge))
    accum = node("GeometryNodeAccumulateField", data_type="FLOAT_VECTOR", domain="POINT")
    wire(accum.inputs["Value"], vector("SCALE", direction, rest_length))
    wire(accum.inputs["Group ID"], curve_of_point)
    integrated = vector("ADD", sample(skin_geo, "FLOAT_VECTOR", pos, root_index), accum.outputs["Leading"])
    # Sculpted single-spine structures (ATTR_STRUCTURE_ID > 0) hold their collar up to ATTR_STRUCTURE_MOUNT
    # and release smoothly into the shared structure transport frame within a bounded transition span.
    mount_idx = named("INT", ATTR_STRUCTURE_MOUNT)
    has_mount = compare("INT", "GREATER_EQUAL", mount_idx, 0)
    local_pt_idx = integer("SUBTRACT", idx, root_index)
    past_mount = math_node("SUBTRACT", local_pt_idx, mount_idx)
    mount_prog = node("ShaderNodeMapRange", interpolation_type="LINEAR", clamp=True)
    wire(mount_prog.inputs["Value"], past_mount)
    wire(mount_prog.inputs["From Min"], 0.0)
    wire(mount_prog.inputs["From Max"], 24.0)
    wire(mount_prog.inputs["To Min"], 0.0)
    wire(mount_prog.inputs["To Max"], 1.0)
    mount_release = math_node("SUBTRACT", 1.0, math_node("POWER", mount_prog.outputs["Result"], 0.55))
    eff_mount = switch("FLOAT", has_mount, 0.0, mount_release)
    sculpt_hold = math_node("MAXIMUM", clamp_station(surface_hold), eff_mount)
    sculpt_skinned = lerp(local_pos, pos, sculpt_hold)
    standard_skinned = switch("VECTOR", has_surface_hold, local_pos, integrated)
    skinned = set_position(skin_geo, "Position", switch("VECTOR", has_structure, standard_skinned, sculpt_skinned))
    gout = node("NodeGroupOutput")
    captured = _store_hair_bind_stations(ng, rest_geo, rest_u)
    uncached = switch("GEOMETRY", gin.outputs[HAIR_CAPTURE_STATIONS], rest_geo, captured)
    wire(gout.inputs["Geometry"], switch("GEOMETRY", proxy, switch("GEOMETRY", direct, uncached, direct_geo), skinned))
    wire(gout.inputs["Residual Error"], switch("FLOAT", proxy, switch("FLOAT", direct, 1.0, direct_ratio), proxy_ratio))
    ng["gpuxpbd_skin_revision"] = 29
    ng["gpuxpbd_schema"] = HAIR_GN_SCHEMA_VERSION
    return ng


def ensure_gpu_hair_dynamics_group(existing=None) -> bpy.types.NodeTree:
    """Creates or migrates the shared `GPU Hair Dynamics` GeometryNodeTree for Blender 5.3+ Curves."""
    if existing is None:
        existing = bpy.data.node_groups.get(NG_HAIR_DYNAMICS)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and (existing.get("gpuxpbd_schema") == HAIR_GN_SCHEMA_VERSION or not existing.is_editable)
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_HAIR_DYNAMICS, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    ng["gpuxpbd_schema"] = HAIR_GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "HAIR_DYNAMICS"
    _SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE.clear()
    ng.is_modifier = True
    if hasattr(ng, "is_type_curve"):
        ng.is_type_curve = True
    if hasattr(ng, "is_type_mesh"):
        ng.is_type_mesh = False
    ng.description = "Simulate dynamic 3D hair, fur, and curve strands on GPU (CUDA / Metal / Vulkan) via XPBD"

    # Outputs
    mig.ensure_socket(
        "Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry",
        description="The simulated hair curves",
    )
    mig.ensure_socket(
        "Residual Error",
        in_out="OUTPUT",
        socket_type="NodeSocketFloat",
        description="Per-point maximum segment stretch ratio (1.0 = rest length, > 1.0 = stretched)",
        default_value=1.0,
        attribute_domain="POINT",
    )

    # Top-level Inputs
    mig.ensure_socket(
        "Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry",
        description="Input hair curves (sculpted groom or procedural Interpolate / Frizz output)",
    )
    mig.ensure_socket(
        "Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Optional extra per-point pin weight [0..1] in addition to automatic scalp root pinning",
        subtype="FACTOR",
        default_value=0.0,
        min_value=0.0,
        max_value=1.0,
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Invert Pin Group",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Invert optional Pin Group weights",
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Stretchiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Axial hair strand elasticity (0 = inextensible keratin strand, higher = stretchy)",
        default_value=0.01,
        min_value=0.0,
        max_value=10.0,
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Bendiness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Hair bending and curl softness (0 = stiff fur/bristles, higher = flowing silky hair)",
        default_value=0.35,
        min_value=0.0,
        max_value=10.0,
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Root Stiffness",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="How strongly hair roots hold their groomed scalp departure angle and rotate with head motion",
        subtype="FACTOR",
        default_value=0.72,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Shape Retention",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Gentle compliant attraction toward the posed rest groom silhouette along each strand",
        subtype="FACTOR",
        default_value=0.06,
        min_value=0.0,
        max_value=1.0,
        force_non_field=True,
    )

    # [Panel] Solver
    p_solver = mig.ensure_panel(
        "Solver",
        description="GPU XPBD hair rod solver quality and root attachment settings",
        default_closed=False,
    )
    mig.ensure_socket(
        "Substeps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="GPU simulation substeps per frame",
        parent=p_solver,
        default_value=12,
        min_value=1,
        max_value=128,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Constraint Steps",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Graph-colored Gauss-Seidel constraint iterations per substep",
        parent=p_solver,
        default_value=3,
        min_value=1,
        max_value=32,
        force_non_field=True,
    )
    mig.ensure_socket(
        "SOR Relaxation",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Successive Over-Relaxation factor for parallel Gauss-Seidel stretch solver",
        parent=p_solver,
        default_value=1.05,
        min_value=0.5,
        max_value=1.35,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Self-Coll Stride",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Run hair-to-hair and hair-to-cloth collision every N substeps",
        parent=p_solver,
        default_value=1,
        min_value=1,
        max_value=8,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Live Timeline",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically simulate on GPU during timeline playback (Spacebar) when unbaked",
        parent=p_solver,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Realtime Adaptive",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically scale preview substeps during live playback to maintain Target FPS",
        parent=p_solver,
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Pinned Root Points",
        in_out="INPUT",
        socket_type="NodeSocketInt",
        description="Number of kinematically locked root points per hair strand (1 = scalp root point)",
        parent=p_solver,
        default_value=1,
        min_value=1,
        max_value=6,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Deform on Surface",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Automatically deform rest hair curves with their attached animated/skinned Surface mesh",
        parent=p_solver,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Guide Proxy", in_out="INPUT", socket_type="NodeSocketBool", parent=p_solver,
        default_value=True, force_non_field=True,
        description="Simulate a representative set of guides when the groom exceeds the guide budget",
    )
    mig.ensure_socket(
        "Max Guide Curves", in_out="INPUT", socket_type="NodeSocketInt", parent=p_solver,
        default_value=DEFAULT_MAX_GUIDES, min_value=64, max_value=32768, force_non_field=True,
    )
    mig.ensure_socket(
        "Points per Guide", in_out="INPUT", socket_type="NodeSocketInt", parent=p_solver,
        default_value=DEFAULT_GUIDE_POINTS, min_value=4, max_value=64, force_non_field=True,
    )

    mig.ensure_socket(HAIR_SPINE_SMOOTHING, in_out="INPUT", socket_type="NodeSocketFloat", parent=p_solver,
                      default_value=0.0, min_value=0.0, max_value=1.0, subtype="FACTOR", force_non_field=True,
                      description=HAIR_SPINE_DESCRIPTION)
    mig.ensure_socket(HAIR_CAPTURE_STATIONS, in_out="INPUT", socket_type="NodeSocketBool",
                      default_value=False, force_non_field=True, hide_in_modifier=True)
    mig.ensure_socket(HAIR_SOURCE, in_out="INPUT", socket_type="NodeSocketObject", parent=p_solver,
                      force_non_field=True, description="Separate posed Hair Curves supplying the simulated guide strands")

    # [Panel] Structure
    p_struct = mig.ensure_panel(
        "Structure",
        description="Physical mass, root-to-tip taper, friction, collision radius, and length scale",
        default_closed=False,
    )
    mig.ensure_socket(
        "Mass",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Hair strand density scale (supports per-point Field)",
        parent=p_struct,
        default_value=0.16,
        min_value=0.01,
        max_value=5.0,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Tip Taper",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Natural mass and collision radius taper from root (1.0) toward tip (1.0 - Tip Taper)",
        parent=p_struct,
        subtype="FACTOR",
        default_value=0.60,
        min_value=0.0,
        max_value=0.95,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Friction",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Coulomb friction coefficient against body, cloth, and adjacent hair locks",
        parent=p_struct,
        default_value=0.20,
        min_value=0.0,
        max_value=2.0,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Collision Radius",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Hair capsule collision radius for hair-hair and hair-cloth contacts",
        parent=p_struct,
        subtype="DISTANCE",
        default_value=0.0018,
        min_value=0.0002,
        max_value=0.05,
        attribute_domain="POINT",
        force_non_field=False,
    )
    mig.ensure_socket(
        "Shrink",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Rest segment length multiplier (< 1.0 shortens, > 1.0 lengthens)",
        parent=p_struct,
        default_value=1.0,
        min_value=0.25,
        max_value=2.0,
        attribute_domain="POINT",
        force_non_field=False,
    )

    # [Panel] Damping
    p_damp = mig.ensure_panel(
        "Damping",
        description="Velocity and constraint-space Rayleigh damping for smooth hair motion",
        default_closed=True,
    )
    mig.ensure_socket(
        "Linear Damping",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Global velocity energy damping rate (1/s)",
        parent=p_damp,
        default_value=1.35,
        min_value=0.0,
        max_value=20.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Constraint Damping",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="XPBD constraint-space Rayleigh damping (damps internal elastic & bend oscillations without slowing free-fall)",
        parent=p_damp,
        default_value=0.15,
        min_value=0.0,
        max_value=10.0,
        force_non_field=True,
    )

    # [Panel] Gravity
    p_grav = mig.ensure_panel(
        "Gravity",
        description="World-space gravity force",
        default_closed=True,
    )
    mig.ensure_socket(
        "Gravity",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable gravity acceleration",
        parent=p_grav,
        default_value=True,
        is_panel_toggle=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Gravity Vector",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space gravity vector (m/s²)",
        parent=p_grav,
        default_value=(0.0, 0.0, -9.81),
        force_non_field=True,
    )

    # [Panel] Wind
    p_wind = mig.ensure_panel(
        "Wind",
        description="Cylindrical hair cross-flow drag and tangential flutter forces",
        default_closed=True,
    )
    mig.ensure_socket(
        "Wind",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable aerodynamic wind forces on hair strands",
        parent=p_wind,
        default_value=False,
        is_panel_toggle=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Wind Velocity",
        in_out="INPUT",
        socket_type="NodeSocketVector",
        description="World-space wind velocity vector (m/s)",
        parent=p_wind,
        default_value=(2.5, 0.5, 0.2),
        force_non_field=True,
    )
    mig.ensure_socket(
        "Air Drag",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Aerodynamic cross-flow drag coefficient on hair strands",
        parent=p_wind,
        default_value=0.60,
        min_value=0.0,
        max_value=5.0,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Air Lift",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Aerodynamic tangential flutter coefficient along hair strands",
        parent=p_wind,
        default_value=0.14,
        min_value=0.0,
        max_value=2.0,
        force_non_field=True,
    )

    # [Panel] Effectors
    p_eff = mig.ensure_panel(
        "Effectors",
        description="Surface collision, hair-cloth co-simulation, force field effectors, and ground plane",
        default_closed=False,
    )
    mig.ensure_socket(
        "Self Collision",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable GPU spatial-hash hair-to-hair and hair-to-cloth co-simulation contacts",
        parent=p_eff,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Surface Collision",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Collide hair strands against the attached Surface mesh and scene obstacle meshes",
        parent=p_eff,
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Body Collider",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Optional additional collision body mesh (attached Curves.surface is included automatically)",
        parent=p_eff,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Effectors Collection",
        in_out="INPUT",
        socket_type="NodeSocketCollection",
        description="Collection containing collider meshes and/or Force Field effectors",
        parent=p_eff,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Body Margin",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer contact clearance distance from scalp and body collider surfaces",
        parent=p_eff,
        subtype="DISTANCE",
        default_value=0.004,
        min_value=0.0002,
        max_value=0.1,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Ground Plane",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Collide with an infinite horizontal floor plane",
        parent=p_eff,
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Ground Z",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="World Z height of the infinite floor plane",
        parent=p_eff,
        subtype="DISTANCE",
        default_value=0.0,
        force_non_field=True,
    )

    # [Panel] Internal GPU Cache Carrier
    p_internal = mig.ensure_panel(
        "GPU Cache Carrier",
        description="Internal GPU solver cache bridge (managed automatically)",
        default_closed=True,
    )
    mig.ensure_socket(
        "_Cache Active",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Internal toggle set automatically when live GPU timeline or .pc2 cache is active",
        parent=p_internal,
        default_value=False,
        hide_in_modifier=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "_Cache Carrier",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Internal hidden mesh object streaming GPU simulated positions into Curves",
        parent=p_internal,
        hide_in_modifier=True,
        force_non_field=True,
    )
    for name in (HAIR_BOUND_SOURCE, HAIR_BIND_REFERENCE):
        mig.ensure_socket(name, in_out="INPUT", socket_type="NodeSocketObject", parent=p_internal,
                          force_non_field=True, hide_in_modifier=True)

    # Build Internal Graph
    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-1350, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (1220, 0)

    # Optional Surface Deformation for upstream rest groom sampling
    deform_surf = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    deform_surf.location = (-930, 100)
    ng.links.new(gin.outputs["Geometry"], _in_sock(deform_surf, "Curves"))

    sw_surf = ng.nodes.new("GeometryNodeSwitch")
    sw_surf.input_type = "GEOMETRY"
    sw_surf.location = (-720, 140)
    ng.links.new(gin.outputs["Deform on Surface"], _in_sock(sw_surf, "Switch"))
    ng.links.new(gin.outputs["Geometry"], _in_sock(sw_surf, "False"))
    ng.links.new(_out_sock(deform_surf, "Curves"), _in_sock(sw_surf, "True"))

    # Pin clamp + optional inversion
    clamp_pin = ng.nodes.new("ShaderNodeClamp")
    clamp_pin.location = (-900, -180)
    inv_math = ng.nodes.new("ShaderNodeMath")
    inv_math.operation = "SUBTRACT"
    inv_math.inputs[0].default_value = 1.0
    inv_math.location = (-720, -260)
    sw_pin = ng.nodes.new("GeometryNodeSwitch")
    sw_pin.input_type = "FLOAT"
    sw_pin.location = (-540, -180)

    ng.links.new(gin.outputs["Pin Group"], clamp_pin.inputs["Value"])
    ng.links.new(clamp_pin.outputs["Result"], inv_math.inputs[1])
    ng.links.new(gin.outputs["Invert Pin Group"], _in_sock(sw_pin, "Switch"))
    ng.links.new(clamp_pin.outputs["Result"], _in_sock(sw_pin, "False"))
    ng.links.new(inv_math.outputs["Value"], _in_sock(sw_pin, "True"))

    field_specs = [
        (ATTR_PIN, _out_sock(sw_pin, "Output")),
        (ATTR_STRETCH, gin.outputs["Stretchiness"]),
        (ATTR_BEND, gin.outputs["Bendiness"]),
        (ATTR_FRICTION, gin.outputs["Friction"]),
        (ATTR_RADIUS, gin.outputs["Collision Radius"]),
        (ATTR_MASS, gin.outputs["Mass"]),
        (ATTR_SHRINK, gin.outputs["Shrink"]),
    ]
    pre_attr_geo = _out_sock(sw_surf, "Output")
    prev_geo = pre_attr_geo
    for idx, (attr_name, val_sock) in enumerate(field_specs):
        st_node = ng.nodes.new("GeometryNodeStoreNamedAttribute")
        st_node.domain = "POINT"
        st_node.data_type = "FLOAT"
        st_node.location = (-320 + idx * 160, 120)
        _in_sock(st_node, "Name").default_value = attr_name
        ng.links.new(prev_geo, _in_sock(st_node, "Geometry"))
        ng.links.new(val_sock, _in_sock(st_node, "Value"))
        prev_geo = _out_sock(st_node, "Geometry")

    # These private fields are only needed for CPU topology extraction with the cache off.
    sw_fields = ng.nodes.new("GeometryNodeSwitch")
    sw_fields.input_type = "GEOMETRY"
    sw_fields.location = (830, 120)
    ng.links.new(gin.outputs["_Cache Active"], _in_sock(sw_fields, "Switch"))
    ng.links.new(prev_geo, _in_sock(sw_fields, "False"))
    ng.links.new(pre_attr_geo, _in_sock(sw_fields, "True"))

    deform = ng.nodes.new("GeometryNodeGroup")
    deform.node_tree = _build_hair_carrier_deform_subgraph()
    deform.location = (1020, 60)
    ng.links.new(gin.outputs["Geometry"], deform.inputs["Geometry"])
    ng.links.new(_out_sock(sw_fields, "Output"), deform.inputs["Rest Groom"])
    ng.links.new(gin.outputs["_Cache Carrier"], deform.inputs["Carrier"])
    ng.links.new(gin.outputs["_Cache Active"], deform.inputs["Cache Active"])
    for name in (HAIR_SOURCE, HAIR_BOUND_SOURCE, HAIR_BIND_REFERENCE, HAIR_CAPTURE_STATIONS):
        ng.links.new(gin.outputs[name], deform.inputs[name])
    ng.links.new(deform.outputs["Geometry"], gout.inputs["Geometry"])
    ng.links.new(deform.outputs["Residual Error"], gout.inputs["Residual Error"])

    return ng


def ensure_gpu_hair_cache_bridge_group(existing=None) -> bpy.types.NodeTree:
    """Internal lightweight Curves cache & surface-follow bridge for N-Panel `role == 'HAIR'` objects."""
    if existing is None:
        existing = bpy.data.node_groups.get(NG_HAIR_CACHE_BRIDGE)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and (existing.get("gpuxpbd_schema") == HAIR_GN_SCHEMA_VERSION or not existing.is_editable)
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_HAIR_CACHE_BRIDGE, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    ng["gpuxpbd_schema"] = HAIR_GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "HAIR_CACHE_BRIDGE"
    _SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE.clear()
    ng.is_modifier = False
    if hasattr(ng, "is_type_curve"):
        ng.is_type_curve = True
    ng.description = "Internal GPU XPBD Curves cache & surface deformation bridge"

    mig.ensure_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mig.ensure_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    mig.ensure_socket(
        "_Deform on Surface",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        default_value=True,
        hide_in_modifier=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "_Cache Active",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        default_value=False,
        hide_in_modifier=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "_Cache Carrier",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        hide_in_modifier=True,
        force_non_field=True,
    )
    mig.ensure_socket(HAIR_CAPTURE_STATIONS, in_out="INPUT", socket_type="NodeSocketBool",
                      default_value=False, force_non_field=True, hide_in_modifier=True)
    for name in (HAIR_SOURCE, HAIR_BOUND_SOURCE, HAIR_BIND_REFERENCE):
        mig.ensure_socket(name, in_out="INPUT", socket_type="NodeSocketObject", force_non_field=True, hide_in_modifier=True)

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-780, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (680, 0)

    deform_surf = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    deform_surf.location = (-360, 40)
    ng.links.new(gin.outputs["Geometry"], _in_sock(deform_surf, "Curves"))

    sw_surf = ng.nodes.new("GeometryNodeSwitch")
    sw_surf.input_type = "GEOMETRY"
    sw_surf.location = (-150, 80)
    ng.links.new(gin.outputs["_Deform on Surface"], _in_sock(sw_surf, "Switch"))
    ng.links.new(gin.outputs["Geometry"], _in_sock(sw_surf, "False"))
    ng.links.new(_out_sock(deform_surf, "Curves"), _in_sock(sw_surf, "True"))

    deform = ng.nodes.new("GeometryNodeGroup")
    deform.node_tree = _build_hair_carrier_deform_subgraph()
    deform.location = (230, 40)
    ng.links.new(gin.outputs["Geometry"], deform.inputs["Geometry"])
    ng.links.new(sw_surf.outputs[0], deform.inputs["Rest Groom"])
    ng.links.new(gin.outputs["_Cache Carrier"], deform.inputs["Carrier"])
    ng.links.new(gin.outputs["_Cache Active"], deform.inputs["Cache Active"])
    for name in (HAIR_SOURCE, HAIR_BOUND_SOURCE, HAIR_BIND_REFERENCE, HAIR_CAPTURE_STATIONS):
        ng.links.new(gin.outputs[name], deform.inputs[name])
    ng.links.new(deform.outputs["Geometry"], gout.inputs["Geometry"])

    return ng


def ensure_gpu_collider_group() -> bpy.types.NodeTree:
    """Creates or migrates the shared `GPU Collider` GeometryNodeTree while preserving socket IDs."""
    existing = bpy.data.node_groups.get(NG_COLLIDER)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_COLLIDER, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "COLLIDER"
    _SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE.clear()
    ng.is_modifier = True
    if hasattr(ng, "is_type_mesh"):
        ng.is_type_mesh = True
    ng.description = "Mark mesh as an external collision obstacle for GPU Cloth Dynamics"

    mig.ensure_socket(
        "Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry",
        description="Collider geometry",
    )
    mig.ensure_socket(
        "Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry",
        description="Collider mesh geometry",
    )
    mig.ensure_socket(
        "Enabled",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Enable this mesh as an active GPU cloth collider",
        default_value=True,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Margin",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer collision clearance margin around this obstacle",
        subtype="DISTANCE",
        default_value=0.008,
        min_value=0.0002,
        max_value=0.1,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Friction",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Coulomb friction coefficient for this collider",
        default_value=0.38,
        min_value=0.0,
        max_value=2.0,
        force_non_field=True,
    )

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
    """Creates or migrates the `GPU Pin Positions` Field helper node group while preserving socket IDs."""
    existing = bpy.data.node_groups.get(NG_PIN_POSITIONS)
    if (
        existing is not None
        and existing.bl_idname == "GeometryNodeTree"
        and existing.get("gpuxpbd_schema") == GN_SCHEMA_VERSION
    ):
        return existing

    ng = existing if existing is not None else bpy.data.node_groups.new(NG_PIN_POSITIONS, "GeometryNodeTree")
    ng.nodes.clear()
    mig = _NodeInterfaceMigrator(ng)
    ng["gpuxpbd_schema"] = GN_SCHEMA_VERSION
    ng["gpuxpbd_kind"] = "PIN_POSITIONS"
    _SOCKET_ID_CACHE.clear()
    _OUT_SOCKET_ID_CACHE.clear()
    ng.is_modifier = False
    ng.description = "Build a Pin Group weight field from boolean selections or proximity to a target object"

    mig.ensure_socket(
        "Pin Group",
        in_out="OUTPUT",
        socket_type="NodeSocketFloat",
        description="Computed per-vertex pin weight [0..1] to connect into GPU Cloth Dynamics",
        attribute_domain="POINT",
    )
    mig.ensure_socket(
        "Selection",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Boolean vertex selection to pin",
        default_value=True,
    )
    mig.ensure_socket(
        "Pin Strength",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Pin weight for selected vertices (1.0 = kinematic lock, 0 < w < 1 = soft pin)",
        subtype="FACTOR",
        default_value=1.0,
        min_value=0.0,
        max_value=1.0,
    )
    mig.ensure_socket(
        "Use Proximity",
        in_out="INPUT",
        socket_type="NodeSocketBool",
        description="Compute smooth pin falloff by distance to Target Object surface",
        default_value=False,
        force_non_field=True,
    )
    mig.ensure_socket(
        "Target Object",
        in_out="INPUT",
        socket_type="NodeSocketObject",
        description="Anchor mesh object (e.g. character body, belt, or collar helper) for proximity pinning",
        force_non_field=True,
    )
    mig.ensure_socket(
        "Pin Distance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Distance within which vertices are pinned at full Pin Strength",
        subtype="DISTANCE",
        default_value=0.02,
        min_value=0.0,
        max_value=1.0,
    )
    mig.ensure_socket(
        "Falloff Distance",
        in_out="INPUT",
        socket_type="NodeSocketFloat",
        description="Outer distance where proximity pin weight smoothly falls off to 0",
        subtype="DISTANCE",
        default_value=0.06,
        min_value=0.0001,
        max_value=2.0,
    )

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


def _is_gpu_hair_tree(ng: Optional[bpy.types.NodeTree]) -> bool:
    if ng is None or not _is_alive(ng) or ng.bl_idname != "GeometryNodeTree":
        return False
    return ng.name == NG_HAIR_DYNAMICS or ng.get("gpuxpbd_kind") == "HAIR_DYNAMICS"


def is_hair_cache_bridge_tree(ng: Optional[bpy.types.NodeTree]) -> bool:
    if ng is None or not _is_alive(ng) or ng.bl_idname != "GeometryNodeTree":
        return False
    return ng.name == NG_HAIR_CACHE_BRIDGE or ng.get("gpuxpbd_kind") == "HAIR_CACHE_BRIDGE"


def _is_gpu_collider_tree(ng: Optional[bpy.types.NodeTree]) -> bool:
    if ng is None or not _is_alive(ng) or ng.bl_idname != "GeometryNodeTree":
        return False
    return ng.name == NG_COLLIDER or ng.get("gpuxpbd_kind") == "COLLIDER"


def _set_mod_socket_val(mod: bpy.types.NodesModifier, ng: bpy.types.NodeTree, socket_name: str, value) -> None:
    sid = _socket_id_map(ng).get(socket_name)
    if not sid:
        return
    ins = getattr(mod.properties, "inputs", None)
    slot = getattr(ins, sid, None) if ins is not None else None
    if slot is not None and hasattr(slot, "value"):
        slot.value = value


def _get_mod_socket_val(mod: bpy.types.NodesModifier, ng: bpy.types.NodeTree, socket_name: str, fallback=None):
    sid = _socket_id_map(ng).get(socket_name)
    if not sid:
        return fallback
    ins = getattr(mod.properties, "inputs", None)
    slot = getattr(ins, sid, None) if ins is not None else None
    if slot is not None and hasattr(slot, "value"):
        return slot.value
    return fallback


def has_upstream_surface_deform(curves_obj: bpy.types.Object, before_mod=None) -> bool:
    """Look for Surface Deform connected to the upstream geometry output, including nested groups."""
    def sources(inputs):
        return (link.from_socket for sock in inputs for link in sock.links if link.is_valid and not link.is_muted)

    def group_has_deform(tree, identifier=None):
        output = next((n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
        if output is None:
            return False
        geom = [sock for sock in output.inputs if sock.type == "GEOMETRY" and (identifier is None or sock.identifier == identifier)]
        pending = list(sources(geom[:1]))
        seen = set()
        while pending:
            sock = pending.pop()
            if sock in seen:
                continue
            seen.add(sock)
            nd = sock.node
            if nd.mute:
                pending.extend(sources(link.from_socket for link in nd.internal_links if link.to_socket == sock))
                continue
            if nd.bl_idname == "GeometryNodeDeformCurvesOnSurface":
                return True
            if nd.type == "GROUP" and nd.node_tree is not None and group_has_deform(nd.node_tree, sock.identifier):
                return True
            if nd.bl_idname == "GeometryNodeSwitch":
                condition = _in_sock(nd, "Switch")
                if not condition.is_linked:
                    pending.extend(sources([_in_sock(nd, "True" if condition.default_value else "False")]))
                continue  # A linked switch is not proof its deformed branch is active.
            pending.extend(sources(s for s in nd.inputs if s.enabled and (s.type == "GEOMETRY" or nd.type == "REROUTE")))
        return False

    for mod in curves_obj.modifiers:
        if mod == before_mod:
            break
        if mod.show_viewport and mod.type == "NODES" and mod.node_group is not None:
            if not is_hair_cache_bridge_tree(mod.node_group) and group_has_deform(mod.node_group):
                return True
    return False


def _tree_has_node(tree, kind):
    seen = set()
    pending = [tree]
    while pending:
        ng = pending.pop()
        if ng is None or ng in seen:
            continue
        seen.add(ng)
        for nd in ng.nodes:
            if nd.mute:
                continue
            if nd.bl_idname == kind:
                return True
            if nd.type == "GROUP":
                pending.append(nd.node_tree)
    return False


def _hair_spawn_kind(mod):
    if mod.type != "NODES" or mod.node_group is None or not (mod.show_viewport or mod.show_render):
        return None
    tree = mod.node_group
    sockets = {s.identifier: (s.in_out, s.socket_type) for s in tree.interface.items_tree if s.item_type == "SOCKET"}
    if sockets.get("Input_0") != ("INPUT", "NodeSocketGeometry"):
        return None
    if (sockets.get("Output_6") == ("OUTPUT", "NodeSocketInt")
            and sockets.get("Input_12") == ("INPUT", "NodeSocketBool")
            and _tree_has_node(tree, "GeometryNodeInterpolateCurves")):
        return "INTERPOLATE"
    if (sockets.get("Output_9") == ("OUTPUT", "NodeSocketInt")
            and sockets.get("Input_2") == ("INPUT", "NodeSocketInt")
            and any(n.bl_idname == "GeometryNodeDuplicateElements" and n.domain == "SPLINE" and not n.mute for n in tree.nodes)):
        return "DUPLICATE"
    return None


def _hair_surface_mod(mod):
    return (mod.type == "NODES" and (mod.show_viewport or mod.show_render)
            and not (_is_gpu_hair_tree(mod.node_group) or is_hair_cache_bridge_tree(mod.node_group))
            and _tree_has_node(mod.node_group, "GeometryNodeDeformCurvesOnSurface"))


def hair_guide_stage(obj, boundary=None):
    """A compatible stock generator and no later surface attachment."""
    mods = list(obj.modifiers)
    start = 0 if boundary is None else mods.index(boundary) + 1
    for i in range(start, len(mods)):
        if _hair_spawn_kind(mods[i]):
            return None if any(_hair_surface_mod(m) for m in mods[i:]) else mods[i]
    return None


def hair_stage_warning(obj, boundary):
    if obj.data.surface is not None:
        suffix = list(obj.modifiers)[list(obj.modifiers).index(boundary) + 1:]
        for mod in suffix:
            if _hair_spawn_kind(mod) == "INTERPOLATE":
                # The stock asset's REST socket is Input_12. The modifier label need not match the asset.
                if getattr(mod.properties.inputs, "Input_12").value:
                    return HAIR_REST_SURFACE_WARNING
    return ""


def place_hair_boundary(obj, mod, prefer_guides):
    mods = list(obj.modifiers)
    source = mods.index(mod)
    generator = hair_guide_stage(obj) if prefer_guides else None
    destination = len(mods) - 1 if generator is None else mods.index(generator)
    if generator is not None and source < destination:
        destination -= 1
    if any(_hair_surface_mod(m) for m in mods[min(source, destination):max(source, destination) + 1]):
        raise ValueError("GPU Hair Dynamics cannot be placed across a surface attachment modifier.")
    if source != destination:
        obj.modifiers.move(source, destination)
    return hair_stage_warning(obj, mod) or (
        "No guide generator follows surface attachment; using post-stack simulation." if prefer_guides and generator is None else ""
    )


def find_hair_cache_bridge(obj, *, include_disabled=False):
    if obj is None or not _is_alive(obj) or obj.type != "CURVES":
        return None
    return next((m for m in obj.modifiers if m.type == "NODES" and (m.show_viewport or include_disabled)
                 and is_hair_cache_bridge_tree(m.node_group)), None)


def ensure_curves_cache_modifier(
    curves_obj: bpy.types.Object,
    carrier_obj: Optional[bpy.types.Object] = None,
    active: bool = False,
    deform_on_surface: Optional[bool] = None,
) -> bpy.types.NodesModifier:
    """Creates or updates the internal `GPU_XPBD_Cache` GN bridge modifier on N-Panel `CURVES` objects."""
    mod = find_hair_cache_bridge(curves_obj, include_disabled=True)
    created = mod is None
    if created:
        ng = ensure_gpu_hair_cache_bridge_group()
        mod = curves_obj.modifiers.new(CACHE_MODIFIER_NAME, "NODES")
        mod.node_group = ng
    else:
        ng = ensure_gpu_hair_cache_bridge_group(mod.node_group)

    cfg = curves_obj.gpuxpbd
    if created and cfg.hair_guide_stage == "GUIDES":
        set_hair_status(curves_obj, place_hair_boundary(curves_obj, mod, True))
    if deform_on_surface is None:
        deform_on_surface = cfg.hair_deform_on_surface
    _set_mod_socket_val(mod, ng, "_Deform on Surface", bool(deform_on_surface) and not has_upstream_surface_deform(curves_obj, mod))
    binding = GnClothBinding(curves_obj, mod, ng)
    binding.set_value(HAIR_SOURCE, validate_hair_source(binding))
    if carrier_obj is not None:
        _set_mod_socket_val(mod, ng, "_Cache Carrier", carrier_obj)
    _set_mod_socket_val(mod, ng, "_Cache Active", bool(active))
    curves_obj.update_tag()
    return mod


def get_curves_cache_carrier(curves_obj: Optional[bpy.types.Object]) -> Optional[bpy.types.Object]:
    mod = find_hair_cache_bridge(curves_obj, include_disabled=True)
    return GnClothBinding(curves_obj, mod, mod.node_group).get_carrier_object() if mod is not None else None


def set_curves_cache_active(
    curves_obj: Optional[bpy.types.Object],
    active: bool,
    deform_on_surface: Optional[bool] = None,
) -> None:
    mod = find_hair_cache_bridge(curves_obj, include_disabled=True)
    if mod is None:
        return
    ng = mod.node_group
    if deform_on_surface is not None:
        _set_mod_socket_val(mod, ng, "_Deform on Surface", bool(deform_on_surface))
    _set_mod_socket_val(mod, ng, "_Cache Active", bool(active))
    curves_obj.update_tag()


def has_baked_curves_cache(curves_obj: Optional[bpy.types.Object]) -> bool:
    mod = find_hair_cache_bridge(curves_obj)
    return mod is not None and GnClothBinding(curves_obj, mod, mod.node_group).is_baked_pc2_active()


def remove_curves_cache_modifier(curves_obj: Optional[bpy.types.Object], delete_file: bool = False) -> None:
    if curves_obj is None or not _is_alive(curves_obj) or curves_obj.type != "CURVES":
        return
    car = get_curves_cache_carrier(curves_obj)
    if car is None:
        cand = bpy.data.objects.get(f"{CARRIER_OBJ_PREFIX}{curves_obj.name}")
        if cand is not None and cand.type == "MESH" and is_internal_carrier(cand):
            car = cand
    mod = find_hair_cache_bridge(curves_obj, include_disabled=True)
    if mod is not None:
        retire_hair_cache(GnClothBinding(curves_obj, mod, mod.node_group), delete_file=delete_file)
        curves_obj.modifiers.remove(mod)
        curves_obj.update_tag()
    elif car is not None and car.get(HAIR_CARRIER_OWNER, curves_obj) == curves_obj:
        remove_mesh_cache_modifier(car, delete_file=delete_file)


@dataclass
class GnClothBinding:
    """Represents an active `GPU Cloth Dynamics` or `GPU Hair Dynamics` modifier / inner node."""

    obj: bpy.types.Object
    modifier: bpy.types.NodesModifier
    cloth_group: bpy.types.NodeTree
    inner_node: Optional[bpy.types.Node] = None  # None when `modifier.node_group == cloth_group`

    @property
    def is_top_level_modifier(self) -> bool:
        return self.inner_node is None

    @property
    def is_hair(self) -> bool:
        return _is_gpu_hair_tree(self.cloth_group)

    def hair_guide_options(self) -> Tuple[bool, int, int, float]:
        if is_hair_cache_bridge_tree(self.cloth_group):
            cfg = self.obj.gpuxpbd
            return cfg.hair_use_guide_proxy, cfg.hair_max_guide_curves, cfg.hair_guide_points, cfg.hair_guide_spine_smoothing
        return (
            bool(self.get_value("Guide Proxy", "Guide Proxy" in _socket_id_map(self.cloth_group))),
            max(64, min(32768, int(self.get_value("Max Guide Curves", DEFAULT_MAX_GUIDES)))),
            max(4, min(64, int(self.get_value("Points per Guide", DEFAULT_GUIDE_POINTS)))),
            float(self.get_value(HAIR_SPINE_SMOOTHING, 0.0)),
        )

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

    def has_baked_pc2_modifier(self) -> bool:
        car = self.get_carrier_object()
        if car is None:
            return False
        cmod = car.modifiers.get(CACHE_MODIFIER_NAME)
        return bool(cmod is not None and cmod.type == "MESH_CACHE" and cmod.show_viewport)

    def is_baked_pc2_active(self) -> bool:
        return self.has_baked_pc2_modifier() and bool(self.get_value("_Cache Active", False))


def find_gn_cloth_binding(obj: Optional[bpy.types.Object], *, include_disabled=False) -> Optional[GnClothBinding]:
    """Finds the active `GPU Cloth Dynamics` (on MESH) or `GPU Hair Dynamics` (on CURVES) modifier/node."""
    if obj is None or not _is_alive(obj) or obj.type not in ("MESH", "CURVES") or is_internal_carrier(obj):
        return None
    matcher = _is_gpu_hair_tree if obj.type == "CURVES" else _is_gpu_cloth_tree
    for mod in obj.modifiers:
        if mod.type != "NODES" or (not include_disabled and not mod.show_viewport):
            continue
        ng = getattr(mod, "node_group", None)
        if ng is None or is_hair_cache_bridge_tree(ng):
            continue
        if matcher(ng):
            return GnClothBinding(obj=obj, modifier=mod, cloth_group=ng, inner_node=None)
        for node in ng.nodes:
            if (
                node.bl_idname == "GeometryNodeGroup"
                and not node.mute
                and matcher(getattr(node, "node_tree", None))
            ):
                return GnClothBinding(obj=obj, modifier=mod, cloth_group=node.node_tree, inner_node=node)
    return None


def find_hair_stage(obj: bpy.types.Object, *, include_disabled=False) -> Optional[GnClothBinding]:
    binding = find_gn_cloth_binding(obj, include_disabled=include_disabled)
    if binding is not None:
        return binding
    mod = find_hair_cache_bridge(obj, include_disabled=include_disabled)
    if mod is not None:
        return GnClothBinding(obj, mod, mod.node_group)
    return None


def requested_hair_source(binding: GnClothBinding):
    if is_hair_cache_bridge_tree(binding.cloth_group):
        return binding.obj.gpuxpbd.guide_curves_object
    if binding.inner_node is not None:
        socket = binding.inner_node.inputs.get(HAIR_SOURCE)
        if socket is not None and socket.is_linked:
            raise HairGuideTopologyError("External Guide Curves requires a top-level GPU Hair Dynamics modifier.")
    return binding.get_value(HAIR_SOURCE)


def _rna_object_refs(value):
    for prop in value.bl_rna.properties:
        if prop.type == "POINTER" and prop.identifier != "rna_type":
            item = getattr(value, prop.identifier)
            if isinstance(item, (bpy.types.Object, bpy.types.Collection)):
                yield item


def validate_hair_source(binding: GnClothBinding):
    donor = requested_hair_source(binding)
    if donor is not None and not binding.is_top_level_modifier:
        raise HairGuideTopologyError("External Guide Curves requires a top-level GPU Hair Dynamics modifier.")
    return _validate_hair_donor(binding.obj, donor)


def _validate_hair_donor(obj, donor):
    if donor is None:
        return None
    if donor == obj or donor.type != "CURVES":
        raise HairGuideTopologyError("External Guide Curves must be a different Hair Curves object.")

    pending = [donor]
    seen = set()
    while pending:
        item = pending.pop()
        if item == obj:
            raise HairGuideTopologyError(f"External Guide Curves '{donor.name}' depends on '{obj.name}' (dependency cycle).")
        if item in seen:
            continue
        seen.add(item)
        if isinstance(item, bpy.types.Collection):
            pending.extend(item.all_objects)
        elif isinstance(item, bpy.types.NodeTree):
            for nd in item.nodes:
                if nd.mute:
                    continue
                if nd.type == "GROUP" and nd.node_tree is not None:
                    pending.append(nd.node_tree)
                for socket in nd.inputs:
                    ref = getattr(socket, "default_value", None)
                    if not socket.is_linked and isinstance(ref, (bpy.types.Object, bpy.types.Collection)):
                        pending.append(ref)
        else:
            for ref in (item.parent, getattr(item.data, "surface", None), item.instance_collection):
                if ref is not None:
                    pending.append(ref)
            for constraint in item.constraints:
                if not constraint.mute:
                    pending.extend(_rna_object_refs(constraint))
                    pending.extend(t.target for t in getattr(constraint, "targets", ()) if t.target is not None)
            for mod in item.modifiers:
                if not (mod.show_viewport or mod.show_render):
                    continue
                pending.extend(_rna_object_refs(mod))
                if mod.type == "NODES" and mod.node_group is not None:
                    pending.append(mod.node_group)
                    ins = mod.properties.inputs
                    for p in ins.bl_rna.properties:
                        ref = getattr(getattr(ins, p.identifier), "value", None)
                        if isinstance(ref, (bpy.types.Object, bpy.types.Collection)):
                            pending.append(ref)
            for block in (item, item.data):
                anim = getattr(block, "animation_data", None)
                if anim is not None:
                    pending.extend(t.id for f in anim.drivers for v in f.driver.variables for t in v.targets
                                   if isinstance(t.id, bpy.types.Object))
    return donor


def hair_stage_key(binding: GnClothBinding, donor=None, *, schema=None) -> str:
    """File-stable stage identity; the carrier separately stores its exact binding revision."""
    obj, boundary = binding.obj, binding.modifier

    def id_key(id_block):
        if id_block is None:
            return None
        return (id_block.name_full, id_block.library.filepath if id_block.library else "")

    def stack(owner, stop=None):
        prefix = []
        for modifier in owner.modifiers:
            if modifier == stop:
                break
            prefix.append((modifier.persistent_uid, modifier.type, id_key(getattr(modifier, "node_group", None)),
                           modifier.show_viewport, modifier.show_render))
        return prefix

    cfg = obj.gpuxpbd
    if schema is None:
        schema = binding.cloth_group.get("gpuxpbd_schema")
    guide_options = binding.hair_guide_options()
    if schema is not None and schema < 11:
        guide_options = guide_options[:3]
    bridge = is_hair_cache_bridge_tree(binding.cloth_group)
    options = (*guide_options, cfg.hair_root_pin_points if bridge else binding.get_value("Pinned Root Points"),
               cfg.hair_deform_on_surface if bridge else binding.get_value("Deform on Surface"))
    return json.dumps((boundary.persistent_uid, boundary.show_viewport, boundary.show_render,
                       schema, id_key(obj), id_key(obj.data), id_key(boundary.node_group),
                       binding.inner_node.name if binding.inner_node is not None else "", stack(obj, boundary), options,
                       None if donor is None else (id_key(donor), id_key(donor.data), stack(donor))), separators=(",", ":"))


def set_hair_status(obj, message):
    if message:
        if obj.get(HAIR_STATUS) != message:
            obj[HAIR_STATUS] = message
            print(f"GPU XPBD ({obj.name}): {message}")
    elif HAIR_STATUS in obj:
        del obj[HAIR_STATUS]


def retire_hair_cache(binding, *, delete_file=False, message=""):
    binding.ensure_cache_active(False)
    close_gn_timeline_session()
    binding.set_value(HAIR_BOUND_SOURCE, None)
    binding.set_value(HAIR_BIND_REFERENCE, None)
    carrier = binding.get_carrier_object()
    if carrier is not None:
        if carrier.get(HAIR_CARRIER_OWNER, binding.obj) == binding.obj:
            remove_mesh_cache_modifier(carrier, delete_file=delete_file)
        else:  # Duplicating the groom can copy the hidden carrier socket, not its ownership.
            binding.set_value("_Cache Carrier", None)
    binding.obj.update_tag()
    set_hair_status(binding.obj, message)


def invalidate_hair_binding(obj, binding, message):
    if binding is not None:
        retire_hair_cache(binding, message=message)
    else:
        close_gn_timeline_session()
        set_hair_status(obj, message)
    obj[HAIR_INVALIDATED] = True


def has_active_gn_cloth(obj: Optional[bpy.types.Object]) -> bool:
    return find_gn_cloth_binding(obj) is not None


def has_active_gn_hair(obj: Optional[bpy.types.Object]) -> bool:
    b = find_gn_cloth_binding(obj)
    return bool(b is not None and b.is_hair)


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


def extract_collider_props_for_object(obj: Optional[bpy.types.Object]) -> Tuple[float, float]:
    """
    Returns `(margin, friction)` for a collider mesh object.
    Returns `(-1.0, -1.0)` when the collider does not specify custom overrides (inheriting garment defaults).
    """
    if obj is None or not _is_alive(obj) or obj.type != "MESH" or is_internal_carrier(obj):
        return (-1.0, -1.0)

    for mod in obj.modifiers:
        if mod.type != "NODES" or not mod.show_viewport:
            continue
        ng = getattr(mod, "node_group", None)
        if ng is None:
            continue
        if _is_gpu_collider_tree(ng):
            smap = _socket_id_map(ng)
            ins = getattr(mod.properties, "inputs", None)
            en_sid = smap.get("Enabled")
            en_slot = getattr(ins, en_sid, None) if (ins is not None and en_sid) else None
            if en_slot is not None and hasattr(en_slot, "value") and not bool(en_slot.value):
                continue
            m_val = 0.008
            f_val = 0.38
            m_sid = smap.get("Margin")
            f_sid = smap.get("Friction")
            if ins is not None and m_sid and hasattr(getattr(ins, m_sid, None), "value"):
                m_val = float(getattr(ins, m_sid).value)
            if ins is not None and f_sid and hasattr(getattr(ins, f_sid, None), "value"):
                f_val = float(getattr(ins, f_sid).value)
            return (max(0.0002, m_val), max(0.0, f_val))

        if ng.name in NATIVE_BLENDER_COLLIDER_GROUP_NAMES:
            smap = _socket_id_map(ng)
            ins = getattr(mod.properties, "inputs", None)
            m_val = -1.0
            f_val = -1.0
            for m_key in ("Margin", "Collision Radius", "Thickness"):
                msid = smap.get(m_key)
                if ins is not None and msid and hasattr(getattr(ins, msid, None), "value"):
                    m_val = max(0.0002, float(getattr(ins, msid).value))
                    break
            fsid = smap.get("Friction")
            if ins is not None and fsid and hasattr(getattr(ins, fsid, None), "value"):
                f_val = max(0.0, float(getattr(ins, fsid).value))
            if m_val >= 0.0 or f_val >= 0.0:
                return (m_val, f_val)

        for node in ng.nodes:
            if node.bl_idname == "GeometryNodeGroup" and not node.mute:
                sub = getattr(node, "node_tree", None)
                if _is_gpu_collider_tree(sub):
                    en_sock = node.inputs.get("Enabled")
                    if en_sock is not None and not bool(en_sock.default_value):
                        continue
                    m_sock = node.inputs.get("Margin")
                    f_sock = node.inputs.get("Friction")
                    m_val = float(m_sock.default_value) if m_sock is not None else 0.008
                    f_val = float(f_sock.default_value) if f_sock is not None else 0.38
                    return (max(0.0002, m_val), max(0.0, f_val))

    cfg = getattr(obj, "gpuxpbd", None)
    if cfg is not None and cfg.role == "COLLIDER" and getattr(cfg, "use_collider_override", False):
        return (max(0.0002, float(cfg.collider_margin)), max(0.0, float(cfg.collider_friction)))

    return (-1.0, -1.0)


def find_native_blender_cloth_gn_modifier(obj: Optional[bpy.types.Object]) -> Optional[bpy.types.NodesModifier]:
    """Detects Blender 5.2/5.3's built-in CPU `Cloth Dynamics` Geometry Nodes modifier."""
    if obj is None or not _is_alive(obj) or obj.type != "MESH":
        return None
    for mod in obj.modifiers:
        if mod.type == "NODES" and getattr(mod, "node_group", None) is not None:
            if mod.node_group.name in NATIVE_BLENDER_CLOTH_GROUP_NAMES:
                return mod
    return None


def find_native_blender_hair_gn_modifier(obj: Optional[bpy.types.Object]) -> Optional[bpy.types.NodesModifier]:
    """Detects Blender 5.3's built-in CPU `Hair Dynamics` Geometry Nodes modifier on `CURVES`."""
    if obj is None or not _is_alive(obj) or obj.type != "CURVES":
        return None
    for mod in obj.modifiers:
        if mod.type == "NODES" and getattr(mod, "node_group", None) is not None:
            if mod.node_group.name in NATIVE_BLENDER_HAIR_GROUP_NAMES:
                return mod
    return None


_HAIR_SAMPLE_DEPTH = 0


@contextmanager
def suspend_gn_post_cloth_for_sample(
    binding: GnClothBinding, *, capture_bind_stations: bool = False,
) -> Iterator[None]:
    global _HAIR_SAMPLE_DEPTH
    hair = binding.obj.type == "CURVES"
    _HAIR_SAMPLE_DEPTH += int(hair)
    try:
        with _suspend_post_gn(binding, hair):
            previous_capture = binding.get_value(HAIR_CAPTURE_STATIONS, False) if capture_bind_stations else False
            if capture_bind_stations and not previous_capture:
                binding.set_value(HAIR_CAPTURE_STATIONS, True)
                binding.obj.update_tag()
            try:
                yield
            finally:
                if capture_bind_stations and not previous_capture and _is_alive(binding.obj):
                    binding.set_value(HAIR_CAPTURE_STATIONS, False)
    finally:
        _HAIR_SAMPLE_DEPTH -= int(hair)


@contextmanager
def _suspend_post_gn(binding: GnClothBinding, hair: bool) -> Iterator[None]:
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
        should_mute = idx > gn_idx or (not hair and (m.name == CACHE_MODIFIER_NAME or m.type in ("CLOTH", "COLLISION")))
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


def _hide_carrier(obj, col):
    obj["gpuxpbd_internal_carrier"] = True
    obj.matrix_world.identity()
    if obj.name not in col.objects:
        col.objects.link(obj)
    obj.hide_set(True)
    obj.hide_render = True
    obj.hide_select = True


def _update_hair_bind_reference(carrier, col, hair_stage, guide_binding, revision):
    ref = carrier.get(HAIR_REFERENCE_OBJECT)
    if hair_stage.target_bind_world is None:
        carrier.pop(HAIR_REFERENCE_OBJECT, None)
        if ref is not None and ref.users == len(ref.users_collection):
            mesh = ref.data
            bpy.data.objects.remove(ref, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        return None
    if (ref is None or ref.data.get("gpuxpbd_binding_revision") != revision
            or ATTR_RENDER_BIND_U not in ref.data.attributes):
        name = carrier.name + "_Bind"
        mesh = bpy.data.meshes.new(name)
        target = hair_stage.target
        mesh.vertices.add(len(target.point_ids))
        mesh.vertices.foreach_set("co", hair_stage.target_bind_world.ravel())
        mesh.attributes.new(ATTR_RENDER_BIND_U, "FLOAT", "POINT").data.foreach_set("value", guide_binding.render_bind_u)
        curves = np.repeat(np.arange(target.offsets.size - 1, dtype=np.int32), np.diff(target.offsets))
        for attr, values in (("_gpuxpbd_target_point", target.point_ids), ("_gpuxpbd_target_curve", curves)):
            mesh.attributes.new(attr, "INT", "POINT").data.foreach_set("value", values)
        if target.lineage is not None:
            mesh.attributes.new("_gpuxpbd_target_lineage", "INT", "POINT").data.foreach_set("value", target.lineage)
        mesh["gpuxpbd_binding_revision"] = revision
        mesh.update()
        if ref is None:
            ref = bpy.data.objects.new(name, mesh)
            carrier[HAIR_REFERENCE_OBJECT] = ref
        else:
            old = ref.data
            ref.data = mesh
            if old.users == 0:
                bpy.data.meshes.remove(old)
    _hide_carrier(ref, col)
    return ref


def ensure_gn_carrier_object(
    scene: bpy.types.Scene,
    cloth_obj: bpy.types.Object,
    rest_world_pos: np.ndarray,
    triangles: np.ndarray,
    binding: Optional[GnClothBinding] = None,
    guide_binding: Optional[HairGuideBinding] = None,
    hair_stage: Optional[HairStageContract] = None,
) -> bpy.types.Object:
    """Creates or updates the hidden world-space carrier Mesh feeding GPU Cloth / Hair Dynamics."""
    if binding is None:
        binding = find_hair_stage(cloth_obj) if cloth_obj.type == "CURVES" else find_gn_cloth_binding(cloth_obj)
    nv = int(rest_world_pos.shape[0])
    gb = guide_binding
    if gb is not None and (hair_stage is None or hair_stage.target_bind_world is None or binding is None):
        raise HairGuideTopologyError("A hair guide proxy requires a sampled Hair Dynamics stage and bind pose.")
    nt = gb.num_render_curves if gb is not None else (0 if cloth_obj.type == "CURVES" else int(triangles.shape[0]))
    signature = gb.signature if gb is not None else None
    revision = hair_stage.revision(gb) if hair_stage is not None else None
    carrier = binding.get_carrier_object() if binding is not None else get_curves_cache_carrier(cloth_obj)
    if carrier is not None and carrier.get(HAIR_CARRIER_OWNER, cloth_obj) != cloth_obj:
        carrier = None
    cname = f"{CARRIER_OBJ_PREFIX}{cloth_obj.name}"
    if carrier is None:
        existing = scene.objects.get(cname) or bpy.data.objects.get(cname)
        if (existing is not None and existing.type == "MESH" and is_internal_carrier(existing)
                and existing.get(HAIR_CARRIER_OWNER, cloth_obj) == cloth_obj):
            carrier = existing

    col = _ensure_carrier_collection(scene)

    if cloth_obj.type == "CURVES":
        if binding is not None:
            retire_hair_cache(binding, message=hair_stage_warning(cloth_obj, binding.modifier))
        # A removed/renamed boundary can leave the name-discovered carrier unattached.
        if carrier is not None:
            remove_mesh_cache_modifier(carrier, delete_file=False)

    need_rebuild = (
        carrier is None
        or not isinstance(carrier.data, bpy.types.Mesh)
        or len(carrier.data.vertices) != nv
        or len(carrier.data.polygons) != nt
        or carrier.data.get("gpuxpbd_guide_sig") != signature
        or carrier.data.get("gpuxpbd_binding_revision") != revision
        or (gb is not None and (ATTR_GUIDE_BIND_SPACE not in carrier.data.attributes
                               or ATTR_GUIDE_BIND_LOCAL not in carrier.data.attributes
                               or (not hair_stage.bind_local_is_world and ATTR_GUIDE_BIND_WORLD not in carrier.data.attributes)))
    )
    if need_rebuild:
        new_mesh = bpy.data.meshes.new(f"{cname}_mesh")
        new_mesh.vertices.add(nv)
        new_mesh.vertices.foreach_set("co", np.ascontiguousarray(rest_world_pos, dtype=np.float32).ravel())
        if nt > 0:
            # In proxy mode FACE rows store per-curve bindings, not simulated topology.
            loops = np.tile(np.arange(3, dtype=np.int32), nt) if gb is not None else np.ascontiguousarray(triangles, dtype=np.int32).ravel()
            new_mesh.loops.add(nt * 3)
            new_mesh.loops.foreach_set("vertex_index", loops)
            new_mesh.polygons.add(nt)
            new_mesh.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
            new_mesh.polygons.foreach_set("loop_total", np.full(nt, 3, dtype=np.int32))
        if gb is not None:
            attributes = (
                ("src_i0", "INT", "POINT", gb.src_i0), ("src_i1", "INT", "POINT", gb.src_i1),
                ("src_a", "FLOAT", "POINT", gb.src_alpha), ("ref_root", "INT", "POINT", gb.ref_root_vert),
                ("guide_k", "INT", "POINT", np.full(nv, gb.guide_points, dtype=np.int32)),
                ("render_points", "INT", "POINT", np.full(nv, gb.num_render_points, dtype=np.int32)),
                ("g0", "INT", "FACE", gb.curve_g0), ("g1", "INT", "FACE", gb.curve_g1),
                ("g2", "INT", "FACE", gb.curve_g2), ("w0", "FLOAT", "FACE", gb.curve_w0),
                ("w1", "FLOAT", "FACE", gb.curve_w1), ("w2", "FLOAT", "FACE", gb.curve_w2),
            )
            for name, data_type, domain, values in attributes:
                new_mesh.attributes.new(f"_gpuxpbd_{name}", data_type, domain).data.foreach_set("value", values)
            new_mesh.attributes.new(ATTR_GUIDE_BIND_LOCAL, "FLOAT_VECTOR", "POINT").data.foreach_set(
                "vector", gb.guide_base_local.ravel(),
            )
            if not hair_stage.bind_local_is_world:
                new_mesh.attributes.new(ATTR_GUIDE_BIND_WORLD, "FLOAT_VECTOR", "POINT").data.foreach_set(
                    "vector", gb.guide_rest_world.ravel(),
                )
            new_mesh.attributes.new(ATTR_GUIDE_BIND_SPACE, "INT", "POINT").data.foreach_set(
                "value", np.full(nv, 1 if hair_stage.bind_local_is_world else 2, dtype=np.int32),
            )
            new_mesh.attributes.new(ATTR_RENDER_HAS_BIND_U, "BOOLEAN", "POINT").data.foreach_set(
                "value", np.full(nv, gb.render_has_bind_u, dtype=bool),
            )
            if gb.guide_tie_groups is not None and np.any(gb.guide_tie_groups > 0):
                tied = gb.guide_tie_groups[gb.curve_g0 // gb.guide_points] > 0
                # Proxy faces share the render curve ordering, including the existing padding.
                values = np.zeros(len(new_mesh.polygons), dtype=bool)
                values[:len(tied)] = tied
                new_mesh.attributes.new("_gpuxpbd_tied_fiber", "BOOLEAN", "FACE").data.foreach_set("value", values)
            new_mesh["gpuxpbd_guide_sig"] = signature
            new_mesh["gpuxpbd_target_binding_fields"] = hair_stage.target_fields
            new_mesh["gpuxpbd_source_binding_fields"] = hair_stage.source_fields
        if hair_stage is not None:
            target, source = hair_stage.target, hair_stage.source
            attrs = [
                ("checked", "BOOLEAN", "POINT", np.ones(nv, dtype=bool)),
                ("external_source", "BOOLEAN", "POINT", np.full(nv, hair_stage.donor is not None, dtype=bool)),
                ("target_builtin_id", "BOOLEAN", "POINT", np.full(nv, target.id_attr == "id", dtype=bool)),
                ("target_has_lineage", "BOOLEAN", "POINT", np.full(nv, target.lineage is not None, dtype=bool)),
                ("target_curves", "INT", "POINT", np.full(nv, target.offsets.size - 1, dtype=np.int32)),
            ]
            if gb is None:
                attrs.extend((
                    ("target_point", "INT", "POINT", target.point_ids),
                    ("target_curve", "INT", "POINT", np.repeat(np.arange(target.offsets.size - 1, dtype=np.int32), np.diff(target.offsets))),
                ))
                if target.lineage is not None:
                    attrs.append(("target_lineage", "INT", "POINT", target.lineage))
            else:
                attrs.extend((
                    ("target_root", "INT", "FACE", target.point_ids[target.offsets[:-1]]),
                    ("target_count", "INT", "FACE", np.diff(target.offsets)),
                    ("source_builtin_id", "BOOLEAN", "POINT", np.full(nv, source.id_attr == "id", dtype=bool)),
                    ("source_i0", "INT", "POINT", source.point_ids[gb.src_i0]),
                    ("source_i1", "INT", "POINT", source.point_ids[gb.src_i1]),
                ))
                if target.lineage is not None:
                    attrs.append(("target_root_lineage", "INT", "FACE", target.lineage[target.offsets[:-1]]))
            for name, data_type, domain, values in attrs:
                new_mesh.attributes.new(f"_gpuxpbd_{name}", data_type, domain).data.foreach_set("value", values)
            new_mesh[HAIR_STAGE_KEY] = hair_stage.key
            new_mesh["gpuxpbd_binding_revision"] = revision
            new_mesh["gpuxpbd_target_topology"] = target.digest().hex()
            new_mesh["gpuxpbd_target_id_attr"] = target.id_attr
            new_mesh["gpuxpbd_source_topology"] = source.digest().hex()
            new_mesh["gpuxpbd_source_id_attr"] = source.id_attr
            new_mesh["gpuxpbd_target_data"] = cloth_obj.data
            new_mesh["gpuxpbd_source_data"] = (hair_stage.donor or cloth_obj).data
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
        if hair_stage is not None:
            me.vertices.foreach_set("co", np.ascontiguousarray(rest_world_pos, dtype=np.float32).ravel())
            me.update()
        if binding is not None and binding.needs_residual_error() and ATTR_STRETCH_RATIO not in me.attributes:
            attr = me.attributes.new(ATTR_STRETCH_RATIO, "FLOAT", "POINT")
            attr.data.foreach_set("value", np.ones(nv, dtype=np.float32))

    _hide_carrier(carrier, col)

    if binding is not None:
        binding.set_value("_Cache Carrier", carrier)
        if hair_stage is not None:
            carrier[HAIR_CARRIER_OWNER] = cloth_obj
            ref = _update_hair_bind_reference(carrier, col, hair_stage, gb, revision)
            binding.set_value(HAIR_BIND_REFERENCE, ref)
            binding.set_value(HAIR_BOUND_SOURCE, hair_stage.donor)
            cloth_obj.pop(HAIR_INVALIDATED, None)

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


_SUPPORTED_FIELD_TYPES = {
    "WIND": XPBD_FORCE_DIRECTIONAL,
    "FORCE": XPBD_FORCE_POINT,
    "VORTEX": XPBD_FORCE_VORTEX,
    "TURBULENCE": XPBD_FORCE_TURBULENCE,
    "HARMONIC": XPBD_FORCE_HARMONIC,
}


def _is_uniform_wind_field(fld) -> bool:
    if getattr(fld, "type", "") != "WIND":
        return False
    has_falloff = float(getattr(fld, "falloff_power", 0.0)) > 1e-6 or bool(getattr(fld, "use_max_distance", False))
    has_noise = float(getattr(fld, "noise", 0.0)) > 1e-6
    return not (has_falloff or has_noise)


def extract_world_force_fields(
    scene: bpy.types.Scene,
    garment_objs: Sequence[bpy.types.Object],
    gn_bindings: Sequence[Optional[GnClothBinding]],
    depsgraph: Optional[bpy.types.Depsgraph],
    current_frame: float,
    fps: float,
    resolved_settings: Optional[Sequence["GnClothResolvedSettings"]] = None,
) -> List[XpbdForceField]:
    """Collects Blender Force Field effectors as v1.0 `XpbdForceField` descriptors."""
    ptr_to_obj: Dict[int, bpy.types.Object] = {}
    scene_objs: Optional[List[bpy.types.Object]] = None

    for g, b in zip(garment_objs, gn_bindings):
        ecol: Optional[bpy.types.Collection] = None
        is_gn_ecol = False

        if b is not None:
            cand_col = b.get_value("Effectors Collection", None)
            if cand_col is not None and _is_alive(cand_col):
                ecol = cand_col
                is_gn_ecol = True

        if ecol is None:
            cfg = getattr(g, "gpuxpbd", None)
            if cfg is not None:
                eff_c = getattr(cfg, "effector_collection", None)
                if eff_c is not None and _is_alive(eff_c):
                    ecol = eff_c

        if ecol is not None:
            g_sources: Sequence[bpy.types.Object] = list(ecol.all_objects)
        else:
            if scene_objs is None:
                scene_objs = list(scene.objects)
            g_sources = scene_objs

        for eo in g_sources:
            if eo is None or not _is_alive(eo) or eo.hide_get() or is_internal_carrier(eo):
                continue
            fld = getattr(eo, "field", None)
            if fld is None:
                continue
            if is_gn_ecol and _is_uniform_wind_field(fld):
                continue
            ftype = str(getattr(fld, "type", "NONE"))
            if ftype not in _SUPPORTED_FIELD_TYPES:
                continue
            if abs(float(getattr(fld, "strength", 0.0))) <= 1e-7:
                continue
            ptr_to_obj[eo.as_pointer()] = eo

    cand_objs = list(ptr_to_obj.values())
    cand_objs.sort(key=lambda o: (o.name, o.as_pointer()))

    time_sec = float(current_frame) / max(1.0, float(fps))
    out: List[XpbdForceField] = []
    include_hair = any(b is not None and b.is_hair for b in gn_bindings)

    for eo in cand_objs:
        ev_eo = eo.evaluated_get(depsgraph) if depsgraph is not None else eo
        fld = getattr(ev_eo, "field", None) or getattr(eo, "field", None)
        if fld is None:
            continue
        ftype = str(getattr(fld, "type", "NONE"))
        kind = _SUPPORTED_FIELD_TYPES.get(ftype, 0)
        if kind <= 0:
            continue

        mw = np.asarray(ev_eo.matrix_world, dtype=np.float32)
        pos = mw[:3, 3]
        z_ax = mw[:3, 2]
        zn = float(np.linalg.norm(z_ax))
        d = (z_ax / zn) if zn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        strength = float(getattr(fld, "strength", 0.0))

        item = XpbdForceField()
        item.struct_size = C.sizeof(XpbdForceField)
        item.type = int(kind)
        item.flags = XPBD_FORCE_MASK_ALL
        item.position[:] = (float(pos[0]), float(pos[1]), float(pos[2]))
        item.radius = max(0.0, float(getattr(fld, "distance_max", 0.0))) if bool(getattr(fld, "use_max_distance", False)) else 0.0
        item.frequency = max(0.02, float(getattr(fld, "size", 0.35) or 0.35))
        seed = int(getattr(fld, "seed", 0))
        item.phase = float(seed) * 1.618034 + time_sec * 0.85

        if ftype == "WIND":
            speed = min(15.0, abs(strength))
            sign = 1.0 if strength >= 0.0 else -1.0
            item.direction[:] = (float(d[0] * speed * sign), float(d[1] * speed * sign), float(d[2] * speed * sign))
            item.strength = 0.0025
            append_wind_field(out, item, include_hair=include_hair)
        else:
            item.direction[:] = (float(d[0]), float(d[1]), float(d[2]))
            item.strength = strength * 0.02
            out.append(item)

    if resolved_settings:
        for rs in resolved_settings:
            if rs.enable_wind:
                wx, wy, wz = rs.wind_vel
                if wx * wx + wy * wy + wz * wz > 1e-8:
                    item = XpbdForceField()
                    item.struct_size = C.sizeof(XpbdForceField)
                    item.type = XPBD_FORCE_DIRECTIONAL
                    item.flags = XPBD_FORCE_MASK_ALL
                    item.position[:] = (0.0, 0.0, 0.0)
                    item.direction[:] = (float(wx), float(wy), float(wz))
                    item.strength = max(0.001, float(rs.air_drag) * 0.01)
                    item.radius = 0.0
                    item.frequency = 1.0
                    item.phase = time_sec
                    append_wind_field(out, item, include_hair=include_hair, hair_specific_drag=float(rs.air_drag))
                    break
    return out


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
    sor_omega: float = 1.05
    self_collision_interval: int = 1
    sew_compliance: float = 1e-5
    sew_rest_scale: float = 0.0
    pin_compliance: float = 1e-5
    enable_tether: bool = True
    tether_max_scale: float = 1.06
    tether_stiffness: float = 0.85
    constraint_damping: float = 0.0
    enable_pressure: bool = False
    pressure: float = 0.0
    volume_scale: float = 1.0
    volume_compliance: float = 1e-4
    air_lift: float = 0.10
    enable_body_collision: bool = True
    is_hair: bool = False
    hair_root_stiffness: float = 0.72
    hair_root_pin_points: int = 1
    hair_shape_retention: float = 0.06
    hair_tip_taper: float = 0.60
    hair_deform_on_surface: bool = True
    hair_use_guide_proxy: bool = True
    hair_max_guide_curves: int = DEFAULT_MAX_GUIDES
    hair_guide_points: int = DEFAULT_GUIDE_POINTS
    hair_guide_spine_smoothing: float = 0.0
    stretch_comp_mult: Optional[np.ndarray] = None
    bend_comp_mult: Optional[np.ndarray] = None
    friction_mult: Optional[np.ndarray] = None
    thickness_mult: Optional[np.ndarray] = None
    mass_mult: Optional[np.ndarray] = None
    shrink_mult: Optional[np.ndarray] = None


def resolve_gn_cloth_settings(
    binding: GnClothBinding,
    field_stretch: Optional[np.ndarray] = None,
    field_bend: Optional[np.ndarray] = None,
    field_friction: Optional[np.ndarray] = None,
    field_radius: Optional[np.ndarray] = None,
    field_mass: Optional[np.ndarray] = None,
    field_shrink: Optional[np.ndarray] = None,
) -> GnClothResolvedSettings:
    """Reads all scalar & Field sockets (plus uniform Wind effectors) from a `GnClothBinding`."""
    is_hair = binding.is_hair
    h_proxy, h_max_guides, h_guide_points, h_smoothing = (
        binding.hair_guide_options() if is_hair else (True, DEFAULT_MAX_GUIDES, DEFAULT_GUIDE_POINTS, 0.0)
    )
    substeps = max(1, int(binding.get_value("Substeps", 12 if is_hair else 16)))
    iters = max(1, int(binding.get_value("Constraint Steps", 3)))
    sor_omega = float(np.clip(float(binding.get_value("SOR Relaxation", 1.05)), 0.5, 1.35))
    sc_stride = max(1, int(binding.get_value("Self-Coll Stride", 1)))
    live_tl = bool(binding.get_value("Live Timeline", True))
    rt_adapt = bool(binding.get_value("Realtime Adaptive", False))

    if is_hair:
        weld = False
        sew = False
        sew_comp = 1e-5
        sew_gap = 0.0
        pin_comp = 0.05
        use_teth = True
        teth_max = 1.03
        teth_stiff = 0.90
        use_press = False
        press_val = 0.0
        vol_scale = 1.0
        vol_comp = 1e-4
        body_coll_on = bool(binding.get_value("Surface Collision", True))
        h_root_stiff = float(np.clip(float(binding.get_value("Root Stiffness", 0.72)), 0.0, 1.0))
        h_root_pins = max(1, int(binding.get_value("Pinned Root Points", 1)))
        h_shape_ret = float(np.clip(float(binding.get_value("Shape Retention", 0.06)), 0.0, 1.0))
        h_tip_taper = float(np.clip(float(binding.get_value("Tip Taper", 0.60)), 0.0, 0.95))
        h_deform_surf = bool(binding.get_value("Deform on Surface", True))
    else:
        weld = bool(binding.get_value("Weld UV Seams", True))
        sew = bool(binding.get_value("Sewing Springs", True))
        sew_comp = max(0.0, float(binding.get_value("Sewing Compliance", 1e-5)))
        sew_gap = float(np.clip(float(binding.get_value("Seam Gap Scale", 0.0)), 0.0, 1.0))
        pin_comp = max(0.0, float(binding.get_value("Soft Pin Compliance", 1e-5)))
        use_teth = bool(binding.get_value("LRA Tethers", True))
        teth_max = max(1.0, float(binding.get_value("Max Geodesic Stretch", 1.06)))
        teth_stiff = float(np.clip(float(binding.get_value("Tether Stiffness", 0.85)), 0.0, 1.0))
        use_press = bool(binding.get_value("Pressure", False))
        press_val = float(binding.get_value("Pressure Strength", 0.0))
        vol_scale = max(0.1, float(binding.get_value("Target Volume Scale", 1.0)))
        vol_comp = max(0.0, float(binding.get_value("Volume Compliance", 1e-4)))
        body_coll_on = True
        h_root_stiff = 0.72
        h_root_pins = 1
        h_shape_ret = 0.06
        h_tip_taper = 0.60
        h_deform_surf = True

    damping = max(0.0, float(binding.get_value("Linear Damping", 1.35 if is_hair else 1.4)))
    cdamping = max(0.0, float(binding.get_value("Constraint Damping", 0.15 if is_hair else 0.0)))

    use_grav = bool(binding.get_value("Gravity", True))
    gvec_raw = binding.get_value("Gravity Vector", (0.0, 0.0, -9.81))
    gvec = (float(gvec_raw[0]), float(gvec_raw[1]), float(gvec_raw[2]))

    use_wind = bool(binding.get_value("Wind", False))
    wvec_raw = binding.get_value("Wind Velocity", (2.5, 0.5, 0.2))
    wx, wy, wz = float(wvec_raw[0]), float(wvec_raw[1]), float(wvec_raw[2])
    air_drag = max(0.0, float(binding.get_value("Air Drag", 0.60 if is_hair else 0.45)))
    air_lift = max(0.0, float(binding.get_value("Air Lift", 0.14 if is_hair else 0.10)))

    self_coll = bool(binding.get_value("Self Collision", True))
    body_obj = binding.get_value("Body Collider", None)
    eff_col = binding.get_value("Effectors Collection", None)
    margin = max(0.0002, float(binding.get_value("Body Margin", 0.004 if is_hair else 0.008)))
    use_ground = bool(binding.get_value("Ground Plane", False))
    ground_z = float(binding.get_value("Ground Z", 0.0))

    # Accumulate uniform WIND Force Field effectors (no spatial falloff/noise) into wind_vel
    if eff_col is not None and _is_alive(eff_col):
        ext_wx, ext_wy, ext_wz = 0.0, 0.0, 0.0
        found_wind_effector = False
        for eo in eff_col.all_objects:
            fld = getattr(eo, "field", None)
            if fld is not None and not eo.hide_get() and _is_uniform_wind_field(fld):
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
        s_base = float(stretchiness_to_compliance(float(binding.get_value("Stretchiness", 0.01 if is_hair else 0.02))))
        s_mult = None

    if field_bend is not None and field_bend.size > 0:
        b_arr = bendiness_to_compliance(field_bend)
        assert isinstance(b_arr, np.ndarray)
        b_base, b_mult = split_field_to_base_and_mult(b_arr, 1e-5)
    else:
        b_base = float(bendiness_to_compliance(float(binding.get_value("Bendiness", 0.35 if is_hair else 0.28))))
        b_mult = None

    if field_friction is not None and field_friction.size > 0:
        f_arr = np.maximum(field_friction, 0.0).astype(np.float32)
        f_base, f_mult = split_field_to_base_and_mult(f_arr, 1e-4)
    else:
        f_base = max(0.0, float(binding.get_value("Friction", 0.20 if is_hair else 0.38)))
        f_mult = None

    rad_floor = 0.0002 if is_hair else 0.0003
    if field_radius is not None and field_radius.size > 0:
        r_arr = np.maximum(field_radius, rad_floor).astype(np.float32)
        r_base, r_mult = split_field_to_base_and_mult(r_arr, rad_floor)
    else:
        r_base = max(rad_floor, float(binding.get_value("Collision Radius", 0.0018 if is_hair else 0.0035)))
        r_mult = None

    if field_mass is not None and field_mass.size > 0:
        m_arr = np.clip(field_mass, 0.005, 50.0).astype(np.float32)
        mass_base, mass_mult = split_field_to_base_and_mult(m_arr, 0.01)
        mass_base = max(0.01, mass_base)
    else:
        mass_base = max(0.01, float(binding.get_value("Mass", 0.16 if is_hair else 0.18)))
        mass_mult = None

    if field_shrink is not None and field_shrink.size > 0:
        sh_arr = np.clip(field_shrink, 0.1, 2.5).astype(np.float32)
        sh_min, sh_max = float(np.min(sh_arr)), float(np.max(sh_arr))
        if abs(sh_max - sh_min) <= 1e-5:
            shrink_base = float(np.clip(sh_arr[0], 0.25, 2.0))
            shrink_mult = None
        else:
            shrink_base = 1.0
            shrink_mult = np.ascontiguousarray(sh_arr, dtype=np.float32)
    else:
        shrink_base = float(np.clip(float(binding.get_value("Shrink", 1.0)), 0.25, 2.0))
        shrink_mult = None

    return GnClothResolvedSettings(
        substeps=substeps,
        constraint_iters=iters,
        live_timeline=live_tl,
        weld_uv_seams=weld,
        enable_sewing=sew,
        fabric_density=mass_base,
        stretch_compliance=s_base,
        bend_compliance=b_base,
        friction=f_base,
        cloth_thickness=r_base,
        shrink_factor=shrink_base,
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
        sor_omega=sor_omega,
        self_collision_interval=sc_stride,
        sew_compliance=sew_comp,
        sew_rest_scale=sew_gap,
        pin_compliance=pin_comp,
        enable_tether=use_teth,
        tether_max_scale=teth_max,
        tether_stiffness=teth_stiff,
        constraint_damping=cdamping,
        enable_pressure=use_press,
        pressure=press_val,
        volume_scale=vol_scale,
        volume_compliance=vol_comp,
        air_lift=air_lift,
        enable_body_collision=body_coll_on,
        is_hair=is_hair,
        hair_root_stiffness=h_root_stiff,
        hair_root_pin_points=h_root_pins,
        hair_shape_retention=h_shape_ret,
        hair_tip_taper=h_tip_taper,
        hair_deform_on_surface=h_deform_surf,
        hair_use_guide_proxy=h_proxy,
        hair_max_guide_curves=h_max_guides,
        hair_guide_points=h_guide_points,
        hair_guide_spine_smoothing=h_smoothing,
        stretch_comp_mult=s_mult,
        bend_comp_mult=b_mult,
        friction_mult=f_mult,
        thickness_mult=r_mult,
        mass_mult=mass_mult,
        shrink_mult=shrink_mult,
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
    world: XpbdWorldClient
    entity_ids: List[int]
    collider_entity_id: Optional[int]
    garment_objs: List[bpy.types.Object]
    carriers: List[bpy.types.Object]
    slices: List[Tuple[int, int]]
    pin_weights: List[np.ndarray]
    rest_comb: np.ndarray
    pin_buf: np.ndarray
    base_locals: List[np.ndarray]
    guide_bindings: List[Optional[HairGuideBinding]]
    hair_stages: List[Optional[HairStageContract]]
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
        if self.world is not None:
            self.world.close()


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


def _saved_hair_stage_matches(binding, donor, mesh):
    saved_key = mesh[HAIR_STAGE_KEY]
    if saved_key == hair_stage_key(binding, donor):
        return True
    # Schema 10 recorded its tree schema in the stage key. Recreate that exact key
    # on migration so existing PC2 caches keep both their station and frame conventions.
    try:
        saved_schema = json.loads(saved_key)[3]
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise HairGuideTopologyError("Hair Dynamics carrier has an invalid saved stage key. Reset or rebake the groom.") from exc
    return (isinstance(saved_schema, int) and 7 <= saved_schema <= 10
            and binding.hair_guide_options()[-1] == 0.0
            and saved_key == hair_stage_key(binding, donor, schema=saved_schema))


def _has_point_attribute(mesh, name, data_type):
    attr = mesh.attributes.get(name)
    return attr is not None and attr.domain == "POINT" and attr.data_type == data_type


def _verify_cached_hair(scene, depsgraph, *, frame_sample=False):
    if _HAIR_SAMPLE_DEPTH or depsgraph.mode != "VIEWPORT":
        return
    updated = {u.id.original for u in depsgraph.updates} if not frame_sample else set()

    def check_topology(owner, curves, mesh, kind):
        topo = _read_hair_topology(curves, owner.name, id_attr=mesh[f"gpuxpbd_{kind}_id_attr"])
        if topo.digest().hex() != mesh[f"gpuxpbd_{kind}_topology"]:
            raise HairGuideTopologyError(f"'{owner.name}': hair curve order or topology changed; reset or rebake the groom.")
        fields = mesh.get(f"gpuxpbd_{kind}_binding_fields")
        if fields is not None and fields != hair_binding_fields_digest(curves, owner.name):
            raise HairGuideTopologyError(f"'{owner.name}': hair bind stations or guide labels changed; reset or rebake the groom.")

    for obj in scene.objects:
        if obj.type != "CURVES" or not obj.is_editable:
            continue
        binding = find_hair_stage(obj, include_disabled=True)
        if binding is None:
            car = scene.objects.get(f"{CARRIER_OBJ_PREFIX}{obj.name}")
            if car is not None and car.get(HAIR_CARRIER_OWNER) == obj and CACHE_MODIFIER_NAME in car.modifiers:
                invalidate_hair_binding(obj, None, "Hair Dynamics boundary removed; reset or rebake the groom.")
                remove_mesh_cache_modifier(car, delete_file=False)
            continue
        car = binding.get_carrier_object()
        if car is None:
            continue
        baked = binding.has_baked_pc2_modifier()
        if not (baked or binding.get_value("_Cache Active", False)):
            continue
        if HAIR_STAGE_KEY not in car.data:
            # Schema 7-9 playback has no ordered ID table or smoothing setting.
            if binding.hair_guide_options()[-1] != 0.0:
                invalidate_hair_binding(obj, binding, HAIR_BINDING_WARNING)
            continue
        try:
            donor = validate_hair_source(binding)
            mesh = car.data
            ref = binding.get_value(HAIR_BIND_REFERENCE)
            if (car[HAIR_CARRIER_OWNER] != obj or donor != binding.get_value(HAIR_BOUND_SOURCE)
                    or not _saved_hair_stage_matches(binding, donor, mesh)
                    or mesh["gpuxpbd_target_data"] != obj.data or mesh["gpuxpbd_source_data"] != (donor or obj).data):
                raise HairGuideTopologyError(f"'{obj.name}': hair stage or guide source changed; reset or rebake the groom.")
            frozen = mesh.get("gpuxpbd_target_binding_fields") is not None
            if frozen:
                required = ((ATTR_GUIDE_BIND_SPACE, "INT"), (ATTR_GUIDE_BIND_LOCAL, "FLOAT_VECTOR"),
                            (ATTR_RENDER_HAS_BIND_U, "BOOLEAN"))
                if any(not _has_point_attribute(mesh, name, kind) for name, kind in required) or not len(mesh.vertices):
                    raise HairGuideTopologyError(HAIR_BINDING_WARNING)
                space = mesh.attributes[ATTR_GUIDE_BIND_SPACE].data[0].value
                if ((space == 1 and donor is not None) or space not in (1, 2)
                        or (space == 2 and not _has_point_attribute(mesh, ATTR_GUIDE_BIND_WORLD, "FLOAT_VECTOR"))):
                    raise HairGuideTopologyError(HAIR_BINDING_WARNING)
            if donor is not None or frozen:
                if (ref is None or ref != car.get(HAIR_REFERENCE_OBJECT)
                        or ref.data.get("gpuxpbd_binding_revision") != mesh["gpuxpbd_binding_revision"]):
                    raise HairGuideTopologyError(f"'{obj.name}': hair binding reference changed; rebake the groom.")
                if frozen and not _has_point_attribute(ref.data, ATTR_RENDER_BIND_U, "FLOAT"):
                    raise HairGuideTopologyError(HAIR_BINDING_WARNING)
            if any(w.message == HAIR_BINDING_WARNING for w in binding.modifier.node_warnings):
                raise HairGuideTopologyError(HAIR_BINDING_WARNING)
            if not baked:
                continue  # The running solver verifies exact ordered IDs before its next upload.
            if donor is not None and (frame_sample or donor in updated or donor.data in updated):
                check_topology(donor, evaluated_hair_source(donor, depsgraph).data, mesh, "source")
            suffix = list(obj.modifiers)[list(obj.modifiers).index(binding.modifier) + 1:]
            if not any(m.show_viewport for m in suffix) and binding.is_top_level_modifier:
                if frame_sample or obj in updated or obj.data in updated:
                    check_topology(obj, obj.evaluated_get(depsgraph).data, mesh, "target")
            elif frame_sample and "gpuxpbd_guide_sig" in mesh:
                # The render suffix can replace IDs. Only read the actual proxy input here.
                # Direct carriers already compare every POINT ID and curve index in GN.
                with suspend_gn_post_cloth_for_sample(binding):
                    dg = bpy.context.evaluated_depsgraph_get()
                    check_topology(obj, obj.evaluated_get(dg).data, mesh, "target")
        except HairGuideTopologyError as exc:
            invalidate_hair_binding(obj, binding, str(exc))


@persistent
def _on_hair_depsgraph_update(scene, depsgraph):
    if not _IN_TIMELINE_HANDLER:
        _verify_cached_hair(scene, depsgraph)


def _discover_live_gn_garments(scene: bpy.types.Scene) -> List[Tuple[bpy.types.Object, GnClothBinding]]:
    items: List[Tuple[bpy.types.Object, GnClothBinding]] = []
    for ob in scene.objects:
        if ob is None or ob.type not in ("MESH", "CURVES") or ob.hide_get() or is_internal_carrier(ob):
            continue
        b = find_gn_cloth_binding(ob)
        if b is None:
            continue
        if b.is_hair and ob.get(HAIR_INVALIDATED):
            continue
        if not bool(b.get_value("Live Timeline", True)):
            continue
        if b.has_baked_pc2_modifier():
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

    cloth_datas = []
    for g, b in pairs:
        try:
            cloth_datas.append(extract_cloth_topology(g, depsgraph))
        except ValueError as exc:
            if not b.is_hair:
                raise
            invalidate_hair_binding(g, b, str(exc))
            raise HairGuideTopologyError(str(exc)) from exc
    resolved = [
        resolve_gn_cloth_settings(
            b,
            field_stretch=cd.gn_raw_stretch,
            field_bend=cd.gn_raw_bend,
            field_friction=cd.gn_raw_friction,
            field_radius=cd.gn_raw_radius,
            field_mass=cd.gn_raw_mass,
            field_shrink=cd.gn_raw_shrink,
        )
        for b, cd in zip(bindings, cloth_datas)
    ]

    garment_ptrs = {g.as_pointer() for g in garments}
    coll_seen = set()
    coll_objs: List[bpy.types.Object] = []
    for g, rs in zip(garments, resolved):
        if rs.enable_body_collision:
            for co in gather_collider_objects(scene, g):
                if co.as_pointer() not in garment_ptrs and co.as_pointer() not in coll_seen:
                    coll_seen.add(co.as_pointer())
                    coll_objs.append(co)
    coll_objs.sort(key=lambda o: (o.name, o.as_pointer()))
    cset = build_collider_set(coll_objs, depsgraph)

    rest_chunks: List[np.ndarray] = []
    slices: List[Tuple[int, int]] = []
    carriers: List[bpy.types.Object] = []
    last_cloth_mws: List[Optional[np.ndarray]] = []
    pin_weights_list: List[np.ndarray] = []

    v_off = 0
    for gi, (g, b, cd, rs) in enumerate(zip(garments, bindings, cloth_datas, resolved)):
        nv = cd.rest_world_pos.shape[0]
        rest_chunks.append(cd.rest_world_pos)
        pin_weights_list.append(np.ascontiguousarray(cd.pin_weights, dtype=np.float32))
        slices.append((v_off, v_off + nv))
        v_off += nv

        car = ensure_gn_carrier_object(
            scene, g, cd.rest_world_pos, cd.triangles, binding=b,
            guide_binding=cd.guide_binding, hair_stage=cd.hair_stage,
        )
        if cd.hair_stage is None:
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

    fps = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
    dt = 1.0 / max(1.0, fps)
    wcfg = getattr(scene, "xpbd_world", None)
    backend_pref = getattr(wcfg, "backend", None) or getattr(scene.gpuxpbd, "compute_backend", "AUTO")
    gravity = resolved[0].gravity if resolved[0].enable_gravity else (0.0, 0.0, 0.0)

    world = XpbdWorldClient(
        backend=backend_pref,
        gravity=gravity,
        fixed_dt=dt,
        initial_particle_capacity=max(256, int(v_off)),
        initial_rigid_capacity=8,
        initial_constraint_capacity=max(1024, int(v_off) * 8),
    )

    entity_ids: List[int] = []
    for gi, (g, b, cd, rs) in enumerate(zip(garments, bindings, cloth_datas, resolved)):
        nv = cd.rest_world_pos.shape[0]
        if b.is_hair:
            hflags = XPBD_HAIR_FLAG_COMPLIANT_PINS
            if rs.enable_self_collision:
                hflags |= XPBD_HAIR_FLAG_ENABLE_SELF_COLLISION
            if rs.enable_body_collision:
                hflags |= XPBD_HAIR_FLAG_ENABLE_BODY_COLLISION
            if rs.enable_ground:
                hflags |= XPBD_HAIR_FLAG_ENABLE_GROUND
            if rs.enable_tether:
                hflags |= XPBD_HAIR_FLAG_ENABLE_TETHER
            if cd.guide_binding is not None:
                gp_n = int(cd.guide_binding.guide_points)
                soff = np.arange(0, nv + gp_n, gp_n, dtype=np.uint32)
                eid = world.add_hair(
                    positions_xyz=cd.rest_world_pos,
                    strand_offsets=soff,
                    pin_weights=cd.pin_weights,
                    flags=hflags,
                    material_id=100 + gi,
                    root_stiffness=float(rs.hair_root_stiffness),
                    shape_retention=float(rs.hair_shape_retention),
                    tip_taper=float(rs.hair_tip_taper),
                    self_collision_radius=float(rs.cloth_thickness),
                    friction=float(rs.friction),
                    thickness=float(rs.cloth_thickness),
                    linear_damping=float(rs.damping),
                    constraint_damping=float(rs.constraint_damping),
                    tether_max_scale=float(rs.tether_max_scale),
                    tether_stiffness=float(rs.tether_stiffness),
                    air_drag=float(rs.air_drag) if rs.enable_wind else 0.0,
                    air_lift=float(rs.air_lift) if rs.enable_wind else 0.0,
                )
            else:
                segs = np.ascontiguousarray(cd.triangles[:, :2], dtype=np.uint32) if cd.triangles.size > 0 else None
                eid = world.add_hair(
                    positions_xyz=cd.rest_world_pos,
                    segment_indices=segs,
                    pin_weights=cd.pin_weights,
                    flags=hflags,
                    material_id=100 + gi,
                    root_stiffness=float(rs.hair_root_stiffness),
                    shape_retention=float(rs.hair_shape_retention),
                    tip_taper=float(rs.hair_tip_taper),
                    self_collision_radius=float(rs.cloth_thickness),
                    friction=float(rs.friction),
                    thickness=float(rs.cloth_thickness),
                    linear_damping=float(rs.damping),
                    constraint_damping=float(rs.constraint_damping),
                    tether_max_scale=float(rs.tether_max_scale),
                    tether_stiffness=float(rs.tether_stiffness),
                    air_drag=float(rs.air_drag) if rs.enable_wind else 0.0,
                    air_lift=float(rs.air_lift) if rs.enable_wind else 0.0,
                )
        else:
            cflags = XPBD_CLOTH_FLAG_HARD_PINS
            if rs.enable_self_collision:
                cflags |= XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION
            if rs.enable_body_collision:
                cflags |= XPBD_CLOTH_FLAG_ENABLE_BODY_COLLISION
            if rs.enable_ground:
                cflags |= XPBD_CLOTH_FLAG_ENABLE_GROUND
            if rs.enable_pressure:
                cflags |= XPBD_CLOTH_FLAG_ENABLE_PRESSURE
            if rs.enable_tether:
                cflags |= XPBD_CLOTH_FLAG_ENABLE_TETHER
            eid = world.add_cloth(
                positions_xyz=cd.rest_world_pos,
                triangles=cd.triangles,
                sewing_edges=cd.sewing_edges if (rs.enable_sewing and cd.sewing_edges.size > 0) else None,
                pin_weights=cd.pin_weights,
                stretch_weights=cd.stretch_comp_mult,
                bend_weights=cd.bend_comp_mult,
                friction_weights=cd.friction_mult,
                thickness_weights=cd.thickness_mult,
                mass_weights=cd.mass_mult,
                shrink_weights=cd.shrink_mult,
                flags=cflags,
                material_id=gi,
                weld_tolerance=0.0002 if rs.weld_uv_seams else 0.0,
                stretch_compliance=float(rs.stretch_compliance),
                bend_compliance=float(rs.bend_compliance),
                sew_compliance=float(rs.sew_compliance),
                pin_compliance=float(rs.pin_compliance),
                constraint_damping=float(rs.constraint_damping),
                thickness=float(rs.cloth_thickness),
                friction=float(rs.friction),
                tether_max_scale=float(rs.tether_max_scale),
                tether_stiffness=float(rs.tether_stiffness),
                volume_compliance=float(rs.volume_compliance) if rs.enable_pressure else -1.0,
                volume_scale=float(rs.volume_scale),
                pressure=float(rs.pressure) if rs.enable_pressure else 0.0,
                air_drag=float(rs.air_drag) if rs.enable_wind else 0.0,
                air_lift=float(rs.air_lift) if rs.enable_wind else 0.0,
            )
        entity_ids.append(eid)

    coll_eid: Optional[int] = None
    if cset.world_verts.size > 0 and cset.triangles.size > 0:
        avg_margin = float(np.mean([r.collision_margin for r in resolved]))
        avg_fric = float(np.mean([r.friction for r in resolved]))
        coll_eid = world.add_collider(
            vertices_xyz=cset.world_verts,
            triangles=cset.triangles.astype(np.uint32),
            flags=XPBD_COLLIDER_FLAG_RIGID,
            margin=avg_margin,
            friction=avg_fric,
        )

    eff_list = extract_world_force_fields(scene, garments, bindings, depsgraph, cur_frame, fps, resolved)
    world.set_force_fields(eff_list)

    for (r0, r1), g in zip(slices, garments):
        g.gpuxpbd.stat_sim_verts = r1 - r0
        g.gpuxpbd.stat_constraints = 0
        g.gpuxpbd.stat_colors = 0

    max_v = max(
        max((cd.sample_point_count for cd in cloth_datas if cd.has_pre_deformers), default=0),
        max(cset.vert_counts, default=0),
    )

    return _GnTimelineRuntime(
        scene_ptr=scene.as_pointer(),
        garment_ptrs=tuple(g.as_pointer() for g in garments),
        vert_counts=tuple(cd.base_local_pos.shape[0] for cd in cloth_datas),
        coll_ptrs=tuple(o.as_pointer() for o in cset.objects),
        world=world,
        entity_ids=entity_ids,
        collider_entity_id=coll_eid,
        garment_objs=garments,
        carriers=carriers,
        slices=slices,
        pin_weights=pin_weights_list,
        rest_comb=comb_rest,
        pin_buf=comb_rest.copy(),
        base_locals=[cd.base_local_pos for cd in cloth_datas],
        guide_bindings=[cd.guide_binding for cd in cloth_datas],
        hair_stages=[cd.hair_stage for cd in cloth_datas],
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


def _resolve_live_gn_step_budget(
    rt: _GnTimelineRuntime,
    scene: bpy.types.Scene,
    bindings: List[GnClothBinding],
) -> Tuple[int, int, int, bool, List[GnClothResolvedSettings]]:
    """Resolves live substep/iteration budget with optional adaptive frame scaling."""
    rs_list = [resolve_gn_cloth_settings(b) for b in bindings]
    scfg = getattr(scene, "gpuxpbd", None)
    adaptive_on = bool(getattr(scfg, "adaptive_realtime", False)) or any(r.realtime_adaptive for r in rs_list)
    base_sub = max(r.substeps for r in rs_list)
    base_it = max(r.constraint_iters for r in rs_list)
    base_sc = min(r.self_collision_interval for r in rs_list)
    eff_sub, eff_it, eff_sc = rt.adaptive_ctrl.resolve(base_sub, base_it, base_sc, adaptive_on)
    return eff_sub, eff_it, eff_sc, adaptive_on, rs_list


@persistent
def on_gn_frame_change_post(scene: bpy.types.Scene, _depsgraph=None) -> None:
    """Drives real-time GPU simulation automatically when playing the timeline (`Spacebar`)."""
    global _TIMELINE_RUNTIME, _IN_TIMELINE_HANDLER
    if _IN_TIMELINE_HANDLER or _HAIR_SAMPLE_DEPTH or has_active_world_sessions() or not _is_alive(scene):
        return
    scfg = getattr(scene, "gpuxpbd", None)
    if scfg is None or scfg.bake_running or scfg.live_running:
        return

    if _depsgraph is not None:
        _verify_cached_hair(scene, _depsgraph, frame_sample=True)
    pairs = _discover_live_gn_garments(scene)
    if not pairs:
        if _TIMELINE_RUNTIME is not None:
            close_gn_timeline_session()
        return

    _IN_TIMELINE_HANDLER = True
    from .core.extractor import (
        ColliderSet,
        HairGuideTopologyError,
        sample_cloth_skinned_world_positions_ex,
        update_collider_world_verts_ex,
    )

    try:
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
            and all(
                not b.is_hair or (
                    b.hair_guide_options() == (rs.hair_use_guide_proxy, rs.hair_max_guide_curves, rs.hair_guide_points,
                                               rs.hair_guide_spine_smoothing)
                    and bool(b.get_value("Deform on Surface", True)) == rs.hair_deform_on_surface
                )
                for b, rs in zip(bindings, rt.initial_resolved)
            )
        )

        # At or before start frame: initialize or cleanly rebuild rest-pose GPU world
        if cur_frame <= f_start or not rt_valid:
            close_gn_timeline_session()
            _TIMELINE_RUNTIME = _build_timeline_runtime(scene, pairs, cur_frame)
            return

        assert rt is not None
        if cur_frame == rt.last_frame:
            return
        if cur_frame < rt.last_frame:
            return

        steps_to_run = min(4, cur_frame - rt.last_frame)
        eff_sub, eff_it, eff_sc, adaptive_on, rs_list = _resolve_live_gn_step_budget(rt, scene, bindings)

        moved_garments: List[bool] = [False] * len(rt.garment_objs)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        if any(rt.has_pre_deformers):
            with ExitStack() as st_stack:
                for b, pre, hair in zip(bindings, rt.has_pre_deformers, rt.hair_stages):
                    if pre and hair is None:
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
                        guide_binding=rt.guide_bindings[gi],
                        hair_stage=rt.hair_stages[gi],
                    )
                    moved_garments[gi] = bool(moved)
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
                    guide_binding=rt.guide_bindings[gi],
                    hair_stage=rt.hair_stages[gi],
                )
                moved_garments[gi] = bool(moved)

        for gi, (moved, (r0, r1), eid, pw) in enumerate(zip(moved_garments, rt.slices, rt.entity_ids, rt.pin_weights)):
            if moved and float(pw.max(initial=0.0)) > 0.0:
                targets = np.empty((r1 - r0, 4), dtype=np.float32)
                targets[:, :3] = rt.pin_buf[r0:r1]
                targets[:, 3] = pw
                rt.world.update_pins(eid, targets)

        if rt.coll_objs and isinstance(rt.cset, ColliderSet) and rt.collider_entity_id is not None:
            rt.coll_buf, any_coll_moved = update_collider_world_verts_ex(
                rt.cset, depsgraph, rt.coll_buf, scratch_1d=rt.scratch_1d
            )
            if any_coll_moved and rt.coll_buf is not None:
                rt.world.update_collider_mesh(rt.collider_entity_id, rt.coll_buf)

        fps_cur = float(scene.render.fps) / max(1e-4, float(scene.render.fps_base))
        rt.world.set_force_fields(
            extract_world_force_fields(scene, rt.garment_objs, bindings, depsgraph, cur_frame, fps_cur, rs_list)
        )

        dt_cur = 1.0 / max(1.0, fps_cur)
        t_step0 = time.perf_counter()
        for _ in range(steps_to_run):
            rt.world.step(
                dt=dt_cur,
                substeps=eff_sub,
                solver_iterations=eff_it,
                self_collision_interval=eff_sc,
            )
        step_ms = (time.perf_counter() - t_step0) * 1000.0

        want_err = [b.needs_residual_error() for b in bindings]
        for eid, g, car, b, w_err in zip(rt.entity_ids, rt.garment_objs, rt.carriers, bindings, want_err):
            g_world = rt.world.read_render_positions(eid)
            v_ratios = rt.world.read_residual_error(eid) if w_err else None
            update_gn_carrier_frame(car, g_world, v_ratios)
            b.ensure_cache_active(True)
            g.gpuxpbd.stat_last_ms = float(step_ms)

        total_frame_ms = (time.perf_counter() - t_frame_start) * 1000.0
        target_fps = int(getattr(scfg, "realtime_target_fps", 30))
        rt.adaptive_ctrl.record_frame_ms(total_frame_ms, adaptive_on, target_fps)
        rt.last_frame = cur_frame
    except HairGuideTopologyError as exc:
        print(f"GPU XPBD: {exc}")
        close_gn_timeline_session()
        for _, binding in pairs:
            binding.ensure_cache_active(False)
    except Exception as exc:
        print(f"GPU XPBD GN timeline error: {exc}")
        close_gn_timeline_session()
    finally:
        _IN_TIMELINE_HANDLER = False


# ---------------------------------------------------------------------------
# Geometry Nodes Operators & Native Menus
# ---------------------------------------------------------------------------


NODE_TYPE_ITEMS = [
    ("CLOTH_DYNAMICS", "GPU Cloth Dynamics", "Add GPU XPBD Cloth Dynamics simulation node"),
    ("HAIR_DYNAMICS", "GPU Hair Dynamics", "Add GPU XPBD Hair & Fur Curves simulation node"),
    ("COLLIDER", "GPU Collider", "Add GPU Collider obstacle marker node"),
    ("PIN_POSITIONS", "GPU Pin Positions", "Add procedural Pin Group selection / proximity falloff node"),
]


class GPUXPBD_OT_add_gn_node(bpy.types.Operator):
    bl_idname = "gpuxpbd.add_gn_node"
    bl_label = "Add GPU Cloth Geometry Node"
    bl_description = "Insert a GPU XPBD Cloth or Hair node group into the active Geometry Nodes tree"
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
        if self.node_type == "HAIR_DYNAMICS":
            ng = ensure_gpu_hair_dynamics_group()
        elif self.node_type == "COLLIDER":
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
        if ob is not None and getattr(ob, "gpuxpbd", None) is not None:
            if ob.type == "CURVES" and self.node_type == "HAIR_DYNAMICS" and ob.gpuxpbd.role == "NONE":
                ob.gpuxpbd.role = "HAIR"
            elif ob.type == "MESH":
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
    bl_description = "Attach a GPU Cloth Dynamics, GPU Hair Dynamics, or GPU Collider Geometry Nodes modifier"
    bl_options = {"REGISTER", "UNDO"}

    modifier_kind: EnumProperty(
        name="Modifier Kind",
        items=[
            ("CLOTH", "GPU Cloth Dynamics", "Simulate this mesh on GPU with Geometry Nodes Field support"),
            ("HAIR", "GPU Hair Dynamics", "Simulate these hair/fur curves on GPU with Geometry Nodes Field support"),
            ("COLLIDER", "GPU Collider", "Mark this mesh as a collision obstacle for GPU Cloth & Hair Dynamics"),
        ],
        default="CLOTH",
    )

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type in ("MESH", "CURVES")

    def execute(self, context):
        ob = context.active_object
        close_gn_timeline_session()

        if ob.type == "CURVES" or self.modifier_kind == "HAIR":
            if ob.type != "CURVES":
                self.report({"ERROR"}, tr_rpt("GPU Hair Dynamics requires a Curves object"))
                return {"CANCELLED"}
            if has_active_world_sessions() or find_gn_cloth_binding(ob) is not None:
                self.report({"ERROR"}, "Stop simulation and remove existing GPU Hair Dynamics before adding another boundary.")
                return {"CANCELLED"}
            try:
                donor = _validate_hair_donor(ob, ob.gpuxpbd.guide_curves_object)
            except HairGuideTopologyError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            remove_curves_cache_modifier(ob, delete_file=False)
            ng = ensure_gpu_hair_dynamics_group()
            mod = ob.modifiers.new(NG_HAIR_DYNAMICS, "NODES")
            mod.node_group = ng
            ob.gpuxpbd.role = "HAIR"
            b = GnClothBinding(obj=ob, modifier=mod, cloth_group=ng, inner_node=None)
            note = place_hair_boundary(ob, mod, ob.gpuxpbd.hair_guide_stage == "GUIDES")
            ob.pop(HAIR_INVALIDATED, None)
            set_hair_status(ob, note)
            if note:
                self.report({"WARNING"}, note)
            if has_upstream_surface_deform(ob, mod):
                b.set_value("Deform on Surface", False)
            b.set_value(HAIR_SOURCE, donor)
            b.set_value(HAIR_SPINE_SMOOTHING, ob.gpuxpbd.hair_guide_spine_smoothing)
            if ob.gpuxpbd.collider_object is not None:
                b.set_value("Body Collider", ob.gpuxpbd.collider_object)
            if ob.gpuxpbd.collider_collection is not None:
                b.set_value("Effectors Collection", ob.gpuxpbd.collider_collection)
            self.report({"INFO"}, tr_rpt("Added '{mod}' Geometry Nodes modifier to '{name}'").format(mod=mod.name, name=ob.name))
            return {"FINISHED"}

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


class GPUXPBD_OT_place_hair_stage(bpy.types.Operator):
    bl_idname = "gpuxpbd.place_hair_stage"
    bl_label = "Place Groom Stage"
    bl_description = "Move the GPU Hair Dynamics boundary to the requested groom stage, invalidating existing playback"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "CURVES" and find_hair_stage(obj) is not None and not has_active_world_sessions()

    def execute(self, context):
        obj = context.active_object
        binding = find_hair_stage(obj)
        old_index = list(obj.modifiers).index(binding.modifier)
        try:
            note = place_hair_boundary(obj, binding.modifier, obj.gpuxpbd.hair_guide_stage == "GUIDES")
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if old_index != list(obj.modifiers).index(binding.modifier):
            invalidate_hair_binding(obj, binding, "Groom stage moved; reset or rebake the groom.")
        if note:
            self.report({"WARNING"}, note)
            set_hair_status(obj, note)
        return {"FINISHED"}


class GPUXPBD_OT_reset_gn_timeline(bpy.types.Operator):
    bl_idname = "gpuxpbd.reset_gn_timeline"
    bl_label = "Reset GPU Node Simulation"
    bl_description = "Reset Geometry Nodes live timeline simulation back to rest pose"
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
            if b.is_hair:
                ob.pop(HAIR_INVALIDATED, None)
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
            "Shrink",
            "Linear Damping",
            "Constraint Damping",
            "Pressure",
            "Pressure Strength",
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
        src_idx = list(ob.modifiers).index(src_mod)
        show_vp, show_rd = src_mod.show_viewport, src_mod.show_render
        ob.modifiers.remove(src_mod)
        dst_mod = ob.modifiers.new(NG_CLOTH_DYNAMICS, "NODES")
        dst_mod.node_group = dst_ng
        dst_mod.show_viewport = show_vp
        dst_mod.show_render = show_rd
        cur_idx = list(ob.modifiers).index(dst_mod)
        if cur_idx != src_idx:
            try:
                ob.modifiers.move(cur_idx, src_idx)
            except Exception:
                pass
        ob.gpuxpbd.role = "CLOTH"

        b = GnClothBinding(obj=ob, modifier=dst_mod, cloth_group=dst_ng, inner_node=None)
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


class GPUXPBD_OT_convert_native_hair_gn(bpy.types.Operator):
    bl_idname = "gpuxpbd.convert_native_hair_gn"
    bl_label = "Switch Native Hair Dynamics to GPU"
    bl_description = "Upgrade Blender's native CPU Hair Dynamics modifier on these curves to GPU Hair Dynamics while preserving physical parameters"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        return find_native_blender_hair_gn_modifier(context.active_object) is not None

    def execute(self, context):
        ob = context.active_object
        src_mod = find_native_blender_hair_gn_modifier(ob)
        if src_mod is None or src_mod.node_group is None:
            return {"CANCELLED"}
        if has_active_world_sessions():
            self.report({"ERROR"}, "Stop simulation before converting Hair Dynamics.")
            return {"CANCELLED"}
        try:
            donor = _validate_hair_donor(ob, ob.gpuxpbd.guide_curves_object)
        except HairGuideTopologyError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        close_gn_timeline_session()
        remove_curves_cache_modifier(ob, delete_file=False)
        src_map = _socket_id_map(src_mod.node_group)
        src_ins = getattr(src_mod.properties, "inputs", None)

        copied_values: Dict[str, object] = {}
        copied_attrs: Dict[str, str] = {}
        direct_map = {
            "Pin Group": "Pin Group",
            "Invert Pin Group": "Invert Pin Group",
            "Stretchiness": "Stretchiness",
            "Bendiness": "Bendiness",
            "Substeps": "Substeps",
            "Friction": "Friction",
            "Surface Friction": "Friction",
            "Collision Radius": "Collision Radius",
            "Radius": "Collision Radius",
            "Linear Damping": "Linear Damping",
            "Linear": "Linear Damping",
            "Deforming": "Deform on Surface",
            "Self Collision": "Self Collision",
            "Effectors Collection": "Effectors Collection",
        }
        if src_ins is not None:
            for src_name, dst_name in direct_map.items():
                sid = src_map.get(src_name)
                slot = getattr(src_ins, sid, None) if sid else None
                if slot is None:
                    continue
                if getattr(slot, "type", "") == "ATTRIBUTE":
                    aname = str(getattr(slot, "attribute_name", "") or "")
                    if aname:
                        copied_attrs[dst_name] = aname
                elif hasattr(slot, "value"):
                    val = slot.value
                    if isinstance(val, bpy.types.bpy_prop_array):
                        val = tuple(val)
                    copied_values.setdefault(dst_name, val)

            cs_sid = src_map.get("Constraint Steps")
            cs_slot = getattr(src_ins, cs_sid, None) if cs_sid else None
            if cs_slot is not None and hasattr(cs_slot, "value"):
                copied_values["Constraint Steps"] = max(2, min(8, int(round(float(cs_slot.value) / 4.0))))

            m_sid = src_map.get("Mass")
            m_slot = getattr(src_ins, m_sid, None) if m_sid else None
            if m_slot is not None:
                if getattr(m_slot, "type", "") == "ATTRIBUTE":
                    aname = str(getattr(m_slot, "attribute_name", "") or "")
                    if aname:
                        copied_attrs["Mass"] = aname
                elif hasattr(m_slot, "value"):
                    mval = float(m_slot.value)
                    copied_values["Mass"] = float(np.clip(mval * 16.0 if mval < 0.05 else mval, 0.05, 5.0))

            rb_sid = src_map.get("Root Bendiness")
            rb_slot = getattr(src_ins, rb_sid, None) if rb_sid else None
            if rb_slot is not None and hasattr(rb_slot, "value"):
                copied_values["Root Stiffness"] = float(np.clip(1.0 - float(rb_slot.value), 0.0, 1.0))

            ang_sid = src_map.get("Angular")
            ang_slot = getattr(src_ins, ang_sid, None) if ang_sid else None
            if ang_slot is not None and hasattr(ang_slot, "value"):
                copied_values["Constraint Damping"] = float(np.clip(float(ang_slot.value) * 0.12, 0.0, 10.0))

            sc_sid = src_map.get("Surface Collision")
            sc_slot = getattr(src_ins, sc_sid, None) if sc_sid else None
            has_surf_mesh = getattr(ob.data, "surface", None) is not None
            if has_surf_mesh:
                copied_values["Surface Collision"] = True
            elif sc_slot is not None and hasattr(sc_slot, "value"):
                copied_values["Surface Collision"] = bool(sc_slot.value)

            gv_sid = src_map.get("Gravity")
            gv_slot = getattr(src_ins, gv_sid, None) if gv_sid else None
            if gv_slot is not None and hasattr(gv_slot, "value"):
                gval = gv_slot.value
                if hasattr(gval, "__len__") and len(gval) == 3:
                    gtup = (float(gval[0]), float(gval[1]), float(gval[2]))
                    copied_values["Gravity Vector"] = gtup
                    copied_values["Gravity"] = bool((gtup[0] ** 2 + gtup[1] ** 2 + gtup[2] ** 2) > 1e-10)
                else:
                    copied_values["Gravity"] = bool(gval)

        dst_ng = ensure_gpu_hair_dynamics_group()
        src_idx = list(ob.modifiers).index(src_mod)
        if has_upstream_surface_deform(ob, src_mod):
            copied_values["Deform on Surface"] = False
            copied_attrs.pop("Deform on Surface", None)
        show_vp, show_rd = src_mod.show_viewport, src_mod.show_render
        ob.modifiers.remove(src_mod)
        dst_mod = ob.modifiers.new(NG_HAIR_DYNAMICS, "NODES")
        dst_mod.node_group = dst_ng
        dst_mod.show_viewport = show_vp
        dst_mod.show_render = show_rd
        cur_idx = list(ob.modifiers).index(dst_mod)
        if cur_idx != src_idx:
            try:
                ob.modifiers.move(cur_idx, src_idx)
            except Exception:
                pass
        ob.gpuxpbd.role = "HAIR"

        b = GnClothBinding(obj=ob, modifier=dst_mod, cloth_group=dst_ng, inner_node=None)
        b.set_value(HAIR_SOURCE, donor)
        ob.pop(HAIR_INVALIDATED, None)
        set_hair_status(ob, hair_stage_warning(ob, dst_mod))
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
            tr_rpt("Upgraded native Hair Dynamics on '{name}' to GPU Hair Dynamics").format(name=ob.name),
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
        if code == "CLOTH_DYNAMICS":
            ico = "MOD_CLOTH"
        elif code == "HAIR_DYNAMICS":
            ico = "CURVES_DATA"
        else:
            ico = "NONE"
        op = layout.operator("gpuxpbd.add_gn_node", text=txt, translate=not explicit, icon=ico)
        op.node_type = code


def _draw_modifier_physics_menu(self, context) -> None:
    ob = getattr(context, "object", None) or getattr(context, "active_object", None)
    if ob is None or ob.type not in ("MESH", "CURVES"):
        return
    layout = self.layout
    layout.separator()
    explicit = get_ui_language() != "AUTO"
    if ob.type == "CURVES":
        txt_hair = tr_iface("GPU Hair Dynamics") if explicit else "GPU Hair Dynamics"
        op_h = layout.operator("gpuxpbd.add_gn_modifier", text=txt_hair, translate=not explicit, icon="CURVES_DATA")
        op_h.modifier_kind = "HAIR"
        return

    txt_cloth = tr_iface("GPU Cloth Dynamics") if explicit else "GPU Cloth Dynamics"
    op_c = layout.operator("gpuxpbd.add_gn_modifier", text=txt_cloth, translate=not explicit, icon="GEOMETRY_NODES")
    op_c.modifier_kind = "CLOTH"

    txt_coll = tr_iface("GPU Collider") if explicit else "GPU Collider"
    op_o = layout.operator("gpuxpbd.add_gn_modifier", text=txt_coll, translate=not explicit, icon="MOD_PHYSICS")
    op_o.modifier_kind = "COLLIDER"


GEONODES_CLASSES = (
    GPUXPBD_OT_add_gn_node,
    GPUXPBD_OT_add_gn_modifier,
    GPUXPBD_OT_place_hair_stage,
    GPUXPBD_OT_reset_gn_timeline,
    GPUXPBD_OT_convert_native_cloth_gn,
    GPUXPBD_OT_convert_native_hair_gn,
)


@persistent
def _migrate_saved_hair_dynamics(_filepath=None) -> None:
    for group in list(bpy.data.node_groups):
        if not group.is_editable:
            continue
        if group.name == NG_HAIR_CARRIER_DEFORM:
            _build_hair_carrier_deform_subgraph()
            continue
        if not 7 <= group.get("gpuxpbd_schema", 0) < HAIR_GN_SCHEMA_VERSION:
            continue
        if _is_gpu_hair_tree(group):
            ensure_gpu_hair_dynamics_group(group)
        elif is_hair_cache_bridge_tree(group):
            ensure_gpu_hair_cache_bridge_group(group)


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
    if _on_hair_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_hair_depsgraph_update)
    if _migrate_saved_hair_dynamics not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_migrate_saved_hair_dynamics)
    # Enabling the add-on also needs to migrate the current file, once bpy.data is accessible.
    if not bpy.app.timers.is_registered(_migrate_saved_hair_dynamics):
        bpy.app.timers.register(_migrate_saved_hair_dynamics)


def unregister_geonodes() -> None:
    if on_gn_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(on_gn_frame_change_post)
    if _on_hair_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_hair_depsgraph_update)
    if _migrate_saved_hair_dynamics in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_migrate_saved_hair_dynamics)
    if bpy.app.timers.is_registered(_migrate_saved_hair_dynamics):
        bpy.app.timers.unregister(_migrate_saved_hair_dynamics)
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
