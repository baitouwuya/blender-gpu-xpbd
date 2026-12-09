# SPDX-License-Identifier: GPL-2.0-or-later
"""
Blender 5.3 RNA PropertyGroups for Unified GPU XPBD World Solver (v1.0.0).
"""

from __future__ import annotations

import math

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .core.hair_guides import DEFAULT_GUIDE_POINTS, DEFAULT_MAX_GUIDES
from .core.mac_adapter import backend_enum_items
from .i18n import ADDON_DOMAIN, LANGUAGE_ENUM_ITEMS, make_translated_enum_callback
from .presets import FABRIC_PRESETS, HAIR_PRESETS, HAIR_PRESET_ENUM_ITEMS, PRESET_ENUM_ITEMS

ROLE_ENUM_ITEMS = [
    ("NONE", "None", "Not participating in GPU XPBD simulation"),
    ("CLOTH", "Cloth Garment", "Simulated on GPU via XPBD solver (CUDA / Metal / Vulkan)"),
    ("HAIR", "Hair / Fur Curves", "Simulated 3D hair, fur, or curve strands on GPU via XPBD elastic rods (CUDA / Metal / Vulkan)"),
    ("COLLIDER", "Collision Obstacle", "Deforming/animated body or obstacle mesh"),
    ("FLUID_SOURCE", "Fluid Source", "Closed mesh sampled into initial fluid particles in Unified XPBD World"),
    ("FLUID_INFLOW", "Fluid Inflow", "Nozzle mesh continuously emitting fluid particles in Unified XPBD World"),
    ("FLUID_OUTFLOW", "Fluid Outflow", "Mesh or Empty drain region absorbing fluid particles in Unified XPBD World"),
    ("RIGID_DYNAMIC", "6-DOF Rigid Body", "Dynamic 6-DOF rigid body coupled with fluid, cloth, and hair in Unified XPBD World"),
    ("SOFT_BODY", "Tet Soft Body", "Stable Neo-Hookean tetrahedral soft body in Unified XPBD World"),
    ("RIGID_JOINT", "6-DOF Rigid Joint", "XPBD joint constraint between two rigid bodies or a rigid body and the world"),
]

JOINT_TYPE_ITEMS = (
    ("FIXED", "Fixed", "Lock all relative translation and rotation"),
    ("BALL", "Ball / Spherical", "Constrain the two anchors while allowing relative rotation"),
    ("HINGE", "Hinge / Revolute", "Allow one relative rotation axis"),
    ("SLIDER", "Slider / Prismatic", "Allow one relative translation axis"),
    ("DISTANCE", "Distance", "Preserve the anchor distance"),
    ("GENERIC_6DOF", "Generic 6-DOF", "Use explicit per-axis limits and drives"),
)

JOINT_LIMIT_MODE_ITEMS = (
    ("FREE", "Free", "No positional or angular limit"),
    ("LIMITED", "Limited", "Clamp the axis between lower and upper bounds"),
    ("LOCKED", "Locked", "Lock the axis at zero relative displacement"),
)

_ROLE_ITEMS_CB = make_translated_enum_callback("role", ROLE_ENUM_ITEMS)
_PRESET_ITEMS_CB = make_translated_enum_callback("fabric_preset", PRESET_ENUM_ITEMS)
_HAIR_PRESET_ITEMS_CB = make_translated_enum_callback("hair_preset", HAIR_PRESET_ENUM_ITEMS)
_BACKEND_ITEMS_CB = make_translated_enum_callback("compute_backend", backend_enum_items())
_DEFAULT_PRESET_INDEX = [k for k, _lbl, _desc in PRESET_ENUM_ITEMS].index("COTTON")
_DEFAULT_HAIR_PRESET_INDEX = [k for k, _lbl, _desc in HAIR_PRESET_ENUM_ITEMS].index("WAVY_LOCKS")


def _on_preset_changed(self, _context) -> None:
    preset = FABRIC_PRESETS.get(self.fabric_preset)
    if not preset:
        return
    self.fabric_density = preset["fabric_density"]
    self.stretch_compliance = preset["stretch_compliance"]
    self.bend_compliance = preset["bend_compliance"]
    self.damping = preset["damping"]
    self.cloth_thickness = preset["cloth_thickness"]
    self.body_friction = preset["body_friction"]
    self.self_friction = preset["self_friction"]
    self.shrink_factor = preset["shrink_factor"]
    self.tether_max_scale = preset["tether_max_scale"]
    self.air_drag = preset["air_drag"]
    self.air_lift = preset["air_lift"]


def _on_hair_preset_changed(self, _context) -> None:
    preset = HAIR_PRESETS.get(self.hair_preset)
    if not preset:
        return
    self.fabric_density = preset["fabric_density"]
    self.stretch_compliance = preset["stretch_compliance"]
    self.bend_compliance = preset["bend_compliance"]
    self.hair_root_stiffness = preset["hair_root_stiffness"]
    self.hair_shape_retention = preset["hair_shape_retention"]
    self.hair_tip_taper = preset["hair_tip_taper"]
    self.damping = preset["damping"]
    self.cloth_thickness = preset["cloth_thickness"]
    self.body_friction = preset["body_friction"]
    self.self_friction = preset["self_friction"]
    self.shrink_factor = preset["shrink_factor"]
    self.tether_max_scale = preset["tether_max_scale"]
    self.air_drag = preset["air_drag"]
    self.air_lift = preset["air_lift"]
    self.pin_compliance = 0.05
    self.constraint_damping = 0.15


def _on_role_changed(self, context) -> None:
    if self.role == "HAIR":
        _on_hair_preset_changed(self, context)
        if abs(float(self.collision_margin) - 0.008) < 1e-6:
            self.collision_margin = 0.004


def _poll_guide_curves(self, obj):
    return obj.type == "CURVES" and obj != self.id_data


def _on_guide_curves_changed(self, _context):
    from .geonodes import (
        HAIR_SOURCE, _validate_hair_donor, find_hair_stage, invalidate_hair_binding,
    )

    obj = self.id_data
    if obj.type != "CURVES":
        return
    binding = find_hair_stage(obj, include_disabled=True)
    if binding is None or not binding.is_top_level_modifier:
        return
    prev = binding.get_value(HAIR_SOURCE)
    try:
        donor = _validate_hair_donor(obj, self.guide_curves_object)
    except ValueError as exc:
        invalidate_hair_binding(obj, binding, str(exc))
        try:
            previous_source = _validate_hair_donor(obj, prev)
        except ValueError:
            previous_source = None
            binding.set_value(HAIR_SOURCE, None)
        if self.guide_curves_object != previous_source:
            self.guide_curves_object = previous_source
        return
    binding.set_value(HAIR_SOURCE, donor)
    if prev != donor and (binding.get_value("_Cache Active") or binding.has_baked_pc2_modifier()):
        invalidate_hair_binding(obj, binding, "External Guide Curves changed; reset or rebake the groom.")
    obj.update_tag()


def _on_guide_spine_smoothing_changed(self, _context):
    from .geonodes import HAIR_SPINE_SMOOTHING, find_hair_stage, invalidate_hair_binding

    obj = self.id_data
    if obj.type != "CURVES":
        return
    binding = find_hair_stage(obj, include_disabled=True)
    if binding is None or not binding.is_top_level_modifier:
        return
    if binding.is_hair:
        binding.set_value(HAIR_SPINE_SMOOTHING, self.hair_guide_spine_smoothing)
    if binding.get_value("_Cache Active") or binding.has_baked_pc2_modifier():
        invalidate_hair_binding(obj, binding, "Guide Spine Smoothing changed; reset or rebake the groom.")
    obj.update_tag()


class GPUXPBD_ObjectSettings(bpy.types.PropertyGroup):
    role: EnumProperty(
        name="Physics Role",
        description="Assign this object as a GPU simulated cloth, hair, tetrahedral soft body, rigid body/joint, fluid entity, or collision obstacle",
        items=_ROLE_ITEMS_CB,
        default=0,
        update=_on_role_changed,
    )

    collider_enabled: BoolProperty(
        name="Enabled",
        description="Include this obstacle in scene-wide garment collision",
        default=True,
    )
    use_collider_override: BoolProperty(
        name="Custom Margin & Friction",
        description="Override contact margin and friction specifically on this obstacle mesh",
        default=False,
    )
    collider_margin: FloatProperty(
        name="Collider Margin",
        description="Outer contact clearance margin around this obstacle mesh",
        default=0.008,
        min=0.0002,
        max=0.1,
        precision=4,
        subtype="DISTANCE",
    )
    collider_friction: FloatProperty(
        name="Collider Friction",
        description="Coulomb friction coefficient on this obstacle mesh",
        default=0.38,
        min=0.0,
        max=2.0,
    )

    fabric_preset: EnumProperty(
        name="Fabric Preset",
        description="Select a calibrated garment material preset",
        items=_PRESET_ITEMS_CB,
        default=_DEFAULT_PRESET_INDEX,
        update=_on_preset_changed,
    )
    hair_preset: EnumProperty(
        name="Hair Preset",
        description="Select a calibrated hair, fur, or bristle rod physics preset",
        items=_HAIR_PRESET_ITEMS_CB,
        default=_DEFAULT_HAIR_PRESET_INDEX,
        update=_on_hair_preset_changed,
    )
    hair_root_stiffness: FloatProperty(
        name="Root Stiffness",
        description="How strongly hair roots hold their groomed scalp departure angle and follow head rotation (0 = free ball joint, 1 = stiff root hold)",
        default=0.72,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    hair_root_pin_points: IntProperty(
        name="Pinned Root Points",
        description="Number of kinematically locked control points at the root of each hair curve (1 = scalp root point)",
        default=1,
        min=1,
        max=6,
    )
    hair_shape_retention: FloatProperty(
        name="Groom Shape Retention",
        description="Gentle compliant attraction toward the posed rest groom silhouette along each strand (0 = pure free swing, higher = stronger style memory)",
        default=0.06,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    hair_tip_taper: FloatProperty(
        name="Root-to-Tip Taper",
        description="Natural mass and collision radius taper from root (1.0) toward tip (1.0 - taper) for whippy tips and stable roots",
        default=0.60,
        min=0.0,
        max=0.95,
        subtype="FACTOR",
    )
    hair_deform_on_surface: BoolProperty(
        name="Follow Surface Mesh",
        description="Automatically deform rest hair curves with their attached animated/skinned Surface mesh and collide against it",
        default=True,
    )
    hair_use_guide_proxy: BoolProperty(
        name="Guide Proxy",
        description="Simulate representative guides when the groom exceeds the guide budget",
        default=True,
    )
    guide_curves_object: PointerProperty(
        name="External Guide Curves",
        description="Use an independently evaluated Hair Curves object as the simulated guide source",
        type=bpy.types.Object,
        poll=_poll_guide_curves,
        update=_on_guide_curves_changed,
    )
    hair_guide_stage: EnumProperty(
        name="Groom Stage",
        items=(
            ("POST", "Post Stack", "Simulate the groom after its procedural modifiers"),
            ("GUIDES", "Before Children", "Simulate sculpted guides before the first compatible child generator"),
        ),
        default="POST",
    )
    hair_max_guide_curves: IntProperty(
        name="Max Guide Curves",
        description="Maximum number of curves simulated in Guide Proxy mode",
        default=DEFAULT_MAX_GUIDES,
        min=64,
        max=32768,
    )
    hair_guide_points: IntProperty(
        name="Points per Guide",
        description="Number of simulated control points on each guide curve",
        default=DEFAULT_GUIDE_POINTS,
        min=4,
        max=64,
    )

    hair_guide_spine_smoothing: FloatProperty(
        name="Guide Spine Smoothing",
        description="Fair the simulated guide spine while keeping the pinned roots, tip, and rendered strand detail",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_guide_spine_smoothing_changed,
    )

    # Solver Quality & Substeps
    substeps: IntProperty(
        name="Substeps",
        description="GPU simulation substeps per frame (Small-Steps XPBD: higher = stiffer & safer fast motion)",
        default=16,
        min=1,
        max=128,
    )
    constraint_iters: IntProperty(
        name="Constraint Iters",
        description="Graph-colored Gauss-Seidel iterations per substep",
        default=3,
        min=1,
        max=32,
    )
    sor_omega: FloatProperty(
        name="SOR Relaxation",
        description="Successive Over-Relaxation factor for parallel Gauss-Seidel stretch solver",
        default=1.05,
        min=0.5,
        max=1.35,
    )
    pre_roll_frames: IntProperty(
        name="Pre-Roll Frames",
        description="Drape & sew settle steps on start frame before timeline bake begins (0 = start directly from rest pose)",
        default=0,
        min=0,
        max=300,
    )

    # Garment Topology & Pinning
    weld_uv_seams: BoolProperty(
        name="Weld Split UV Seams",
        description="Automatically weld colocated split UV-seam vertices in physics while preserving render UVs",
        default=True,
    )
    weld_distance: FloatProperty(
        name="Weld Tolerance",
        description="Distance threshold (meters) for merging split seam vertices",
        default=0.0002,
        min=0.0,
        max=0.01,
        precision=5,
        subtype="DISTANCE",
    )
    pin_group: StringProperty(
        name="Pin Group",
        description="Vertex group controlling pinned/skinned attachment (1.0 = locked to rig/body, 0.0 = free cloth)",
        default="",
    )
    invert_pin: BoolProperty(
        name="Invert Pin",
        description="Invert vertex group weights (only active when a valid Pin Group is selected)",
        default=False,
    )
    hard_pin_mode: BoolProperty(
        name="Kinematic Full Pins",
        description="Vertices with weight >= 0.999 strictly follow animated skinning without lag",
        default=True,
    )
    pin_compliance: FloatProperty(
        name="Soft Pin Compliance",
        description="Compliance for partially-weighted (0 < w < 1) transition vertices",
        default=1e-5,
        min=0.0,
        max=1.0,
        precision=6,
    )

    # Per-Vertex Weight Maps (Stiffness, Thickness, Friction)
    stretch_stiffness_group: StringProperty(
        name="Stretch Stiffness Group",
        description="Vertex group scaling structural stretch stiffness (weight 0 = base preset, weight 1 = scaled by Stretch Stiffness Scale)",
        default="",
    )
    invert_stretch_stiffness: BoolProperty(
        name="Invert Stretch Group",
        description="Invert stretch stiffness vertex group weights",
        default=False,
    )
    stretch_stiffness_scale: FloatProperty(
        name="Stretch Stiffness Scale",
        description="Stretch stiffness multiplier at weight = 1.0 (> 1 = stiffer/less elastic, < 1 = softer/more stretchy)",
        default=10.0,
        min=0.01,
        max=1000.0,
    )

    bend_stiffness_group: StringProperty(
        name="Bend Stiffness Group",
        description="Vertex group scaling dihedral bending stiffness (e.g. stiff collars, cuffs, belts at weight = 1.0)",
        default="",
    )
    invert_bend_stiffness: BoolProperty(
        name="Invert Bend Group",
        description="Invert bending stiffness vertex group weights",
        default=False,
    )
    bend_stiffness_scale: FloatProperty(
        name="Bend Stiffness Scale",
        description="Bending stiffness multiplier at weight = 1.0 (> 1 = crisp structured folds, < 1 = softer drape)",
        default=20.0,
        min=0.01,
        max=1000.0,
    )

    thickness_group: StringProperty(
        name="Thickness Group",
        description="Vertex group scaling cloth collision half-thickness (weight 0 = base Cloth Half-Thickness, weight 1 = scaled by Thickness Scale)",
        default="",
    )
    invert_thickness: BoolProperty(
        name="Invert Thickness Group",
        description="Invert thickness vertex group weights",
        default=False,
    )
    thickness_scale: FloatProperty(
        name="Thickness Scale",
        description="Cloth half-thickness multiplier at weight = 1.0 (> 1 = padded collar/hem, < 1 = thin sheer border)",
        default=2.0,
        min=0.1,
        max=10.0,
    )

    friction_group: StringProperty(
        name="Friction Group",
        description="Vertex group scaling body, garment, and ground friction (weight 0 = base friction, weight 1 = scaled by Friction Scale)",
        default="",
    )
    invert_friction: BoolProperty(
        name="Invert Friction Group",
        description="Invert friction vertex group weights",
        default=False,
    )
    friction_scale: FloatProperty(
        name="Friction Scale",
        description="Friction multiplier at weight = 1.0 (0.0 = slippery zero-friction lining, > 1.0 = anti-slip belt/shoulder)",
        default=2.0,
        min=0.0,
        max=10.0,
    )

    shrink_group: StringProperty(
        name="Shrink Group",
        description="Vertex group scaling rest edge length (weight 0 = base Shrink / Swell, weight 1 = scaled by Shrink Scale)",
        default="",
    )
    invert_shrink: BoolProperty(
        name="Invert Shrink Group",
        description="Invert shrink vertex group weights",
        default=False,
    )
    shrink_scale: FloatProperty(
        name="Shrink Scale",
        description="Rest edge length multiplier at weight = 1.0 (< 1 = elastic cuffs/gathering/ruffles, > 1 = flared ruffle hem)",
        default=0.75,
        min=0.1,
        max=2.5,
    )

    mass_group: StringProperty(
        name="Mass Group",
        description="Vertex group scaling vertex mass density (weight 0 = base Area Density, weight 1 = scaled by Mass Scale)",
        default="",
    )
    invert_mass: BoolProperty(
        name="Invert Mass Group",
        description="Invert mass vertex group weights",
        default=False,
    )
    mass_scale: FloatProperty(
        name="Mass Scale",
        description="Mass multiplier at weight = 1.0 (> 1 = weighted hem/beaded trim, < 1 = sheer lightweight border)",
        default=2.0,
        min=0.05,
        max=20.0,
    )

    # Material & Garment Shaping
    fabric_density: FloatProperty(
        name="Area Density (kg/m²)",
        description="Physical mass per square meter of fabric",
        default=0.18,
        min=0.01,
        max=5.0,
    )
    stretch_compliance: FloatProperty(
        name="Stretch Compliance",
        description="XPBD inverse stretch stiffness (0 = inextensible, 0.01..1.0 = elastic stretch)",
        default=5e-6,
        min=0.0,
        soft_max=1.0,
        max=50.0,
        precision=7,
    )
    bend_compliance: FloatProperty(
        name="Bend Compliance",
        description="XPBD out-of-plane dihedral bending compliance (lower preserves crisp pleats & structured folds)",
        default=0.04,
        min=0.0,
        soft_max=10.0,
        max=1000.0,
        precision=5,
    )
    shrink_factor: FloatProperty(
        name="Shrink / Swell",
        description="Rest edge length multiplier (< 1.0 gathers/tightens garment fit, > 1.0 loosens)",
        default=1.0,
        min=0.5,
        max=1.5,
    )

    # Pattern Sewing
    enable_sewing: BoolProperty(
        name="Pattern Sewing Springs",
        description="Pull loose mesh edges (0-face sewing lines) closed to stitch flat garment panels",
        default=True,
    )
    sew_compliance: FloatProperty(
        name="Sewing Compliance",
        description="Inverse stiffness of loose sewing springs",
        default=1e-5,
        min=0.0,
        max=1.0,
        precision=6,
    )
    sew_rest_scale: FloatProperty(
        name="Seam Gap Scale",
        description="Target fraction of initial sewing edge length (0.0 stitches panels flush together)",
        default=0.0,
        min=0.0,
        max=1.0,
    )

    # Long-Range Attachment (LRA)
    enable_tether: BoolProperty(
        name="LRA Anti-Stretch Tethers",
        description="Geodesic Long-Range Attachment from pinned anchors (automatically relaxes for high elastic Stretch Compliance)",
        default=True,
    )
    tether_max_scale: FloatProperty(
        name="Max Geodesic Stretch",
        description="Maximum allowed geodesic distance ratio from nearest pinned anchor (e.g. 1.06 = max 6% stretch)",
        default=1.06,
        min=1.0,
        max=2.0,
    )
    tether_stiffness: FloatProperty(
        name="Tether Stiffness",
        description="Projection strength when geodesic tether limit is exceeded",
        default=0.85,
        min=0.0,
        max=1.0,
    )

    # Collisions
    enable_body_collision: BoolProperty(
        name="Body / Obstacle Collision",
        description="Collide against animated character body or obstacle meshes using GPU SAH BVH",
        default=True,
    )
    collider_object: PointerProperty(
        name="Body Collider",
        description="Primary collision body mesh (e.g. rigged character body)",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
    )
    collider_collection: PointerProperty(
        name="Collider Collection",
        description="Optional collection of additional collision meshes",
        type=bpy.types.Collection,
    )
    collision_margin: FloatProperty(
        name="Body Margin",
        description="Outer contact clearance distance from body surface (meters; clamped per vertex to rest-pose clearance)",
        default=0.008,
        min=0.0002,
        max=0.1,
        precision=4,
        subtype="DISTANCE",
    )
    body_friction: FloatProperty(
        name="Body Friction",
        description="Coulomb friction coefficient against moving character body",
        default=0.38,
        min=0.0,
        max=2.0,
    )

    enable_self_collision: BoolProperty(
        name="Self-Collision (GPU Hash)",
        description="Prevent cloth layers and pleats from interpenetrating via GPU spatial hashing",
        default=True,
    )
    collide_other_garments: BoolProperty(
        name="Collide Other Garments",
        description="Co-simulate all Cloth Garment objects in the scene together on GPU with order-independent per-garment materials",
        default=True,
    )
    self_collision_interval: IntProperty(
        name="Self-Coll Substep Stride",
        description="Run self-collision every N substeps (1 = highest quality, 2 = faster)",
        default=1,
        min=1,
        max=8,
    )
    cloth_thickness: FloatProperty(
        name="Cloth Half-Thickness",
        description="Particle collision radius (self-collision separation = 2x thickness)",
        default=0.0035,
        min=0.0002,
        max=0.05,
        precision=4,
        subtype="DISTANCE",
    )
    self_friction: FloatProperty(
        name="Self Friction",
        description="Tangential friction between colliding cloth layers",
        default=0.28,
        min=0.0,
        max=2.0,
    )

    enable_ground: BoolProperty(
        name="Ground Plane",
        description="Collide with an infinite horizontal floor plane",
        default=False,
    )
    ground_z: FloatProperty(
        name="Ground Z",
        description="World Z height of ground plane",
        default=0.0,
        subtype="DISTANCE",
    )
    ground_friction: FloatProperty(
        name="Ground Friction",
        default=0.5,
        min=0.0,
        max=2.0,
    )

    # Forces & Wind Aerodynamics
    gravity: FloatVectorProperty(
        name="Gravity",
        description="World-space gravity acceleration (m/s²)",
        default=(0.0, 0.0, -9.81),
        size=3,
        subtype="ACCELERATION",
    )
    damping: FloatProperty(
        name="Velocity Damping",
        description="Global velocity energy damping rate (1/s)",
        default=1.4,
        min=0.0,
        max=20.0,
    )
    constraint_damping: FloatProperty(
        name="Constraint Damping",
        description="XPBD constraint-space Rayleigh damping (damps internal elastic & fold oscillations without slowing rigid free-fall)",
        default=0.0,
        min=0.0,
        soft_max=2.0,
        max=10.0,
    )
    enable_pressure: BoolProperty(
        name="Pressure & Volume",
        description="Enable surface overpressure inflation and exact closed-mesh XPBD volume preservation",
        default=False,
    )
    pressure: FloatProperty(
        name="Pressure Strength",
        description="Uniform internal surface pressure along triangle normals in Pascals (works on both open sails/parachutes and closed puffers/pillows)",
        default=0.0,
        min=-500.0,
        soft_min=-100.0,
        soft_max=100.0,
        max=500.0,
    )
    volume_scale: FloatProperty(
        name="Target Volume Scale",
        description="Target enclosed volume multiplier relative to rest volume on closed meshes (1.0 = preserve rest volume, > 1.0 = inflate)",
        default=1.0,
        min=0.1,
        soft_max=10.0,
        max=50.0,
    )
    volume_compliance: FloatProperty(
        name="Volume Compliance",
        description="Scale-invariant XPBD inverse stiffness of closed-mesh volume constraint (0 = incompressible, higher = compressible)",
        default=1e-4,
        min=0.0,
        soft_max=1.0,
        max=100.0,
        precision=6,
    )
    effector_collection: PointerProperty(
        name="Effector Collection",
        description="Optional collection containing Blender Force Field objects (Wind, Force, Vortex, Turbulence, Harmonic)",
        type=bpy.types.Collection,
    )
    max_speed: FloatProperty(
        name="Max Speed Clamp",
        description="Safety velocity cap (m/s) to prevent blowups during sudden character teleports",
        default=25.0,
        min=1.0,
        max=200.0,
    )
    sleep_threshold: FloatProperty(
        name="Micro-Sleep Velocity",
        description="Resting velocity threshold (m/s) that damps sub-millimeter float32 tremor to complete stillness",
        default=0.006,
        min=0.0,
        max=0.2,
        precision=4,
    )
    stretch_warn_limit: FloatProperty(
        name="Stretch Alert Ratio",
        description="Post-bake stability self-check threshold for maximum edge length ratio (L / L_rest)",
        default=1.50,
        min=1.05,
        max=5.0,
    )
    jitter_warn_mm: FloatProperty(
        name="Jitter Alert (mm)",
        description="Minimum frame-to-frame reversal amplitude (mm) counted as vertex jitter in post-bake self-check",
        default=2.0,
        min=0.2,
        max=50.0,
    )
    enable_wind: BoolProperty(
        name="Aerodynamic Wind",
        description="Apply triangle-normal aerodynamic wind drag and lift forces",
        default=False,
    )
    wind_velocity: FloatVectorProperty(
        name="Wind Velocity",
        description="World-space wind velocity vector (m/s)",
        default=(2.5, 0.5, 0.2),
        size=3,
        subtype="VELOCITY",
    )
    air_drag: FloatProperty(
        name="Air Drag",
        description="Aerodynamic normal pressure drag coefficient",
        default=0.45,
        min=0.0,
        max=5.0,
    )
    air_lift: FloatProperty(
        name="Air Lift",
        description="Aerodynamic tangential flutter/lift coefficient",
        default=0.10,
        min=0.0,
        max=2.0,
    )

    # Cache & Telemetry
    custom_cache_path: StringProperty(
        name="Cache File (.pc2)",
        description="Optional custom path for baked .pc2 point cache (leave empty for automatic path)",
        default="",
        subtype="FILE_PATH",
    )
    keep_live_drape_on_stop: BoolProperty(
        name="Keep Live Drape on Stop",
        description="Preserve the simulated GPU_Live_Drape shape key when exiting interactive live mode",
        default=True,
    )

    # Unified XPBD World 6-DOF Rigid & Attachment Settings
    rigid_density_ratio: FloatProperty(
        name="Rigid Density Ratio",
        description="Rigid body density relative to fluid density (values < 1 float in water, > 1 sink)",
        default=0.45,
        min=0.05,
        max=50.0,
        soft_max=5.0,
    )
    rigid_friction: FloatProperty(
        name="Rigid Friction",
        description="Contact and hydrodynamic friction coefficient for this 6-DOF rigid body",
        default=0.25,
        min=0.0,
        max=2.0,
    )
    rigid_attach_target: PointerProperty(
        name="Attach to Rigid Body",
        description="Optional 6-DOF Rigid Body object to attach selected cloth/hair vertices to (e.g. sail to boat)",
        type=bpy.types.Object,
        poll=lambda self, obj: obj != self.id_data and (obj.type == "MESH" or (obj.type == "EMPTY" and obj.empty_display_type == "SPHERE")),
    )
    rigid_attach_group: StringProperty(
        name="Attach Vertex Group",
        description="Vertex group (weight >= 0.5) attached to the target 6-DOF Rigid Body",
        default="",
    )
    rigid_attach_compliance: FloatProperty(
        name="Attach Compliance",
        description="XPBD compliance for cloth/hair-to-rigid attachment constraints (0 = rigid lock)",
        default=1e-6,
        min=0.0,
        max=1.0,
        precision=7,
    )

    # Phase 3: tetrahedral stable Neo-Hookean soft body.
    soft_young_modulus: FloatProperty(name="Young Modulus", description="Stable Neo-Hookean Young's modulus", default=5000.0, min=0.0, max=1e9)
    soft_poisson_ratio: FloatProperty(name="Poisson Ratio", description="Stable Neo-Hookean Poisson ratio", default=0.45, min=0.0, max=0.4999, precision=5)
    soft_hydro_compliance: FloatProperty(name="Hydrostatic Compliance", description="Optional volumetric XPBD compliance override (0 = derived from Young/Poisson)", default=0.0, min=0.0, max=1.0, precision=8)
    soft_dev_compliance: FloatProperty(name="Deviatoric Compliance", description="Optional deviatoric XPBD compliance override (0 = derived from Young/Poisson)", default=0.0, min=0.0, max=1.0, precision=8)
    soft_volume_scale: FloatProperty(name="Volume Scale", description="Rest-volume scale for the soft body", default=1.0, min=0.01, max=10.0)
    soft_damping: FloatProperty(name="Soft Body Damping", description="Velocity damping for the soft body", default=0.05, min=0.0, max=10.0)
    soft_friction: FloatProperty(name="Soft Body Friction", description="Contact friction for the soft body", default=0.25, min=0.0, max=2.0)
    soft_thickness: FloatProperty(name="Soft Body Thickness", description="Collision thickness for the soft body", default=0.0035, min=0.0, max=0.2, subtype="DISTANCE")
    soft_tet_resolution: IntProperty(name="Tet Resolution", description="Deterministic voxel/Kuhn tetrahedralizer resolution when no explicit tets are authored", default=8, min=2, max=64)
    soft_pin_group: StringProperty(name="Soft Pin Group", description="Vertex group used as soft-body pin weights", default="")
    soft_enable_ground: BoolProperty(name="Ground Collision", description="Enable soft-body ground contact", default=True)
    soft_enable_collision: BoolProperty(name="Body Collision", description="Enable soft-body collision against the shared dynamic BVH", default=True)

    # Phase 3: generic rigid-body joint.  Per-axis limit modes are separate
    # RNA enum fields because Blender does not expose enum vectors.
    joint_type: EnumProperty(name="Joint Type", description="XPBD rigid-body joint type", items=JOINT_TYPE_ITEMS, default="FIXED")
    joint_body_a: PointerProperty(name="Body A", description="First rigid body; empty means the world anchor", type=bpy.types.Object)
    joint_body_b: PointerProperty(name="Body B", description="Second rigid body; None means the world anchor", type=bpy.types.Object)
    joint_linear_limit_mode_x: EnumProperty(name="Linear X Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_linear_limit_mode_y: EnumProperty(name="Linear Y Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_linear_limit_mode_z: EnumProperty(name="Linear Z Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_angular_limit_mode_x: EnumProperty(name="Angular X Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_angular_limit_mode_y: EnumProperty(name="Angular Y Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_angular_limit_mode_z: EnumProperty(name="Angular Z Mode", items=JOINT_LIMIT_MODE_ITEMS, default="LOCKED")
    joint_linear_lower: FloatVectorProperty(name="Linear Lower", description="Lower linear limits in the joint frame", default=(-1.0, -1.0, -1.0), size=3, subtype="XYZ_LENGTH")
    joint_linear_upper: FloatVectorProperty(name="Linear Upper", description="Upper linear limits in the joint frame", default=(1.0, 1.0, 1.0), size=3, subtype="XYZ_LENGTH")
    joint_angular_lower: FloatVectorProperty(name="Angular Lower", description="Lower angular limits in radians", default=(-math.pi, -math.pi, -math.pi), size=3, subtype="EULER")
    joint_angular_upper: FloatVectorProperty(name="Angular Upper", description="Upper angular limits in radians", default=(math.pi, math.pi, math.pi), size=3, subtype="EULER")
    joint_linear_compliance: FloatVectorProperty(name="Linear Compliance", description="Per-axis linear XPBD compliance", default=(0.0, 0.0, 0.0), size=3, min=0.0, max=1.0, precision=8)
    joint_angular_compliance: FloatVectorProperty(name="Angular Compliance", description="Per-axis angular XPBD compliance", default=(0.0, 0.0, 0.0), size=3, min=0.0, max=1.0, precision=8)
    joint_damping: FloatVectorProperty(name="Joint Damping", description="Per-axis linear XYZ and angular XYZ damping", default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), size=6, min=0.0, max=100.0)
    joint_enable_motor: BoolProperty(name="Enable Motor / Drive", description="Enable per-axis XPBD drive targets", default=False)
    joint_motor_target_position: FloatVectorProperty(name="Drive Position", description="Target linear XYZ and angular XYZ positions", default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), size=6)
    joint_motor_target_velocity: FloatVectorProperty(name="Drive Velocity", description="Target linear XYZ and angular XYZ velocities", default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), size=6)
    joint_motor_stiffness: FloatVectorProperty(name="Drive Stiffness", description="Per-axis motor/drive stiffness", default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), size=6, min=0.0, max=1e9)
    joint_breakable: BoolProperty(name="Breakable", description="Break this joint when force or torque exceeds its threshold", default=False)
    joint_break_force: FloatProperty(name="Break Force", description="Joint break force threshold", default=0.0, min=0.0, max=1e9)
    joint_break_torque: FloatProperty(name="Break Torque", description="Joint break torque threshold", default=0.0, min=0.0, max=1e9)

    # Phase 3: opt-in cloth plasticity and topology tearing.
    cloth_enable_plasticity: BoolProperty(name="Enable Cloth Plasticity", description="Persist stretch and bend deformation after yield", default=False)
    cloth_stretch_yield: FloatProperty(name="Stretch Yield", description="Stretch strain at which plastic creep begins", default=0.10, min=0.0, max=10.0)
    cloth_stretch_plastic_rate: FloatProperty(name="Stretch Plastic Rate", description="Stretch plastic creep rate", default=0.10, min=0.0, max=10.0)
    cloth_stretch_plastic_max: FloatProperty(name="Stretch Plastic Max", description="Maximum persistent stretch strain", default=0.50, min=0.0, max=10.0)
    cloth_bend_yield: FloatProperty(name="Bend Yield Angle", description="Bend angle at which plastic creep begins", default=0.35, min=0.0, max=math.pi)
    cloth_bend_plastic_rate: FloatProperty(name="Bend Plastic Rate", description="Bend plastic creep rate", default=0.10, min=0.0, max=10.0)
    cloth_bend_plastic_max: FloatProperty(name="Bend Plastic Max", description="Maximum persistent bend offset", default=1.0, min=0.0, max=math.pi * 2.0)
    cloth_enable_tearing: BoolProperty(name="Enable Tearing", description="Break overstressed stretch and bend constraints", default=False)
    cloth_tear_stretch_threshold: FloatProperty(name="Tear Stretch Threshold", description="Length divided by rest length that triggers a tear in tension (1.25 means 25% longer)", default=2.0, min=1.0, max=100.0)
    cloth_tear_bend_threshold: FloatProperty(name="Tear Bend Threshold", description="Bend angle at which a constraint breaks", default=1.5, min=0.0, max=math.pi * 2.0)
    cloth_max_tears_per_frame: IntProperty(name="Max Tears per Frame", description="Upper bound on deterministic topology edits per frame", default=64, min=1, max=100000)
    cloth_enable_topology_split: BoolProperty(name="Split Torn Vertices", description="Apply render-topology vertex splits at frame boundaries", default=True)

    # Phase 3: opt-in Cosserat rod frames for torsion-preserving hair.
    hair_enable_cosserat: BoolProperty(name="Enable Cosserat Twist", description="Preserve per-segment bend and twist with material frames", default=False)
    hair_cosserat_stretch_shear_compliance: FloatProperty(name="Stretch-Shear Compliance", default=1e-6, min=0.0, max=1.0, precision=8)
    hair_cosserat_bend_compliance: FloatProperty(name="Cosserat Bend Compliance", default=1e-6, min=0.0, max=1.0, precision=8)
    hair_cosserat_twist_compliance: FloatProperty(name="Cosserat Twist Compliance", default=1e-6, min=0.0, max=1.0, precision=8)
    hair_cosserat_angular_damping: FloatProperty(name="Angular Damping", default=0.05, min=0.0, max=10.0)
    hair_cosserat_frame_inertia_scale: FloatProperty(name="Frame Inertia Scale", default=1.0, min=0.0, max=100.0)
    hair_cosserat_rest_twist_rate: FloatProperty(name="Rest Twist Rate", default=0.0, min=-100.0, max=100.0, subtype="ANGLE")

    # Read-only runtime telemetry & stability self-check stored for UI display
    stat_last_ms: FloatProperty(name="Last GPU Step (ms)", default=0.0)
    stat_sim_verts: IntProperty(name="Welded Particles", default=0)
    stat_constraints: IntProperty(name="Total Constraints", default=0)
    stat_colors: IntProperty(name="GS Graph Colors", default=0)
    stat_baked_frames: IntProperty(name="Baked Frames", default=0)
    stat_max_stretch: FloatProperty(name="Max Edge Stretch Ratio", default=1.0)
    stat_max_stretch_frame: IntProperty(name="Peak Stretch Frame", default=0)
    stat_jitter_verts: IntProperty(name="Jittering Vertices", default=0)
    stat_max_jitter_mm: FloatProperty(name="Max Jitter Amplitude (mm)", default=0.0)
    stat_stability_passed: BoolProperty(name="Stability Self-Check Passed", default=True)
    stat_stability_summary: StringProperty(name="Stability Summary", default="")
    stat_collider_warning: BoolProperty(name="Collider Irregularity Warning", default=False)
    stat_collider_summary: StringProperty(name="Collider Topology Summary", default="")


def _on_backend_changed(self, _context) -> None:
    self.gpu_summary = ""


class GPUXPBD_SceneSettings(bpy.types.PropertyGroup):
    compute_backend: EnumProperty(
        name="Compute Backend",
        description="GPU compute backend: Auto prefers NVIDIA CUDA or Apple Silicon Metal fast path and falls back to Universal Vulkan Compute",
        items=_BACKEND_ITEMS_CB,
        default=0,
        update=_on_backend_changed,
    )
    adaptive_realtime: BoolProperty(
        name="Adaptive Realtime FPS",
        description="Automatically scale preview substeps during live playback to maintain Target FPS (offline .pc2 Bake always uses full quality)",
        default=False,
    )
    realtime_target_fps: IntProperty(
        name="Target FPS",
        description="Target viewport frame rate when Adaptive Realtime FPS is enabled",
        default=30,
        min=15,
        max=120,
    )
    live_grab_enabled: BoolProperty(
        name="Ctrl+LMB Cloth Grab",
        description="Hold Ctrl + Left Mouse Button in 3D Viewport during Live Drape to grab and sculpt cloth folds in real time (Mouse Wheel adjusts radius)",
        default=True,
    )
    live_grab_radius: FloatProperty(
        name="Grab Radius",
        description="3D brush radius for interactive Ctrl+LMB cloth grabbing during Live Drape",
        default=0.08,
        min=0.005,
        max=1.0,
        precision=3,
        subtype="DISTANCE",
    )
    live_running: BoolProperty(
        name="Live Simulation Running",
        default=False,
    )
    live_object_name: StringProperty(
        name="Live Active Object",
        default="",
    )
    bake_running: BoolProperty(
        name="Modal Bake Running",
        default=False,
    )
    bake_progress_text: StringProperty(
        name="Bake Progress",
        default="",
    )
    gpu_summary: StringProperty(
        name="GPU Device Summary",
        default="",
    )


def _poll_world_domain(_self, obj) -> bool:
    return obj.type == "EMPTY" and obj.empty_display_type == "CUBE"


def _on_world_backend_changed(self, _context) -> None:
    self.stat_backend_summary = ""


def _on_world_live_playback_changed(self, context) -> None:
    from .core.world_session import get_live_world_session, set_live_world_session

    scene = getattr(context, "scene", None)
    if scene is None:
        return
    if not self.live_playback:
        sess = get_live_world_session(scene)
        if sess is not None:
            set_live_world_session(scene, None)


class GPUXPBD_WorldSettings(bpy.types.PropertyGroup):
    backend: EnumProperty(
        name="World Backend",
        description="Compute backend for the Unified XPBD Multi-Physics World (Auto prefers Metal on macOS, CUDA on Win/Linux, fallback Vulkan)",
        items=_BACKEND_ITEMS_CB,
        default=0,
        update=_on_world_backend_changed,
    )
    substeps: IntProperty(
        name="World Substeps",
        description="Unified multi-physics substeps per frame shared across cloth, hair, fluid, and 6-DOF rigid bodies",
        default=4,
        min=1,
        max=64,
    )
    solver_iterations: IntProperty(
        name="Solver Iterations",
        description="Unified XPBD constraint & coupling solver iterations per substep",
        default=4,
        min=1,
        max=32,
    )
    use_scene_gravity: BoolProperty(
        name="Use Scene Gravity",
        description="Inherit world gravity acceleration from Blender Scene gravity settings",
        default=True,
    )
    gravity: FloatVectorProperty(
        name="World Gravity",
        description="Custom world-space gravity acceleration (m/s²) when Use Scene Gravity is off",
        default=(0.0, 0.0, -9.81),
        size=3,
        subtype="ACCELERATION",
    )

    # Fluid domain & PBF parameters
    fluid_domain: PointerProperty(
        name="World Fluid Domain",
        description="Optional unrotated cube Empty bounding the Unified World fluid volume (auto-fitted if unset)",
        type=bpy.types.Object,
        poll=_poll_world_domain,
    )
    fluid_spacing: FloatProperty(
        name="Fluid Spacing",
        description="Initial fluid particle lattice spacing in meters",
        default=0.06,
        min=0.002,
        max=1.0,
        precision=4,
        subtype="DISTANCE",
    )
    fluid_rest_density: FloatProperty(
        name="Fluid Rest Density",
        description="PBF kernel rest density target for calm hydrostatic water",
        default=6.0,
        min=0.1,
        max=1000.0,
    )
    fluid_compliance: FloatProperty(
        name="Fluid Compliance",
        description="XPBD fluid density compliance (higher = softer, calmer hydrostatic water)",
        default=0.01,
        min=0.0,
        max=1.0,
        precision=6,
    )
    fluid_viscosity: FloatProperty(
        name="Fluid Viscosity",
        description="XSPH velocity smoothing blend for fluid cohesion",
        default=0.08,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    fluid_vorticity: FloatProperty(
        name="Fluid Vorticity",
        description="Vorticity confinement strength restoring fluid eddies and wakes",
        default=0.15,
        min=0.0,
        max=5.0,
    )
    fluid_pair_separation: FloatProperty(
        name="Pair Separation Ratio",
        description="Short-range fluid anti-clustering separation ratio relative to particle spacing",
        default=0.5,
        min=0.0,
        max=2.0,
    )
    fluid_initial_velocity: FloatVectorProperty(
        name="Fluid Initial Velocity",
        description="Default initial world velocity for Fluid Source particles",
        default=(0.0, 0.0, 0.0),
        size=3,
        subtype="VELOCITY",
    )
    fluid_max_particles: IntProperty(
        name="Fluid Max Particles",
        description="Dynamic fluid particle pool cap when continuous inflow emitters are active",
        default=200_000,
        min=1_000,
        max=5_000_000,
    )

    # Two-Way Coupling Matrix & Physical Wetness
    enable_fluid_cloth: BoolProperty(
        name="Fluid <-> Cloth",
        description="Enable two-way momentum, drag, and wetness coupling between fluid and cloth",
        default=True,
    )
    enable_fluid_hair: BoolProperty(
        name="Fluid <-> Hair",
        description="Enable two-way drag, buoyancy, and wetness coupling between fluid and hair strands",
        default=True,
    )
    enable_cloth_rigid: BoolProperty(
        name="Cloth <-> 6-DOF Rigid",
        description="Enable two-way 6-DOF contact & attachment coupling between cloth and dynamic rigid bodies",
        default=True,
    )
    enable_hair_rigid: BoolProperty(
        name="Hair <-> 6-DOF Rigid",
        description="Enable two-way 6-DOF contact & attachment coupling between hair strands and dynamic rigid bodies",
        default=True,
    )
    fluid_cloth_compliance: FloatProperty(
        name="Fluid-Cloth Compliance",
        description="XPBD contact compliance for fluid-surface coupling",
        default=1e-6,
        min=0.0,
        max=1.0,
        precision=7,
    )
    fluid_cloth_drag: FloatProperty(
        name="Fluid-Cloth Drag",
        description="Two-way viscous velocity coupling strength between fluid and cloth/hair",
        default=2.0,
        min=0.0,
        max=20.0,
    )
    fluid_buoyancy: FloatProperty(
        name="Fluid Buoyancy",
        description="Upward buoyancy lift applied to submerged cloth/hair particles",
        default=0.25,
        min=-2.0,
        max=5.0,
    )
    wetness_rate: FloatProperty(
        name="Wetness Rate",
        description="Rate at which fluid contact accumulates physical wetness [0..1] on cloth/hair vertices",
        default=2.5,
        min=0.0,
        max=20.0,
    )
    wetness_mass_scale: FloatProperty(
        name="Wetness Mass Scale",
        description="Extra gravity weight multiplier when cloth/hair wetness reaches 1.0 (heavier wet sag)",
        default=1.5,
        min=0.0,
        max=10.0,
    )
    max_effective_mass_ratio: FloatProperty(
        name="Max Mass Ratio",
        description="Maximum effective fluid-to-cloth mass ratio clamp for unconditional stability",
        default=8.0,
        min=1.0,
        max=64.0,
    )
    cloth_rigid_compliance: FloatProperty(
        name="Cloth-Rigid Compliance",
        description="XPBD contact compliance between cloth/hair and 6-DOF rigid bodies",
        default=1e-7,
        min=0.0,
        max=1.0,
        precision=7,
    )
    cloth_rigid_friction: FloatProperty(
        name="Cloth-Rigid Friction",
        description="Tangential friction & attachment velocity damping between cloth/hair and rigid bodies",
        default=0.25,
        min=0.0,
        max=5.0,
    )
    max_rigid_mass_ratio: FloatProperty(
        name="Max Rigid Mass Ratio",
        description="Maximum effective cloth-to-rigid mass ratio clamp in the 6x6 Schur solver",
        default=12.0,
        min=1.0,
        max=64.0,
    )
    max_position_correction: FloatProperty(
        name="Max Correction Step",
        description="Per-substep coupling position correction safety clamp in meters",
        default=0.05,
        min=0.001,
        max=1.0,
        precision=4,
        subtype="DISTANCE",
    )

    # Playback & Bake controls
    live_playback: BoolProperty(
        name="Live Unified Playback",
        description="Step the Unified XPBD Multi-Physics World live on Blender timeline playback (Spacebar)",
        default=False,
        update=_on_world_live_playback_changed,
    )
    use_custom_frame_range: BoolProperty(
        name="Custom Bake Range",
        description="Override Scene Start/End frames when baking the Unified XPBD World",
        default=False,
    )
    bake_frame_start: IntProperty(name="Bake Start", default=1, min=0)
    bake_frame_end: IntProperty(name="Bake End", default=120, min=1)
    liquid_result: PointerProperty(type=bpy.types.Object, options={"HIDDEN"})

    # Runtime telemetry
    bake_running: BoolProperty(name="Unified Bake Running", default=False)
    bake_progress_text: StringProperty(name="Unified Bake Progress", default="")
    stat_backend_summary: StringProperty(name="World Backend Summary", default="")
    stat_last_ms: FloatProperty(name="Last World Step (ms)", default=0.0)
    stat_particles: IntProperty(name="World Particles", default=0)
    stat_rigids: IntProperty(name="World Rigid Bodies", default=0)
    stat_max_wetness: FloatProperty(name="Peak Wetness", default=0.0)


def _on_ui_language_changed(self, context) -> None:
    if getattr(context, "screen", None) is not None:
        for area in context.screen.areas:
            area.tag_redraw()


class GPUXPBD_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_DOMAIN

    ui_language: EnumProperty(
        name="Interface Language",
        description="Choose GPU XPBD World UI language (Automatic follows Blender's global Interface > Translation setting)",
        items=LANGUAGE_ENUM_ITEMS,
        default="AUTO",
        update=_on_ui_language_changed,
    )

    def draw(self, _context) -> None:
        from .i18n import get_ui_language, tr_iface

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        explicit = get_ui_language() != "AUTO"
        layout.prop(
            self,
            "ui_language",
            text=tr_iface("Interface Language") if explicit else "Interface Language",
            translate=not explicit,
        )
        if self.ui_language != "AUTO":
            row = layout.row()
            row.operator(
                "gpuxpbd.sync_blender_language",
                text=tr_iface("Apply to Blender Global Language"),
                translate=False,
                icon="WORLD",
            )
