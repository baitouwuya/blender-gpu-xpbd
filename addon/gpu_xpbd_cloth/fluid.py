# SPDX-License-Identifier: GPL-2.0-or-later
"""GPU liquid domain setup, 6-DOF rigid/obstacle/emitter controls, and cancellable cache bake."""

from __future__ import annotations

import math

import bmesh
import bpy
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty
from mathutils import Vector

from .core.fluid_binding import (
    FLUID_BACKEND_NAME,
    FLUID_MAX_DENSITY_RATIO,
    FLUID_MAX_PARTICLES,
    FLUID_MIN_DENSITY_RATIO,
    FLUID_MIN_SPHERE_RADIUS,
    fluid_library_path,
    require_cuda_liquid,
)
from .core.fluid_scene import DISPLAY_MODIFIER, LiquidBake, domain_bounds, liquid_display_input, source_bounds
from .i18n import tr_iface, tr_rpt
from .ui import GPUXPBD_PanelBase, _label, _op, _prop


def _is_baked_output(obj) -> bool:
    return bool(
        obj.get("gpuxpbd_liquid_result", False)
        or obj.get("gpuxpbd_liquid_sphere_result", False)
        or obj.get("gpuxpbd_liquid_body_result", False)
    )


def _source_poll(_self, obj):
    return obj.type == "MESH" and not _is_baked_output(obj)


def _domain_poll(_self, obj):
    return obj.type == "EMPTY" and obj.empty_display_type == "CUBE"


def _body_poll(_self, obj):
    if _is_baked_output(obj):
        return False
    return (obj.type == "EMPTY" and obj.empty_display_type == "SPHERE") or obj.type == "MESH"


def _outflow_poll(_self, obj):
    return obj.type in ("MESH", "EMPTY") and not _is_baked_output(obj)


class GPUXPBD_LiquidSettings(bpy.types.PropertyGroup):
    source: PointerProperty(
        name="Liquid Source",
        type=bpy.types.Object,
        poll=_source_poll,
        description="Optional closed mesh sampled at the first frame",
    )
    domain: PointerProperty(
        name="Liquid Domain",
        type=bpy.types.Object,
        poll=_domain_poll,
        description="Unrotated cube Empty defining the closed liquid container",
    )
    inflow: PointerProperty(
        name="Inflow Emitter",
        type=bpy.types.Object,
        poll=_source_poll,
        description="Optional nozzle mesh continuously emitting liquid particles",
    )
    inflow_collection: PointerProperty(
        name="Inflow Collection",
        type=bpy.types.Collection,
        description="Optional collection of nozzle meshes (override per object via gpuxpbd_inflow_velocity)",
    )
    inflow_velocity: FloatVectorProperty(
        name="Inflow Velocity",
        size=3,
        default=(0.0, 0.0, -2.2),
        subtype="VELOCITY",
        description="Initial velocity of emitted particles",
    )
    inflow_local_space: BoolProperty(
        name="Local Nozzle Axis",
        default=True,
        description="Rotate inflow velocity by the emitter object's orientation",
    )
    inflow_end_frame: IntProperty(
        name="Inflow End Frame",
        default=0,
        min=0,
        description="Stop emitting after this frame (0 emits through the entire bake)",
    )
    outflow: PointerProperty(
        name="Outflow Drain",
        type=bpy.types.Object,
        poll=_outflow_poll,
        description="Optional Mesh or Empty region that absorbs liquid particles and recycles slots",
    )
    outflow_collection: PointerProperty(
        name="Outflow Collection",
        type=bpy.types.Collection,
        description="Optional collection of drain meshes or Empties",
    )
    obstacle: PointerProperty(
        name="Static Obstacle",
        type=bpy.types.Object,
        poll=_source_poll,
        description="Optional static triangle mesh collider inside the domain",
    )
    obstacle_collection: PointerProperty(
        name="Obstacle Collection",
        type=bpy.types.Collection,
        description="Optional collection of static triangle mesh obstacles",
    )
    obstacle_friction: FloatProperty(
        name="Obstacle Friction",
        default=0.12,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Tangential velocity damping along static mesh obstacles",
    )
    obstacle_margin: FloatProperty(
        name="Obstacle Margin",
        default=0.0,
        min=0.0,
        max=2.0,
        precision=3,
        description="Extra collision clearance on static obstacles, in particle spacings",
    )
    sphere: PointerProperty(
        name="Floating Body",
        type=bpy.types.Object,
        poll=_body_poll,
        description="Optional sphere Empty or closed mesh for two-way 6-DOF buoyancy and torque",
    )
    rigid_collection: PointerProperty(
        name="Rigid Bodies",
        type=bpy.types.Collection,
        description="Optional collection of closed meshes or sphere Empties (up to 16 bodies)",
    )
    sphere_density: FloatProperty(
        name="Relative Density",
        default=0.35,
        min=FLUID_MIN_DENSITY_RATIO,
        max=FLUID_MAX_DENSITY_RATIO,
        soft_max=3.0,
        description="Rigid body density divided by liquid density (override per object via gpuxpbd_density_ratio)",
    )
    body_friction: FloatProperty(
        name="Hydrodynamic Drag",
        default=0.08,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Reciprocal boundary-layer viscous coupling between liquid and rigid bodies",
    )
    result: PointerProperty(type=bpy.types.Object, options={"HIDDEN"})
    spacing: FloatProperty(
        name="Particle Spacing",
        default=0.075,
        min=0.00001,
        soft_max=1.0,
        precision=4,
        subtype="DISTANCE",
        unit="LENGTH",
        description="Initial spacing in Blender units; lower values use more particles",
    )
    max_particles: IntProperty(
        name="Max Particles",
        default=120_000,
        min=1_000,
        max=FLUID_MAX_PARTICLES,
        description="Maximum particle pool capacity when continuous inflow emitters are active",
    )
    initial_velocity: FloatVectorProperty(
        name="Initial Velocity",
        size=3,
        default=(0.0, 0.0, 0.0),
        subtype="VELOCITY",
        description="Initial particle velocity in world axes, in Blender units per second",
    )
    compliance: FloatProperty(
        name="Density Compliance",
        default=1e-6,
        min=0.0,
        max=1.0,
        soft_max=0.001,
        precision=7,
        description="XPBD density compliance; lower values resist compression more",
    )
    viscosity: FloatProperty(
        name="Viscosity Blend",
        default=0.08,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="XSPH velocity smoothing per frame",
    )
    vorticity: FloatProperty(
        name="Vorticity Confinement",
        default=0.15,
        min=0.0,
        max=5.0,
        soft_max=1.5,
        description="Restores rotational eddies and energetic wakes damped by numerical viscosity",
    )
    surface_tension: FloatProperty(
        name="Anti-Clustering",
        default=0.08,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Short-range pair separation stiffness preventing particle clumping under impact",
    )
    substeps: IntProperty(name="Liquid Substeps", default=5, min=1, max=32)
    iterations: IntProperty(name="Density Iterations", default=3, min=1, max=16)


class GPUXPBD_OT_create_liquid_domain(bpy.types.Operator):
    bl_idname = "gpuxpbd.create_liquid_domain"
    bl_label = "Fit Liquid Domain"
    bl_description = "Create a box container around the liquid source or inflow emitter"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        cfg = context.scene.gpuxpbd_liquid
        seed = cfg.source or cfg.inflow or context.active_object
        return context.mode == "OBJECT" and seed is not None and _source_poll(None, seed) and _active_bake is None

    def execute(self, context):
        scene = context.scene
        cfg = scene.gpuxpbd_liquid
        seed = cfg.source or cfg.inflow or context.active_object
        if scene.objects.get(seed.name) != seed:
            self.report({"ERROR"}, tr_rpt("Choose a mesh in this scene as the liquid source"))
            return {"CANCELLED"}
        lo, hi = source_bounds(seed, context.evaluated_depsgraph_get())
        extent = hi - lo
        largest = max(extent)
        if not all(math.isfinite(x) and x > 0 for x in extent) or largest <= 1e-5:
            self.report({"ERROR"}, tr_rpt("Liquid source must have nonzero volume"))
            return {"CANCELLED"}
        e = Vector(max(x, largest / 8) for x in extent)
        lo -= Vector((0.35 * e.x, 0.50 * e.y, 1.25 * e.z))
        hi += Vector((1.50 * e.x, 0.50 * e.y, 0.50 * e.z))
        ob = bpy.data.objects.new("XPBD Liquid Domain", None)
        ob.empty_display_type = "CUBE"
        ob.empty_display_size = 1.0
        ob.location = (lo + hi) * 0.5
        ob.scale = (hi - lo) * 0.5
        (context.collection or scene.collection).objects.link(ob)
        cfg.domain = ob
        if cfg.source is None and cfg.inflow is None:
            cfg.source = seed
        cfg.spacing = largest / 16
        return {"FINISHED"}


class GPUXPBD_OT_create_liquid_sphere(bpy.types.Operator):
    bl_idname = "gpuxpbd.create_liquid_sphere"
    bl_label = "Add Liquid Sphere"
    bl_description = "Create a sphere Empty for two-way liquid interaction"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        cfg = context.scene.gpuxpbd_liquid
        return (
            context.mode == "OBJECT"
            and cfg.domain is not None
            and (cfg.source is not None or cfg.inflow is not None)
            and _active_bake is None
        )

    def execute(self, context):
        scene = context.scene
        cfg = scene.gpuxpbd_liquid
        try:
            seed = cfg.source or cfg.inflow
            if seed is None or scene.objects.get(seed.name) != seed:
                raise ValueError("Choose a mesh in this scene as the liquid source")
            if scene.objects.get(cfg.domain.name) != cfg.domain:
                raise ValueError("Choose a liquid domain in this scene")
            depsgraph = context.evaluated_depsgraph_get()
            lower, size = domain_bounds(cfg.domain, depsgraph)
            lo, hi = source_bounds(seed, depsgraph)
            radius = min(4 * cfg.spacing, 0.23 * min(size))
            if radius < FLUID_MIN_SPHERE_RADIUS * cfg.spacing:
                raise ValueError("Liquid sphere radius must span at least two particle spacings")
            center = (lo + hi) * 0.5
            center.z = hi.z + 1.5 * radius
            if not all(math.isfinite(c) for c in center):
                raise ValueError("Liquid source has non-finite coordinates")
            center = tuple(min(max(c, a + radius), a + d - radius) for c, a, d in zip(center, lower, size))
        except ValueError as exc:
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}
        ob = bpy.data.objects.new("XPBD Liquid Sphere", None)
        ob.empty_display_type = "SPHERE"
        ob.empty_display_size = radius
        ob.location = center
        (context.collection or scene.collection).objects.link(ob)
        cfg.sphere = ob
        return {"FINISHED"}


class GPUXPBD_OT_create_liquid_inflow(bpy.types.Operator):
    bl_idname = "gpuxpbd.create_liquid_inflow"
    bl_label = "Add Liquid Inflow"
    bl_description = "Create a circular nozzle emitter inside the upper liquid domain"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        cfg = context.scene.gpuxpbd_liquid
        return context.mode == "OBJECT" and cfg.domain is not None and _active_bake is None

    def execute(self, context):
        scene = context.scene
        cfg = scene.gpuxpbd_liquid
        try:
            if scene.objects.get(cfg.domain.name) != cfg.domain:
                raise ValueError("Choose a liquid domain in this scene")
            lower, size = domain_bounds(cfg.domain, context.evaluated_depsgraph_get())
        except ValueError as exc:
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}

        radius = max(1.8 * cfg.spacing, 0.08 * min(size.x, size.y))
        mesh = bpy.data.meshes.new("XPBD Liquid Inflow")
        bm = bmesh.new()
        try:
            bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=True, segments=24, radius=radius)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        ob = bpy.data.objects.new("XPBD Liquid Inflow", mesh)
        ob.location = (
            lower.x + 0.25 * size.x,
            lower.y + 0.50 * size.y,
            lower.z + size.z - max(2.0 * cfg.spacing, 0.12 * size.z),
        )
        ob.display_type = "WIRE"
        ob.hide_render = True
        (context.collection or scene.collection).objects.link(ob)
        cfg.inflow = ob
        return {"FINISHED"}


class GPUXPBD_OT_create_liquid_outflow(bpy.types.Operator):
    bl_idname = "gpuxpbd.create_liquid_outflow"
    bl_label = "Add Liquid Outflow"
    bl_description = "Create a box drain region near the floor of the liquid domain"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        cfg = context.scene.gpuxpbd_liquid
        return context.mode == "OBJECT" and cfg.domain is not None and _active_bake is None

    def execute(self, context):
        scene = context.scene
        cfg = scene.gpuxpbd_liquid
        try:
            if scene.objects.get(cfg.domain.name) != cfg.domain:
                raise ValueError("Choose a liquid domain in this scene")
            lower, size = domain_bounds(cfg.domain, context.evaluated_depsgraph_get())
        except ValueError as exc:
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}

        ob = bpy.data.objects.new("XPBD Liquid Outflow", None)
        ob.empty_display_type = "CUBE"
        ob.empty_display_size = 1.0
        half = Vector((0.14 * size.x, 0.35 * size.y, max(1.5 * cfg.spacing, 0.08 * size.z)))
        ob.scale = half
        ob.location = (lower.x + size.x - half.x, lower.y + 0.50 * size.y, lower.z + half.z)
        (context.collection or scene.collection).objects.link(ob)
        cfg.outflow = ob
        return {"FINISHED"}


_active_bake = None


def cancel_active_liquid_bake() -> None:
    if _active_bake is not None:
        _active_bake._close()


class GPUXPBD_OT_bake_liquid(bpy.types.Operator):
    bl_idname = "gpuxpbd.bake_liquid"
    bl_label = f"Bake {FLUID_BACKEND_NAME} Liquid"
    bl_description = f"Solve the scene frame range on {FLUID_BACKEND_NAME} and create a new cached liquid object"
    bl_options = {"REGISTER", "UNDO"}

    _bake = None
    _wm = None
    _timer = None

    @classmethod
    def poll(cls, context):
        cfg = context.scene.gpuxpbd_liquid
        if not bpy.data.is_saved:
            cls.poll_message_set(f"Save the blend file before baking {FLUID_BACKEND_NAME} liquid")
            return False
        if _active_bake is not None or context.scene.gpuxpbd.bake_running or context.scene.gpuxpbd.live_running:
            cls.poll_message_set("Another XPBD simulation is running")
            return False
        return (
            context.mode == "OBJECT"
            and cfg.domain is not None
            and (cfg.source is not None or cfg.inflow is not None or cfg.inflow_collection is not None)
        )

    def _start(self, context):
        require_cuda_liquid()
        self._bake = LiquidBake(context, context.scene.gpuxpbd_liquid)

    def _publish(self):
        result = self._bake.publish()
        self._bake.scene.gpuxpbd_liquid.result = result
        text = tr_rpt("Baked {particles:,} liquid particles over {frames} frames")
        self.report({"INFO"}, text.format(particles=self._bake.particle_summary_count, frames=self._bake.frames))

    def _close(self):
        global _active_bake
        if _active_bake is self:
            _active_bake = None
        try:
            if self._timer is not None:
                self._wm.event_timer_remove(self._timer)
                self._wm.progress_end()
        finally:
            self._timer = self._wm = None
            if self._bake is not None:
                bake, self._bake = self._bake, None
                try:
                    bake.close()
                except OSError as exc:
                    self.report(
                        {"WARNING"},
                        tr_rpt("Could not clean up the provisional liquid cache: {error}").format(error=exc),
                    )

    def execute(self, context):
        """Synchronous path for Blender background scripts."""
        try:
            self._start(context)
            while self._bake.done < self._bake.frames:
                self._bake.step()
            self._publish()
            return {"FINISHED"}
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}
        finally:
            self._close()

    def invoke(self, context, _event):
        global _active_bake
        if bpy.app.background or context.window is None:
            return self.execute(context)
        try:
            self._start(context)
            self._wm = context.window_manager
            self._timer = self._wm.event_timer_add(0.01, window=context.window)
            self._wm.progress_begin(0, self._bake.frames)
            self._wm.modal_handler_add(self)
            _active_bake = self
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self._close()
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}

    def modal(self, context, event):
        if self._bake is None:
            return {"CANCELLED"}
        if event.type == "ESC" or context.scene != self._bake.scene:
            self._close()
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"RUNNING_MODAL"}
        try:
            self._bake.step()
            self._wm.progress_update(self._bake.done)
            if self._bake.done == self._bake.frames:
                self._publish()
                self._close()
                return {"FINISHED"}
        except Exception as exc:
            self._close()
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def cancel(self, _context):
        self._close()


class GPUXPBD_PT_liquid(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_liquid"
    bl_label = f"{FLUID_BACKEND_NAME} Liquid"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 10

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.gpuxpbd_liquid
        if _active_bake is not None and _active_bake._bake.scene == context.scene:
            bake = _active_bake._bake
            text = tr_iface("Liquid: {done}/{frames} frames").format(done=bake.done, frames=bake.frames)
            _label(layout, text, raw_dynamic=True, icon="TIME")
            return

        settings = layout.column(align=True)
        path = fluid_library_path()
        if path is None or not path.is_file():
            _label(settings, f"{FLUID_BACKEND_NAME} liquid module unavailable", icon="ERROR")
            settings.enabled = False

        _prop(settings, cfg, "source")
        row = settings.row(align=True)
        _prop(row, cfg, "domain")
        _op(row, "gpuxpbd.create_liquid_domain", text="", icon="CUBE")
        _prop(settings, cfg, "spacing")
        if cfg.inflow is not None or cfg.inflow_collection is not None:
            _prop(settings, cfg, "max_particles")

        settings.separator()
        row = settings.row(align=True)
        _prop(row, cfg, "substeps", text="Substeps")
        _prop(row, cfg, "iterations", text="Density Iterations")
        _prop(settings, cfg, "compliance")
        _prop(settings, cfg, "viscosity")
        _prop(settings, cfg, "vorticity")
        _prop(settings, cfg, "surface_tension")
        _prop(settings, cfg, "initial_velocity")

        settings.separator()
        row = settings.row(align=True)
        _prop(row, cfg, "inflow")
        _op(row, "gpuxpbd.create_liquid_inflow", text="", icon="MOD_FLUIDSIM")
        _prop(settings, cfg, "inflow_collection")
        if cfg.inflow is not None or cfg.inflow_collection is not None:
            _prop(settings, cfg, "inflow_velocity")
            row_in = settings.row(align=True)
            _prop(row_in, cfg, "inflow_local_space")
            _prop(row_in, cfg, "inflow_end_frame")

        row = settings.row(align=True)
        _prop(row, cfg, "outflow")
        _op(row, "gpuxpbd.create_liquid_outflow", text="", icon="SELECT_SUBTRACT")
        _prop(settings, cfg, "outflow_collection")

        settings.separator()
        _prop(settings, cfg, "obstacle")
        _prop(settings, cfg, "obstacle_collection")
        if cfg.obstacle is not None or cfg.obstacle_collection is not None:
            row_obs = settings.row(align=True)
            _prop(row_obs, cfg, "obstacle_friction")
            _prop(row_obs, cfg, "obstacle_margin")

        settings.separator()
        row = settings.row(align=True)
        _prop(row, cfg, "sphere")
        _op(row, "gpuxpbd.create_liquid_sphere", text="", icon="MESH_UVSPHERE")
        _prop(settings, cfg, "rigid_collection")
        if cfg.sphere is not None or cfg.rigid_collection is not None:
            row_rb = settings.row(align=True)
            _prop(row_rb, cfg, "sphere_density")
            _prop(row_rb, cfg, "body_friction")

        settings.separator()
        _op(settings, GPUXPBD_OT_bake_liquid.bl_idname, text=GPUXPBD_OT_bake_liquid.bl_label, icon="MOD_FLUID")

        result = cfg.result
        if result is not None and result.name in context.scene.objects:
            layout.separator()
            _label(layout, result.name, raw_dynamic=True, icon="MESH_DATA")
            mod = result.modifiers.get(DISPLAY_MODIFIER)
            socket = liquid_display_input(mod, "Liquid Surface")
            if socket is not None:
                _prop(layout, socket, "value", text="Liquid Surface")
            smooth_socket = liquid_display_input(mod, "Surface Smooth")
            if smooth_socket is not None:
                _prop(layout, smooth_socket, "value", text="Surface Smooth")


LIQUID_CLASSES = (
    GPUXPBD_LiquidSettings,
    GPUXPBD_OT_create_liquid_domain,
    GPUXPBD_OT_create_liquid_sphere,
    GPUXPBD_OT_create_liquid_inflow,
    GPUXPBD_OT_create_liquid_outflow,
    GPUXPBD_OT_bake_liquid,
    GPUXPBD_PT_liquid,
)
