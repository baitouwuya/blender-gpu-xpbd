# SPDX-License-Identifier: GPL-2.0-or-later
"""Operators and live timeline handlers for Unified XPBD Multi-Physics World (v1.0)."""

from __future__ import annotations

import math

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

from .core.extractor import is_rna_alive
from .core.fluid_scene import source_bounds
from .core.world_session import (
    XPBDWorldSession,
    close_all_world_sessions,
    discover_world_entities,
    free_unified_world_bake,
    get_live_world_session,
    set_live_world_session,
)
from .i18n import tr_rpt

_active_world_bake = None
_in_frame_handler = False


def cancel_active_world_bake() -> None:
    if _active_world_bake is not None:
        _active_world_bake._close()


@persistent
def on_world_load_pre(_dummy) -> None:
    """Release all Unified XPBD World sessions & mapped buffers before reloading a .blend."""
    cancel_active_world_bake()
    close_all_world_sessions(restore_live=False)


@persistent
def on_world_frame_change_post(scene, depsgraph) -> None:
    """Drive realtime Unified XPBD World playback directly on the Blender timeline."""
    global _in_frame_handler
    if _in_frame_handler or _active_world_bake is not None:
        return
    if scene is None or not is_rna_alive(scene) or not hasattr(scene, "xpbd_world"):
        return
    wcfg = scene.xpbd_world
    if not wcfg.live_playback or wcfg.bake_running:
        return

    _in_frame_handler = True
    try:
        frame = int(scene.frame_current)
        sess = get_live_world_session(scene)
        start_f = int(scene.frame_start)
        if sess is None or frame <= start_f or frame < sess.last_frame:
            if sess is not None:
                set_live_world_session(scene, None)
            sess = XPBDWorldSession(bpy.context, mode="LIVE", frame_start=start_f, frame_end=int(scene.frame_end))
            sess.last_frame = frame
            set_live_world_session(scene, sess)
            return

        steps = max(1, min(4, frame - sess.last_frame))
        dg = depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get()
        for k in range(steps):
            sess.step_frame(dg, frame=sess.last_frame + k + 1)
        sess.last_frame = frame
    except Exception:
        set_live_world_session(scene, None)
        wcfg.live_playback = False
    finally:
        _in_frame_handler = False


class GPUXPBD_OT_create_world_domain(bpy.types.Operator):
    bl_idname = "gpuxpbd.create_world_domain"
    bl_label = "Fit World Fluid Domain"
    bl_description = "Create a cube Empty domain framing fluid sources, cloth, and rigid bodies in the scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        wcfg = scene.xpbd_world
        roster = discover_world_entities(scene)
        seeds = [*roster["FLUID_SOURCE"], *roster["FLUID_INFLOW"], *roster["CLOTH"], *roster["RIGID_DYNAMIC"]]
        if not seeds and context.active_object is not None and context.active_object.type == "MESH":
            seeds = [context.active_object]
        if not seeds:
            self.report({"ERROR"}, tr_rpt("Add at least one Fluid Source, Cloth, or Rigid Body first"))
            return {"CANCELLED"}

        depsgraph = context.evaluated_depsgraph_get()
        lows, highs = [], []
        for ob in seeds:
            lo, hi = source_bounds(ob, depsgraph)
            lows.append(lo)
            highs.append(hi)
        lo = Vector((min(p.x for p in lows), min(p.y for p in lows), min(p.z for p in lows)))
        hi = Vector((max(p.x for p in highs), max(p.y for p in highs), max(p.z for p in highs)))
        extent = hi - lo
        pad = max(0.35, float(wcfg.fluid_spacing) * 6.0)
        lo -= Vector((pad, pad, pad))
        hi += Vector((pad, pad, pad))
        half = (hi - lo) * 0.5
        if any(not math.isfinite(x) or x <= 1e-4 for x in half):
            self.report({"ERROR"}, tr_rpt("Computed world fluid domain has degenerate bounds"))
            return {"CANCELLED"}

        ob = bpy.data.objects.new("XPBD World Domain", None)
        ob.empty_display_type = "CUBE"
        ob.empty_display_size = 1.0
        ob.location = (lo + hi) * 0.5
        ob.scale = half
        (context.collection or scene.collection).objects.link(ob)
        wcfg.fluid_domain = ob
        return {"FINISHED"}


class GPUXPBD_OT_toggle_unified_live(bpy.types.Operator):
    bl_idname = "gpuxpbd.toggle_unified_live"
    bl_label = "Live Unified Playback"
    bl_description = "Toggle realtime Unified XPBD Multi-Physics playback on the Blender timeline (Spacebar)"
    bl_options = {"REGISTER"}

    def execute(self, context):
        scene = context.scene
        wcfg = scene.xpbd_world
        if wcfg.live_playback:
            wcfg.live_playback = False
            set_live_world_session(scene, None)
            self.report({"INFO"}, tr_rpt("Stopped Live Unified Playback"))
            return {"FINISHED"}

        try:
            sess = XPBDWorldSession(context, mode="LIVE", frame_start=scene.frame_start, frame_end=scene.frame_end)
            sess.last_frame = int(scene.frame_current)
            set_live_world_session(scene, sess)
            wcfg.live_playback = True
            self.report({"INFO"}, tr_rpt("Live Unified Playback active — press Spacebar to play"))
            return {"FINISHED"}
        except Exception as exc:
            set_live_world_session(scene, None)
            wcfg.live_playback = False
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}


class GPUXPBD_OT_reset_unified_world(bpy.types.Operator):
    bl_idname = "gpuxpbd.reset_unified_world"
    bl_label = "Reset Live World"
    bl_description = "Reset live Unified XPBD World state and restore rest poses"
    bl_options = {"REGISTER"}

    def execute(self, context):
        scene = context.scene
        scene.xpbd_world.live_playback = False
        set_live_world_session(scene, None)
        self.report({"INFO"}, tr_rpt("Reset Unified XPBD World live session"))
        return {"FINISHED"}


class GPUXPBD_OT_free_unified_bake(bpy.types.Operator):
    bl_idname = "gpuxpbd.free_unified_bake"
    bl_label = "Free Unified Bake"
    bl_description = "Remove baked Unified XPBD World .pc2 caches and generated liquid object"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        set_live_world_session(scene, None)
        removed = free_unified_world_bake(scene)
        self.report({"INFO"}, tr_rpt("Freed {count} Unified XPBD World cache items").format(count=removed))
        return {"FINISHED"}


class GPUXPBD_OT_bake_unified_world(bpy.types.Operator):
    bl_idname = "gpuxpbd.bake_unified_world"
    bl_label = "Bake Unified World"
    bl_description = "Bake all coupled Cloth, Hair, Fluid, and 6-DOF Rigid Body entities in one unified GPU simulation"
    bl_options = {"REGISTER", "UNDO"}

    _session: XPBDWorldSession | None = None
    _wm = None
    _timer = None
    _saved_frame: int = 1
    _saved_subframe: float = 0.0

    @classmethod
    def poll(cls, context):
        if _active_world_bake is not None or context.scene.xpbd_world.bake_running:
            cls.poll_message_set("Unified XPBD World bake is already running")
            return False
        return context.mode == "OBJECT"

    def _start(self, context) -> None:
        scene = context.scene
        wcfg = scene.xpbd_world
        wcfg.live_playback = False
        set_live_world_session(scene, None)

        self._saved_frame = int(scene.frame_current)
        self._saved_subframe = float(scene.frame_subframe)
        f_start = int(wcfg.bake_frame_start if wcfg.use_custom_frame_range else scene.frame_start)
        f_end = int(wcfg.bake_frame_end if wcfg.use_custom_frame_range else scene.frame_end)
        if f_end < f_start:
            raise ValueError("Bake end frame must be >= start frame")

        scene.frame_set(f_start)
        self._session = XPBDWorldSession(context, mode="BAKE", frame_start=f_start, frame_end=f_end)
        wcfg.bake_running = True
        wcfg.bake_progress_text = f"1/{self._session.frames}"

    def _step_one(self, context) -> bool:
        assert self._session is not None
        if self._session.done >= self._session.frames:
            return True
        cur_frame = self._session.first + self._session.done
        self._session.scene.frame_set(cur_frame)
        depsgraph = context.evaluated_depsgraph_get()
        self._session.step_frame(depsgraph, frame=cur_frame)
        self._session.wcfg.bake_progress_text = f"{self._session.done}/{self._session.frames}"
        return self._session.done >= self._session.frames

    def _publish(self) -> None:
        assert self._session is not None
        self._session.publish_bake()
        msg = tr_rpt("Baked Unified World: {frames} frames ({particles:,} particles, {rigids} rigids)")
        self.report(
            {"INFO"},
            msg.format(
                frames=self._session.frames,
                particles=int(self._session.wcfg.stat_particles),
                rigids=int(self._session.wcfg.stat_rigids),
            ),
        )

    def _close(self) -> None:
        global _active_world_bake
        if _active_world_bake is self:
            _active_world_bake = None
        try:
            if self._timer is not None and self._wm is not None:
                self._wm.event_timer_remove(self._timer)
                self._wm.progress_end()
        finally:
            self._timer = None
            self._wm = None
            if self._session is not None:
                sess, self._session = self._session, None
                scene = sess.scene
                if is_rna_alive(scene):
                    scene.xpbd_world.bake_running = False
                    scene.xpbd_world.bake_progress_text = ""
                    try:
                        scene.frame_set(self._saved_frame, subframe=self._saved_subframe)
                    except Exception:
                        pass
                sess.close(restore_live=False)

    def execute(self, context):
        """Synchronous bake path for headless Blender / Python scripts."""
        try:
            self._start(context)
            while not self._step_one(context):
                pass
            self._publish()
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}
        finally:
            self._close()

    def invoke(self, context, _event):
        global _active_world_bake
        if bpy.app.background or context.window is None:
            return self.execute(context)
        try:
            self._start(context)
            self._wm = context.window_manager
            self._timer = self._wm.event_timer_add(0.01, window=context.window)
            self._wm.progress_begin(0, self._session.frames)
            self._wm.modal_handler_add(self)
            _active_world_bake = self
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self._close()
            self.report({"ERROR"}, tr_rpt(str(exc)))
            return {"CANCELLED"}

    def modal(self, context, event):
        if self._session is None:
            return {"CANCELLED"}
        if event.type == "ESC" or context.scene != self._session.scene:
            self._close()
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"RUNNING_MODAL"}
        try:
            finished = self._step_one(context)
            if self._wm is not None:
                self._wm.progress_update(self._session.done)
            if finished:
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


class GPUXPBD_OT_quick_setup_world_entity(bpy.types.Operator):
    bl_idname = "gpuxpbd.quick_setup_world_entity"
    bl_label = "Quick Setup World Entity"
    bl_description = "Quickly create and configure a Unified XPBD World entity or coupled multi-physics demo"
    bl_options = {"REGISTER", "UNDO"}

    setup_kind: bpy.props.EnumProperty(
        name="Setup Kind",
        items=[
            ("FLUID_DOMAIN", "Fluid Domain", "Create a cube Empty domain for fluid simulation"),
            ("FLUID_INFLOW", "Fluid Inflow", "Create a nozzle cube emitting continuous fluid"),
            ("FLUID_OUTFLOW", "Fluid Outflow", "Create a drain region removing fluid particles"),
            ("RIGID_DYNAMIC", "6-DOF Rigid Body", "Create a dynamic 6-DOF rigid sphere/cube"),
            ("COUPLED_DEMO", "Coupled Demo", "Create a waterfall + hanging cloth + rigid body coupled scene"),
        ],
        default="FLUID_DOMAIN",
    )

    def execute(self, context):
        import bmesh

        scene = context.scene
        col = context.collection or scene.collection
        kind = self.setup_kind

        def _make_cube(name: str, loc, scale, subdiv: int = 0) -> bpy.types.Object:
            me = bpy.data.meshes.new(name)
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new(name, me)
            ob.location = loc
            ob.scale = scale
            col.objects.link(ob)
            return ob

        if kind == "FLUID_DOMAIN":
            ob = bpy.data.objects.new("XPBD World Domain", None)
            ob.empty_display_type = "CUBE"
            ob.empty_display_size = 1.0
            ob.location = (0.0, 0.0, 1.0)
            ob.scale = (1.5, 1.5, 1.2)
            col.objects.link(ob)
            scene.xpbd_world.fluid_domain = ob
        elif kind == "FLUID_INFLOW":
            ob = _make_cube("XPBD Fluid Inflow", (0.0, 0.0, 1.6), (0.35, 0.35, 0.15))
            ob.gpuxpbd.role = "FLUID_INFLOW"
            ob["gpuxpbd_inflow_velocity"] = (0.0, 0.0, -2.5)
        elif kind == "FLUID_OUTFLOW":
            ob = bpy.data.objects.new("XPBD Fluid Outflow", None)
            ob.empty_display_type = "CUBE"
            ob.empty_display_size = 0.5
            ob.location = (0.0, 0.0, 0.1)
            ob.scale = (1.0, 1.0, 0.2)
            col.objects.link(ob)
            ob.gpuxpbd.role = "FLUID_OUTFLOW"
        elif kind == "RIGID_DYNAMIC":
            ob = _make_cube("XPBD Rigid Body", (0.0, 0.0, 0.9), (0.3, 0.3, 0.3))
            ob.gpuxpbd.role = "RIGID_DYNAMIC"
            ob.gpuxpbd.rigid_density_ratio = 0.55
        elif kind == "COUPLED_DEMO":
            dom = bpy.data.objects.new("XPBD Demo Domain", None)
            dom.empty_display_type = "CUBE"
            dom.empty_display_size = 1.0
            dom.location = (0.0, 0.0, 1.0)
            dom.scale = (1.4, 1.4, 1.2)
            col.objects.link(dom)
            scene.xpbd_world.fluid_domain = dom

            src = _make_cube("XPBD Demo Fluid", (0.0, 0.0, 1.55), (0.55, 0.55, 0.35))
            src.gpuxpbd.role = "FLUID_SOURCE"

            me_c = bpy.data.meshes.new("XPBD Demo Cloth")
            bm_c = bmesh.new()
            bmesh.ops.create_grid(bm_c, x_segments=14, y_segments=14, size=0.55)
            bm_c.to_mesh(me_c)
            bm_c.free()
            cloth = bpy.data.objects.new("XPBD Demo Cloth", me_c)
            cloth.location = (0.0, 0.0, 0.95)
            col.objects.link(cloth)
            vg = cloth.vertex_groups.new(name="Pin")
            vg.add([0, 14], 1.0, "REPLACE")
            cloth.gpuxpbd.role = "CLOTH"
            cloth.gpuxpbd.pin_group = "Pin"

            rb = _make_cube("XPBD Demo Rigid", (0.25, 0.0, 0.45), (0.24, 0.24, 0.24))
            rb.gpuxpbd.role = "RIGID_DYNAMIC"
            rb.gpuxpbd.rigid_density_ratio = 0.55

        self.report({"INFO"}, tr_rpt("Created Unified XPBD World setup: {kind}").format(kind=kind))
        return {"FINISHED"}


WORLD_OPERATOR_CLASSES = (
    GPUXPBD_OT_create_world_domain,
    GPUXPBD_OT_quick_setup_world_entity,
    GPUXPBD_OT_toggle_unified_live,
    GPUXPBD_OT_reset_unified_world,
    GPUXPBD_OT_free_unified_bake,
    GPUXPBD_OT_bake_unified_world,
)


def register_world_handlers() -> None:
    if on_world_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(on_world_frame_change_post)
    if on_world_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(on_world_load_pre)


def unregister_world_handlers() -> None:
    cancel_active_world_bake()
    if on_world_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(on_world_frame_change_post)
    if on_world_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(on_world_load_pre)
