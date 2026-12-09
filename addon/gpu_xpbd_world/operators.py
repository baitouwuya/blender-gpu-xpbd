# SPDX-License-Identifier: GPL-2.0-or-later
"""
Blender 5.3 Operators for Unified GPU XPBD v1.0:
  - Offline .pc2 Point Cache Bake (Cloth/Hair/Multi-Physics via XPBDWorldSession)
  - Interactive Live Drape + Ctrl+LMB 3D Viewport Grab (via XPBDWorldSession + ClothGrabSession)
  - Shape Key Snapshot & Cache Management
  - Unified v1.0 GPU 10k-Vertex Benchmark (libgpu_xpbd_world)
  - Bilingual UI Language Switching (EN / Simplified Chinese)
"""

from __future__ import annotations

import time
from typing import Optional

import bpy
from bpy.props import StringProperty
from bpy_extras import view3d_utils
from mathutils import Vector
import numpy as np

from .core.extractor import is_rna_alive, world_to_local_points
from .core.pc2_io import (
    CACHE_MODIFIER_NAME,
    LIVE_SHAPEKEY_NAME,
    remove_mesh_cache_modifier,
)
from .core.realtime import AdaptiveStepController, ClothGrabSession
from .core.world_binding import (
    BACKEND_ENUM_TO_NAME,
    XPBD_CLOTH_FLAG_ENABLE_GROUND,
    XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION,
    XPBD_CLOTH_FLAG_ENABLE_TETHER,
    XPBD_CLOTH_FLAG_HARD_PINS,
    XpbdWorldClient,
)
from .core.world_session import XPBDWorldSession, has_active_world_sessions
from .i18n import effective_locale, set_ui_language, tr_iface, tr_rpt


def _ray_from_mouse(context, event):
    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return None, None
    coord = (event.mouse_region_x, event.mouse_region_y)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()
    return (
        np.array([origin.x, origin.y, origin.z], dtype=np.float32),
        np.array([direction.x, direction.y, direction.z], dtype=np.float32),
    )


def _ray_plane_hit(ray_origin: np.ndarray, ray_dir: np.ndarray, plane_point: np.ndarray, plane_normal: np.ndarray):
    denom = float(np.dot(ray_dir, plane_normal))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_point - ray_origin, plane_normal)) / denom
    if t <= 0.0:
        return None
    return (ray_origin + ray_dir * t).astype(np.float32)


def _view_forward(context) -> np.ndarray:
    rv3d = context.region_data
    if rv3d is None:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
    return np.array([v.x, v.y, v.z], dtype=np.float32)


def _sync_live_shapekey(obj: bpy.types.Object, local_pos: np.ndarray) -> None:
    if obj.type != "MESH" or not is_rna_alive(obj):
        return
    me = obj.data
    if len(me.vertices) != local_pos.shape[0]:
        return
    if me.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk = me.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
    if sk is None:
        sk = obj.shape_key_add(name=LIVE_SHAPEKEY_NAME, from_mix=False)
    sk.data.foreach_set("co", local_pos.ravel())
    sk.value = 1.0
    me.update()
    obj.update_tag()


class GPUXPBD_OT_bake_cache(bpy.types.Operator):
    bl_idname = "gpuxpbd.bake_cache"
    bl_label = "Bake GPU Cache (.pc2)"
    bl_description = "Simulate cloth/hair/world entities on GPU (libgpu_xpbd_world) and stream baked frames to .pc2 Mesh Cache"

    _timer = None
    _session: Optional[XPBDWorldSession] = None
    _scene = None
    _wm = None
    _area = None
    _saved_frame: int = 1
    _frame_prepared: bool = False
    _t0: float = 0.0

    @classmethod
    def poll(cls, context) -> bool:
        scene = context.scene
        if scene is None:
            return False
        scfg = getattr(scene, "gpuxpbd", None)
        wcfg = getattr(scene, "xpbd_world", None)
        if scfg is not None and (scfg.bake_running or scfg.live_running):
            return False
        if wcfg is not None and wcfg.bake_running:
            return False
        return not has_active_world_sessions()

    def _begin(self, context) -> bool:
        scene = context.scene
        wcfg = scene.xpbd_world
        self._first = int(wcfg.bake_frame_start if wcfg.use_custom_frame_range else scene.frame_start)
        self._last = int(wcfg.bake_frame_end if wcfg.use_custom_frame_range else scene.frame_end)
        if self._last < self._first:
            self.report({"ERROR"}, tr_rpt("End frame must be >= Start frame"))
            return False

        self._scene = scene
        self._wm = context.window_manager
        self._area = context.area
        self._saved_frame = int(scene.frame_current)
        self._frame_prepared = False
        self._t0 = time.perf_counter()
        scene.gpuxpbd.bake_running = wcfg.bake_running = True
        self._wm.progress_begin(0, 100)
        self._progress(0, tr_iface("Preparing GPU XPBD bake"))
        return True

    def _progress(self, percent, message):
        self._wm.progress_update(percent)
        self._scene.gpuxpbd.bake_progress_text = message
        self._scene.xpbd_world.bake_progress_text = message
        if is_rna_alive(self._area):
            self._area.header_text_set(message)
            self._area.tag_redraw()

    def _prepare_frame(self):
        from .geonodes import close_gn_timeline_session

        close_gn_timeline_session()
        self._frame_prepared = True
        self._scene.frame_set(self._first)
        self._progress(2, tr_iface("Extracting GPU XPBD simulation input"))

    def _step_progress(self, session):
        message = tr_iface("GPU XPBD Bake: Frame {cur}/{end} ({ms:.1f} ms)").format(
            cur=session.first + session.done - 1, end=session.last, ms=session._last_step_ms,
        )
        self._progress(5 + 90 * session.done / session.frames, message)

    def _publish(self):
        sess = self._session
        self._progress(95, tr_iface("Publishing GPU XPBD cache"))
        sess.publish_bake()
        self._wm.progress_update(100)
        elapsed = max(1e-4, time.perf_counter() - self._t0)
        reports = [tr_rpt("Baked {frames} frames in {sec:.2f}s ({fps:.1f} FPS)").format(
            frames=sess.done, sec=elapsed, fps=sess.done / elapsed,
        )]
        reports.extend(rec.stability_report.summary for rec in sess.cloths if rec.stability_report is not None)
        self.report({"INFO"}, " | ".join(reports))

    def _finish(self):
        scene, wm, area = self._scene, self._wm, self._area
        if scene is None:
            return
        self._scene = self._wm = self._area = None
        sess, self._session = self._session, None
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        try:
            if sess is not None:
                sess.close()
        finally:
            wm.progress_end()
            if is_rna_alive(scene):
                scene.gpuxpbd.bake_running = scene.xpbd_world.bake_running = False
                scene.gpuxpbd.bake_progress_text = scene.xpbd_world.bake_progress_text = ""
                if self._frame_prepared:
                    scene.frame_set(self._saved_frame)
            if is_rna_alive(area):
                area.header_text_set(None)
                area.tag_redraw()

    def execute(self, context):
        if not self._begin(context):
            return {"CANCELLED"}
        try:
            self._prepare_frame()
            self._session = XPBDWorldSession(context, mode="BAKE", frame_start=self._first, frame_end=self._last)
            sess = self._session
            self._step_progress(sess)
            for frame in range(self._first + 1, self._last + 1):
                self._scene.frame_set(frame)
                sess.step_frame(context.evaluated_depsgraph_get(), frame=frame)
                self._step_progress(sess)
            self._publish()
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            self._finish()
        return {"FINISHED"}

    def invoke(self, context, _event):
        if bpy.app.background or context.window is None:
            return self.execute(context)
        if not self._begin(context):
            return {"CANCELLED"}
        try:
            self._timer = self._wm.event_timer_add(0.01, window=context.window)
            self._wm.modal_handler_add(self)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            self._finish()
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def cancel(self, _context):
        self._finish()

    def modal(self, context, event):
        if event.type == "ESC" or context.scene != self._scene:
            self._finish()
            self.report({"WARNING"}, tr_rpt("GPU XPBD bake cancelled by user"))
            return {"CANCELLED"}
        if event.type != "TIMER" or getattr(event, "timer", self._timer) != self._timer:
            return {"PASS_THROUGH"}
        try:
            # Yield between startup phases so Blender can paint progress and
            # dispatch cancellation before sampling or constructing the world.
            if not self._frame_prepared:
                self._prepare_frame()
                return {"RUNNING_MODAL"}
            if self._session is None:
                self._session = XPBDWorldSession(context, mode="BAKE", frame_start=self._first, frame_end=self._last)
                self._step_progress(self._session)
                return {"RUNNING_MODAL"}
            sess = self._session
            if not sess.is_open:
                self._finish()
                return {"CANCELLED"}
            if sess.done < sess.frames:
                frame = sess.first + sess.done
                self._scene.frame_set(frame)
                sess.step_frame(context.evaluated_depsgraph_get(), frame=frame)
                self._step_progress(sess)
                return {"RUNNING_MODAL"}
            self._publish()
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            self._finish()
            return {"CANCELLED"}

        self._finish()
        return {"FINISHED"}


class GPUXPBD_OT_free_bake(bpy.types.Operator):
    bl_idname = "gpuxpbd.free_bake"
    bl_label = "Free GPU Cache"
    bl_description = "Remove GPU_XPBD_Cache Mesh Cache modifier and delete its .pc2 cache file"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type in ("MESH", "CURVES") and not has_active_world_sessions()

    def execute(self, context):
        from .geonodes import find_gn_cloth_binding

        ob = context.active_object
        removed = False
        b = find_gn_cloth_binding(ob)
        if b is not None:
            car = b.get_carrier_object()
            if car is not None and car.modifiers.get(CACHE_MODIFIER_NAME) is not None:
                remove_mesh_cache_modifier(car, delete_file=True)
                removed = True
            b.ensure_cache_active(False)
        if ob.type == "MESH" and ob.modifiers.get(CACHE_MODIFIER_NAME) is not None:
            remove_mesh_cache_modifier(ob, delete_file=True)
            removed = True
        if removed:
            self.report({"INFO"}, tr_rpt("Freed GPU XPBD cache on '{name}'").format(name=ob.name))
        else:
            self.report({"INFO"}, tr_rpt("No GPU XPBD cache found on '{name}'").format(name=ob.name))
        return {"FINISHED"}


class GPUXPBD_OT_live_simulate(bpy.types.Operator):
    bl_idname = "gpuxpbd.live_simulate"
    bl_label = "Interactive Live Drape (Ctrl+LMB Grab)"
    bl_description = "Start interactive real-time GPU XPBD drape with Ctrl+Left-Click 3D cloth grabbing (ESC to stop)"

    _timer = None
    _session: Optional[XPBDWorldSession] = None
    _adaptive: Optional[AdaptiveStepController] = None
    _grab: Optional[ClothGrabSession] = None
    _grab_obj: Optional[bpy.types.Object] = None
    _grab_plane_pt: Optional[np.ndarray] = None
    _grab_plane_norm: Optional[np.ndarray] = None

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        scene = context.scene
        if ob is None or scene is None:
            return False
        if scene.gpuxpbd.bake_running or scene.xpbd_world.bake_running:
            return False
        return ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def _stop(self, context) -> None:
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        if getattr(context, "area", None) is not None:
            context.area.header_text_set(None)

        scene = context.scene
        scene.gpuxpbd.live_running = False
        scene.gpuxpbd.live_object_name = ""

        if self._session is not None:
            sess = self._session
            self._session = None
            keep_drape = False
            if self._grab_obj is not None and is_rna_alive(self._grab_obj):
                keep_drape = bool(self._grab_obj.gpuxpbd.keep_live_drape_on_stop)
                if keep_drape:
                    wpos = sess.get_cloth_world_positions(self._grab_obj)
                    if wpos is not None:
                        local_pos = world_to_local_points(wpos, self._grab_obj.matrix_world)
                        _sync_live_shapekey(self._grab_obj, local_pos)
            sess.close(restore_live=True)
        self._grab = None
        self._grab_obj = None
        self._adaptive = None
        if getattr(context, "area", None) is not None:
            context.area.tag_redraw()

    def invoke(self, context, _event):
        from .geonodes import close_gn_timeline_session

        scene = context.scene
        if scene.gpuxpbd.live_running:
            self.report({"WARNING"}, tr_rpt("Live drape is already running"))
            return {"CANCELLED"}

        close_gn_timeline_session()
        ob = context.active_object
        try:
            self._session = XPBDWorldSession(context, mode="LIVE", frame_start=scene.frame_current)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self._adaptive = AdaptiveStepController()
        self._grab = ClothGrabSession()
        self._grab_obj = ob
        scene.gpuxpbd.live_running = True
        scene.gpuxpbd.live_object_name = ob.name

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 60.0, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        scene = context.scene
        if event.type == "ESC" or not scene.gpuxpbd.live_running:
            self._stop(context)
            return {"FINISHED"}
        if self._session is None or not self._session.is_open:
            self._stop(context)
            return {"CANCELLED"}

        # Interactive Ctrl+LMB 3D Cloth Grab
        if (
            scene.gpuxpbd.live_grab_enabled
            and self._grab is not None
            and self._grab_obj is not None
            and is_rna_alive(self._grab_obj)
        ):
            rec = self._session.get_cloth_record(self._grab_obj)
            if rec is not None:
                if event.type == "LEFTMOUSE" and event.value == "PRESS" and event.ctrl:
                    ro, rd = _ray_from_mouse(context, event)
                    wpos = self._session.get_cloth_world_positions(self._grab_obj)
                    if ro is not None and rd is not None and wpos is not None:
                        hit = self._grab.begin_grab(
                            wpos,
                            ro,
                            rd,
                            radius=float(scene.gpuxpbd.live_grab_radius),
                        )
                        if hit is not None:
                            self._grab_plane_pt = hit
                            self._grab_plane_norm = _view_forward(context)
                            return {"RUNNING_MODAL"}
                elif event.type == "MOUSEMOVE" and self._grab.active:
                    ro, rd = _ray_from_mouse(context, event)
                    if ro is not None and rd is not None and self._grab_plane_pt is not None and self._grab_plane_norm is not None:
                        pt = _ray_plane_hit(ro, rd, self._grab_plane_pt, self._grab_plane_norm)
                        if pt is not None:
                            wpos = self._session.get_cloth_world_positions(self._grab_obj)
                            if wpos is not None:
                                targets_xyz, mask = self._grab.compute_grab_targets(wpos, pt)
                                if targets_xyz is not None and mask is not None:
                                    xyzw = np.empty((wpos.shape[0], 4), dtype=np.float32)
                                    xyzw[:, :3] = targets_xyz
                                    xyzw[:, 3] = np.maximum(rec.mesh_data.pin_weights, mask)
                                    self._session.set_cloth_pin_override(self._grab_obj, xyzw)
                    return {"RUNNING_MODAL"}
                elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self._grab.active:
                    self._grab.end_grab()
                    self._session.clear_cloth_pin_overrides()
                    return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        t0 = time.perf_counter()
        wcfg = scene.xpbd_world
        scfg = scene.gpuxpbd
        base_sub = int(wcfg.substeps)
        base_it = int(wcfg.solver_iterations)
        eff_sub, eff_it, _ = (
            self._adaptive.resolve(base_sub, base_it, 1, bool(scfg.adaptive_realtime))
            if self._adaptive is not None
            else (base_sub, base_it, 1)
        )
        try:
            depsgraph = context.evaluated_depsgraph_get()
            self._session.step_frame(
                depsgraph,
                frame=scene.frame_current,
                substeps_override=eff_sub,
                iters_override=eff_it,
            )
            frame_ms = (time.perf_counter() - t0) * 1000.0
            if self._adaptive is not None:
                self._adaptive.record_frame_ms(frame_ms, bool(scfg.adaptive_realtime), int(scfg.realtime_target_fps))
            if getattr(context, "area", None) is not None:
                context.area.header_text_set(
                    tr_iface("GPU XPBD Live Drape | {ms:.1f} ms | Substeps {sub} | Ctrl+LMB Grab | ESC Stop").format(
                        ms=self._session._last_step_ms, sub=eff_sub
                    )
                )
                context.area.tag_redraw()
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            self._stop(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


class GPUXPBD_OT_clear_live_drape(bpy.types.Operator):
    bl_idname = "gpuxpbd.clear_live_drape"
    bl_label = "Reset Live Drape"
    bl_description = "Remove the temporary GPU_Live_Drape shape key and restore the base rest mesh"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return (
            ob is not None
            and ob.type == "MESH"
            and ob.data.shape_keys is not None
            and LIVE_SHAPEKEY_NAME in ob.data.shape_keys.key_blocks
        )

    def execute(self, context):
        ob = context.active_object
        sk = ob.data.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
        if sk is not None:
            ob.shape_key_remove(sk)
            ob.data.update()
        self.report({"INFO"}, tr_rpt("Cleared live drape shape key on '{name}'").format(name=ob.name))
        return {"FINISHED"}


class GPUXPBD_OT_save_drape_shapekey(bpy.types.Operator):
    bl_idname = "gpuxpbd.save_drape_shapekey"
    bl_label = "Save Drape to Shape Key"
    bl_description = "Snapshot the current evaluated cloth deformation into a permanent Blender Shape Key"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH"

    def execute(self, context):
        ob = context.active_object
        dg = context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        if me is None:
            return {"CANCELLED"}
        try:
            nv = len(me.vertices)
            if nv != len(ob.data.vertices):
                self.report({"ERROR"}, tr_rpt("Evaluated vertex count differs from base mesh; apply modifiers first"))
                return {"CANCELLED"}
            coords = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", coords)
        finally:
            ev.to_mesh_clear()

        if ob.data.shape_keys is None:
            ob.shape_key_add(name="Basis", from_mix=False)
        sk = ob.shape_key_add(name=f"GPU_Drape_F{context.scene.frame_current}", from_mix=False)
        sk.data.foreach_set("co", coords)
        sk.value = 1.0
        ob.data.update()
        self.report({"INFO"}, tr_rpt("Saved shape key '{name}'").format(name=sk.name))
        return {"FINISHED"}


class GPUXPBD_OT_benchmark_gpu(bpy.types.Operator):
    bl_idname = "gpuxpbd.benchmark_gpu"
    bl_label = "Check GPU & Run 10k-Vert Benchmark"
    bl_description = "Verify Unified XPBD v1.0 GPU backend (CUDA / Metal / Vulkan) and benchmark a 10,201-vertex cloth mesh"

    def execute(self, context):
        wcfg = context.scene.xpbd_world
        backend_pref = getattr(wcfg, "backend", "AUTO")

        n = 101
        xs, ys = np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(-0.5, 0.5, n))
        zs = np.ones_like(xs) * 1.2
        verts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=-1).astype(np.float32)

        r_idx = np.arange(n - 1, dtype=np.int32)[:, None]
        c_idx = np.arange(n - 1, dtype=np.int32)[None, :]
        i0 = r_idx * n + c_idx
        i1 = i0 + 1
        i2 = i0 + n
        i3 = i2 + 1
        t1 = np.stack([i0, i1, i3], axis=-1).reshape((-1, 3))
        t2 = np.stack([i0, i3, i2], axis=-1).reshape((-1, 3))
        tri_arr = np.ascontiguousarray(np.vstack([t1, t2]), dtype=np.uint32)

        pins = np.zeros(n * n, dtype=np.float32)
        pins[0] = 1.0
        pins[n - 1] = 1.0

        flags = (
            XPBD_CLOTH_FLAG_HARD_PINS
            | XPBD_CLOTH_FLAG_ENABLE_TETHER
            | XPBD_CLOTH_FLAG_ENABLE_SELF_COLLISION
            | XPBD_CLOTH_FLAG_ENABLE_GROUND
        )
        try:
            with XpbdWorldClient(
                backend=backend_pref,
                gravity=(0.0, 0.0, -9.81),
                fixed_dt=1.0 / 60.0,
                initial_particle_capacity=n * n,
                initial_rigid_capacity=4,
                initial_constraint_capacity=n * n * 8,
            ) as client:
                info = client.get_info()
                client.add_cloth(
                    positions_xyz=verts,
                    triangles=tri_arr,
                    pin_weights=pins,
                    flags=flags,
                    stretch_compliance=1e-6,
                    bend_compliance=0.02,
                    thickness=0.0025,
                    friction=0.25,
                )
                for _ in range(3):
                    client.step(dt=1.0 / 60.0, substeps=8, solver_iterations=3)
                step_ms = []
                for _ in range(12):
                    t0 = time.perf_counter()
                    client.step(dt=1.0 / 60.0, substeps=8, solver_iterations=3)
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            err_msg = tr_iface("Unavailable: {err}").format(err=str(exc))
            context.scene.gpuxpbd.gpu_summary = err_msg
            wcfg.stat_backend_summary = err_msg
            self.report({"ERROR"}, err_msg)
            return {"CANCELLED"}

        avg_ms = float(np.mean(step_ms))
        fps_eq = 1000.0 / max(0.01, avg_ms)
        bname = BACKEND_ENUM_TO_NAME.get(int(info.backend), str(info.backend))
        dev_name = info.device_name.decode("utf-8", errors="replace")
        summary = tr_iface("{name} ({arch}) | 10k cloth: {ms:.2f} ms/frame ({fps:.0f} FPS)").format(
            name=dev_name,
            arch=f"{bname} v10000",
            ms=avg_ms,
            fps=fps_eq,
        )
        context.scene.gpuxpbd.gpu_summary = summary
        wcfg.stat_backend_summary = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class GPUXPBD_OT_set_language(bpy.types.Operator):
    bl_idname = "gpuxpbd.set_language"
    bl_label = "Select UI Language"
    bl_description = "Switch GPU XPBD interface language"

    language: StringProperty(
        name="Language",
        default="AUTO",
    )

    def execute(self, context):
        set_ui_language(self.language)
        if getattr(context, "screen", None) is not None:
            for area in context.screen.areas:
                area.tag_redraw()
        return {"FINISHED"}


class GPUXPBD_OT_sync_blender_language(bpy.types.Operator):
    bl_idname = "gpuxpbd.sync_blender_language"
    bl_label = "Apply to Blender Global Language"
    bl_description = "Apply the selected language to Blender's global Interface & Tooltip translation settings"

    def execute(self, context):
        loc = effective_locale()
        view = context.preferences.view
        view.language = loc
        if loc != "en_US":
            view.use_translate_interface = True
            view.use_translate_tooltips = True
        if getattr(context, "screen", None) is not None:
            for area in context.screen.areas:
                area.tag_redraw()
        return {"FINISHED"}
