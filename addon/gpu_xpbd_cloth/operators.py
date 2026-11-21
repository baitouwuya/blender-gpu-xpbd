# SPDX-License-Identifier: GPL-2.0-or-later
"""
Blender 5.3 Operators for High-Speed GPU Timeline Baking (Synchronous & Cancellable Modal),
Real-Time Multi-Garment & Armature Live Draping, Shape-Key Capture, and RTX CUDA Benchmarking.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import bpy
from bpy.props import StringProperty
import numpy as np

from .core.binding import GpuClothSolver, GpuXpbdParams, query_gpu_device
from .core.diagnostics import analyze_collider_topology
from .core.extractor import is_rna_alive, world_to_local_points
from .core.pc2_io import (
    CACHE_MODIFIER_NAME,
    LIVE_SHAPEKEY_NAME,
    POST_CLOTH_MODIFIER_TYPES,
    remove_mesh_cache_modifier,
)
from .core.realtime import ClothGrabSession
from .core.session import BakeFinalizeSummary, SimulationSession
from .i18n import effective_locale, set_ui_language, tr_iface, tr_rpt


def _ray_from_view3d_mouse(context, event) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Computes a world-space 3D picking ray `(origin, unit_dir)` when cursor is inside a VIEW_3D window."""
    screen = getattr(context, "screen", None)
    if screen is None:
        return None
    mx, my = int(event.mouse_x), int(event.mouse_y)
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        if not (area.x <= mx < area.x + area.width and area.y <= my < area.y + area.height):
            continue
        rv3d = getattr(area.spaces.active, "region_3d", None)
        if rv3d is None:
            continue
        for region in area.regions:
            if region.type == "WINDOW" and (
                region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height
            ):
                from bpy_extras import view3d_utils

                coord = (mx - region.x, my - region.y)
                orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
                vec = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
                orig_np = np.asarray(orig, dtype=np.float32)
                dir_np = np.asarray(vec, dtype=np.float32)
                nrm = float(np.linalg.norm(dir_np))
                if nrm > 1e-8:
                    return orig_np, dir_np / nrm
    return None


def _ensure_live_shapekey(obj: bpy.types.Object) -> bpy.types.ShapeKey:
    me: bpy.types.Mesh = obj.data
    if me.shape_keys is None or not me.shape_keys.key_blocks:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk = me.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
    if sk is None:
        sk = obj.shape_key_add(name=LIVE_SHAPEKEY_NAME, from_mix=False)
    sk.mute = False
    sk.slider_min = 0.0
    sk.slider_max = 1.0
    sk.value = 1.0
    return sk


def _emit_bake_report(
    op: bpy.types.Operator,
    summary: BakeFinalizeSummary,
    elapsed_s: float,
    extra_warnings: List[str],
    cancelled: bool = False,
) -> None:
    co_tag = (
        tr_rpt(" ({n} garments)").format(n=summary.num_garments)
        if summary.num_garments > 1
        else ""
    )
    fps_val = 1000.0 / max(0.01, summary.avg_step_ms)
    if cancelled:
        perf_msg = tr_rpt(
            "Cancelled bake at {frames}f{co_tag} in {elapsed:.2f}s ({ms:.2f} ms/f, {fps:.0f} FPS)"
        ).format(
            frames=summary.total_frames,
            co_tag=co_tag,
            elapsed=elapsed_s,
            ms=summary.avg_step_ms,
            fps=fps_val,
        )
    else:
        perf_msg = tr_rpt(
            "Baked {frames}f{co_tag} in {elapsed:.2f}s ({ms:.2f} ms/f, {fps:.0f} FPS)"
        ).format(
            frames=summary.total_frames,
            co_tag=co_tag,
            elapsed=elapsed_s,
            ms=summary.avg_step_ms,
            fps=fps_val,
        )
    warn_parts: List[str] = []
    if summary.warning_summary:
        warn_parts.append(summary.warning_summary)
    if summary.num_garments > 1:
        for w in extra_warnings:
            if w not in summary.warning_summary:
                warn_parts.append(w)
    warn_tail = f" | {' ; '.join(warn_parts)}" if warn_parts else ""

    if not summary.primary_stability.passed:
        op.report({"WARNING"}, f"{perf_msg} | {summary.primary_stability.summary}{warn_tail}")
    elif summary.has_any_warning or extra_warnings or cancelled:
        op.report({"WARNING"}, f"{perf_msg} | {summary.primary_stability.summary}{warn_tail}")
    else:
        op.report({"INFO"}, f"{perf_msg} | {summary.primary_stability.summary} -> {summary.primary_pc2_path.name}")


class GPUXPBD_OT_bake_cache(bpy.types.Operator):
    bl_idname = "gpuxpbd.bake_cache"
    bl_label = "Bake GPU Cloth Cache"
    bl_description = "Simulate garment(s) on GPU via XPBD (CUDA / Metal / Vulkan) and bind non-destructive .pc2 Mesh Cache (ESC to cancel)"
    bl_options = {"REGISTER"}

    _timer: Optional[bpy.types.Timer] = None
    _session: Optional[SimulationSession] = None
    _f_curr: int = 1
    _f_end: int = 1
    _orig_frame: int = 1
    _t0: float = 0.0
    _missing_warnings: Sequence[str] = ()

    @classmethod
    def poll(cls, context) -> bool:
        from .geonodes import has_active_gn_cloth

        ob = context.active_object
        scfg = context.scene.gpuxpbd
        return (
            ob is not None
            and ob.type in ("MESH", "CURVES")
            and getattr(ob, "gpuxpbd", None) is not None
            and (ob.gpuxpbd.role in ("CLOTH", "HAIR") or has_active_gn_cloth(ob))
            and not scfg.live_running
            and not scfg.bake_running
        )

    def execute(self, context):
        """Synchronous execution path (used by headless CLI, Python scripts, and batch pipelines)."""
        scene = context.scene
        obj = context.active_object

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        f_start = int(scene.frame_start)
        f_end = int(scene.frame_end)
        if f_end < f_start:
            self.report({"ERROR"}, tr_rpt("Scene frame_end must be >= frame_start"))
            return {"CANCELLED"}

        orig_frame = scene.frame_current
        total_frames = f_end - f_start + 1
        wm = context.window_manager
        wm.progress_begin(0, total_frames)
        t0 = time.perf_counter()

        scene.gpuxpbd.bake_running = True
        try:
            try:
                with SimulationSession(context, obj, for_bake=True, f_start=f_start) as session:
                    session.open(context)
                    missing_warns = session.collect_all_missing_group_warnings()
                    for idx, frame in enumerate(range(f_start, f_end + 1)):
                        session.step_bake_frame(context, frame)
                        wm.progress_update(idx + 1)
                    summary = session.finalize_bake(total_frames)
            finally:
                scene.frame_set(orig_frame)
        except Exception as exc:
            self.report({"ERROR"}, tr_rpt("GPU XPBD Bake failed: {err}").format(err=exc))
            return {"CANCELLED"}
        finally:
            scene.gpuxpbd.bake_running = False
            wm.progress_end()

        _emit_bake_report(self, summary, time.perf_counter() - t0, missing_warns, cancelled=False)
        return {"FINISHED"}

    def invoke(self, context, _event):
        """Interactive non-blocking modal execution path when clicked in 3D Viewport UI (ESC cancellable)."""
        if bpy.app.background or context.window is None:
            return self.execute(context)

        scene = context.scene
        obj = context.active_object
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        f_start = int(scene.frame_start)
        f_end = int(scene.frame_end)
        if f_end < f_start:
            self.report({"ERROR"}, tr_rpt("Scene frame_end must be >= frame_start"))
            return {"CANCELLED"}

        self._orig_frame = scene.frame_current
        self._f_curr = f_start
        self._f_end = f_end
        self._t0 = time.perf_counter()

        try:
            self._session = SimulationSession(context, obj, for_bake=True, f_start=f_start)
            self._session.open(context)
            self._missing_warnings = self._session.collect_all_missing_group_warnings()
        except Exception as exc:
            if self._session is not None:
                self._session.close()
                self._session = None
            scene.frame_set(self._orig_frame)
            self.report({"ERROR"}, tr_rpt("GPU XPBD Bake failed: {err}").format(err=exc))
            return {"CANCELLED"}

        total_frames = f_end - f_start + 1
        scene.gpuxpbd.bake_running = True
        scene.gpuxpbd.bake_progress_text = tr_iface("Baking {done}/{total} (ESC to cancel)").format(
            done=0,
            total=total_frames,
        )

        wm = context.window_manager
        wm.progress_begin(0, total_frames)
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        scene = getattr(context, "scene", None)
        if not is_rna_alive(scene) or self._session is None or not self._session.are_objects_valid(scene):
            self._abort_modal(context)
            return {"CANCELLED"}

        if event.type == "ESC" or not scene.gpuxpbd.bake_running:
            baked = max(0, self._f_curr - int(scene.frame_start))
            self._finish_modal(context, baked_frames=baked, cancelled=True)
            return {"FINISHED"}

        if event.type == "TIMER":
            f_start = int(scene.frame_start)
            total_frames = self._f_end - f_start + 1
            slice_deadline = time.perf_counter() + 0.035

            try:
                while self._f_curr <= self._f_end:
                    if not self._session.are_objects_valid(scene):
                        raise RuntimeError(
                            tr_rpt("Participating scene object was removed or invalidated during bake")
                        )
                    self._session.step_bake_frame(context, self._f_curr)
                    self._f_curr += 1
                    if time.perf_counter() >= slice_deadline:
                        break
            except Exception as exc:
                self._abort_modal(context)
                self.report({"ERROR"}, tr_rpt("GPU XPBD Bake failed: {err}").format(err=exc))
                return {"CANCELLED"}

            done = self._f_curr - f_start
            context.window_manager.progress_update(done)
            scene.gpuxpbd.bake_progress_text = tr_iface("Baking {done}/{total} (ESC to cancel)").format(
                done=done,
                total=total_frames,
            )
            if getattr(context, "screen", None) is not None:
                for area in context.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()

            if self._f_curr > self._f_end:
                self._finish_modal(context, baked_frames=total_frames, cancelled=False)
                return {"FINISHED"}

        return {"PASS_THROUGH"}

    def _finish_modal(self, context, baked_frames: int, cancelled: bool) -> None:
        wm = getattr(context, "window_manager", None)
        if wm is not None and is_rna_alive(wm):
            if self._timer is not None:
                try:
                    wm.event_timer_remove(self._timer)
                except Exception:
                    pass
                self._timer = None
            try:
                wm.progress_end()
            except Exception:
                pass

        scene = getattr(context, "scene", None)
        scene_ok = is_rna_alive(scene)
        if scene_ok:
            scene.gpuxpbd.bake_running = False
            scene.gpuxpbd.bake_progress_text = ""

        if self._session is not None:
            try:
                if baked_frames > 0 and scene_ok and self._session.are_objects_valid(scene):
                    summary = self._session.finalize_bake(baked_frames)
                    scene.frame_set(self._orig_frame)
                    _emit_bake_report(
                        self,
                        summary,
                        time.perf_counter() - self._t0,
                        list(self._missing_warnings),
                        cancelled=cancelled,
                    )
                else:
                    self._session.close()
                    if scene_ok:
                        scene.frame_set(self._orig_frame)
                    self.report({"INFO"}, tr_rpt("GPU XPBD Bake cancelled before frame 1"))
            finally:
                self._session.close()
                self._session = None

    def _abort_modal(self, context) -> None:
        wm = getattr(context, "window_manager", None)
        if wm is not None and is_rna_alive(wm):
            if self._timer is not None:
                try:
                    wm.event_timer_remove(self._timer)
                except Exception:
                    pass
                self._timer = None
            try:
                wm.progress_end()
            except Exception:
                pass

        if self._session is not None:
            self._session.close()
            self._session = None

        scene = getattr(context, "scene", None)
        if is_rna_alive(scene):
            scene.gpuxpbd.bake_running = False
            scene.gpuxpbd.bake_progress_text = ""
            try:
                scene.frame_set(self._orig_frame)
            except Exception:
                pass


class GPUXPBD_OT_cancel_bake(bpy.types.Operator):
    bl_idname = "gpuxpbd.cancel_bake"
    bl_label = "Cancel GPU Bake"
    bl_description = "Stop active GPU cloth cache bake and keep frames baked so far"

    def execute(self, context):
        context.scene.gpuxpbd.bake_running = False
        return {"FINISHED"}


class GPUXPBD_OT_free_bake(bpy.types.Operator):
    bl_idname = "gpuxpbd.free_bake"
    bl_label = "Free GPU Cache"
    bl_description = "Remove baked GPU_XPBD_Cache modifier and delete its .pc2 cache file"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        from .geonodes import find_gn_cloth_binding, has_baked_curves_cache

        ob = context.active_object
        if ob is None or ob.type not in ("MESH", "CURVES"):
            return False
        if ob.type == "CURVES":
            if has_baked_curves_cache(ob):
                return True
        elif CACHE_MODIFIER_NAME in ob.modifiers:
            return True
        gn_b = find_gn_cloth_binding(ob)
        return gn_b is not None and gn_b.has_baked_pc2_modifier()

    def execute(self, context):
        from .geonodes import (
            close_gn_timeline_session,
            find_gn_cloth_binding,
            remove_curves_cache_modifier,
        )

        obj = context.active_object
        close_gn_timeline_session()
        if obj.type == "CURVES":
            remove_curves_cache_modifier(obj, delete_file=True)
        else:
            remove_mesh_cache_modifier(obj, delete_file=True)
        gn_b = find_gn_cloth_binding(obj)
        if gn_b is not None:
            car = gn_b.get_carrier_object()
            if car is not None:
                remove_mesh_cache_modifier(car, delete_file=True)
            gn_b.set_value("_Cache Active", False)
            obj.update_tag()
        obj.gpuxpbd.stat_baked_frames = 0
        context.view_layer.update()
        self.report({"INFO"}, tr_rpt("Cleared GPU cloth cache on '{name}'").format(name=obj.name))
        return {"FINISHED"}


class GPUXPBD_OT_live_simulate(bpy.types.Operator):
    bl_idname = "gpuxpbd.live_simulate"
    bl_label = "Start Live GPU Drape"
    bl_description = "Interactive real-time GPU XPBD simulation in 3D Viewport with Ctrl+LMB cloth grabbing, multi-garment & Armature support (ESC to stop)"
    bl_options = {"REGISTER"}

    _timer: Optional[bpy.types.Timer] = None
    _session: Optional[SimulationSession] = None
    _muted_mods: Sequence[Tuple[str, str, bool]] = ()
    _grab: Optional[ClothGrabSession] = None
    _grab_ray: Optional[Tuple[np.ndarray, np.ndarray]] = None
    _last_sim_world: Optional[np.ndarray] = None

    @classmethod
    def poll(cls, context) -> bool:
        from .geonodes import has_active_gn_cloth

        ob = context.active_object
        return (
            ob is not None
            and ob.type in ("MESH", "CURVES")
            and getattr(ob, "gpuxpbd", None) is not None
            and (ob.gpuxpbd.role in ("CLOTH", "HAIR") or has_active_gn_cloth(ob))
            and not context.scene.gpuxpbd.bake_running
        )

    def invoke(self, context, _event):
        from .geonodes import ensure_curves_cache_modifier, update_gn_carrier_frame

        scene = context.scene
        if scene.gpuxpbd.live_running:
            scene.gpuxpbd.live_running = False
            return {"FINISHED"}

        obj = context.active_object
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        self._muted_mods = []
        self._grab = ClothGrabSession()
        self._grab_ray = None
        self._last_sim_world = None
        try:
            self._session = SimulationSession(context, obj, for_bake=False, f_start=scene.frame_current)
            self._session.open(context)

            assert self._session.solver is not None
            st = self._session.solver.get_stats()
            coll_rep = analyze_collider_topology(st)
            if self._session.pin_buf is not None:
                self._last_sim_world = self._session.pin_buf.copy()

            for gi, (g, cd, (r0, r1)) in enumerate(
                zip(self._session.garment_objs, self._session.cloth_datas, self._session.render_slices)
            ):
                car = self._session.gn_carriers[gi]
                gn_b = self._session.gn_bindings[gi]
                if car is not None and gn_b is not None:
                    init_ratios = (
                        np.ones(r1 - r0, dtype=np.float32) if gn_b.needs_residual_error() else None
                    )
                    update_gn_carrier_frame(car, cd.rest_world_pos, init_ratios)
                    gn_b.ensure_cache_active(True)
                elif car is not None and g.type == "CURVES":
                    update_gn_carrier_frame(car, cd.rest_world_pos, None)
                    ensure_curves_cache_modifier(
                        g,
                        carrier_obj=car,
                        active=True,
                        deform_on_surface=bool(g.gpuxpbd.hair_deform_on_surface),
                    )
                else:
                    for m in g.modifiers:
                        if (m.name == CACHE_MODIFIER_NAME or m.type == "ARMATURE") and m.show_viewport:
                            self._muted_mods.append((g.name, m.name, True))
                            m.show_viewport = False

                    sk = _ensure_live_shapekey(g)
                    local_init = world_to_local_points(cd.rest_world_pos, g.matrix_world)
                    sk.data.foreach_set("co", local_init.ravel())
                    g.data.update()

                gcfg = g.gpuxpbd
                notes: List[str] = []
                m_warn = self._session.format_missing_groups_warning(gi)
                if m_warn:
                    notes.append(m_warn)
                if coll_rep.has_collider and coll_rep.summary:
                    notes.append(coll_rep.summary)
                if self._session.num_garments > 1:
                    others = [o.name for o in self._session.garment_objs if o != g]
                    notes.append(tr_iface("Co-simulated with {names}").format(names=", ".join(others)))

                gcfg.stat_sim_verts = st.num_sim_verts if self._session.num_garments == 1 else (r1 - r0)
                gcfg.stat_constraints = (
                    st.num_stretch_constraints + st.num_bend_constraints + st.num_sew_constraints
                )
                gcfg.stat_colors = st.num_stretch_colors
                gcfg.stat_collider_warning = bool(m_warn) or coll_rep.has_warning
                gcfg.stat_collider_summary = " | ".join(notes)

            all_missing = self._session.collect_all_missing_group_warnings()
            if all_missing:
                self.report({"WARNING"}, " ; ".join(all_missing))
            elif coll_rep.has_warning:
                self.report({"WARNING"}, coll_rep.summary)

        except Exception as exc:
            self._cleanup(context, restore_drape=True)
            self.report({"ERROR"}, tr_rpt("Could not start Live GPU Sim: {err}").format(err=exc))
            return {"CANCELLED"}

        scene.gpuxpbd.live_running = True
        label = (
            f"{obj.name} +{self._session.num_garments - 1}"
            if self._session.num_garments > 1
            else obj.name
        )
        scene.gpuxpbd.live_object_name = label

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 60.0, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        scene = getattr(context, "scene", None)
        if not is_rna_alive(scene) or self._session is None or not self._session.are_objects_valid(scene):
            self._cleanup(context, restore_drape=False)
            return {"FINISHED"}

        if not scene.gpuxpbd.live_running or event.type == "ESC":
            keep = True
            if is_rna_alive(self._session.primary_obj):
                keep = self._session.primary_obj.gpuxpbd.keep_live_drape_on_stop
            self._cleanup(context, restore_drape=not keep)
            return {"FINISHED"}

        # Interactive Ctrl + LMB 3D cloth grabbing & fold sculpting
        if self._grab is not None and self._session.solver is not None and self._session.comb_pin is not None:
            if (
                event.type == "LEFTMOUSE"
                and event.value == "PRESS"
                and event.ctrl
                and scene.gpuxpbd.live_grab_enabled
                and self._last_sim_world is not None
            ):
                ray = _ray_from_view3d_mouse(context, event)
                if ray is not None:
                    merged_pins = self._grab.begin_pick(
                        self._last_sim_world,
                        self._session.comb_pin,
                        ray[0],
                        ray[1],
                        radius=scene.gpuxpbd.live_grab_radius,
                    )
                    if merged_pins is not None:
                        self._session.solver.set_pin_weights(merged_pins)
                        self._grab_ray = ray
                        return {"RUNNING_MODAL"}

            if self._grab.active:
                if event.type in ("MOUSEMOVE", "INBETWEEN_MOUSEMOVE"):
                    ray = _ray_from_view3d_mouse(context, event)
                    if ray is not None:
                        self._grab_ray = ray
                    return {"RUNNING_MODAL"}
                if event.type == "WHEELUPMOUSE" and event.value == "PRESS":
                    scene.gpuxpbd.live_grab_radius = min(1.0, scene.gpuxpbd.live_grab_radius * 1.15)
                    return {"RUNNING_MODAL"}
                if event.type == "WHEELDOWNMOUSE" and event.value == "PRESS":
                    scene.gpuxpbd.live_grab_radius = max(0.005, scene.gpuxpbd.live_grab_radius / 1.15)
                    return {"RUNNING_MODAL"}
                if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                    restored = self._grab.end_grab(self._session.comb_pin)
                    self._session.solver.set_pin_weights(restored)
                    self._grab_ray = None
                    return {"RUNNING_MODAL"}

        if event.type == "TIMER":
            from .geonodes import update_gn_carrier_frame

            t_live0 = time.perf_counter()
            try:
                grab_cb = None
                if self._grab is not None and self._grab.active and self._grab_ray is not None:
                    r_orig, r_dir = self._grab_ray
                    grab_cb = lambda pbuf: self._grab.update_target(pbuf, r_orig, r_dir)

                sim_out, step_ms = self._session.step_live_frame(context, grab_override_cb=grab_cb)
                self._last_sim_world = sim_out
                want_err = [
                    bool(b is not None and b.needs_residual_error()) for b in self._session.gn_bindings
                ]
                gpu_vert_ratios = (
                    self._session.solver.get_vertex_stretch_ratios()
                    if (any(want_err) and self._session.solver is not None)
                    else None
                )

                for gi, ((r0, r1), g, lbuf) in enumerate(
                    zip(
                        self._session.render_slices,
                        self._session.garment_objs,
                        self._session.local_out_bufs,
                    )
                ):
                    car = self._session.gn_carriers[gi]
                    if car is not None:
                        g_world = sim_out[r0:r1]
                        ratios = (
                            gpu_vert_ratios[r0:r1]
                            if (want_err[gi] and gpu_vert_ratios is not None)
                            else None
                        )
                        update_gn_carrier_frame(car, g_world, ratios)
                    else:
                        local_pos = world_to_local_points(sim_out[r0:r1], g.matrix_world, out=lbuf)
                        sk = _ensure_live_shapekey(g)
                        sk.data.foreach_set("co", local_pos.ravel())
                        g.data.update()
                    g.gpuxpbd.stat_last_ms = step_ms

                total_live_ms = (time.perf_counter() - t_live0) * 1000.0
                adapt_on = bool(scene.gpuxpbd.adaptive_realtime) or any(
                    bool(getattr(r, "realtime_adaptive", False))
                    for r in self._session.gn_resolved
                    if r is not None
                )
                self._session.adaptive_ctrl.record_frame_ms(
                    total_live_ms, adapt_on, int(scene.gpuxpbd.realtime_target_fps)
                )
            except Exception as exc:
                self._cleanup(context, restore_drape=False)
                self.report({"ERROR"}, tr_rpt("Live GPU Drape stopped: {err}").format(err=exc))
                return {"CANCELLED"}

            if getattr(context, "screen", None) is not None:
                for area in context.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()

        return {"PASS_THROUGH"}

    def _cleanup(self, context, restore_drape: bool) -> None:
        from .geonodes import (
            find_gn_cloth_binding,
            has_baked_curves_cache,
            set_curves_cache_active,
        )

        wm = getattr(context, "window_manager", None)
        if wm is not None and is_rna_alive(wm) and self._timer is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None

        garments = list(self._session.garment_objs) if self._session is not None else []
        if self._session is not None:
            self._session.close()
            self._session = None
        self._grab = None
        self._grab_ray = None
        self._last_sim_world = None

        scene = getattr(context, "scene", None)
        if is_rna_alive(scene):
            scene.gpuxpbd.live_running = False
            scene.gpuxpbd.live_object_name = ""

            for g in garments:
                if restore_drape and is_rna_alive(g) and scene.objects.get(g.name) == g:
                    try:
                        gn_b = find_gn_cloth_binding(g)
                        if gn_b is not None and not gn_b.is_baked_pc2_active():
                            gn_b.set_value("_Cache Active", False)
                            g.update_tag()
                        elif g.type == "CURVES" and not has_baked_curves_cache(g):
                            set_curves_cache_active(g, False)
                        elif g.type == "MESH" and g.data.shape_keys and LIVE_SHAPEKEY_NAME in g.data.shape_keys.key_blocks:
                            g.shape_key_remove(g.data.shape_keys.key_blocks[LIVE_SHAPEKEY_NAME])
                    except ReferenceError:
                        pass

            for obj_name, mod_name, was_vis in self._muted_mods:
                ob = scene.objects.get(obj_name)
                if ob is not None and is_rna_alive(ob):
                    mod = ob.modifiers.get(mod_name)
                    if mod is not None:
                        mod.show_viewport = was_vis
                    ob.data.update()
        self._muted_mods = ()


class GPUXPBD_OT_stop_live_simulate(bpy.types.Operator):
    bl_idname = "gpuxpbd.stop_live_simulate"
    bl_label = "Stop Live GPU Drape"
    bl_description = "Stop active interactive GPU cloth simulation"

    def execute(self, context):
        context.scene.gpuxpbd.live_running = False
        return {"FINISHED"}


class GPUXPBD_OT_clear_live_drape(bpy.types.Operator):
    bl_idname = "gpuxpbd.clear_live_drape"
    bl_label = "Reset Live Drape"
    bl_description = "Remove the GPU_Live_Drape shape key or live Curves pose and restore rest groom/mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        from .geonodes import _get_mod_socket_val, has_baked_curves_cache, is_hair_cache_bridge_tree

        ob = context.active_object
        if ob is None:
            return False
        if ob.type == "CURVES" and not has_baked_curves_cache(ob):
            cm = ob.modifiers.get(CACHE_MODIFIER_NAME)
            if cm is not None and cm.type == "NODES" and is_hair_cache_bridge_tree(getattr(cm, "node_group", None)):
                return bool(_get_mod_socket_val(cm, cm.node_group, "_Cache Active", False))
            return False
        return (
            ob.type == "MESH"
            and ob.data.shape_keys is not None
            and LIVE_SHAPEKEY_NAME in ob.data.shape_keys.key_blocks
        )

    def execute(self, context):
        from .geonodes import set_curves_cache_active

        ob = context.active_object
        if ob.type == "CURVES":
            set_curves_cache_active(ob, False)
            context.view_layer.update()
            return {"FINISHED"}
        kb = ob.data.shape_keys.key_blocks.get(LIVE_SHAPEKEY_NAME)
        if kb is not None:
            ob.shape_key_remove(kb)
            ob.data.update()
        return {"FINISHED"}


class GPUXPBD_OT_save_drape_shapekey(bpy.types.Operator):
    bl_idname = "gpuxpbd.save_drape_shapekey"
    bl_label = "Save Current Pose as Shape Key"
    bl_description = "Capture the current simulated cloth frame into a permanent Shape Key"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH"

    def execute(self, context):
        ob = context.active_object

        saved = []
        for m in ob.modifiers:
            if m.type in POST_CLOTH_MODIFIER_TYPES and m.show_viewport:
                saved.append(m)
                m.show_viewport = False

        try:
            depsgraph = context.evaluated_depsgraph_get()
            ev_ob = ob.evaluated_get(depsgraph)
            ev = ev_ob.to_mesh()
            try:
                if len(ev.vertices) != len(ob.data.vertices):
                    self.report({"ERROR"}, tr_rpt("Evaluated vertex count differs from base mesh"))
                    return {"CANCELLED"}
                coords = np.empty(len(ev.vertices) * 3, dtype=np.float32)
                ev.vertices.foreach_get("co", coords)
            finally:
                ev_ob.to_mesh_clear()
        finally:
            for m in saved:
                m.show_viewport = True

        if ob.data.shape_keys is None or not ob.data.shape_keys.key_blocks:
            ob.shape_key_add(name="Basis", from_mix=False)
        else:
            for kb in ob.data.shape_keys.key_blocks:
                if kb.name == LIVE_SHAPEKEY_NAME or kb.name.startswith("GPU_Drape_F"):
                    kb.value = 0.0

        sk = ob.shape_key_add(name=f"GPU_Drape_F{context.scene.frame_current}", from_mix=False)
        sk.data.foreach_set("co", coords)
        sk.value = 1.0
        ob.data.update()
        self.report({"INFO"}, tr_rpt("Saved shape key '{name}'").format(name=sk.name))
        return {"FINISHED"}


class GPUXPBD_OT_benchmark_gpu(bpy.types.Operator):
    bl_idname = "gpuxpbd.benchmark_gpu"
    bl_label = "Check GPU & Run 10k-Vert Benchmark"
    bl_description = "Verify selected GPU backend (CUDA / Metal / Vulkan) and benchmark 10,201-vertex cloth (16 substeps x 3 GS iters + self-collision)"

    def execute(self, context):
        backend_pref = context.scene.gpuxpbd.compute_backend
        info = query_gpu_device(backend_pref)
        if not info.available:
            context.scene.gpuxpbd.gpu_summary = tr_iface("Unavailable: {err}").format(err=info.error)
            self.report(
                {"ERROR"},
                tr_rpt("GPU backend ({backend}) unavailable: {err}").format(
                    backend=backend_pref,
                    err=info.error,
                ),
            )
            return {"CANCELLED"}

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
        tri_arr = np.ascontiguousarray(np.vstack([t1, t2]), dtype=np.int32)

        pins = np.zeros(n * n, dtype=np.float32)
        pins[0] = 1.0
        pins[n - 1] = 1.0

        params = GpuXpbdParams()
        params.substeps = 16
        params.constraint_iters = 3
        params.frame_dt = 1.0 / 60.0
        params.stretch_compliance = 1e-6
        params.bend_compliance = 0.02
        params.sew_compliance = 1e-5
        params.pin_compliance = 1e-5
        params.shrink_factor = 1.0
        params.sew_rest_scale = 0.0
        params.sor_omega = 1.05
        params.hard_pin_mode = 1
        params.enable_tether = 1
        params.tether_max_scale = 1.06
        params.tether_stiffness = 0.85
        params.gravity[:] = (0.0, 0.0, -9.81)
        params.damping = 1.2
        params.max_speed = 25.0
        params.enable_wind = 1
        params.wind_vel[:] = (2.0, 0.5, 0.0)
        params.air_drag = 0.45
        params.air_lift = 0.10
        params.enable_self_collision = 1
        params.self_collision_interval = 1
        params.cloth_thickness = 0.0025
        params.self_friction = 0.25
        params.enable_body_collision = 0
        params.enable_ground = 1
        params.ground_z = 0.0
        params.ground_friction = 0.5

        with GpuClothSolver(
            verts, tri_arr, pin_weights=pins, fabric_density=0.20, weld_tolerance=0.0, backend=backend_pref
        ) as solver:
            solver.set_params(params)
            for _ in range(3):
                solver.step_frame(verts, None)
            step_ms = []
            for _ in range(15):
                solver.step_frame(verts, None)
                step_ms.append(solver.get_stats().last_step_ms)
            st = solver.get_stats()

        avg_ms = float(np.mean(step_ms))
        fps_eq = 1000.0 / max(0.01, avg_ms)
        if info.backend == "VULKAN":
            arch_tag = f"Vulkan {info.major}.{info.minor} SPIR-V"
        elif info.backend == "METAL":
            arch_tag = f"Metal {info.major}.{info.minor} MSL"
        else:
            cubin_tag = "SASS" if st.using_native_cubin == 1 else "PTX-JIT"
            arch_tag = f"SM {info.major}.{info.minor} {cubin_tag}"
        summary = tr_iface("{name} ({arch}) | 10k cloth: {ms:.2f} ms/frame ({fps:.0f} FPS)").format(
            name=info.name,
            arch=arch_tag,
            ms=avg_ms,
            fps=fps_eq,
        )
        context.scene.gpuxpbd.gpu_summary = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class GPUXPBD_OT_set_language(bpy.types.Operator):
    bl_idname = "gpuxpbd.set_language"
    bl_label = "Select UI Language"
    bl_description = "Switch GPU XPBD Cloth interface language"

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
