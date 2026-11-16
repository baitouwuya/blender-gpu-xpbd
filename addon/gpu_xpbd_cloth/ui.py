# SPDX-License-Identifier: GPL-2.0-or-later
"""
3D Viewport Sidebar UI Panels (N-Panel -> GPU Cloth) for Blender 5.3 (v1.6).
"""

from __future__ import annotations

import bpy

from .core.binding import query_gpu_device
from .core.pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME

_CACHED_DEVICE_HEADERS: dict[str, str] = {}


def _get_device_header(backend_pref: str) -> str:
    if backend_pref not in _CACHED_DEVICE_HEADERS:
        info = query_gpu_device(backend_pref)
        if info.available:
            if info.backend == "VULKAN":
                _CACHED_DEVICE_HEADERS[backend_pref] = (
                    f"{info.name} | Vulkan {info.major}.{info.minor} ({info.vram_gb:.0f} GB)"
                )
            elif info.backend == "METAL":
                _CACHED_DEVICE_HEADERS[backend_pref] = f"{info.name} | Metal ({info.vram_gb:.0f} GB)"
            else:
                _CACHED_DEVICE_HEADERS[backend_pref] = (
                    f"{info.name} | SM {info.major}.{info.minor} ({info.vram_gb:.0f} GB)"
                )
        else:
            _CACHED_DEVICE_HEADERS[backend_pref] = f"GPU Error: {info.error}"
    return _CACHED_DEVICE_HEADERS[backend_pref]


def _draw_missing_vgroup_alert(layout: bpy.types.UILayout, ob: bpy.types.Object, group_name: str) -> bool:
    gname = group_name.strip() if group_name else ""
    if gname and gname not in ob.vertex_groups:
        row = layout.row()
        row.alert = True
        row.label(text=f"Vertex group '{gname}' not found (ignored)", icon="ERROR")
        return True
    return False


class GPUXPBD_PanelBase:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU Cloth"


class GPUXPBD_PT_main(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_main"
    bl_label = "GPU XPBD Garment Solver"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        scfg = scene.gpuxpbd

        box = layout.box()
        row = box.row(align=True)
        row.label(text=scfg.gpu_summary or _get_device_header(scfg.compute_backend), icon="PREFERENCES")
        row.operator("gpuxpbd.benchmark_gpu", text="", icon="TIME")
        brow = box.row(align=True)
        brow.enabled = not (scfg.bake_running or scfg.live_running)
        brow.prop(scfg, "compute_backend", text="Backend")

        obj = context.active_object
        if obj is None or obj.type != "MESH":
            layout.label(text="Select a Mesh object to configure.", icon="INFO")
            return

        cfg = obj.gpuxpbd
        col = layout.column(align=True)
        col.prop(cfg, "role", expand=True)

        if cfg.role == "COLLIDER":
            cbox = layout.box()
            cbox.prop(cfg, "collider_enabled", text="Active Scene Collider Obstacle")
            cbox.label(text="Deforming Armature & modifiers supported.", icon="MOD_ARMATURE")
            return

        if cfg.role != "CLOTH":
            return

        act_box = layout.box()
        if scfg.bake_running:
            act_box.operator(
                "gpuxpbd.cancel_bake",
                text=scfg.bake_progress_text or "Cancel GPU Bake (ESC)",
                icon="CANCEL",
                depress=True,
            )
        elif scfg.live_running:
            act_box.operator(
                "gpuxpbd.stop_live_simulate",
                text=f"Stop Live GPU Drape ({scfg.live_object_name})",
                icon="PAUSE",
                depress=True,
            )
        else:
            row = act_box.row(align=True)
            row.scale_y = 1.35
            row.operator("gpuxpbd.bake_cache", text="Bake GPU Cache (.pc2)", icon="MOD_CLOTH")
            row.operator("gpuxpbd.live_simulate", text="Live Drape", icon="PLAY")

        sub_row = act_box.row(align=True)
        if CACHE_MODIFIER_NAME in obj.modifiers:
            sub_row.operator("gpuxpbd.free_bake", text="Free Cache", icon="TRASH")
        if obj.data.shape_keys and LIVE_SHAPEKEY_NAME in obj.data.shape_keys.key_blocks:
            sub_row.operator("gpuxpbd.clear_live_drape", text="Reset Live", icon="LOOP_BACK")
        sub_row.operator("gpuxpbd.save_drape_shapekey", text="To Shape Key", icon="SHAPEKEY_DATA")

        if cfg.stat_sim_verts > 0:
            tbox = layout.box()
            fps_est = 1000.0 / max(0.01, cfg.stat_last_ms) if cfg.stat_last_ms > 0 else 0.0
            tbox.label(
                text=f"Solve: {cfg.stat_last_ms:.2f} ms/frame (~{fps_est:.0f} FPS)",
                icon="SORTTIME",
            )
            tbox.label(
                text=f"Particles: {cfg.stat_sim_verts:,} | Constraints: {cfg.stat_constraints:,} ({cfg.stat_colors} GS colors)"
            )
            if cfg.stat_collider_summary:
                c_row = tbox.row()
                c_row.alert = cfg.stat_collider_warning
                c_row.label(
                    text=cfg.stat_collider_summary,
                    icon="ERROR" if cfg.stat_collider_warning else "MESH_DATA",
                )
            if cfg.stat_baked_frames > 0 and cfg.stat_stability_summary:
                s_row = tbox.row()
                s_row.alert = not cfg.stat_stability_passed
                s_row.label(
                    text=cfg.stat_stability_summary,
                    icon="ERROR" if not cfg.stat_stability_passed else "CHECKMARK",
                )


class GPUXPBD_PT_material(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_material"
    bl_label = "Fabric & Solver Quality"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(cfg, "fabric_preset")

        col = layout.column(align=True)
        col.prop(cfg, "substeps")
        col.prop(cfg, "constraint_iters")
        col.prop(cfg, "sor_omega")
        col.prop(cfg, "pre_roll_frames")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "fabric_density")
        col.prop(cfg, "stretch_compliance")
        col.prop(cfg, "bend_compliance")
        col.prop(cfg, "shrink_factor")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "weld_uv_seams")
        if cfg.weld_uv_seams:
            col.prop(cfg, "weld_distance")
        col.prop(cfg, "enable_sewing")
        if cfg.enable_sewing:
            col.prop(cfg, "sew_compliance")
            col.prop(cfg, "sew_rest_scale")


class GPUXPBD_PT_pins(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_pins"
    bl_label = "Skinned Pins & LRA Tethers"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop_search(cfg, "pin_group", ob, "vertex_groups", text="Pin Vertex Group")
        missing = _draw_missing_vgroup_alert(layout, ob, cfg.pin_group)
        col = layout.column(align=True)
        if cfg.pin_group.strip() and not missing:
            col.prop(cfg, "invert_pin")
        col.prop(cfg, "hard_pin_mode")
        col.prop(cfg, "pin_compliance")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "enable_tether")
        if cfg.enable_tether:
            col.prop(cfg, "tether_max_scale")
            col.prop(cfg, "tether_stiffness")


class GPUXPBD_PT_vertex_maps(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_vertex_maps"
    bl_label = "Vertex Weight Maps (Stiffness / Thickness / Friction)"
    bl_parent_id = "GPUXPBD_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        for idx, (label, grp_prop, scale_prop, inv_prop) in enumerate([
            ("Stretch Stiffness", "stretch_stiffness_group", "stretch_stiffness_scale", "invert_stretch_stiffness"),
            ("Bend Stiffness", "bend_stiffness_group", "bend_stiffness_scale", "invert_bend_stiffness"),
            ("Thickness", "thickness_group", "thickness_scale", "invert_thickness"),
            ("Friction", "friction_group", "friction_scale", "invert_friction"),
        ]):
            if idx > 0:
                layout.separator()
            col = layout.column(align=True)
            col.prop_search(cfg, grp_prop, ob, "vertex_groups", text=label)
            gname = getattr(cfg, grp_prop).strip()
            missing = _draw_missing_vgroup_alert(layout, ob, gname)
            if gname and not missing:
                col = layout.column(align=True)
                col.prop(cfg, scale_prop, text="Scale (w=1)")
                col.prop(cfg, inv_prop, text="Invert")


class GPUXPBD_PT_collisions(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_collisions"
    bl_label = "Body BVH & Self-Collision"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column(align=True)
        col.prop(cfg, "enable_body_collision")
        if cfg.enable_body_collision:
            col.prop(cfg, "collider_object")
            col.prop(cfg, "collider_collection")
            col.prop(cfg, "collision_margin")
            col.prop(cfg, "body_friction")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "enable_self_collision")
        col.prop(cfg, "collide_other_garments")
        if cfg.enable_self_collision or cfg.collide_other_garments:
            col.prop(cfg, "cloth_thickness")
            col.prop(cfg, "self_friction")
            col.prop(cfg, "self_collision_interval")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "enable_ground")
        if cfg.enable_ground:
            col.prop(cfg, "ground_z")
            col.prop(cfg, "ground_friction")


class GPUXPBD_PT_forces(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_forces"
    bl_label = "Forces, Wind & Cache Options"
    bl_parent_id = "GPUXPBD_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH"

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column(align=True)
        col.prop(cfg, "gravity")
        col.prop(cfg, "damping")
        col.prop(cfg, "max_speed")
        col.prop(cfg, "sleep_threshold")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "stretch_warn_limit")
        col.prop(cfg, "jitter_warn_mm")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "enable_wind")
        if cfg.enable_wind:
            col.prop(cfg, "wind_velocity")
            col.prop(cfg, "air_drag")
            col.prop(cfg, "air_lift")

        layout.separator()
        col = layout.column(align=True)
        col.prop(cfg, "custom_cache_path")
        col.prop(cfg, "keep_live_drape_on_stop")
