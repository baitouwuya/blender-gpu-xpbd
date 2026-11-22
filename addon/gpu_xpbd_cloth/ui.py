# SPDX-License-Identifier: GPL-2.0-or-later
"""
3D Viewport Sidebar UI Panels (N-Panel -> GPU Cloth) for Blender 5.3+ with Multilingual Support.
"""

from __future__ import annotations

from typing import Optional

import bpy

from .core.binding import GpuDeviceInfo, query_gpu_device
from .core.pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME
from .geonodes import (
    HAIR_SOURCE,
    HAIR_STATUS,
    _socket_id_map,
    find_gn_cloth_binding,
    find_hair_stage,
    find_native_blender_cloth_gn_modifier,
    find_native_blender_hair_gn_modifier,
    has_active_gn_cloth,
    has_baked_curves_cache,
)
from .i18n import LANGUAGE_ENUM_ITEMS, get_ui_language, tr_iface

_CACHED_DEVICE_INFO: dict[str, GpuDeviceInfo] = {}


def _get_device_header(backend_pref: str) -> str:
    if backend_pref not in _CACHED_DEVICE_INFO:
        _CACHED_DEVICE_INFO[backend_pref] = query_gpu_device(backend_pref)
    info = _CACHED_DEVICE_INFO[backend_pref]
    if info.available:
        if info.backend == "VULKAN":
            return f"{info.name} | Vulkan {info.major}.{info.minor} ({info.vram_gb:.0f} GB)"
        if info.backend == "METAL":
            return f"{info.name} | Metal {info.major}.{info.minor} ({info.vram_gb:.0f} GB)"
        return f"{info.name} | SM {info.major}.{info.minor} ({info.vram_gb:.0f} GB)"
    return tr_iface("GPU Error: {error}").format(error=info.error)


def _prop(
    layout: bpy.types.UILayout,
    data,
    prop_name: str,
    text: Optional[str] = None,
    **kwargs,
) -> None:
    if get_ui_language() == "AUTO":
        if text is None:
            layout.prop(data, prop_name, **kwargs)
        else:
            layout.prop(data, prop_name, text=text, **kwargs)
        return
    raw_label = text if text is not None else data.bl_rna.properties[prop_name].name
    layout.prop(
        data,
        prop_name,
        text=tr_iface(raw_label) if raw_label else "",
        translate=False,
        **kwargs,
    )


def _prop_search(
    layout: bpy.types.UILayout,
    data,
    prop_name: str,
    search_data,
    search_prop: str,
    text: str,
    **kwargs,
) -> None:
    if get_ui_language() == "AUTO":
        layout.prop_search(data, prop_name, search_data, search_prop, text=text, **kwargs)
    else:
        layout.prop_search(
            data,
            prop_name,
            search_data,
            search_prop,
            text=tr_iface(text),
            translate=False,
            **kwargs,
        )


def _label(
    layout: bpy.types.UILayout,
    text: str,
    raw_dynamic: bool = False,
    **kwargs,
) -> None:
    if raw_dynamic:
        layout.label(text=text, translate=False, **kwargs)
    elif get_ui_language() == "AUTO":
        layout.label(text=text, **kwargs)
    else:
        layout.label(text=tr_iface(text), translate=False, **kwargs)


def _op(
    layout: bpy.types.UILayout,
    op_id: str,
    text: Optional[str] = None,
    raw_dynamic: bool = False,
    **kwargs,
):
    if text == "":
        return layout.operator(op_id, text="", **kwargs)
    if raw_dynamic:
        return layout.operator(op_id, text=text, translate=False, **kwargs)
    if get_ui_language() == "AUTO":
        if text is None:
            return layout.operator(op_id, **kwargs)
        return layout.operator(op_id, text=text, **kwargs)
    label = tr_iface(text, "Operator") if text is not None else ""
    return layout.operator(op_id, text=label, translate=False, **kwargs)


def _draw_missing_vgroup_alert(
    layout: bpy.types.UILayout,
    ob: bpy.types.Object,
    group_name: str,
) -> bool:
    gname = group_name.strip() if group_name else ""
    if gname and gname not in ob.vertex_groups:
        row = layout.row()
        row.alert = True
        msg = tr_iface("Vertex group '{name}' not found (ignored)").format(name=gname)
        _label(row, msg, raw_dynamic=True, icon="ERROR")
        return True
    return False


class GPUXPBD_PanelBase:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU Cloth"


class GPUXPBD_PT_language_popover(bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_language_popover"
    bl_label = "Interface Language"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 13

    def draw(self, _context):
        layout = self.layout
        cur_lang = get_ui_language()
        col = layout.column(align=True)
        _label(col, "Interface Language", icon="WORLD")
        col.separator()
        for code, label, _desc in LANGUAGE_ENUM_ITEMS:
            display_lbl = tr_iface(label) if code == "AUTO" else label
            op_props = col.operator(
                "gpuxpbd.set_language",
                text=display_lbl,
                translate=False,
                icon="RADIOBUT_ON" if cur_lang == code else "RADIOBUT_OFF",
                depress=(cur_lang == code),
            )
            op_props.language = code

        if cur_lang != "AUTO":
            layout.separator()
            _op(
                layout,
                "gpuxpbd.sync_blender_language",
                text="Apply to Blender Global Language",
                icon="PREFERENCES",
            )


class GPUXPBD_PT_main(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_main"
    bl_label = "GPU XPBD Garment Solver"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        scfg = scene.gpuxpbd

        box = layout.box()
        row = box.row(align=True)
        _label(
            row,
            scfg.gpu_summary or _get_device_header(scfg.compute_backend),
            raw_dynamic=True,
            icon="PREFERENCES",
        )
        row.popover(panel="GPUXPBD_PT_language_popover", text="", icon="WORLD")
        _op(row, "gpuxpbd.benchmark_gpu", text="", icon="TIME")
        brow = box.row(align=True)
        brow.enabled = not (scfg.bake_running or scfg.live_running)
        _prop(brow, scfg, "compute_backend", text="Backend")
        arow = box.row(align=True)
        _prop(arow, scfg, "adaptive_realtime", text="Adaptive Realtime FPS")
        if scfg.adaptive_realtime:
            _prop(arow, scfg, "realtime_target_fps", text="Target FPS")

        obj = context.active_object
        if obj is None or obj.type not in ("MESH", "CURVES"):
            _label(layout, "Select a Mesh or Hair Curves object to configure.", icon="INFO")
            return

        cfg = obj.gpuxpbd
        gn_b = find_gn_cloth_binding(obj)
        nat_mod = find_native_blender_cloth_gn_modifier(obj)
        nat_hair_mod = find_native_blender_hair_gn_modifier(obj)

        col = layout.column(align=True)
        _prop(col, cfg, "role", expand=True)

        gn_box = layout.box()
        if nat_hair_mod is not None:
            _op(
                gn_box,
                "gpuxpbd.convert_native_hair_gn",
                text="Switch Native Hair Dynamics to GPU",
                icon="CURVES_DATA",
            )
        elif nat_mod is not None:
            _op(
                gn_box,
                "gpuxpbd.convert_native_cloth_gn",
                text="Switch Native Cloth Dynamics to GPU",
                icon="GEOMETRY_NODES",
            )
        elif gn_b is not None:
            gn_row = gn_box.row(align=True)
            gn_txt = tr_iface("Geometry Nodes: {name}").format(name=gn_b.modifier.name)
            _label(gn_row, gn_txt, raw_dynamic=True, icon="CURVES_DATA" if gn_b.is_hair else "GEOMETRY_NODES")
            _op(gn_row, "gpuxpbd.reset_gn_timeline", text="", icon="LOOP_BACK")
        elif obj.type == "CURVES":
            gn_row = gn_box.row(align=True)
            op_h = _op(gn_row, "gpuxpbd.add_gn_modifier", text="GPU Hair Node", icon="CURVES_DATA")
            op_h.modifier_kind = "HAIR"
        else:
            gn_row = gn_box.row(align=True)
            op_c = _op(gn_row, "gpuxpbd.add_gn_modifier", text="GPU Cloth Node", icon="GEOMETRY_NODES")
            op_c.modifier_kind = "CLOTH"
            op_o = _op(gn_row, "gpuxpbd.add_gn_modifier", text="GPU Collider Node", icon="MOD_PHYSICS")
            op_o.modifier_kind = "COLLIDER"

        if obj.type == "CURVES" and (cfg.role == "HAIR" or gn_b is not None):
            stage = gn_box.column(align=True)
            stage.enabled = not (scfg.bake_running or scfg.live_running)
            row = stage.row(align=True)
            _prop(row, cfg, "hair_guide_stage")
            if find_hair_stage(obj) is not None:
                _op(row, "gpuxpbd.place_hair_stage", text="Apply", icon="SORTSIZE")
            if gn_b is None:
                _prop(stage, cfg, "guide_curves_object")
            elif gn_b.is_top_level_modifier:
                sid = _socket_id_map(gn_b.cloth_group).get(HAIR_SOURCE)
                if sid is not None:
                    _prop(stage, getattr(gn_b.modifier.properties.inputs, sid), "value", text=HAIR_SOURCE)
            if note := obj.get(HAIR_STATUS):
                _label(gn_box, note, raw_dynamic=True, icon="ERROR")

        if obj.type == "MESH" and cfg.role == "COLLIDER" and gn_b is None:
            cbox = layout.box()
            _prop(cbox, cfg, "collider_enabled", text="Active Scene Collider Obstacle")
            _prop(cbox, cfg, "use_collider_override")
            if cfg.use_collider_override:
                ccol = cbox.column(align=True)
                _prop(ccol, cfg, "collider_margin")
                _prop(ccol, cfg, "collider_friction")
            _label(cbox, "Deforming Armature & modifiers supported.", icon="MOD_ARMATURE")
            return

        is_active_role = (obj.type == "MESH" and cfg.role == "CLOTH") or (
            obj.type == "CURVES" and cfg.role == "HAIR"
        )
        if not is_active_role and gn_b is None:
            return

        act_box = layout.box()
        if scfg.bake_running:
            if scfg.bake_progress_text:
                _op(
                    act_box,
                    "gpuxpbd.cancel_bake",
                    text=scfg.bake_progress_text,
                    raw_dynamic=True,
                    icon="CANCEL",
                    depress=True,
                )
            else:
                _op(
                    act_box,
                    "gpuxpbd.cancel_bake",
                    text="Cancel GPU Bake (ESC)",
                    icon="CANCEL",
                    depress=True,
                )
        elif scfg.live_running:
            stop_txt = tr_iface("Stop Live GPU Drape ({name})").format(name=scfg.live_object_name)
            _op(
                act_box,
                "gpuxpbd.stop_live_simulate",
                text=stop_txt,
                raw_dynamic=True,
                icon="PAUSE",
                depress=True,
            )
            grow = act_box.row(align=True)
            _prop(grow, scfg, "live_grab_enabled", text="Ctrl+LMB Cloth Grab")
            if scfg.live_grab_enabled:
                _prop(grow, scfg, "live_grab_radius", text="Grab Radius")
        else:
            row = act_box.row(align=True)
            row.scale_y = 1.35
            _op(
                row,
                "gpuxpbd.bake_cache",
                text="Bake GPU Cache (.pc2)",
                icon="CURVES_DATA" if obj.type == "CURVES" else "MOD_CLOTH",
            )
            _op(row, "gpuxpbd.live_simulate", text="Live Drape", icon="PLAY")

        sub_row = act_box.row(align=True)
        if obj.type == "CURVES":
            has_baked_cache = has_baked_curves_cache(obj) or (gn_b is not None and gn_b.has_baked_pc2_modifier())
        else:
            has_baked_cache = CACHE_MODIFIER_NAME in obj.modifiers or (gn_b is not None and gn_b.has_baked_pc2_modifier())
        if has_baked_cache:
            _op(sub_row, "gpuxpbd.free_bake", text="Free Cache", icon="TRASH")
        from .operators import GPUXPBD_OT_clear_live_drape

        if GPUXPBD_OT_clear_live_drape.poll(context):
            _op(sub_row, "gpuxpbd.clear_live_drape", text="Reset Live", icon="LOOP_BACK")
        if obj.type == "MESH":
            _op(sub_row, "gpuxpbd.save_drape_shapekey", text="To Shape Key", icon="SHAPEKEY_DATA")

        if cfg.stat_sim_verts > 0:
            tbox = layout.box()
            fps_est = 1000.0 / max(0.01, cfg.stat_last_ms) if cfg.stat_last_ms > 0 else 0.0
            solve_line = tr_iface("Solve: {ms:.2f} ms/frame (~{fps:.0f} FPS)").format(
                ms=cfg.stat_last_ms,
                fps=fps_est,
            )
            _label(tbox, solve_line, raw_dynamic=True, icon="SORTTIME")
            part_line = tr_iface(
                "Particles: {verts:,} | Constraints: {cons:,} ({colors} GS colors)"
            ).format(
                verts=cfg.stat_sim_verts,
                cons=cfg.stat_constraints,
                colors=cfg.stat_colors,
            )
            _label(tbox, part_line, raw_dynamic=True)
            if cfg.stat_collider_summary:
                c_row = tbox.row()
                c_row.alert = cfg.stat_collider_warning
                _label(
                    c_row,
                    cfg.stat_collider_summary,
                    raw_dynamic=True,
                    icon="ERROR" if cfg.stat_collider_warning else "MESH_DATA",
                )
            if cfg.stat_baked_frames > 0 and cfg.stat_stability_summary:
                s_row = tbox.row()
                s_row.alert = not cfg.stat_stability_passed
                _label(
                    s_row,
                    cfg.stat_stability_summary,
                    raw_dynamic=True,
                    icon="ERROR" if not cfg.stat_stability_passed else "CHECKMARK",
                )


def _is_npanel_sim_object(ob: Optional[bpy.types.Object]) -> bool:
    if ob is None or has_active_gn_cloth(ob):
        return False
    return (ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH") or (
        ob.type == "CURVES" and ob.gpuxpbd.role == "HAIR"
    )


class GPUXPBD_PT_material(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_material"
    bl_label = "Fabric & Solver Quality"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        return _is_npanel_sim_object(context.active_object)

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        if ob.type == "CURVES":
            _prop(layout, cfg, "hair_preset")
        else:
            _prop(layout, cfg, "fabric_preset")

        col = layout.column(align=True)
        _prop(col, cfg, "substeps")
        _prop(col, cfg, "constraint_iters")
        _prop(col, cfg, "sor_omega")
        _prop(col, cfg, "pre_roll_frames")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "fabric_density", text="Strand Density" if ob.type == "CURVES" else None)
        _prop(col, cfg, "stretch_compliance")
        _prop(col, cfg, "bend_compliance")
        _prop(col, cfg, "shrink_factor")

        if ob.type == "CURVES":
            layout.separator()
            col = layout.column(align=True)
            _prop(col, cfg, "hair_root_stiffness")
            _prop(col, cfg, "hair_root_pin_points")
            _prop(col, cfg, "hair_shape_retention")
            _prop(col, cfg, "hair_tip_taper")
            _prop(col, cfg, "hair_deform_on_surface")
            layout.separator()
            gcol = layout.column(align=True)
            _prop(gcol, cfg, "hair_use_guide_proxy")
            if cfg.hair_use_guide_proxy or cfg.guide_curves_object is not None:
                _prop(gcol, cfg, "hair_max_guide_curves")
                _prop(gcol, cfg, "hair_guide_points")
            return

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "enable_pressure")
        if cfg.enable_pressure:
            _prop(col, cfg, "pressure")
            _prop(col, cfg, "volume_scale")
            _prop(col, cfg, "volume_compliance")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "weld_uv_seams")
        if cfg.weld_uv_seams:
            _prop(col, cfg, "weld_distance")
        _prop(col, cfg, "enable_sewing")
        if cfg.enable_sewing:
            _prop(col, cfg, "sew_compliance")
            _prop(col, cfg, "sew_rest_scale")


class GPUXPBD_PT_pins(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_pins"
    bl_label = "Skinned Pins & LRA Tethers"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        return _is_npanel_sim_object(context.active_object)

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        if ob.type == "CURVES":
            _prop_search(layout, cfg, "pin_group", ob.data, "attributes", text="Pin Point Attribute")
            col = layout.column(align=True)
            if cfg.pin_group.strip():
                _prop(col, cfg, "invert_pin")
        else:
            _prop_search(layout, cfg, "pin_group", ob, "vertex_groups", text="Pin Vertex Group")
            missing = _draw_missing_vgroup_alert(layout, ob, cfg.pin_group)
            col = layout.column(align=True)
            if cfg.pin_group.strip() and not missing:
                _prop(col, cfg, "invert_pin")
        _prop(col, cfg, "hard_pin_mode")
        _prop(col, cfg, "pin_compliance")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "enable_tether")
        if cfg.enable_tether:
            _prop(col, cfg, "tether_max_scale")
            _prop(col, cfg, "tether_stiffness")


class GPUXPBD_PT_vertex_maps(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_vertex_maps"
    bl_label = "Vertex Weight Maps (Stiffness / Thickness / Friction)"
    bl_parent_id = "GPUXPBD_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and ob.gpuxpbd.role == "CLOTH" and not has_active_gn_cloth(ob)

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
            ("Shrink / Swell", "shrink_group", "shrink_scale", "invert_shrink"),
            ("Mass Density", "mass_group", "mass_scale", "invert_mass"),
        ]):
            if idx > 0:
                layout.separator()
            col = layout.column(align=True)
            _prop_search(col, cfg, grp_prop, ob, "vertex_groups", text=label)
            gname = getattr(cfg, grp_prop).strip()
            missing = _draw_missing_vgroup_alert(layout, ob, gname)
            if gname and not missing:
                col = layout.column(align=True)
                _prop(col, cfg, scale_prop, text="Scale (w=1)")
                _prop(col, cfg, inv_prop, text="Invert")


class GPUXPBD_PT_collisions(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_collisions"
    bl_label = "Body BVH & Self-Collision"
    bl_parent_id = "GPUXPBD_PT_main"

    @classmethod
    def poll(cls, context) -> bool:
        return _is_npanel_sim_object(context.active_object)

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column(align=True)
        _prop(col, cfg, "enable_body_collision")
        if cfg.enable_body_collision:
            if ob.type == "CURVES":
                surf = getattr(ob.data, "surface", None)
                if surf is not None:
                    surf_txt = tr_iface("Surface Mesh: {name} (auto-included)").format(name=surf.name)
                    _label(col, surf_txt, raw_dynamic=True, icon="OUTLINER_OB_MESH")
            _prop(col, cfg, "collider_object")
            _prop(col, cfg, "collider_collection")
            _prop(col, cfg, "collision_margin")
            _prop(col, cfg, "body_friction")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "enable_self_collision")
        _prop(col, cfg, "collide_other_garments")
        if cfg.enable_self_collision or cfg.collide_other_garments:
            _prop(col, cfg, "cloth_thickness", text="Strand Radius" if ob.type == "CURVES" else None)
            _prop(col, cfg, "self_friction")
            _prop(col, cfg, "self_collision_interval")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "enable_ground")
        if cfg.enable_ground:
            _prop(col, cfg, "ground_z")
            _prop(col, cfg, "ground_friction")


class GPUXPBD_PT_forces(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_forces"
    bl_label = "Forces, Wind & Cache Options"
    bl_parent_id = "GPUXPBD_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        return _is_npanel_sim_object(context.active_object)

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column(align=True)
        _prop(col, cfg, "gravity")
        _prop(col, cfg, "damping")
        _prop(col, cfg, "constraint_damping")
        _prop(col, cfg, "max_speed")
        _prop(col, cfg, "sleep_threshold")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "stretch_warn_limit")
        _prop(col, cfg, "jitter_warn_mm")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "effector_collection")
        _prop(col, cfg, "enable_wind")
        if cfg.enable_wind:
            _prop(col, cfg, "wind_velocity")
            _prop(col, cfg, "air_drag")
            _prop(col, cfg, "air_lift")

        layout.separator()
        col = layout.column(align=True)
        _prop(col, cfg, "custom_cache_path")
        _prop(col, cfg, "keep_live_drape_on_stop")
