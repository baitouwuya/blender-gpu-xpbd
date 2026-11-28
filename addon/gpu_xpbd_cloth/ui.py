# SPDX-License-Identifier: GPL-2.0-or-later
"""
Blender 5.3 Active Object Physics UI Panels for Unified GPU XPBD v1.0.
Consolidates all per-object Cloth, Hair, Collider, Rigid, and Fluid role controls under
the single `GPU XPBD` N-panel category with zero legacy duplication.
"""

from __future__ import annotations

import bpy

from .core.pc2_io import CACHE_MODIFIER_NAME, LIVE_SHAPEKEY_NAME
from .geonodes import (
    HAIR_STATUS,
    find_gn_cloth_binding,
    find_native_blender_cloth_gn_modifier,
    find_native_blender_hair_gn_modifier,
)
from .i18n import LANGUAGE_ENUM_ITEMS, effective_locale, get_ui_language, tr_iface


def _tr(text: str) -> str:
    return tr_iface(text)


def _is_cloth_or_hair(ob) -> bool:
    if ob is None or ob.type not in ("MESH", "CURVES"):
        return False
    return ob.gpuxpbd.role in ("CLOTH", "HAIR") or find_gn_cloth_binding(ob) is not None


class GPUXPBD_PT_language_popover(bpy.types.Panel):
    bl_label = "UI Language"
    bl_idname = "GPUXPBD_PT_language_popover"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_options = {"INSTANCED"}

    def draw(self, context):
        layout = self.layout
        cur = get_ui_language()
        col = layout.column(align=True)
        col.label(text=_tr("Interface Language"), icon="WORLD")
        col.separator()
        for code, label, _desc in LANGUAGE_ENUM_ITEMS:
            row = col.row(align=True)
            ico = "RADIOBUT_ON" if cur == code else "RADIOBUT_OFF"
            op = row.operator("gpuxpbd.set_language", text=_tr(label), icon=ico, depress=(cur == code))
            op.language = code
        col.separator()
        loc = effective_locale()
        col.operator(
            "gpuxpbd.sync_blender_language",
            text=_tr("Apply to Blender ({loc})").format(loc=loc),
            icon="PREFERENCES",
        )


class GPUXPBD_PT_active_object(bpy.types.Panel):
    bl_label = "Active Object Physics"
    bl_idname = "GPUXPBD_PT_active_object"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        if ob is None:
            layout.label(text=_tr("Select an object to assign a physics role"), icon="INFO")
            return

        cfg = ob.gpuxpbd
        scene = context.scene
        scfg = scene.gpuxpbd

        row_role = layout.row(align=True)
        row_role.prop(cfg, "role", text=_tr("Role"))

        # GeoNodes quick integration / native upgrade banners
        gn_binding = find_gn_cloth_binding(ob) if ob.type in ("MESH", "CURVES") else None
        native_cloth = find_native_blender_cloth_gn_modifier(ob) if ob.type == "MESH" else None
        native_hair = find_native_blender_hair_gn_modifier(ob) if ob.type == "CURVES" else None
        if native_cloth is not None:
            layout.operator("gpuxpbd.convert_native_cloth_gn", text=_tr("Switch Native Cloth Dynamics to GPU"), icon="MOD_CLOTH")
        if native_hair is not None:
            layout.operator("gpuxpbd.convert_native_hair_gn", text=_tr("Switch Native Hair Dynamics to GPU"), icon="CURVES_DATA")

        if cfg.role == "CLOTH" or (gn_binding is not None and not gn_binding.is_hair):
            box_p = layout.box()
            box_p.prop(cfg, "fabric_preset", text=_tr("Fabric Preset"))
            row_gn = box_p.row(align=True)
            if gn_binding is None:
                op = row_gn.operator("gpuxpbd.add_gn_modifier", text=_tr("Add GPU Cloth Nodes"), icon="GEOMETRY_NODES")
                op.modifier_kind = "CLOTH"
            else:
                row_gn.operator("gpuxpbd.reset_gn_timeline", text=_tr("Reset GN Sim"), icon="LOOP_BACK")

            # Live drape & Shape Key actions
            row_drape = layout.row(align=True)
            if scfg.live_running:
                row_drape.label(text=_tr("Live Drape Running (ESC Stop)"), icon="PLAY")
            else:
                row_drape.operator("gpuxpbd.live_simulate", text=_tr("Live Drape (Ctrl+LMB)"), icon="BRUSH_GRAB")
            row_drape.operator("gpuxpbd.save_drape_shapekey", text="", icon="SHAPEKEY_DATA")
            if ob.data.shape_keys is not None and LIVE_SHAPEKEY_NAME in ob.data.shape_keys.key_blocks:
                row_drape.operator("gpuxpbd.clear_live_drape", text="", icon="X")

            row_cache = layout.row(align=True)
            row_cache.operator("gpuxpbd.bake_cache", text=_tr("Bake Cache (.pc2)"), icon="REC")
            if ob.modifiers.get(CACHE_MODIFIER_NAME) is not None or (gn_binding is not None and gn_binding.has_baked_pc2_modifier()):
                row_cache.operator("gpuxpbd.free_bake", text="", icon="TRASH")

        elif cfg.role == "HAIR" or (gn_binding is not None and gn_binding.is_hair):
            box_h = layout.box()
            box_h.prop(cfg, "hair_preset", text=_tr("Hair Preset"))
            if gn_binding is None and ob.type == "CURVES":
                op = box_h.operator("gpuxpbd.add_gn_modifier", text=_tr("Add GPU Hair Nodes"), icon="CURVES_DATA")
                op.modifier_kind = "HAIR"
            elif gn_binding is not None:
                box_h.operator("gpuxpbd.reset_gn_timeline", text=_tr("Reset GN Hair Sim"), icon="LOOP_BACK")
            status = str(ob.get(HAIR_STATUS, "") or "")
            if status:
                box_h.label(text=status, icon="ERROR")

            col_h = layout.column(align=True)
            col_h.prop(cfg, "hair_root_stiffness", text=_tr("Root Stiffness"))
            col_h.prop(cfg, "hair_root_pin_points", text=_tr("Pinned Root Points"))
            col_h.prop(cfg, "hair_shape_retention", text=_tr("Shape Retention"))
            col_h.prop(cfg, "hair_tip_taper", text=_tr("Tip Taper"))
            col_h.prop(cfg, "hair_use_guide_proxy", text=_tr("Guide Proxy Skinning"))
            col_h.prop(cfg, "guide_curves_object", text=_tr("External Guide Curves"))
            if cfg.hair_use_guide_proxy or cfg.guide_curves_object is not None:
                col_h.prop(cfg, "hair_guide_spine_smoothing", text=_tr("Guide Spine Smoothing"))
                row_g = col_h.row(align=True)
                row_g.prop(cfg, "hair_max_guide_curves", text=_tr("Max Guides"))
                row_g.prop(cfg, "hair_guide_points", text=_tr("Pts/Guide"))

        elif cfg.role == "RIGID_DYNAMIC":
            box_r = layout.box()
            box_r.prop(cfg, "rigid_density_ratio", text=_tr("Density Ratio"))
            box_r.prop(cfg, "rigid_friction", text=_tr("Friction"))

        elif cfg.role == "COLLIDER":
            box_c = layout.box()
            box_c.prop(cfg, "collider_enabled", text=_tr("Collision Enabled"))
            box_c.prop(cfg, "use_collider_override", text=_tr("Per-Object Override"))
            if cfg.use_collider_override:
                box_c.prop(cfg, "collider_margin", text=_tr("Margin"))
                box_c.prop(cfg, "collider_friction", text=_tr("Friction"))
            op = box_c.operator("gpuxpbd.add_gn_modifier", text=_tr("Add GPU Collider Node"), icon="MOD_PHYSICS")
            op.modifier_kind = "COLLIDER"

        elif cfg.role in ("FLUID_SOURCE", "FLUID_INFLOW", "FLUID_OUTFLOW"):
            box_f = layout.box()
            box_f.label(text=_tr("Managed by Unified GPU XPBD World"), icon="MOD_FLUIDSIM")
            box_f.operator("gpuxpbd.create_world_domain", text=_tr("Fit Fluid Domain"), icon="FULLSCREEN_ENTER")


class GPUXPBD_PT_material(bpy.types.Panel):
    bl_label = "Material & Compliance"
    bl_idname = "GPUXPBD_PT_material"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_active_object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        return _is_cloth_or_hair(context.active_object)

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        col = layout.column(align=True)
        col.prop(cfg, "fabric_density", text=_tr("Density (kg/m2)"))
        col.prop(cfg, "stretch_compliance", text=_tr("Stretch Compliance"))
        col.prop(cfg, "bend_compliance", text=_tr("Bend Compliance"))
        col.prop(cfg, "constraint_damping", text=_tr("Internal Damping"))
        col.prop(cfg, "damping", text=_tr("Velocity Damping"))
        col.prop(cfg, "shrink_factor", text=_tr("Shrink Factor"))
        layout.separator()
        col2 = layout.column(align=True)
        col2.prop(cfg, "enable_tether", text=_tr("Long-Range Tethers"))
        if cfg.enable_tether:
            row_t = col2.row(align=True)
            row_t.prop(cfg, "tether_max_scale", text=_tr("Max Scale"))
            row_t.prop(cfg, "tether_stiffness", text=_tr("Stiffness"))
        col2.prop(cfg, "enable_sewing", text=_tr("Sewing Springs"))
        if cfg.enable_sewing:
            col2.prop(cfg, "sew_compliance", text=_tr("Sew Compliance"))
        col2.prop(cfg, "enable_pressure", text=_tr("Internal Pressure"))
        if cfg.enable_pressure:
            col2.prop(cfg, "pressure", text=_tr("Pressure"))
            col2.prop(cfg, "volume_scale", text=_tr("Target Volume"))
        layout.separator()
        col3 = layout.column(align=True)
        col3.label(text=_tr("6-DOF Rigid Body Attachment"), icon="RIGID_BODY")
        col3.prop(cfg, "rigid_attach_target", text=_tr("Rigid Body"))
        if cfg.rigid_attach_target is not None:
            col3.prop(cfg, "rigid_attach_group", text=_tr("Attach Group"))
            col3.prop(cfg, "rigid_attach_compliance", text=_tr("Compliance"))


class GPUXPBD_PT_weight_maps(bpy.types.Panel):
    bl_label = "Pin & Vertex Weight Maps"
    bl_idname = "GPUXPBD_PT_weight_maps"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_active_object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and _is_cloth_or_hair(ob)

    def draw(self, context):
        layout = self.layout
        ob = context.active_object
        cfg = ob.gpuxpbd

        row_pin = layout.row(align=True)
        row_pin.prop_search(cfg, "pin_group", ob, "vertex_groups", text=_tr("Pin Group"))
        row_pin.prop(cfg, "invert_pin", text="", icon="ARROW_LEFTRIGHT")
        layout.prop(cfg, "hard_pin_mode", text=_tr("Hard Kinematic Pins"))

        layout.separator()
        col = layout.column(align=True)
        col.prop_search(cfg, "stretch_group", ob, "vertex_groups", text=_tr("Stretch Map"))
        col.prop_search(cfg, "bend_group", ob, "vertex_groups", text=_tr("Bend Map"))
        col.prop_search(cfg, "friction_group", ob, "vertex_groups", text=_tr("Friction Map"))
        col.prop_search(cfg, "thickness_group", ob, "vertex_groups", text=_tr("Thickness Map"))
        col.prop_search(cfg, "mass_group", ob, "vertex_groups", text=_tr("Mass Map"))
        col.prop_search(cfg, "shrink_group", ob, "vertex_groups", text=_tr("Shrink Map"))


class GPUXPBD_PT_collision(bpy.types.Panel):
    bl_label = "Collision, Ground & Aero"
    bl_idname = "GPUXPBD_PT_collision"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_active_object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        return _is_cloth_or_hair(context.active_object)

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd

        col = layout.column(align=True)
        col.prop(cfg, "enable_self_collision", text=_tr("Self-Collision"))
        col.prop(cfg, "cloth_thickness", text=_tr("Thickness"))
        col.prop(cfg, "enable_body_collision", text=_tr("Body Collision"))
        if cfg.enable_body_collision:
            col.prop(cfg, "collision_margin", text=_tr("Collision Margin"))
            col.prop(cfg, "body_friction", text=_tr("Body Friction"))
        col.prop(cfg, "enable_ground", text=_tr("Ground Floor"))
        if cfg.enable_ground:
            col.prop(cfg, "ground_z", text=_tr("Ground Z"))
        layout.separator()
        col.prop(cfg, "enable_wind", text=_tr("Aerodynamic Drag / Lift"))
        if cfg.enable_wind:
            col.prop(cfg, "air_drag", text=_tr("Air Drag"))
            col.prop(cfg, "air_lift", text=_tr("Air Lift"))


class GPUXPBD_PT_diagnostics(bpy.types.Panel):
    bl_label = "Diagnostics & Stability"
    bl_idname = "GPUXPBD_PT_diagnostics"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_active_object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context) -> bool:
        return _is_cloth_or_hair(context.active_object)

    def draw(self, context):
        layout = self.layout
        cfg = context.active_object.gpuxpbd
        box = layout.box()
        box.label(
            text=f"{_tr('Particles')}: {cfg.stat_sim_verts:,} | {_tr('Step')}: {cfg.stat_last_ms:.2f} ms",
            icon="TIME",
        )
        if cfg.stat_collider_summary:
            box.label(
                text=cfg.stat_collider_summary,
                icon="ERROR" if cfg.stat_collider_warning else "CHECKMARK",
            )
        if cfg.stat_stability_summary:
            box.label(
                text=cfg.stat_stability_summary,
                icon="CHECKMARK" if cfg.stat_stability_passed else "ERROR",
            )
        layout.prop(cfg, "custom_cache_path", text=_tr("Cache Path"))
        layout.prop(cfg, "keep_live_drape_on_stop", text=_tr("Keep Live Drape"))
