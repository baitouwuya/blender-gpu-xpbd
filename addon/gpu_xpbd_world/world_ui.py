# SPDX-License-Identifier: GPL-2.0-or-later
"""Unified GPU XPBD World v1.0 N-Panel UI (Zero-Duplication Single-Hierarchy Layout)."""

from __future__ import annotations

import bpy

from .core.world_session import discover_world_entities, get_live_world_session
from .i18n import get_ui_language, tr_iface


def _t(msg: str) -> str:
    return tr_iface(msg)


class GPUXPBD_PT_unified_world(bpy.types.Panel):
    bl_label = "Unified GPU XPBD World"
    bl_idname = "GPUXPBD_PT_unified_world"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_order = 0

    def draw_header(self, context):
        lang = get_ui_language()
        badge = "中" if lang == "zh_HANS" else ("EN" if lang == "en_US" else "A/中")
        self.layout.popover(panel="GPUXPBD_PT_language_popover", text=badge, icon="WORLD", translate=False)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        w = scene.xpbd_world
        roster = discover_world_entities(scene)
        live_sess = get_live_world_session(scene)

        # Compute Backend & 1-click Benchmark
        box_hw = layout.box()
        row_be = box_hw.row(align=True)
        row_be.prop(w, "backend", text=_t("Backend"))
        row_be.operator("gpuxpbd.benchmark_gpu", text="", icon="PLAY")
        if w.stat_backend_summary:
            box_hw.label(text=w.stat_backend_summary, icon="SYSTEM")

        # Active World Roster Overview
        box_roster = layout.box()
        box_roster.label(text=_t("World Entities"), icon="PHYSICS")
        grid = box_roster.grid_flow(columns=2, even_columns=True, align=True)
        grid.label(text=f"{_t('Cloth')}: {len(roster['CLOTH'])}", icon="MOD_CLOTH")
        grid.label(text=f"{_t('Hair')}: {len(roster['HAIR'])}", icon="CURVES_DATA")
        grid.label(text=f"{_t('Fluid')}: {len(roster['FLUID_SOURCE']) + len(roster['FLUID_INFLOW'])}", icon="MOD_FLUIDSIM")
        grid.label(text=f"{_t('Rigid 6-DOF')}: {len(roster['RIGID_DYNAMIC'])}", icon="RIGID_BODY")
        grid.label(text=f"{_t('Soft Bodies')}: {len(roster['SOFT_BODY'])}", icon="MOD_SOFT_BODY")
        grid.label(text=f"{_t('Joints')}: {len(roster['RIGID_JOINT'])}", icon="CONSTRAINT_BONE")
        grid.label(text=f"{_t('Colliders')}: {len(roster['COLLIDER'])}", icon="MOD_PHYSICS")
        grid.label(text=f"{_t('Fields')}: {len(roster['FORCE_FIELD'])}", icon="FORCE_WIND")

        # Primary Actions: Bake / Live Playback / Reset / Free
        col_act = layout.column(align=True)
        col_act.scale_y = 1.25
        if w.bake_running:
            col_act.label(text=w.bake_progress_text or _t("Baking Unified World..."), icon="TIME")
        else:
            col_act.operator("gpuxpbd.bake_unified_world", text=_t("Bake Unified World"), icon="REC")

        row_live = layout.row(align=True)
        live_label = _t("Stop Live World") if (live_sess is not None or w.live_playback) else _t("Live Unified Playback")
        live_icon = "PAUSE" if (live_sess is not None or w.live_playback) else "PLAY"
        row_live.operator("gpuxpbd.toggle_unified_live", text=live_label, icon=live_icon)
        row_live.operator("gpuxpbd.reset_unified_world", text="", icon="LOOP_BACK")
        row_live.operator("gpuxpbd.free_unified_bake", text="", icon="TRASH")

        if w.stat_particles > 0 or w.stat_rigids > 0:
            box_stat = layout.box()
            box_stat.label(
                text=f"{_t('Particles')}: {w.stat_particles:,} | {_t('Rigids')}: {w.stat_rigids} | {w.stat_last_ms:.2f} ms",
                icon="TIME",
            )
            if w.stat_max_wetness > 1e-4:
                box_stat.label(text=f"{_t('Peak Wetness')}: {w.stat_max_wetness:.3f}", icon="MOD_FLUID")


class GPUXPBD_PT_world_solver(bpy.types.Panel):
    bl_label = "World Solver & Realtime"
    bl_idname = "GPUXPBD_PT_world_solver"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_unified_world"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        w = scene.xpbd_world
        scfg = scene.gpuxpbd

        row_sub = layout.row(align=True)
        row_sub.prop(w, "substeps", text=_t("Substeps"))
        row_sub.prop(w, "solver_iterations", text=_t("Iterations"))

        layout.prop(w, "use_scene_gravity", text=_t("Use Scene Gravity"))
        if not w.use_scene_gravity:
            layout.prop(w, "gravity", text=_t("Gravity"))

        layout.prop(w, "use_custom_frame_range", text=_t("Custom Frame Range"))
        if w.use_custom_frame_range:
            row_fr = layout.row(align=True)
            row_fr.prop(w, "bake_frame_start", text=_t("Start"))
            row_fr.prop(w, "bake_frame_end", text=_t("End"))

        layout.separator()
        row_rt = layout.row(align=True)
        row_rt.prop(scfg, "adaptive_realtime", text=_t("Adaptive FPS"))
        if scfg.adaptive_realtime:
            row_rt.prop(scfg, "realtime_target_fps", text=_t("Target"))
        row_gr = layout.row(align=True)
        row_gr.prop(scfg, "live_grab_enabled", text=_t("Ctrl+LMB Grab"))
        if scfg.live_grab_enabled:
            row_gr.prop(scfg, "live_grab_radius", text=_t("Radius"))


class GPUXPBD_PT_world_fluid_coupling(bpy.types.Panel):
    bl_label = "Fluid Domain & 2-Way Coupling"
    bl_idname = "GPUXPBD_PT_world_fluid_coupling"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_unified_world"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        w = context.scene.xpbd_world

        row_dom = layout.row(align=True)
        row_dom.prop(w, "fluid_domain", text=_t("Domain"))
        row_dom.operator("gpuxpbd.create_world_domain", text="", icon="FULLSCREEN_ENTER")

        col_fl = layout.column(align=True)
        col_fl.prop(w, "fluid_spacing", text=_t("Spacing"))
        col_fl.prop(w, "fluid_rest_density", text=_t("Rest Density"))
        row_fv = col_fl.row(align=True)
        row_fv.prop(w, "fluid_viscosity", text=_t("Viscosity"))
        row_fv.prop(w, "fluid_vorticity", text=_t("Vorticity"))
        col_fl.prop(w, "fluid_max_particles", text=_t("Max Particles"))

        layout.separator()
        layout.label(text=_t("2-Way Multi-Physics Coupling"), icon="LINKED")
        row_c1 = layout.row(align=True)
        row_c1.prop(w, "enable_fluid_cloth", text=_t("Fluid-Cloth"))
        row_c1.prop(w, "enable_fluid_hair", text=_t("Fluid-Hair"))
        row_c2 = layout.row(align=True)
        row_c2.prop(w, "enable_cloth_rigid", text=_t("Cloth-Rigid"))
        row_c2.prop(w, "enable_hair_rigid", text=_t("Hair-Rigid"))

        col_cp = layout.column(align=True)
        col_cp.prop(w, "fluid_cloth_drag", text=_t("Fluid Drag"))
        col_cp.prop(w, "fluid_buoyancy", text=_t("Buoyancy"))
        col_cp.prop(w, "wetness_rate", text=_t("Wetness Rate"))
        col_cp.prop(w, "wetness_mass_scale", text=_t("Wet Mass Gain"))
        col_cp.prop(w, "cloth_rigid_friction", text=_t("Rigid Friction"))


class GPUXPBD_PT_world_phase3_objects(bpy.types.Panel):
    bl_label = "Phase 3 Object Physics"
    bl_idname = "GPUXPBD_PT_world_phase3_objects"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_unified_world"
    bl_options = {"DEFAULT_CLOSED"}

    @staticmethod
    def _axis_modes(layout, cfg, prefix: str, label: str) -> None:
        box = layout.box()
        box.label(text=_t(label))
        row = box.row(align=True)
        row.prop(cfg, f"{prefix}_x", text="X")
        row.prop(cfg, f"{prefix}_y", text="Y")
        row.prop(cfg, f"{prefix}_z", text="Z")

    def draw(self, context):
        obj = context.object
        layout = self.layout
        if obj is None or getattr(obj, "gpuxpbd", None) is None:
            layout.label(text=_t("Select an object to assign a physics role"), icon="INFO")
            return
        cfg = obj.gpuxpbd
        layout.prop(cfg, "role", text=_t("Physics Role"))

        if cfg.role == "SOFT_BODY":
            box = layout.box()
            box.label(text=_t("Tet Soft Body"), icon="MOD_SOFT_BODY")
            box.prop(cfg, "soft_young_modulus")
            box.prop(cfg, "soft_poisson_ratio")
            row = box.row(align=True)
            row.prop(cfg, "soft_hydro_compliance")
            row.prop(cfg, "soft_dev_compliance")
            row.prop(cfg, "soft_volume_scale")
            row.prop(cfg, "soft_tet_resolution")
            row = box.row(align=True)
            row.prop(cfg, "soft_damping")
            row.prop(cfg, "soft_friction")
            row.prop(cfg, "soft_thickness")
            box.prop(cfg, "soft_pin_group")
            row = box.row(align=True)
            row.prop(cfg, "soft_enable_ground")
            row.prop(cfg, "soft_enable_collision")

        if cfg.role == "RIGID_JOINT":
            box = layout.box()
            box.label(text=_t("6-DOF Rigid Joint"), icon="CONSTRAINT_BONE")
            box.prop(cfg, "joint_type")
            box.prop(cfg, "joint_body_a")
            box.prop(cfg, "joint_body_b")
            self._axis_modes(box, cfg, "joint_linear_limit_mode", "Linear Limit Modes")
            self._axis_modes(box, cfg, "joint_angular_limit_mode", "Angular Limit Modes")
            box.prop(cfg, "joint_linear_lower")
            box.prop(cfg, "joint_linear_upper")
            box.prop(cfg, "joint_angular_lower")
            box.prop(cfg, "joint_angular_upper")
            box.prop(cfg, "joint_linear_compliance")
            box.prop(cfg, "joint_angular_compliance")
            box.prop(cfg, "joint_damping")
            box.prop(cfg, "joint_enable_motor")
            if cfg.joint_enable_motor:
                box.prop(cfg, "joint_motor_target_position")
                box.prop(cfg, "joint_motor_target_velocity")
                box.prop(cfg, "joint_motor_stiffness")
            box.prop(cfg, "joint_breakable")
            if cfg.joint_breakable:
                box.prop(cfg, "joint_break_force")
                box.prop(cfg, "joint_break_torque")
            if obj.get("gpuxpbd_joint_broken", False):
                box.label(text=_t("Joint Broken"), icon="ERROR")

        if cfg.role == "CLOTH":
            box = layout.box()
            box.label(text=_t("Cloth Plasticity & Tearing"), icon="MOD_CLOTH")
            box.prop(cfg, "cloth_enable_plasticity")
            if cfg.cloth_enable_plasticity:
                box.prop(cfg, "cloth_stretch_yield")
                box.prop(cfg, "cloth_stretch_plastic_rate")
                box.prop(cfg, "cloth_stretch_plastic_max")
                box.prop(cfg, "cloth_bend_yield")
                box.prop(cfg, "cloth_bend_plastic_rate")
                box.prop(cfg, "cloth_bend_plastic_max")
            box.prop(cfg, "cloth_enable_tearing")
            if cfg.cloth_enable_tearing:
                box.prop(cfg, "cloth_tear_stretch_threshold")
                box.prop(cfg, "cloth_tear_bend_threshold")
                box.prop(cfg, "cloth_max_tears_per_frame")
                box.prop(cfg, "cloth_enable_topology_split")
                if obj.get("gpuxpbd_topology_epoch", 0):
                    box.label(text=f"{_t('Topology Epoch')}: {obj.get('gpuxpbd_topology_epoch')}", icon="MESH_DATA")

        if cfg.role == "HAIR":
            box = layout.box()
            box.label(text=_t("Cosserat Twist Hair"), icon="CURVES_DATA")
            box.prop(cfg, "hair_enable_cosserat")
            if cfg.hair_enable_cosserat:
                box.prop(cfg, "hair_cosserat_stretch_shear_compliance")
                box.prop(cfg, "hair_cosserat_bend_compliance")
                box.prop(cfg, "hair_cosserat_twist_compliance")
                box.prop(cfg, "hair_cosserat_angular_damping")
                box.prop(cfg, "hair_cosserat_frame_inertia_scale")
                box.prop(cfg, "hair_cosserat_rest_twist_rate")


class GPUXPBD_PT_world_quick_setup(bpy.types.Panel):
    bl_label = "Quick Setup Helpers"
    bl_idname = "GPUXPBD_PT_world_quick_setup"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GPU XPBD"
    bl_parent_id = "GPUXPBD_PT_unified_world"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        op1 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Add Fluid Domain"), icon="CUBE")
        op1.setup_kind = "FLUID_DOMAIN"
        op2 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Add Fluid Inflow Emitter"), icon="MOD_FLUIDSIM")
        op2.setup_kind = "FLUID_INFLOW"
        op3 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Add Fluid Outflow Drain"), icon="X")
        op3.setup_kind = "FLUID_OUTFLOW"
        op4 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Add 6-DOF Rigid Body"), icon="RIGID_BODY")
        op4.setup_kind = "RIGID_DYNAMIC"
        op5 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Create Soft Body Drop"), icon="MOD_SOFT_BODY")
        op5.setup_kind = "SOFT_BODY_DROP"
        op6 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Create Hinge Pendulum Chain"), icon="CONSTRAINT_BONE")
        op6.setup_kind = "RIGID_HINGE_CHAIN"
        op7 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Create Tearable Cloth Curtain"), icon="MOD_CLOTH")
        op7.setup_kind = "TEARABLE_CLOTH"
        op8 = col.operator("gpuxpbd.quick_setup_world_entity", text=_t("Create Cosserat Curly Hair"), icon="CURVES_DATA")
        op8.setup_kind = "COSSERAT_HAIR"
        layout.separator()
        op9 = layout.operator("gpuxpbd.quick_setup_world_entity", text=_t("Create Coupled Demo Scene"), icon="SCENE_DATA")
        op9.setup_kind = "COUPLED_DEMO"


WORLD_UI_CLASSES = (
    GPUXPBD_PT_unified_world,
    GPUXPBD_PT_world_solver,
    GPUXPBD_PT_world_fluid_coupling,
    GPUXPBD_PT_world_phase3_objects,
    GPUXPBD_PT_world_quick_setup,
)
