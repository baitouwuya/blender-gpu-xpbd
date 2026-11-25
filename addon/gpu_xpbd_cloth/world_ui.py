# SPDX-License-Identifier: GPL-2.0-or-later
"""Blender 5.3 N-Panel UI for the Unified XPBD Multi-Physics World (v1.0)."""

from __future__ import annotations

import bpy

from .core.world_binding import query_world_device
from .core.world_session import discover_world_entities
from .i18n import tr_iface
from .ui import GPUXPBD_PanelBase, _label, _op, _prop, _prop_search


class GPUXPBD_PT_unified_world(GPUXPBD_PanelBase, bpy.types.Panel):
    bl_idname = "GPUXPBD_PT_unified_world"
    bl_label = "Unified XPBD World"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        wcfg = scene.xpbd_world

        # 1. Engine & Backend status
        box = layout.box()
        summary = wcfg.stat_backend_summary
        if not summary:
            info = query_world_device(wcfg.backend)
            if info.available:
                summary = f"{info.device_name} | {info.backend} (ABI v{info.abi_version})"
            else:
                summary = tr_iface("World Error: {error}").format(error=info.error)
        _label(box, summary, raw_dynamic=True, icon="WORLD")
        col = box.column(align=True)
        col.enabled = not (wcfg.bake_running or wcfg.live_playback)
        _prop(col, wcfg, "backend", text="World Backend")
        row = col.row(align=True)
        _prop(row, wcfg, "substeps", text="Substeps")
        _prop(row, wcfg, "solver_iterations", text="Iters")
        _prop(col, wcfg, "use_scene_gravity", text="Use Scene Gravity")
        if not wcfg.use_scene_gravity:
            _prop(col, wcfg, "gravity", text="World Gravity")

        # 2. Scene Entity Roster Summary
        roster = discover_world_entities(scene)
        rbox = layout.box()
        _label(rbox, "Unified Scene Roster", icon="OUTLINER")
        n_fluid = len(roster["FLUID_SOURCE"]) + len(roster["FLUID_INFLOW"]) + len(roster["FLUID_OUTFLOW"])
        roster_line = tr_iface(
            "Cloth: {c} | Hair: {h} | Fluid: {f} | Rigid: {r} | Colliders: {col} | Fields: {ff}"
        ).format(
            c=len(roster["CLOTH"]),
            h=len(roster["HAIR"]),
            f=n_fluid,
            r=len(roster["RIGID_DYNAMIC"]),
            col=len(roster["COLLIDER"]),
            ff=len(roster["FORCE_FIELD"]),
        )
        _label(rbox, roster_line, raw_dynamic=True)

        # Quick active object role & rigid/attachment shortcuts
        ob = context.active_object
        if ob is not None and hasattr(ob, "gpuxpbd"):
            ocfg = ob.gpuxpbd
            if ocfg.role == "RIGID_DYNAMIC":
                rcol = rbox.column(align=True)
                _prop(rcol, ocfg, "rigid_density_ratio", text="Rigid Density Ratio")
                _prop(rcol, ocfg, "rigid_friction", text="Rigid Friction")
            elif ocfg.role in ("CLOTH", "HAIR"):
                acol = rbox.column(align=True)
                _prop(acol, ocfg, "rigid_attach_target", text="Attach to Rigid Body")
                if ocfg.rigid_attach_target is not None:
                    if ob.type == "MESH":
                        _prop_search(acol, ocfg, "rigid_attach_group", ob, "vertex_groups", text="Attach Vertex Group")
                    _prop(acol, ocfg, "rigid_attach_compliance", text="Attach Compliance")

        # 3. Fluid Domain & Coupling Matrix
        fbox = layout.box()
        _label(fbox, "Fluid Domain & Coupling Matrix", icon="MOD_FLUIDSIM")
        row = fbox.row(align=True)
        _prop(row, wcfg, "fluid_domain", text="Domain")
        _op(row, "gpuxpbd.create_world_domain", text="", icon="ADD")
        row2 = fbox.row(align=True)
        _prop(row2, wcfg, "fluid_spacing", text="Spacing")
        _prop(row2, wcfg, "fluid_compliance", text="Compliance")
        row3 = fbox.row(align=True)
        _prop(row3, wcfg, "fluid_viscosity", text="Viscosity")
        _prop(row3, wcfg, "fluid_vorticity", text="Vorticity")

        grid = fbox.grid_flow(columns=2, even_columns=True, align=True)
        _prop(grid, wcfg, "enable_fluid_cloth", text="Fluid <-> Cloth", toggle=True)
        _prop(grid, wcfg, "enable_fluid_hair", text="Fluid <-> Hair", toggle=True)
        _prop(grid, wcfg, "enable_cloth_rigid", text="Cloth <-> 6-DOF Rigid", toggle=True)
        _prop(grid, wcfg, "enable_hair_rigid", text="Hair <-> 6-DOF Rigid", toggle=True)

        ccol = fbox.column(align=True)
        crow1 = ccol.row(align=True)
        _prop(crow1, wcfg, "fluid_cloth_drag", text="Drag")
        _prop(crow1, wcfg, "fluid_buoyancy", text="Buoyancy")
        crow2 = ccol.row(align=True)
        _prop(crow2, wcfg, "wetness_rate", text="Wetness Rate")
        _prop(crow2, wcfg, "wetness_mass_scale", text="Wet Mass Scale")
        crow3 = ccol.row(align=True)
        _prop(crow3, wcfg, "cloth_rigid_friction", text="Rigid Friction")
        _prop(crow3, wcfg, "max_effective_mass_ratio", text="Max Mass Ratio")

        # 4. Playback & Bake Actions
        abox = layout.box()
        if wcfg.bake_running:
            _label(
                abox,
                tr_iface("Baking Unified World: {progress} (ESC to cancel)").format(progress=wcfg.bake_progress_text),
                raw_dynamic=True,
                icon="TIME",
            )
            return

        prow = abox.row(align=True)
        prow.scale_y = 1.25
        _op(
            prow,
            "gpuxpbd.toggle_unified_live",
            text="Stop Live Playback" if wcfg.live_playback else "Live Unified Playback",
            icon="PAUSE" if wcfg.live_playback else "PLAY",
            depress=wcfg.live_playback,
        )
        _op(prow, "gpuxpbd.reset_unified_world", text="", icon="LOOP_BACK")

        _prop(abox, wcfg, "use_custom_frame_range", text="Custom Bake Range")
        if wcfg.use_custom_frame_range:
            rrow = abox.row(align=True)
            _prop(rrow, wcfg, "bake_frame_start", text="Start")
            _prop(rrow, wcfg, "bake_frame_end", text="End")

        brow = abox.row(align=True)
        brow.scale_y = 1.3
        _op(brow, "gpuxpbd.bake_unified_world", text="Bake Unified World", icon="RENDER_ANIMATION")
        _op(brow, "gpuxpbd.free_unified_bake", text="", icon="TRASH")

        if wcfg.stat_particles > 0 or wcfg.stat_rigids > 0:
            t_msg = tr_iface("Last Step: {ms:.2f} ms | Particles: {p:,} | Peak Wetness: {w:.2f}").format(
                ms=wcfg.stat_last_ms,
                p=wcfg.stat_particles,
                w=wcfg.stat_max_wetness,
            )
            _label(abox, t_msg, raw_dynamic=True, icon="INFO")


WORLD_UI_CLASSES = (
    GPUXPBD_PT_unified_world,
)
