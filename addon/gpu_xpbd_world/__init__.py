# SPDX-License-Identifier: GPL-2.0-or-later
"""
GPU XPBD World — Unified Multi-Physics GPU Solver for Blender 5.3+ (v1.0.6)
Supports NVIDIA CUDA, Apple Silicon Metal, and Cross-Platform Vulkan Compute via Slang (`libgpu_xpbd_world`).
"""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent
from bpy.props import PointerProperty

from .core.world_session import close_all_world_sessions
from .geonodes import close_gn_timeline_session, register_geonodes, unregister_geonodes
from .i18n import register_translations, unregister_translations
from .operators import (
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_set_language,
    GPUXPBD_OT_sync_blender_language,
)
from .properties import (
    GPUXPBD_AddonPreferences,
    GPUXPBD_ObjectSettings,
    GPUXPBD_SceneSettings,
    GPUXPBD_WorldSettings,
)
from .ui import (
    GPUXPBD_PT_active_object,
    GPUXPBD_PT_collision,
    GPUXPBD_PT_diagnostics,
    GPUXPBD_PT_language_popover,
    GPUXPBD_PT_material,
    GPUXPBD_PT_weight_maps,
)
from .world_operators import (
    WORLD_OPERATOR_CLASSES,
    register_world_handlers,
    unregister_world_handlers,
)
from .world_ui import WORLD_UI_CLASSES

# Post-stack proxy sampling, root reconstruction, and PC2 publication in bake_cache().
HAIR_GUIDE_BAKE_ABI = 4

bl_info = {
    "name": "GPU XPBD World (Cloth, Hair, Fluid & Rigid)",
    "author": "GPU XPBD Contributors",
    "version": (1, 0, 4),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar (N) > GPU XPBD",
    "description": "Unified GPU XPBD multi-physics solver (Cloth, Hair, PBF Fluid, 6-DOF Rigid, 2-Way Coupling) powered by CUDA, Metal, and Vulkan Compute",
    "category": "Physics",
}

CLASSES = (
    GPUXPBD_AddonPreferences,
    GPUXPBD_ObjectSettings,
    GPUXPBD_SceneSettings,
    GPUXPBD_WorldSettings,
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_OT_set_language,
    GPUXPBD_OT_sync_blender_language,
    *WORLD_OPERATOR_CLASSES,
    GPUXPBD_PT_language_popover,
    *WORLD_UI_CLASSES,
    GPUXPBD_PT_active_object,
    GPUXPBD_PT_material,
    GPUXPBD_PT_weight_maps,
    GPUXPBD_PT_collision,
    GPUXPBD_PT_diagnostics,
)


@persistent
def _on_load_pre(_filepath=None) -> None:
    """Close all active GPU world & GeoNodes sessions before a new .blend file invalidates RNA pointers."""
    close_all_world_sessions(restore_live=False)
    close_gn_timeline_session()


def register() -> None:
    register_translations()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.gpuxpbd = PointerProperty(type=GPUXPBD_ObjectSettings)
    bpy.types.Scene.gpuxpbd = PointerProperty(type=GPUXPBD_SceneSettings)
    bpy.types.Scene.xpbd_world = PointerProperty(type=GPUXPBD_WorldSettings)
    register_geonodes()
    register_world_handlers()
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister() -> None:
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    unregister_world_handlers()
    unregister_geonodes()
    close_all_world_sessions(restore_live=False)
    if hasattr(bpy.types.Scene, "xpbd_world"):
        del bpy.types.Scene.xpbd_world
    if hasattr(bpy.types.Scene, "gpuxpbd"):
        del bpy.types.Scene.gpuxpbd
    if hasattr(bpy.types.Object, "gpuxpbd"):
        del bpy.types.Object.gpuxpbd
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    unregister_translations()
