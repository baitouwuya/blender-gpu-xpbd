# SPDX-License-Identifier: GPL-2.0-or-later
"""
GPU XPBD Cloth - High-Performance Multi-Backend GPU Garment & Cloth Solver Extension for Blender 5.3+.
"""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent
from bpy.props import PointerProperty

from .core.binding import shutdown_native_runtime
from .core.session import close_all_active_sessions
from .core.world_session import close_all_world_sessions
from .fluid import LIQUID_CLASSES, GPUXPBD_LiquidSettings, cancel_active_liquid_bake
from .geonodes import register_geonodes, unregister_geonodes
from .i18n import register_translations, unregister_translations
from .operators import (
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_OT_cancel_bake,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_set_language,
    GPUXPBD_OT_stop_live_simulate,
    GPUXPBD_OT_sync_blender_language,
)
from .properties import (
    GPUXPBD_AddonPreferences,
    GPUXPBD_ObjectSettings,
    GPUXPBD_SceneSettings,
    GPUXPBD_WorldSettings,
)
from .ui import (
    GPUXPBD_PT_collisions,
    GPUXPBD_PT_forces,
    GPUXPBD_PT_language_popover,
    GPUXPBD_PT_main,
    GPUXPBD_PT_material,
    GPUXPBD_PT_pins,
    GPUXPBD_PT_vertex_maps,
)
from .world_operators import (
    WORLD_OPERATOR_CLASSES,
    cancel_active_world_bake,
    on_world_frame_change_post,
    on_world_load_pre,
)
from .world_ui import WORLD_UI_CLASSES

CLASSES = (
    GPUXPBD_AddonPreferences,
    GPUXPBD_ObjectSettings,
    GPUXPBD_SceneSettings,
    GPUXPBD_WorldSettings,
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_cancel_bake,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_stop_live_simulate,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_OT_set_language,
    GPUXPBD_OT_sync_blender_language,
    GPUXPBD_PT_language_popover,
    GPUXPBD_PT_main,
    GPUXPBD_PT_material,
    GPUXPBD_PT_pins,
    GPUXPBD_PT_vertex_maps,
    GPUXPBD_PT_collisions,
    GPUXPBD_PT_forces,
    *LIQUID_CLASSES,
    *WORLD_OPERATOR_CLASSES,
    *WORLD_UI_CLASSES,
)


@persistent
def _on_load_pre(_dummy) -> None:
    """Release active simulation sessions before opening or creating a .blend."""
    cancel_active_liquid_bake()
    cancel_active_world_bake()
    close_all_active_sessions()
    close_all_world_sessions(restore_live=False)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    register_geonodes()
    register_translations()
    bpy.types.Object.gpuxpbd = PointerProperty(type=GPUXPBD_ObjectSettings)
    bpy.types.Scene.gpuxpbd = PointerProperty(type=GPUXPBD_SceneSettings)
    bpy.types.Scene.gpuxpbd_liquid = PointerProperty(type=GPUXPBD_LiquidSettings)
    bpy.types.Scene.xpbd_world = PointerProperty(type=GPUXPBD_WorldSettings)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if on_world_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(on_world_load_pre)
    if on_world_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(on_world_frame_change_post)


def unregister() -> None:
    if on_world_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(on_world_frame_change_post)
    if on_world_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(on_world_load_pre)
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    cancel_active_liquid_bake()
    cancel_active_world_bake()
    close_all_active_sessions()
    close_all_world_sessions(restore_live=False)
    if hasattr(bpy.types.Scene, "xpbd_world"):
        del bpy.types.Scene.xpbd_world
    if hasattr(bpy.types.Scene, "gpuxpbd_liquid"):
        del bpy.types.Scene.gpuxpbd_liquid
    if hasattr(bpy.types.Scene, "gpuxpbd"):
        del bpy.types.Scene.gpuxpbd
    if hasattr(bpy.types.Object, "gpuxpbd"):
        del bpy.types.Object.gpuxpbd
    unregister_translations()
    unregister_geonodes()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    shutdown_native_runtime()
