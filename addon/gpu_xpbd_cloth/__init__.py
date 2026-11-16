# SPDX-License-Identifier: GPL-2.0-or-later
"""
GPU XPBD Cloth - High-Performance GPU Garment & Cloth Solver Extension for Blender 5.3 (v1.7.1).
"""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent
from bpy.props import PointerProperty

from .core.binding import shutdown_native_runtime
from .core.session import close_all_active_sessions
from .operators import (
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_OT_cancel_bake,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_stop_live_simulate,
)
from .properties import GPUXPBD_ObjectSettings, GPUXPBD_SceneSettings
from .ui import (
    GPUXPBD_PT_collisions,
    GPUXPBD_PT_forces,
    GPUXPBD_PT_main,
    GPUXPBD_PT_material,
    GPUXPBD_PT_pins,
    GPUXPBD_PT_vertex_maps,
)

CLASSES = (
    GPUXPBD_ObjectSettings,
    GPUXPBD_SceneSettings,
    GPUXPBD_OT_bake_cache,
    GPUXPBD_OT_cancel_bake,
    GPUXPBD_OT_free_bake,
    GPUXPBD_OT_live_simulate,
    GPUXPBD_OT_stop_live_simulate,
    GPUXPBD_OT_clear_live_drape,
    GPUXPBD_OT_save_drape_shapekey,
    GPUXPBD_OT_benchmark_gpu,
    GPUXPBD_PT_main,
    GPUXPBD_PT_material,
    GPUXPBD_PT_pins,
    GPUXPBD_PT_vertex_maps,
    GPUXPBD_PT_collisions,
    GPUXPBD_PT_forces,
)


@persistent
def _on_load_pre(_dummy) -> None:
    """Releases active GPU cloth sessions before Blender unloads scene IDs on File -> Open / New."""
    close_all_active_sessions()


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.gpuxpbd = PointerProperty(type=GPUXPBD_ObjectSettings)
    bpy.types.Scene.gpuxpbd = PointerProperty(type=GPUXPBD_SceneSettings)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister() -> None:
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    close_all_active_sessions()
    if hasattr(bpy.types.Scene, "gpuxpbd"):
        del bpy.types.Scene.gpuxpbd
    if hasattr(bpy.types.Object, "gpuxpbd"):
        del bpy.types.Object.gpuxpbd
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    shutdown_native_runtime()
