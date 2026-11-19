# SPDX-License-Identifier: GPL-2.0-or-later
"""
High-speed Point Cache 2 (.pc2) binary streamer and non-destructive Blender 5.3
MeshCacheModifier stack manager.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import BinaryIO, Optional

import bpy
import numpy as np

CACHE_MODIFIER_NAME = "GPU_XPBD_Cache"
LIVE_SHAPEKEY_NAME = "GPU_Live_Drape"

# Generative / post-cloth modifiers that should evaluate AFTER cloth simulation
POST_CLOTH_MODIFIER_TYPES = {
    "SOLIDIFY",
    "SUBSURF",
    "MULTIRES",
    "CORRECTIVE_SMOOTH",
    "SMOOTH",
    "LAPLACIANSMOOTH",
    "BEVEL",
    "WIREFRAME",
    "TRIANGULATE",
    "DECIMATE",
    "WELD",
    "WEIGHTED_NORMAL",
    "NORMAL_EDIT",
}


class Pc2StreamWriter:
    """Streams simulated local-space float32 vertex frames directly into a .pc2 file."""

    def __init__(self, filepath: Path, num_verts: int, frame_start: int, sample_rate: float = 1.0) -> None:
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.num_verts = int(num_verts)
        self.frame_start = float(frame_start)
        self.sample_rate = float(sample_rate)
        self.num_samples = 0
        self._fh: Optional[BinaryIO] = open(self.filepath, "wb")
        self._write_header(0)

    def _write_header(self, sample_count: int) -> None:
        assert self._fh is not None
        self._fh.seek(0)
        hdr = struct.pack(
            "<12siiffi",
            b"POINTCACHE2\x00",
            1,
            self.num_verts,
            self.frame_start,
            self.sample_rate,
            int(sample_count),
        )
        self._fh.write(hdr)

    def append_frame(self, local_positions: np.ndarray) -> None:
        assert self._fh is not None
        arr = np.ascontiguousarray(local_positions, dtype="<f4")
        if arr.shape != (self.num_verts, 3):
            raise ValueError(f"Expected frame shape {(self.num_verts, 3)}, got {arr.shape}")
        self._fh.seek(0, os.SEEK_END)
        self._fh.write(memoryview(arr))
        self.num_samples += 1

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._write_header(self.num_samples)
            finally:
                file, self._fh = self._fh, None
                file.close()

    def __enter__(self) -> "Pc2StreamWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def default_cache_path_for_object(obj: bpy.types.Object) -> Path:
    """Returns a clean cache path alongside the .blend file or in Blender's temp directory."""
    safe_name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in obj.name)
    if bpy.data.is_saved and bpy.data.filepath:
        base_dir = Path(bpy.path.abspath("//")) / f"blendcache_{Path(bpy.data.filepath).stem}_gpuxpbd"
    else:
        base_dir = Path(bpy.app.tempdir) / "gpu_xpbd_cloth_cache"
    return base_dir / f"{safe_name}.pc2"


def ensure_mesh_cache_modifier(
    obj: bpy.types.Object,
    pc2_path: Path,
    frame_start: int,
) -> bpy.types.Modifier:
    """Attaches or updates a non-destructive MESH_CACHE modifier placed before Solidify/Subsurf."""
    # Mute native Blender CPU Cloth modifier if present so baked GPU cache drives the mesh cleanly
    for m in obj.modifiers:
        if m.type == "CLOTH" and (m.show_viewport or m.show_render):
            m.show_viewport = False
            m.show_render = False

    mod = obj.modifiers.get(CACHE_MODIFIER_NAME)
    created = False
    if mod is None or mod.type != "MESH_CACHE":
        if mod is not None:
            obj.modifiers.remove(mod)
        mod = obj.modifiers.new(CACHE_MODIFIER_NAME, "MESH_CACHE")
        created = True

    mod.cache_format = "PC2"
    mod.filepath = str(pc2_path)
    mod.time_mode = "FRAME"
    mod.play_mode = "SCENE"
    mod.deform_mode = "OVERWRITE"
    mod.interpolation = "LINEAR"
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    mod.frame_start = float(frame_start)
    mod.frame_scale = 1.0
    mod.factor = 1.0
    mod.show_viewport = True
    mod.show_render = True

    # Place right before the first post-cloth generative modifier (Solidify/Subsurf/CorrectiveSmooth)
    if created or len(obj.modifiers) > 1:
        target_idx = len(obj.modifiers) - 1
        for idx, m in enumerate(obj.modifiers):
            if m == mod:
                continue
            if m.type in POST_CLOTH_MODIFIER_TYPES:
                target_idx = idx
                break
        cur_idx = list(obj.modifiers).index(mod)
        if cur_idx > target_idx:
            try:
                obj.modifiers.move(cur_idx, target_idx)
            except Exception:
                pass

    return mod


def remove_mesh_cache_modifier(obj: bpy.types.Object, delete_file: bool = True) -> None:
    mod = obj.modifiers.get(CACHE_MODIFIER_NAME)
    if mod is not None:
        fp = Path(bpy.path.abspath(mod.filepath)) if getattr(mod, "filepath", "") else None
        obj.modifiers.remove(mod)
        if delete_file and fp and fp.is_file() and fp.suffix.lower() == ".pc2":
            try:
                fp.unlink()
            except OSError:
                pass
