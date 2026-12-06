#!/usr/bin/env python3
"""
Unified XPBD Multi-Physics Engine (v1.0) — Build-Time Slang Shader Compiler

Compiles single-source Slang compute shaders (`shaders/`) into three embedded
C++20 headers with zero end-user runtime SDK dependencies:
  - native/generated/world_shaders_msl.h    (MSL 3.0 text + Metal hot-kernel overrides)
  - native/generated/world_shaders_spirv.h  (Vulkan 1.1 / SPIR-V 1.3 words, no float32 atomics)
  - native/generated/world_shaders_cuda.h   (Portable CUDA C++ + reflection + PTX/CUBIN placeholders)

Enforces cross-backend architecture invariants at build time using Slang reflection:
  - Buffer slot count <= 20 per kernel
  - Push-constant payload <= 128 bytes
  - Identical push-constant field offsets across Metal, SPIR-V, and CUDA
  - Zero float32 atomic SPIR-V extensions (Vulkan 1.1 Core compatible)
  - Deterministic SHA-256 content hash for strict MTLBinaryArchive cache keying
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADERS_DIR = ROOT / "shaders"
GENERATED_DIR = ROOT / "native" / "generated"

MAX_BUFFER_SLOTS = 20
MAX_PUSH_CONSTANT_BYTES = 128


@dataclass(frozen=True)
class OverrideSpec:
    path: str
    entry: str
    threadgroup_size: int
    num_storage_buffers: int
    push_constant_bytes: int


@dataclass(frozen=True)
class KernelSpec:
    enum_name: str
    logical_name: str
    source: str
    entry: str
    metal_override: OverrideSpec | None = None
    cuda_override: OverrideSpec | None = None
    binding_slots: tuple[int, ...] | None = None
    push_constant_bytes: int | None = None
    defines: tuple[str, ...] = ()


def _slots(count: int) -> tuple[int, ...]:
    return tuple(range(count))


WORLD_KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_PHASE0_PREDICT",
        logical_name="phase0_predict",
        source="shaders/modules/phase0_smoke.slang",
        entry="phase0_predict",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_PHASE0_ACCUMULATE",
        logical_name="phase0_accumulate",
        source="shaders/modules/phase0_smoke.slang",
        entry="phase0_accumulate",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_PHASE0_HOT_KERNEL",
        logical_name="phase0_hot_kernel",
        source="shaders/modules/phase0_smoke.slang",
        entry="phase0_hot_kernel",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/phase0_override.metal",
            entry="phase0_hot_override",
            threadgroup_size=1,
            num_storage_buffers=3,
            push_constant_bytes=32,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_PREDICT",
        logical_name="cloth_hair_predict",
        source="shaders/modules/cloth_hair_predict.slang",
        entry="cloth_hair_predict",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_CLEAR_FORCE",
        logical_name="cloth_hair_clear_force",
        source="shaders/modules/cloth_hair_predict.slang",
        entry="cloth_hair_clear_force",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_AERODYNAMICS",
        logical_name="cloth_hair_aerodynamics",
        source="shaders/modules/cloth_hair_aero.slang",
        entry="cloth_hair_aerodynamics",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_DISTANCE",
        logical_name="cloth_hair_solve_distance",
        source="shaders/modules/cloth_hair_constraints.slang",
        entry="cloth_hair_solve_distance",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/cloth_hair_distance.metal",
            entry="cloth_hair_solve_distance_override",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/cloth_hair_hot.cu",
            entry="cloth_hair_solve_distance_cuda",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_BEND",
        logical_name="cloth_hair_solve_bend",
        source="shaders/modules/cloth_hair_constraints.slang",
        entry="cloth_hair_solve_bend",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/cloth_hair_bend.metal",
            entry="cloth_hair_solve_bend_override",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/cloth_hair_hot.cu",
            entry="cloth_hair_solve_bend_cuda",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_PINS_LRA",
        logical_name="cloth_hair_solve_pins_lra",
        source="shaders/modules/cloth_hair_constraints.slang",
        entry="cloth_hair_solve_pins_lra",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/cloth_hair_pins.metal",
            entry="cloth_hair_solve_pins_lra_override",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/cloth_hair_hot.cu",
            entry="cloth_hair_solve_pins_lra_cuda",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_COLLISION",
        logical_name="cloth_hair_solve_collision",
        source="shaders/modules/cloth_hair_collision.slang",
        entry="cloth_hair_solve_collision",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_VOLUME",
        logical_name="cloth_hair_solve_volume",
        source="shaders/modules/cloth_hair_volume.slang",
        entry="cloth_hair_solve_volume",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_VOLUME_DENOM",
        logical_name="cloth_hair_volume_denom",
        source="shaders/modules/cloth_hair_volume.slang",
        entry="cloth_hair_volume_denom",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_VOLUME_APPLY",
        logical_name="cloth_hair_volume_apply",
        source="shaders/modules/cloth_hair_volume.slang",
        entry="cloth_hair_volume_apply",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_VOLUME_CLEAR",
        logical_name="cloth_hair_volume_clear",
        source="shaders/modules/cloth_hair_volume.slang",
        entry="cloth_hair_volume_clear",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_COMMIT",
        logical_name="cloth_hair_commit",
        source="shaders/modules/cloth_hair_post.slang",
        entry="cloth_hair_commit",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SCATTER_RESIDUAL",
        logical_name="cloth_hair_scatter_residual",
        source="shaders/modules/cloth_hair_post.slang",
        entry="cloth_hair_scatter_residual",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_RESIDUAL",
        logical_name="cloth_hair_residual",
        source="shaders/modules/cloth_hair_post.slang",
        entry="cloth_hair_residual",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_CLEAR",
        logical_name="cloth_hair_self_hash_clear",
        source="shaders/modules/cloth_hair_self_hash_clear.slang",
        entry="cloth_hair_self_hash_clear",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_COUNT",
        logical_name="cloth_hair_self_hash_count",
        source="shaders/modules/cloth_hair_self_hash_count.slang",
        entry="cloth_hair_self_hash_count",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_SCAN",
        logical_name="cloth_hair_self_hash_scan_blocks",
        source="shaders/modules/cloth_hair_self_hash_scan.slang",
        entry="cloth_hair_self_hash_scan_blocks",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_TOP",
        logical_name="cloth_hair_self_hash_scan_top",
        source="shaders/modules/cloth_hair_self_hash_scan.slang",
        entry="cloth_hair_self_hash_scan_top",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_SCAN_ADD",
        logical_name="cloth_hair_self_hash_scan_add",
        source="shaders/modules/cloth_hair_self_hash_scan.slang",
        entry="cloth_hair_self_hash_scan_add",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SELF_HASH_SCATTER",
        logical_name="cloth_hair_self_hash_scatter",
        source="shaders/modules/cloth_hair_self_hash_scatter.slang",
        entry="cloth_hair_self_hash_scatter",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_SELF_COLLISION",
        logical_name="cloth_hair_solve_self_collision",
        source="shaders/modules/cloth_hair_self_collision.slang",
        entry="cloth_hair_solve_self_collision",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SHARED_BVH_REFIT_LEVEL",
        logical_name="shared_bvh_refit_level",
        source="shaders/modules/shared_acceleration.slang",
        entry="shared_bvh_refit_level",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUNTING_SORT_CLEAR",
        logical_name="counting_sort_clear",
        source="shaders/modules/counting_sort_grid.slang",
        entry="counting_sort_clear",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUNTING_SORT_COUNT",
        logical_name="counting_sort_count",
        source="shaders/modules/counting_sort_grid.slang",
        entry="counting_sort_count",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUNTING_SORT_SCAN",
        logical_name="counting_sort_scan",
        source="shaders/modules/counting_sort_grid.slang",
        entry="counting_sort_scan",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUNTING_SORT_SCATTER",
        logical_name="counting_sort_scatter",
        source="shaders/modules/counting_sort_grid.slang",
        entry="counting_sort_scatter",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_SOLVE_COLLISION_GROUND",
        logical_name="cloth_hair_solve_collision_ground",
        source="shaders/modules/cloth_hair_collision_ground.slang",
        entry="cloth_hair_solve_collision_ground",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_CLEAR",
        logical_name="fluid_grid_clear",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_clear",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_clear_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_clear_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_COUNT",
        logical_name="fluid_grid_count",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_count",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_count_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_count_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_SCAN_BLOCKS",
        logical_name="fluid_grid_scan_blocks",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_scan_blocks",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_scan_blocks_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_scan_blocks_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_SCAN_TOP",
        logical_name="fluid_grid_scan_top",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_scan_top",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_scan_top_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_scan_top_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_SCAN_ADD",
        logical_name="fluid_grid_scan_add",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_scan_add",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_scan_add_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_scan_add_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_SCATTER",
        logical_name="fluid_grid_scatter",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_scatter",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_scatter_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_scatter_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_PREDICT",
        logical_name="fluid_predict",
        source="shaders/modules/fluid_predict.slang",
        entry="fluid_predict",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_DENSITY",
        logical_name="fluid_density",
        source="shaders/modules/fluid_density.slang",
        entry="fluid_density",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_density.metal",
            entry="fluid_density_override",
            threadgroup_size=256,
            num_storage_buffers=5,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_density_cuda",
            threadgroup_size=256,
            num_storage_buffers=5,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_OUTFLOW",
        logical_name="fluid_outflow",
        source="shaders/modules/fluid_emit.slang",
        entry="fluid_outflow",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_INFLOW",
        logical_name="fluid_inflow",
        source="shaders/modules/fluid_emit.slang",
        entry="fluid_inflow",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_PREDICT",
        logical_name="fluid_body_predict",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_predict",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_SOLVE",
        logical_name="fluid_body_solve",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_solve",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_PROJECT",
        logical_name="fluid_body_project",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_project",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_COMMIT",
        logical_name="fluid_body_commit",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_commit",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_DRAG_GATHER",
        logical_name="fluid_body_drag_gather",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_drag_gather",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_DRAG_APPLY",
        logical_name="fluid_body_drag_apply",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_drag_apply",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_VELOCITY_POST",
        logical_name="fluid_velocity_post",
        source="shaders/modules/fluid_post.slang",
        entry="fluid_velocity_post",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_post.metal",
            entry="fluid_velocity_post_override",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_velocity_post_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_COMMIT",
        logical_name="fluid_commit",
        source="shaders/modules/fluid_post.slang",
        entry="fluid_commit",
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_commit_cuda",
            threadgroup_size=256,
            num_storage_buffers=10,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_VORTICITY",
        logical_name="fluid_vorticity",
        source="shaders/modules/fluid_post.slang",
        entry="fluid_vorticity",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_post.metal",
            entry="fluid_vorticity_override",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_vorticity_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_CORRECT",
        logical_name="fluid_correct",
        source="shaders/modules/fluid_correct.slang",
        entry="fluid_correct",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_GRID_REFRESH",
        logical_name="fluid_grid_refresh",
        source="shaders/modules/fluid_grid.slang",
        entry="fluid_grid_refresh",
        metal_override=OverrideSpec(
            path="shaders/overrides/metal/fluid_grid.metal",
            entry="fluid_grid_refresh_override",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/fluid_hot.cu",
            entry="fluid_grid_refresh_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_FLUID_BODY_RESET",
        logical_name="fluid_body_reset",
        source="shaders/modules/fluid_body.slang",
        entry="fluid_body_reset",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_SURFACE_CLEAR",
        logical_name="coupling_surface_clear",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_surface_clear",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_SURFACE_BUILD",
        logical_name="coupling_surface_build",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_surface_build",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_WETNESS_PREDICT",
        logical_name="coupling_wetness_predict",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_wetness_predict",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_FLUID_CLOTH_SOLVE",
        logical_name="coupling_fluid_cloth_solve",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_fluid_cloth_solve",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_CLOTH_RIGID_SOLVE",
        logical_name="coupling_cloth_rigid_solve",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_cloth_rigid_solve",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_RIGID_PROJECT",
        logical_name="coupling_rigid_project",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_rigid_project",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_APPLY_ACCUM",
        logical_name="coupling_apply_accum",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_apply_accum",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_POST_VELOCITY",
        logical_name="coupling_post_velocity",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_post_velocity",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_RIGID_VELOCITY",
        logical_name="coupling_rigid_velocity",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_rigid_velocity",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_ATTACHMENT_VELOCITY",
        logical_name="coupling_attachment_velocity",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_attachment_velocity",
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COUPLING_RIGID_DRAG_APPLY",
        logical_name="coupling_rigid_drag_apply",
        source="shaders/modules/coupling_surface.slang",
        entry="coupling_rigid_drag_apply",
    ),
    # Phase 3 kernel IDs are append-only.  Existing v1.0 IDs 0..62 are frozen.
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_PREDICT",
        logical_name="soft_body_predict",
        source="shaders/modules/soft_body_predict.slang",
        entry="soft_body_predict",
        binding_slots=_slots(9),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_predict_cuda",
            threadgroup_size=256,
            num_storage_buffers=9,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SOLVE_TET_HYDRO",
        logical_name="soft_body_solve_tet_hydro",
        source="shaders/modules/soft_body_constraints.slang",
        entry="soft_body_solve_tet_hydro",
        binding_slots=_slots(9),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_solve_tet_hydro_cuda",
            threadgroup_size=256,
            num_storage_buffers=9,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SOLVE_TET_DEVIATORIC",
        logical_name="soft_body_solve_tet_deviatoric",
        source="shaders/modules/soft_body_constraints.slang",
        entry="soft_body_solve_tet_deviatoric",
        binding_slots=_slots(9),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_solve_tet_deviatoric_cuda",
            threadgroup_size=256,
            num_storage_buffers=9,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_COLLISION",
        logical_name="soft_body_collision",
        source="shaders/modules/soft_body_collision.slang",
        entry="soft_body_collision",
        binding_slots=_slots(14),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_collision_cuda",
            threadgroup_size=256,
            num_storage_buffers=14,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_PLASTIC_UPDATE",
        logical_name="soft_body_plastic_update",
        source="shaders/modules/soft_body_post.slang",
        entry="soft_body_plastic_update",
        binding_slots=_slots(9),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_plastic_update_cuda",
            threadgroup_size=256,
            num_storage_buffers=9,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_COMMIT",
        logical_name="soft_body_commit",
        source="shaders/modules/soft_body_post.slang",
        entry="soft_body_commit",
        binding_slots=_slots(4),
        push_constant_bytes=128,
        defines=("XPBD_SOFT_POST_SHORT=1",),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_commit_cuda",
            threadgroup_size=256,
            num_storage_buffers=4,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SURFACE_SCATTER",
        logical_name="soft_body_surface_scatter",
        source="shaders/modules/soft_body_post.slang",
        entry="soft_body_surface_scatter",
        binding_slots=_slots(4),
        push_constant_bytes=128,
        defines=("XPBD_SOFT_POST_SHORT=1",),
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="soft_body_surface_scatter_cuda",
            threadgroup_size=256,
            num_storage_buffers=4,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_RIGID_JOINT_CLEAR",
        logical_name="rigid_joint_clear",
        source="shaders/modules/rigid_joint_post.slang",
        entry="rigid_joint_clear",
        binding_slots=_slots(13),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="rigid_joint_clear_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_RIGID_JOINT_SOLVE",
        logical_name="rigid_joint_solve",
        source="shaders/modules/rigid_joint_constraints.slang",
        entry="rigid_joint_solve",
        binding_slots=_slots(13),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="rigid_joint_solve_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_RIGID_JOINT_BREAK",
        logical_name="rigid_joint_break",
        source="shaders/modules/rigid_joint_constraints.slang",
        entry="rigid_joint_break",
        binding_slots=_slots(13),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="rigid_joint_break_cuda",
            threadgroup_size=64,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_RIGID_JOINT_VELOCITY",
        logical_name="rigid_joint_velocity",
        source="shaders/modules/rigid_joint_post.slang",
        entry="rigid_joint_velocity",
        binding_slots=_slots(13),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="rigid_joint_velocity_cuda",
            threadgroup_size=256,
            num_storage_buffers=13,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_PLASTIC_UPDATE",
        logical_name="cloth_hair_plastic_update",
        source="shaders/modules/cloth_hair_phase3.slang",
        entry="cloth_hair_plastic_update",
        binding_slots=_slots(7),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cloth_hair_plastic_update_cuda",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_CLOTH_HAIR_TEAR_MARK",
        logical_name="cloth_hair_tear_mark",
        source="shaders/modules/cloth_hair_phase3.slang",
        entry="cloth_hair_tear_mark",
        binding_slots=_slots(7),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cloth_hair_tear_mark_cuda",
            threadgroup_size=256,
            num_storage_buffers=7,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COSSERAT_PREDICT",
        logical_name="cosserat_predict",
        source="shaders/modules/cosserat_rods.slang",
        entry="cosserat_predict",
        binding_slots=_slots(11),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cosserat_predict_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COSSERAT_SOLVE_STRETCH_SHEAR",
        logical_name="cosserat_solve_stretch_shear",
        source="shaders/modules/cosserat_rods.slang",
        entry="cosserat_solve_stretch_shear",
        binding_slots=_slots(11),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cosserat_solve_stretch_shear_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COSSERAT_SOLVE_BEND_TWIST",
        logical_name="cosserat_solve_bend_twist",
        source="shaders/modules/cosserat_rods.slang",
        entry="cosserat_solve_bend_twist",
        binding_slots=_slots(11),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cosserat_solve_bend_twist_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_COSSERAT_COMMIT",
        logical_name="cosserat_commit",
        source="shaders/modules/cosserat_rods.slang",
        entry="cosserat_commit",
        binding_slots=_slots(11),
        push_constant_bytes=128,
        cuda_override=OverrideSpec(
            path="shaders/overrides/cuda/phase3_hot.cu",
            entry="cosserat_commit_cuda",
            threadgroup_size=256,
            num_storage_buffers=11,
            push_constant_bytes=128,
        ),
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SURFACE_HASH_CLEAR",
        logical_name="soft_body_surface_hash_clear",
        source="shaders/modules/soft_body_surface_clear.slang",
        entry="soft_body_surface_hash_clear",
        binding_slots=_slots(1),
        push_constant_bytes=128,
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SURFACE_HASH_BUILD",
        logical_name="soft_body_surface_hash_build",
        source="shaders/modules/soft_body_surface_build.slang",
        entry="soft_body_surface_hash_build",
        binding_slots=_slots(4),
        push_constant_bytes=128,
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SURFACE_COLLISION",
        logical_name="soft_body_surface_collision",
        source="shaders/modules/soft_body_surface_collision.slang",
        entry="soft_body_surface_collision",
        binding_slots=_slots(8),
        push_constant_bytes=128,
    ),
    KernelSpec(
        enum_name="XPBD_WORLD_KERNEL_SOFT_BODY_SURFACE_APPLY",
        logical_name="soft_body_surface_apply",
        source="shaders/modules/soft_body_surface_apply.slang",
        entry="soft_body_surface_apply",
        binding_slots=_slots(3),
        push_constant_bytes=128,
    ),

)


def locate_slangc(allow_download: bool = True) -> Path:
    fetch_script = ROOT / "tools" / "fetch_slang.py"
    cmd = [sys.executable, str(fetch_script), "--offline", "--print-path"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip())
    if not allow_download:
        raise RuntimeError(f"Offline slangc not available: {proc.stderr.strip()}")
    proc = subprocess.run(
        [sys.executable, str(fetch_script), "--print-path"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(proc.stdout.strip())


def slang_env(slangc: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dir = slangc.parent.parent / "lib"
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(lib_dir), env.get("DYLD_LIBRARY_PATH", "")])
        )
    elif os.name == "nt":
        env["PATH"] = os.pathsep.join([str(lib_dir), env.get("PATH", "")])
    else:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(lib_dir), env.get("LD_LIBRARY_PATH", "")])
        )
    return env


def run_slangc(slangc: Path, args: list[str]) -> str:
    proc = subprocess.run(
        [str(slangc), *args],
        cwd=str(ROOT),
        env=slang_env(slangc),
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(f"slangc failed ({proc.returncode}): {' '.join(args)}\n{combined}")
    if combined:
        print(f"[slangc warning]\n{combined}", file=sys.stderr)
    return combined


def extract_push_constant_layout(refl: dict) -> tuple[int, dict[str, tuple[int, int]]]:
    for param in refl.get("parameters", []):
        binding = param.get("binding", {})
        if binding.get("kind") in {"pushConstantBuffer", "constantBuffer", "uniform"}:
            ptype = param.get("type", {})
            if ptype.get("kind") == "constantBuffer":
                elem = ptype.get("elementType", {})
                if elem.get("kind") == "struct":
                    total = 0
                    for sz in elem.get("sizes", []):
                        if sz.get("kind") == "uniform":
                            total = int(sz.get("value", 0))
                    fields: dict[str, tuple[int, int]] = {}
                    for f in elem.get("fields", []):
                        fb = f.get("binding", {})
                        fields[f["name"]] = (int(fb.get("offset", -1)), int(fb.get("size", -1)))
                    return total, fields
    return 0, {}


def extract_spirv_extensions(spv_bytes: bytes) -> list[str]:
    if len(spv_bytes) < 20 or len(spv_bytes) % 4 != 0:
        raise RuntimeError(f"Invalid SPIR-V binary size: {len(spv_bytes)}")
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    if words[0] != 0x07230203:
        raise RuntimeError(f"Invalid SPIR-V magic: 0x{words[0]:08x}")
    exts: list[str] = []
    idx = 5
    while idx < len(words):
        word_count = words[idx] >> 16
        opcode = words[idx] & 0xFFFF
        if word_count == 0 or idx + word_count > len(words):
            break
        if opcode == 10:  # OpExtension
            raw = struct.pack(f"<{word_count - 1}I", *words[idx + 1 : idx + word_count])
            exts.append(raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace"))
        idx += word_count
    return exts


def format_c_raw_string(var_name: str, text: str) -> str:
    delim = "XPBD_SLANG_SRC"
    while f"){delim}\"" in text:
        delim += "_X"
    return f'static const char {var_name}[] = R"{delim}(\n{text}\n){delim}";'


def format_c_u32_array(var_name: str, data: bytes) -> str:
    assert len(data) % 4 == 0, f"SPIR-V binary must be 4-byte aligned, got {len(data)}"
    words = struct.unpack(f"<{len(data) // 4}I", data)
    lines = [f"alignas(16) static const uint32_t {var_name}[{len(words)}] = {{"]
    for i in range(0, len(words), 10):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 10])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def uniquify_generated_symbols(code: str, source_id: int) -> str:
    if source_id == 0:
        return code
    # Slang gives internal helper/context symbols local suffixes such as
    # `KernelContext_0` and `xpbd_eval_force_0` for each translation unit.
    # The runtime concatenates those units into one Metal/CUDA module, so make
    # the generated symbols translation-unit-unique before concatenation.
    return re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*_\d+)\b",
        rf"xpbd_m{source_id}_\1",
        code,
    )


def strip_duplicate_metal_preamble(code: str, source_id: int = 0) -> str:
    cleaned: list[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if stripped in {
            "#include <metal_stdlib>",
            "#include <metal_math>",
            "#include <metal_texture>",
            "using namespace metal;",
        }:
            continue
        cleaned.append(line)
    return uniquify_generated_symbols("\n".join(cleaned).strip(), source_id)


def sanitize_cuda_source(code: str, source_id: int = 0) -> str:
    # Replace machine-specific absolute slang-cuda-prelude.h path with portable include
    # (keep only one include at the top of the concatenated CUDA translation unit).
    if source_id == 0:
        sanitized = re.sub(
            r'#include\s+"[^"]*slang-cuda-prelude\.h"',
            '#include "slang-cuda-prelude.h"',
            code,
        )
    else:
        sanitized = re.sub(
            r'#include\s+"[^"]*slang-cuda-prelude\.h"\s*',
            "",
            code,
        )
    sanitized = uniquify_generated_symbols(sanitized, source_id)
    # Each Slang CUDA translation unit emits its own distinct GlobalParams struct layout
    # under the symbol `SLANG_globalParams`; uniquify per translation unit before merging.
    sanitized = re.sub(r"\bSLANG_globalParams\b", f"xpbd_m{source_id}_SLANG_globalParams", sanitized)
    return sanitized


def kernel_enum_block() -> str:
    lines = [
        "#ifndef XPBD_WORLD_KERNEL_ID_DEFINED",
        "#define XPBD_WORLD_KERNEL_ID_DEFINED",
        "enum XpbdWorldKernelId : uint32_t {",
    ]
    for idx, spec in enumerate(WORLD_KERNELS):
        lines.append(f"    {spec.enum_name} = {idx}u,")
    lines.append(f"    XPBD_WORLD_KERNEL_COUNT = {len(WORLD_KERNELS)}u,")
    lines.append("};")
    lines.append("#endif")
    return "\n".join(lines)


def compute_input_hash(slangc: Path) -> hashlib._Hash:
    h = hashlib.sha256()
    ver_proc = subprocess.run(
        [str(slangc), "-version"],
        env=slang_env(slangc),
        capture_output=True,
        text=True,
        check=True,
    )
    h.update((ver_proc.stdout + ver_proc.stderr).strip().encode("utf-8"))
    h.update(b"\0")

    all_inputs: list[Path] = []
    for sub in ("common", "modules"):
        sub_dir = SHADERS_DIR / sub
        if sub_dir.is_dir():
            all_inputs.extend(sorted(sub_dir.rglob("*.slang")))
    for spec in WORLD_KERNELS:
        if spec.metal_override:
            all_inputs.append(ROOT / spec.metal_override.path)
        if spec.cuda_override:
            all_inputs.append(ROOT / spec.cuda_override.path)

    seen: set[Path] = set()
    for p in sorted(all_inputs):
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        rel = p.relative_to(ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    for spec in WORLD_KERNELS:
        h.update(spec.logical_name.encode("utf-8"))
        h.update(b"\0")
        for define in spec.defines:
            h.update(define.encode("utf-8"))
            h.update(b"\0")
    return h


def compile_all(allow_download: bool = True) -> dict[str, object]:
    slangc = locate_slangc(allow_download=allow_download)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    content_hasher = compute_input_hash(slangc)
    push_layouts_by_target: dict[str, tuple[int, dict[str, tuple[int, int]]]] = {}

    spirv_blobs: dict[str, bytes] = {}
    spirv_meta: list[dict[str, object]] = []
    msl_sections: list[str] = []
    msl_meta: list[dict[str, object]] = []
    cuda_sections: list[str] = []
    cuda_meta: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="xpbd-slang-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. SPIR-V 1.3 (Vulkan 1.1 Core, per-entry module with "main")
        for spec in WORLD_KERNELS:
            out_spv = tmp / f"{spec.logical_name}.spv"
            out_refl = tmp / f"{spec.logical_name}_vk.json"
            args = [
                spec.source,
                "-target", "spirv",
                "-profile", "spirv_1_3",
                "-capability", "spvGroupNonUniform+spvGroupNonUniformArithmetic",
                "-emit-spirv-directly",
                "-fp-mode", "precise",
                "-DXPBD_TARGET_VULKAN=1",
            ]
            args.extend(f"-D{define}" for define in spec.defines)
            args.extend([
                "-entry", spec.entry,
                "-reflection-json", str(out_refl),
                "-o", str(out_spv),
            ])
            run_slangc(slangc, args)
            spv_bytes = out_spv.read_bytes()
            exts = extract_spirv_extensions(spv_bytes)
            for ext in exts:
                if "atomic_float" in ext.lower():
                    raise RuntimeError(
                        f"Kernel {spec.logical_name} emitted forbidden Vulkan float atomic extension: {ext}"
                    )
            refl = json.loads(out_refl.read_text(encoding="utf-8"))
            pc_size, pc_fields = extract_push_constant_layout(refl)
            if pc_size > MAX_PUSH_CONSTANT_BYTES:
                raise RuntimeError(
                    f"Kernel {spec.logical_name} push constants ({pc_size} B) exceed {MAX_PUSH_CONSTANT_BYTES} B"
                )
            if spec.push_constant_bytes is not None and pc_size != spec.push_constant_bytes:
                raise RuntimeError(
                    f"Kernel {spec.logical_name} push constants ({pc_size} B) do not match "
                    f"the frozen contract ({spec.push_constant_bytes} B)"
                )
            if pc_fields:
                push_layouts_by_target.setdefault("spirv", (pc_size, pc_fields))

            ep = refl["entryPoints"][0]
            tg_x = int(ep.get("threadGroupSize", [256, 1, 1])[0])
            binding_mask = 0
            max_slot = -1
            for b in ep.get("bindings", []):
                binfo = b.get("binding", {})
                if binfo.get("kind") == "descriptorTableSlot":
                    slot = int(binfo["index"])
                    if slot < 0 or slot >= MAX_BUFFER_SLOTS:
                        raise RuntimeError(
                            f"SPIR-V kernel {spec.logical_name} slot {slot} exceeds MAX_BUFFER_SLOTS={MAX_BUFFER_SLOTS}"
                        )
                    binding_mask |= 1 << slot
                    max_slot = max(max_slot, slot)

            num_ssbos = max_slot + 1 if max_slot >= 0 else 0
            actual_slots = tuple(i for i in range(MAX_BUFFER_SLOTS) if binding_mask & (1 << i))
            if spec.binding_slots is not None and actual_slots != spec.binding_slots:
                raise RuntimeError(
                    f"SPIR-V kernel {spec.logical_name} bindings {actual_slots} do not match "
                    f"the frozen contract {spec.binding_slots}"
                )
            spirv_blobs[spec.logical_name] = spv_bytes
            spirv_meta.append(
                {
                    "spec": spec,
                    "tg_x": tg_x,
                    "num_ssbos": num_ssbos,
                    "push_bytes": pc_size,
                    "binding_mask": binding_mask,
                }
            )
            content_hasher.update(spv_bytes)

        # 2. Metal (MSL 3.0 unified library + Metal hot-kernel overrides)
        slang_msl_entries_by_group: dict[tuple[str, tuple[str, ...]], list[KernelSpec]] = {}
        for spec in WORLD_KERNELS:
            if spec.metal_override is None:
                slang_msl_entries_by_group.setdefault((spec.source, spec.defines), []).append(spec)

        msl_refl_by_entry: dict[str, dict[str, object]] = {}
        for src_idx, ((src_path, defines), specs) in enumerate(slang_msl_entries_by_group.items()):
            out_metal = tmp / f"mod_{src_idx}.metal"
            out_refl = tmp / f"mod_{src_idx}_mtl.json"
            args = [
                src_path,
                "-target", "metal",
                "-fp-mode", "precise",
                "-line-directive-mode", "none",
                "-module-name", f"xpbd_world_msl_{src_idx}",
                "-DXPBD_TARGET_METAL=1",
                "-reflection-json", str(out_refl),
                "-o", str(out_metal),
            ]
            args.extend(f"-D{define}" for define in defines)
            for s in specs:
                args.extend(["-entry", s.entry])
            run_slangc(slangc, args)

            metal_text = out_metal.read_text(encoding="utf-8").strip()
            if src_idx == 0:
                msl_sections.append(uniquify_generated_symbols(metal_text, src_idx))
            else:
                msl_sections.append(strip_duplicate_metal_preamble(metal_text, src_idx))

            refl = json.loads(out_refl.read_text(encoding="utf-8"))
            pc_size, pc_fields = extract_push_constant_layout(refl)
            if pc_size > MAX_PUSH_CONSTANT_BYTES:
                raise RuntimeError(f"Metal push constants ({pc_size} B) exceed {MAX_PUSH_CONSTANT_BYTES} B")
            if pc_fields:
                push_layouts_by_target.setdefault("metal", (pc_size, pc_fields))

            for ep in refl.get("entryPoints", []):
                entry_spec = next((s for s in specs if s.entry == ep["name"]), None)
                tg_x = int(ep.get("threadGroupSize", [256, 1, 1])[0])
                max_buf_slot = 0
                for b in ep.get("bindings", []):
                    binfo = b.get("binding", {})
                    if binfo.get("kind") == "constantBuffer":
                        idx = int(binfo["index"])
                        if idx > MAX_BUFFER_SLOTS:
                            raise RuntimeError(
                                f"Metal kernel {ep['name']} buffer({idx}) exceeds {MAX_BUFFER_SLOTS}"
                            )
                        max_buf_slot = max(max_buf_slot, idx)
                if entry_spec is not None and entry_spec.push_constant_bytes is not None and pc_size != entry_spec.push_constant_bytes:
                    raise RuntimeError(
                        f"Metal kernel {entry_spec.logical_name} push constants ({pc_size} B) do not match "
                        f"the frozen contract ({entry_spec.push_constant_bytes} B)"
                    )
                if entry_spec is not None and entry_spec.binding_slots is not None and max_buf_slot != len(entry_spec.binding_slots):
                    raise RuntimeError(
                        f"Metal kernel {entry_spec.logical_name} uses {max_buf_slot} storage buffers; "
                        f"the frozen contract requires {len(entry_spec.binding_slots)}"
                    )
                msl_refl_by_entry[ep["name"]] = {
                    "tg_x": tg_x,
                    "num_ssbos": max_buf_slot,  # buffer(0) is push constants, buffer(1..N) are storage buffers
                    "push_bytes": pc_size,
                }

        appended_metal_overrides: set[str] = set()
        for spec in WORLD_KERNELS:
            if spec.metal_override is not None:
                ov = spec.metal_override
                if ov.num_storage_buffers > MAX_BUFFER_SLOTS:
                    raise RuntimeError(
                        f"Metal override {ov.entry} storage buffers ({ov.num_storage_buffers}) > {MAX_BUFFER_SLOTS}"
                    )
                if ov.path not in appended_metal_overrides:
                    ov_code = (ROOT / ov.path).read_text(encoding="utf-8")
                    msl_sections.append(
                        f"// --- Metal Hot-Kernel Override: {ov.path} ---\n"
                        + strip_duplicate_metal_preamble(ov_code)
                    )
                    appended_metal_overrides.add(ov.path)
                msl_meta.append(
                    {
                        "spec": spec,
                        "entry_name": ov.entry,
                        "tg_x": ov.threadgroup_size,
                        "num_ssbos": ov.num_storage_buffers,
                        "push_bytes": ov.push_constant_bytes,
                        "is_override": True,
                    }
                )
            else:
                info = msl_refl_by_entry[spec.entry]
                msl_meta.append(
                    {
                        "spec": spec,
                        "entry_name": spec.entry,
                        "tg_x": info["tg_x"],
                        "num_ssbos": info["num_ssbos"],
                        "push_bytes": info["push_bytes"],
                        "is_override": False,
                    }
                )

        unified_msl = "\n\n".join(msl_sections) + "\n"
        content_hasher.update(unified_msl.encode("utf-8"))

        # 3. CUDA C++ (portable Slang output + optional CUDA hot-kernel overrides + SLANG_globalParams reflection)
        slang_cuda_entries_by_group: dict[tuple[str, tuple[str, ...]], list[KernelSpec]] = {}
        for spec in WORLD_KERNELS:
            if spec.cuda_override is None:
                slang_cuda_entries_by_group.setdefault((spec.source, spec.defines), []).append(spec)

        cuda_refl_by_entry: dict[str, dict[str, object]] = {}
        for src_idx, ((src_path, defines), specs) in enumerate(slang_cuda_entries_by_group.items()):
            out_cu = tmp / f"mod_{src_idx}.cu"
            out_refl = tmp / f"mod_{src_idx}_cuda.json"
            args = [
                src_path,
                "-target", "cuda",
                "-fp-mode", "precise",
                "-line-directive-mode", "none",
                "-module-name", f"xpbd_world_cuda_{src_idx}",
                "-DXPBD_TARGET_CUDA=1",
                "-reflection-json", str(out_refl),
                "-o", str(out_cu),
            ]
            args.extend(f"-D{define}" for define in defines)
            for s in specs:
                args.extend(["-entry", s.entry])
            run_slangc(slangc, args)

            cu_text = sanitize_cuda_source(out_cu.read_text(encoding="utf-8").strip(), src_idx)
            cuda_sections.append(cu_text)

            refl = json.loads(out_refl.read_text(encoding="utf-8"))
            pc_size, pc_fields = extract_push_constant_layout(refl)
            if pc_size > MAX_PUSH_CONSTANT_BYTES:
                raise RuntimeError(f"CUDA push constants ({pc_size} B) exceed {MAX_PUSH_CONSTANT_BYTES} B")
            if pc_fields:
                push_layouts_by_target.setdefault("cuda", (pc_size, pc_fields))

            # Map parameter name -> byte offset in SLANG_globalParams
            params_offset = 0
            slot_offsets: list[int] = []
            global_params_size = 0
            for p in refl.get("parameters", []):
                b = p.get("binding", {})
                off = int(b.get("offset", 0))
                sz = int(b.get("size", 0))
                global_params_size = max(global_params_size, off + sz)
                pkind = p.get("type", {}).get("kind", "")
                if pkind == "constantBuffer":
                    params_offset = off
                elif pkind == "resource":
                    slot_offsets.append(off)
            if len(slot_offsets) > MAX_BUFFER_SLOTS:
                raise RuntimeError(f"CUDA module {src_path} uses {len(slot_offsets)} slots > {MAX_BUFFER_SLOTS}")

            for ep in refl.get("entryPoints", []):
                entry_spec = next((s for s in specs if s.entry == ep["name"]), None)
                if entry_spec is not None and entry_spec.push_constant_bytes is not None and pc_size != entry_spec.push_constant_bytes:
                    raise RuntimeError(
                        f"CUDA kernel {entry_spec.logical_name} push constants ({pc_size} B) do not match "
                        f"the frozen contract ({entry_spec.push_constant_bytes} B)"
                    )
                if entry_spec is not None and entry_spec.binding_slots is not None and len(slot_offsets) != len(entry_spec.binding_slots):
                    raise RuntimeError(
                        f"CUDA kernel {entry_spec.logical_name} uses {len(slot_offsets)} storage buffers; "
                        f"the frozen contract requires {len(entry_spec.binding_slots)}"
                    )
                tg_x = int(ep.get("threadGroupSize", [256, 1, 1])[0])
                cuda_refl_by_entry[ep["name"]] = {
                    "tg_x": tg_x,
                    "num_ssbos": len(slot_offsets),
                    "push_bytes": pc_size,
                    "global_params_name": f"xpbd_m{src_idx}_SLANG_globalParams",
                    "global_params_size": global_params_size,
                    "params_offset": params_offset,
                    "slot_offsets": slot_offsets,
                }

        appended_cuda_overrides: set[str] = set()
        for spec in WORLD_KERNELS:
            if spec.cuda_override is not None:
                ov = spec.cuda_override
                if ov.num_storage_buffers > MAX_BUFFER_SLOTS:
                    raise RuntimeError(
                        f"CUDA override {ov.entry} storage buffers ({ov.num_storage_buffers}) > {MAX_BUFFER_SLOTS}"
                    )
                if ov.push_constant_bytes > MAX_PUSH_CONSTANT_BYTES:
                    raise RuntimeError(
                        f"CUDA override {ov.entry} push constants ({ov.push_constant_bytes} B) > {MAX_PUSH_CONSTANT_BYTES}"
                    )
                if ov.path not in appended_cuda_overrides:
                    ov_code = (ROOT / ov.path).read_text(encoding="utf-8").strip()
                    cuda_sections.append(f"// --- CUDA Hot-Kernel Override: {ov.path} ---\n{ov_code}")
                    appended_cuda_overrides.add(ov.path)
                cuda_meta.append(
                    {
                        "spec": spec,
                        "entry_name": ov.entry,
                        "tg_x": ov.threadgroup_size,
                        "num_ssbos": ov.num_storage_buffers,
                        "push_bytes": ov.push_constant_bytes,
                        "global_params_name": "",
                        "global_params_size": 0,
                        "params_offset": 0,
                        "slot_offsets": [],
                        "is_override": True,
                    }
                )
            else:
                info = cuda_refl_by_entry[spec.entry]
                cuda_meta.append(
                    {
                        "spec": spec,
                        "entry_name": spec.entry,
                        "tg_x": info["tg_x"],
                        "num_ssbos": info["num_ssbos"],
                        "push_bytes": info["push_bytes"],
                        "global_params_name": info["global_params_name"],
                        "global_params_size": info["global_params_size"],
                        "params_offset": info["params_offset"],
                        "slot_offsets": info["slot_offsets"],
                        "is_override": False,
                    }
                )

        unified_cuda = "\n\n".join(cuda_sections) + "\n"
        content_hasher.update(unified_cuda.encode("utf-8"))

    # Cross-backend push-constant layout consistency check
    if len(push_layouts_by_target) >= 2:
        ref_name, ref_layout = next(iter(push_layouts_by_target.items()))
        for other_name, other_layout in push_layouts_by_target.items():
            if other_layout != ref_layout:
                raise RuntimeError(
                    f"Push-constant struct layout mismatch between {ref_name} and {other_name}:\n"
                    f"  {ref_name}: {ref_layout}\n"
                    f"  {other_name}: {other_layout}"
                )

    digest_hex = content_hasher.hexdigest()
    hash_u64 = int(digest_hex[:16], 16)

    # Emit native/generated/world_shaders_msl.h
    msl_rows = []
    for m in msl_meta:
        spec = m["spec"]
        msl_rows.append(
            f'    {{{spec.enum_name}, "{spec.logical_name}", "{m["entry_name"]}", '
            f'{m["tg_x"]}u, {m["num_ssbos"]}u, {m["push_bytes"]}u, '
            f'{"true" if m["is_override"] else "false"}}},'
        )
    msl_header = "\n".join(
        [
            "#pragma once",
            "// Auto-generated by tools/compile_shaders.py — DO NOT EDIT MANUALLY",
            "#include <cstddef>",
            "#include <cstdint>",
            "",
            kernel_enum_block(),
            "",
            f'static constexpr uint64_t XPBD_WORLD_SHADER_CONTENT_HASH = 0x{hash_u64:016x}ULL;',
            f'static constexpr const char* XPBD_WORLD_SHADER_CONTENT_HASH_STR = "{digest_hex}";',
            f"static constexpr uint32_t XPBD_WORLD_MAX_BUFFER_SLOTS = {MAX_BUFFER_SLOTS}u;",
            "",
            "struct XpbdWorldMslKernelMeta {",
            "    XpbdWorldKernelId id;",
            "    const char* logical_name;",
            "    const char* entry_name;",
            "    uint32_t threadgroup_size;",
            "    uint32_t num_storage_buffers;",
            "    uint32_t push_constant_bytes;",
            "    bool is_override;",
            "};",
            "",
            "static constexpr XpbdWorldMslKernelMeta g_world_msl_kernels[XPBD_WORLD_KERNEL_COUNT] = {",
            *msl_rows,
            "};",
            "",
            format_c_raw_string("g_world_msl_source", unified_msl),
            "",
        ]
    )
    (GENERATED_DIR / "world_shaders_msl.h").write_text(msl_header, encoding="utf-8")

    # Emit native/generated/world_shaders_spirv.h
    spv_arrays = [
        format_c_u32_array(f"g_world_spv_{spec.logical_name}", spirv_blobs[spec.logical_name])
        for spec in WORLD_KERNELS
    ]
    spv_rows = []
    for m in spirv_meta:
        spec = m["spec"]
        arr_name = f"g_world_spv_{spec.logical_name}"
        spv_rows.append(
            f'    {{{spec.enum_name}, "{spec.logical_name}", "main", {arr_name}, sizeof({arr_name}), '
            f'{m["tg_x"]}u, {m["num_ssbos"]}u, {m["push_bytes"]}u, 0x{m["binding_mask"]:x}u}},'
        )
    spirv_header = "\n".join(
        [
            "#pragma once",
            "// Auto-generated by tools/compile_shaders.py — DO NOT EDIT MANUALLY",
            "#include <cstddef>",
            "#include <cstdint>",
            "",
            kernel_enum_block(),
            "",
            f'static constexpr uint64_t XPBD_WORLD_SPIRV_CONTENT_HASH = 0x{hash_u64:016x}ULL;',
            f'static constexpr const char* XPBD_WORLD_SPIRV_CONTENT_HASH_STR = "{digest_hex}";',
            "",
            *spv_arrays,
            "",
            "struct XpbdWorldSpirvKernelMeta {",
            "    XpbdWorldKernelId id;",
            "    const char* logical_name;",
            "    const char* entry_name;",
            "    const uint32_t* spv_words;",
            "    size_t spv_byte_size;",
            "    uint32_t threadgroup_size;",
            "    uint32_t num_storage_buffers;",
            "    uint32_t push_constant_bytes;",
            "    uint32_t binding_mask;",
            "};",
            "",
            "static constexpr XpbdWorldSpirvKernelMeta g_world_spirv_kernels[XPBD_WORLD_KERNEL_COUNT] = {",
            *spv_rows,
            "};",
            "",
        ]
    )
    (GENERATED_DIR / "world_shaders_spirv.h").write_text(spirv_header, encoding="utf-8")

    # Emit native/generated/world_shaders_cuda.h
    cuda_rows = []
    for m in cuda_meta:
        spec = m["spec"]
        padded_slots = list(m["slot_offsets"]) + [0xFFFFFFFF] * (MAX_BUFFER_SLOTS - len(m["slot_offsets"]))
        slots_lit = ", ".join(f"0x{v:x}u" for v in padded_slots)
        cuda_rows.append(
            f'    {{{spec.enum_name}, "{spec.logical_name}", "{m["entry_name"]}", "{m["global_params_name"]}", '
            f'{m["tg_x"]}u, {m["num_ssbos"]}u, {m["push_bytes"]}u, '
            f'{m["global_params_size"]}u, {m["params_offset"]}u, {{{slots_lit}}}, '
            f'{"true" if m["is_override"] else "false"}}},'
        )
    cuda_header = "\n".join(
        [
            "#pragma once",
            "// Auto-generated by tools/compile_shaders.py — DO NOT EDIT MANUALLY",
            "#include <cstddef>",
            "#include <cstdint>",
            "",
            kernel_enum_block(),
            "",
            f'static constexpr uint64_t XPBD_WORLD_CUDA_CONTENT_HASH = 0x{hash_u64:016x}ULL;',
            f'static constexpr const char* XPBD_WORLD_CUDA_CONTENT_HASH_STR = "{digest_hex}";',
            "",
            "struct XpbdWorldCudaKernelMeta {",
            "    XpbdWorldKernelId id;",
            "    const char* logical_name;",
            "    const char* entry_name;",
            "    const char* global_params_name;",
            "    uint32_t threadgroup_size;",
            "    uint32_t num_storage_buffers;",
            "    uint32_t push_constant_bytes;",
            "    uint32_t global_params_size;",
            "    uint32_t params_offset;",
            f"    uint32_t slot_offsets[{MAX_BUFFER_SLOTS}];",
            "    bool is_override;",
            "};",
            "",
            "static constexpr XpbdWorldCudaKernelMeta g_world_cuda_kernels[XPBD_WORLD_KERNEL_COUNT] = {",
            *cuda_rows,
            "};",
            "",
            format_c_raw_string("g_world_cuda_source", unified_cuda),
            "",
            "// Precompiled CUDA binaries (populated by build.py when NVRTC is available).",
            "#define XPBD_WORLD_CUDA_HAS_CUBIN 1",
            "static constexpr const unsigned char* g_world_cuda_cubin_sm89 = nullptr;",
            "static constexpr size_t g_world_cuda_cubin_sm89_size = 0u;",
            "",
            "static constexpr const unsigned char* g_world_cuda_ptx = nullptr;",
            "static constexpr size_t g_world_cuda_ptx_size = 0u;",
            "",
        ]
    )
    (GENERATED_DIR / "world_shaders_cuda.h").write_text(cuda_header, encoding="utf-8")

    return {
        "hash": digest_hex,
        "hash_u64": hash_u64,
        "kernels": len(WORLD_KERNELS),
        "msl_bytes": len(unified_msl.encode("utf-8")),
        "spirv_bytes": sum(len(b) for b in spirv_blobs.values()),
        "cuda_bytes": len(unified_cuda.encode("utf-8")),
        "push_layout": push_layouts_by_target,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile unified XPBD Slang shaders for Metal, SPIR-V, and CUDA.")
    parser.add_argument("--offline", action="store_true", help="Do not download slangc if missing from .cache")
    args = parser.parse_args()
    summary = compile_all(allow_download=not args.offline)
    print(
        f"Compiled {summary['kernels']} Slang world kernels (hash={summary['hash'][:16]}): "
        f"MSL={summary['msl_bytes']:,} B, SPIR-V={summary['spirv_bytes']:,} B, CUDA={summary['cuda_bytes']:,} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
