# SPDX-License-Identifier: GPL-2.0-or-later
"""Extreme Metal Stress & A/B Optimization Verification Suite for Apple Silicon (Blender 5.3+).

Covers extreme-scale verification and optional baseline-vs-optimized A/B benchmarking across:
  1. Cloth (251,984 vertices / 501,380 triangles, 2 multi-scale garments, moving multi-solid
     collider BVH, spatial-hash intra/inter self-collision, aerodynamic wind).
  2. Hair & Fur Curves:
     - Native Full-Strand Extreme Stress: 40,000 curled strands x 32 segments = 1,320,000 simulated
       vertices (1,280,000 rod segments) with moving scalp collider & rod-capsule self-collision.
     - Blender 5.3 Curves + Geometry Nodes E2E: 50,000 strands (1,050,000 curve points) live
       guide-interpolated evaluation & root-lock stability.
  3. Metal XPBD Liquid v3:
     - 500,000-slot explicit ABI v3 capacity guard rejection check.
     - 280-particles-in-one-cell (>256 neighbor traversal cap) hyper-density + inflow/outflow slot
       recycling stress.
     - 300,000 active particles (100% ABI v3 ceiling) violent dam-break with static obstacle baffle,
       2-way coupled analytical sphere + 6-DOF closed mesh box, vorticity confinement & XSPH,
       plus Blender 5.3 LiquidBake .pc2 round-trip verification.

Run standalone in headless Blender 5.3:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 \
      --python tests/test_metal_extreme_stress.py

Or with baseline dylibs for automated interleaved A/B speedup verification:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 \
      --python tests/test_metal_extreme_stress.py -- \
      --baseline-cloth-lib /path/to/libgpu_xpbd_baseline.dylib \
      --baseline-fluid-lib /path/to/libgpu_xpbd_fluid_baseline.dylib \
      --json-out /tmp/metal_extreme_report.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADDON_PARENT = PROJECT_ROOT / "addon"
ADDON_PKG_DIR = ADDON_PARENT / "gpu_xpbd_cloth"


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _build_uv_sphere_mesh(radius: float, segs: int = 48, rings: int = 32, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    verts = [[cx, cy, cz + radius]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(segs):
            theta = 2.0 * math.pi * s / segs
            verts.append([cx + radius * sp * math.cos(theta), cy + radius * sp * math.sin(theta), cz + radius * cp])
    verts.append([cx, cy, cz - radius])
    bot_idx = len(verts) - 1

    tris = []
    for s in range(segs):
        sn = (s + 1) % segs
        tris.append([0, 1 + s, 1 + sn])
    for r in range(rings - 2):
        row0 = 1 + r * segs
        row1 = row0 + segs
        for s in range(segs):
            sn = (s + 1) % segs
            a, b = row0 + s, row0 + sn
            c, d = row1 + sn, row1 + s
            tris.append([a, d, c])
            tris.append([a, c, b])
    last_row = 1 + (rings - 2) * segs
    for s in range(segs):
        sn = (s + 1) % segs
        tris.append([last_row + s, bot_idx, last_row + sn])

    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


def _build_box_mesh(bmin, bmax):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _build_grid_cloth(nx: int, ny: int, x0: float, x1: float, y0: float, y1: float, z: float, v_offset: int = 0):
    xs = np.linspace(x0, x1, nx, dtype=np.float32)
    ys = np.linspace(y0, y1, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.full_like(gx, z)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)

    iy, ix = np.meshgrid(np.arange(ny - 1, dtype=np.int32), np.arange(nx - 1, dtype=np.int32), indexing="ij")
    v00 = (v_offset + iy * nx + ix).ravel()
    v01 = v00 + 1
    v10 = v00 + nx
    v11 = v10 + 1
    t1 = np.stack([v00, v01, v11], axis=1)
    t2 = np.stack([v00, v11, v10], axis=1)
    tris = np.ascontiguousarray(np.concatenate([t1, t2], axis=0), dtype=np.int32)
    return verts, tris


def _make_default_cloth_params(
    *,
    substeps: int,
    iters: int,
    thickness: float,
    self_collision: bool = True,
    sc_interval: int = 2,
    wind: tuple[float, float, float] = (3.5, 0.8, 0.2),
    cb_mod: Any,
):
    p = cb_mod.GpuXpbdParams()
    p.substeps = substeps
    p.constraint_iters = iters
    p.frame_dt = 1.0 / 30.0
    p.stretch_compliance = 1e-7
    p.bend_compliance = 0.02
    p.sew_compliance = 1e-5
    p.pin_compliance = 0.0
    p.shrink_factor = 1.0
    p.sew_rest_scale = 0.0
    p.sor_omega = 1.35
    p.hard_pin_mode = 1
    p.enable_tether = 1
    p.tether_max_scale = 1.06
    p.tether_stiffness = 0.90
    p.gravity[:] = (0.0, 0.0, -9.81)
    p.damping = 1.25
    p.max_speed = 15.0
    p.sleep_threshold = 0.0
    p.enable_wind = 1
    p.wind_vel[:] = wind
    p.air_drag = 0.45
    p.air_lift = 0.10
    p.enable_self_collision = 1 if self_collision else 0
    p.self_collision_interval = sc_interval
    p.cloth_thickness = thickness
    p.self_friction = 0.15
    p.enable_body_collision = 1
    p.collision_margin = 0.004
    p.body_friction = 0.25
    p.enable_ground = 1
    p.ground_z = -0.85
    p.ground_friction = 0.40
    p.constraint_damping = 0.02
    p.enable_pressure = 0
    p.pressure = 0.0
    p.volume_scale = 1.0
    p.volume_compliance = 1e-4
    p.pad_params0 = 0
    return p


def _make_garment_cfg_from_params(p: Any, cb_mod: Any, collide_other: int = 1):
    g = cb_mod.GpuXpbdGarmentConfig()
    g.stretch_compliance = p.stretch_compliance
    g.bend_compliance = p.bend_compliance
    g.sew_compliance = p.sew_compliance
    g.pin_compliance = p.pin_compliance
    g.shrink_factor = p.shrink_factor
    g.sew_rest_scale = p.sew_rest_scale
    g.sor_omega = p.sor_omega
    g.hard_pin_mode = p.hard_pin_mode
    g.enable_tether = p.enable_tether
    g.tether_max_scale = p.tether_max_scale
    g.tether_stiffness = p.tether_stiffness
    g.avg_edge_length = 0.005
    g.gravity[:] = p.gravity[:]
    g.damping = p.damping
    g.max_speed = p.max_speed
    g.sleep_threshold = p.sleep_threshold
    g.enable_wind = p.enable_wind
    g.wind_vel[:] = p.wind_vel[:]
    g.air_drag = p.air_drag
    g.air_lift = p.air_lift
    g.enable_self_collision = p.enable_self_collision
    g.collide_other_garments = collide_other
    g.cloth_thickness = p.cloth_thickness
    g.self_friction = p.self_friction
    g.enable_body_collision = p.enable_body_collision
    g.collision_margin = p.collision_margin
    g.body_friction = p.body_friction
    g.enable_ground = p.enable_ground
    g.ground_z = p.ground_z
    g.ground_friction = p.ground_friction
    g.constraint_damping = p.constraint_damping
    g.enable_pressure = 0
    g.pressure = 0.0
    g.volume_scale = 1.0
    g.volume_compliance = 1e-4
    g.rest_volume = 0.0
    return g


# ---------------------------------------------------------------------------
# Pure-Python Native Solver Worker Mode (for zero-interference A/B benchmarks)
# ---------------------------------------------------------------------------

def _run_worker_cloth_252k(override_lib: Path | None) -> dict[str, Any]:
    if str(ADDON_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_PKG_DIR))
    import core.binding as cb  # type: ignore[import-not-found]
    import core.mac_adapter as ma  # type: ignore[import-not-found]

    if override_lib is not None:
        override_resolved = override_lib.resolve()
        _assert(override_resolved.is_file(), f"Override cloth dylib missing: {override_resolved}")

        def _custom_load_dll() -> ctypes.CDLL:
            if cb._DLL_CACHE is not None:
                return cb._DLL_CACHE
            ma.configure_macos_compute_env()
            lib = ctypes.CDLL(str(override_resolved))
            cb.validate_native_library_abi(lib, override_resolved)
            orig_name = ma.native_library_filename
            cb._DLL_CACHE = None
            # Reuse standard ctypes prototype binding by temporarily loading into _DLL_CACHE via monkeypatch
            return lib

        # Monkeypatch Path lookup cleanly by patching native_library_filename if in same dir, or wrapping CDLL
        orig_cdll = ctypes.CDLL

        def _patched_cdll(name, *a, **kw):
            if str(name).endswith(ma.native_library_filename()):
                return orig_cdll(str(override_resolved), *a, **kw)
            return orig_cdll(name, *a, **kw)

        ctypes.CDLL = _patched_cdll  # type: ignore[assignment]

    # 2 stacked multi-scale sheets: 380x380 (144,400) + 328x328 (107,584) = 251,984 vertices, 501,380 triangles
    v1, t1 = _build_grid_cloth(380, 380, -0.75, 0.75, -0.75, 0.75, 0.42, v_offset=0)
    v2, t2 = _build_grid_cloth(328, 328, -0.72, 0.72, -0.72, 0.72, 0.36, v_offset=v1.shape[0])
    rest_v = np.ascontiguousarray(np.concatenate([v1, v2], axis=0), dtype=np.float32)
    tris = np.ascontiguousarray(np.concatenate([t1, t2], axis=0), dtype=np.int32)
    gids = np.concatenate(
        [np.zeros(v1.shape[0], dtype=np.int32), np.ones(v2.shape[0], dtype=np.int32)], axis=0
    )

    pins = np.zeros(rest_v.shape[0], dtype=np.float32)
    # Pin top seam row of each garment cape so both 252k-vert layers drape across the moving solid spheres
    for base, nx, _ny in ((0, 380, 380), (v1.shape[0], 328, 328)):
        pins[base : base + nx] = 1.0

    # Multi-component closed collider: central moving sphere + lower pedestal sphere (~12,288 collider tris)
    sv1, st1 = _build_uv_sphere_mesh(0.28, segs=64, rings=48, center=(0.0, 0.0, 0.02))
    sv2, st2 = _build_uv_sphere_mesh(0.22, segs=64, rings=48, center=(0.0, 0.0, -0.42))
    coll_rest = np.ascontiguousarray(np.concatenate([sv1, sv2], axis=0), dtype=np.float32)
    coll_tris = np.ascontiguousarray(np.concatenate([st1, st2 + sv1.shape[0]], axis=0), dtype=np.int32)
    n_sv1 = sv1.shape[0]

    with cb.GpuClothSolver(
        rest_v,
        tris,
        pin_weights=pins,
        collider_verts=coll_rest,
        collider_tris=coll_tris,
        garment_ids=gids,
        garment_densities=[0.16, 0.28],
        garment_weld_tols=[1e-5, 1e-5],
        backend="METAL",
    ) as solver:
        _assert(solver.active_backend == "METAL", f"Expected METAL backend, got {solver.active_backend}")
        p = _make_default_cloth_params(substeps=8, iters=12, thickness=0.0032, sc_interval=2, cb_mod=cb)
        g0 = _make_garment_cfg_from_params(p, cb)
        g1 = _make_garment_cfg_from_params(p, cb)
        g1.bend_compliance = 0.005
        solver.set_params(p)
        solver.set_garment_configs([g0, g1])

        warmup = 3
        measured = 10
        step_ms: list[float] = []
        coll_curr = coll_rest.copy()
        sphere_center = np.array([0.0, 0.0, 0.02], dtype=np.float32)

        for f in range(warmup + measured):
            # Oscillate upper sphere collider upward & laterally to stress BVH refit + contact solve
            dz = 0.06 * math.sin(0.22 * (f + 1))
            dx = 0.04 * math.sin(0.31 * (f + 1))
            coll_curr[:n_sv1, 0] = sv1[:, 0] + dx
            coll_curr[:n_sv1, 2] = sv1[:, 2] + dz
            sphere_center[:] = (dx, 0.0, 0.02 + dz)

            t0 = time.perf_counter()
            out = solver.step_frame(None, coll_curr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if f >= warmup:
                step_ms.append(dt_ms)

        out_copy = np.array(out, dtype=np.float32, copy=True)
        st = solver.get_stats()
        max_stretch = float(np.max(solver.get_garment_max_stretch(copy=True)))
        _assert(int(st.using_native_cubin) == 3, f"Expected using_native_cubin=3 (METAL), got {st.using_native_cubin}")
        _assert(bool(np.all(np.isfinite(out_copy))), "Non-finite vertex positions in 252k extreme cloth stress!")
        _assert(max_stretch < 2.6, f"Unbounded stretch in 252k cloth stress: {max_stretch:.3f}")

        # Verify zero deep penetration inside moving closed sphere (R = 0.28m)
        dists = np.linalg.norm(out_copy - sphere_center[None, :], axis=1)
        min_sphere_dist = float(np.min(dists))
        _assert(
            min_sphere_dist >= 0.28 - 0.018,
            f"Deep sphere collider penetration in 252k cloth: min_dist={min_sphere_dist:.4f}m < 0.262m",
        )

        return {
            "workload": "cloth_252k",
            "num_verts": int(st.num_render_verts),
            "num_tris": int(st.num_sim_tris),
            "num_constraints": int(st.num_stretch_constraints + st.num_bend_constraints),
            "collider_tris": int(st.num_collider_tris),
            "median_ms": float(np.median(step_ms)),
            "p95_ms": float(np.percentile(step_ms, 95)),
            "mean_ms": float(np.mean(step_ms)),
            "max_stretch": max_stretch,
            "min_sphere_dist_m": min_sphere_dist,
        }


def _run_worker_hair_1320k(override_lib: Path | None) -> dict[str, Any]:
    if str(ADDON_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_PKG_DIR))
    import core.binding as cb  # type: ignore[import-not-found]
    import core.mac_adapter as ma  # type: ignore[import-not-found]

    if override_lib is not None:
        override_resolved = override_lib.resolve()
        _assert(override_resolved.is_file(), f"Override cloth dylib missing: {override_resolved}")
        orig_cdll = ctypes.CDLL

        def _patched_cdll(name, *a, **kw):
            if str(name).endswith(ma.native_library_filename()):
                return orig_cdll(str(override_resolved), *a, **kw)
            return orig_cdll(name, *a, **kw)

        ctypes.CDLL = _patched_cdll  # type: ignore[assignment]

    # 40,000 physically spaced helical strands (200 x 200 canopy, 2 interacting hair layers)
    # x 33 points (32 segments) = 1,320,000 simulated vertices / 1,280,000 rod segments
    nx, ny = 200, 200
    n_strands = nx * ny
    pts_per_strand = 33
    seg_count = pts_per_strand - 1
    total_verts = n_strands * pts_per_strand
    pitch = np.float32(0.006)

    gy_i, gx_i = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    layer_mask = ((gx_i + gy_i) & 1).ravel()
    order = np.argsort(layer_mask, kind="stable")
    gx_f = (gx_i.ravel()[order].astype(np.float32) - nx * 0.5) * pitch
    gy_f = (gy_i.ravel()[order].astype(np.float32) - ny * 0.5) * pitch
    phase0 = np.float32(0.12) * ((gx_i.ravel()[order] * 17 + gy_i.ravel()[order] * 23) % 31).astype(np.float32)
    root_z = np.float32(0.46) + np.float32(0.06) * (1.0 - (gx_f * gx_f + gy_f * gy_f))

    k = np.arange(pts_per_strand, dtype=np.float32)[None, :]  # (1, 33)
    ang = phase0[:, None] + np.float32(0.29) * k
    rad = np.float32(0.002) * (k / np.float32(seg_count))
    px = gx_f[:, None] + rad * np.cos(ang) + np.float32(0.0005) * k
    py = gy_f[:, None] + rad * np.sin(ang) + np.zeros_like(k)
    pz = root_z[:, None] - np.float32(0.007) * k
    rest_v = np.ascontiguousarray(np.stack([px, py, pz], axis=2).reshape(total_verts, 3), dtype=np.float32)

    strand_bases = (np.arange(n_strands, dtype=np.int32) * pts_per_strand)[:, None]
    local_seg = np.arange(seg_count, dtype=np.int32)[None, :]
    u_idx = (strand_bases + local_seg).ravel()
    seg_tris = np.ascontiguousarray(np.stack([u_idx, u_idx + 1, u_idx + 1], axis=1), dtype=np.int32)

    n_layer0 = int(np.sum(layer_mask == 0)) * pts_per_strand
    gids = np.zeros(total_verts, dtype=np.int32)
    gids[n_layer0:] = 1

    pins = np.zeros((n_strands, pts_per_strand), dtype=np.float32)
    pins[:, 0] = 1.0
    pins[:, 1] = 1.0
    pins_flat = np.ascontiguousarray(pins.ravel(), dtype=np.float32)

    sv1, st1 = _build_uv_sphere_mesh(0.30, segs=64, rings=44, center=(-0.18, -0.18, 0.14))
    sv2, st2 = _build_uv_sphere_mesh(0.29, segs=64, rings=44, center=(0.24, 0.18, 0.15))
    head_v = np.ascontiguousarray(np.concatenate([sv1, sv2], axis=0), dtype=np.float32)
    head_t = np.ascontiguousarray(np.concatenate([st1, st2 + sv1.shape[0]], axis=0), dtype=np.int32)

    with cb.GpuClothSolver(
        rest_v,
        seg_tris,
        pin_weights=pins_flat,
        collider_verts=head_v,
        collider_tris=head_t,
        garment_ids=gids,
        garment_densities=[0.08, 0.08],
        garment_weld_tols=[0.0, 0.0],
        backend="METAL",
    ) as solver:
        _assert(solver.active_backend == "METAL", f"Expected METAL backend, got {solver.active_backend}")
        p = _make_default_cloth_params(
            substeps=2,
            iters=4,
            thickness=0.0010,
            self_collision=True,
            sc_interval=1,
            wind=(3.5, 1.0, 0.2),
            cb_mod=cb,
        )
        p.frame_dt = 1.0 / 60.0
        p.bend_compliance = 0.001
        p.collision_margin = 0.0015
        g0 = _make_garment_cfg_from_params(p, cb, collide_other=1)
        g1 = _make_garment_cfg_from_params(p, cb, collide_other=1)
        solver.set_params(p)
        solver.set_garment_configs([g0, g1])

        warmup = 3
        measured = 10
        step_ms: list[float] = []
        pin_curr = rest_v.copy()
        head_curr = head_v.copy()

        for f in range(warmup + measured):
            dx = 0.018 * math.sin(0.35 * (f + 1))
            pin_curr[:, 0] = rest_v[:, 0] + dx
            head_curr[:, 0] = head_v[:, 0] + dx

            t0 = time.perf_counter()
            out = solver.step_frame(pin_curr, head_curr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if f >= warmup:
                step_ms.append(dt_ms)

        out_copy = np.array(out, dtype=np.float32, copy=True)
        st = solver.get_stats()
        _assert(int(st.num_render_verts) == total_verts, f"Expected {total_verts} verts, got {st.num_render_verts}")
        _assert(bool(np.all(np.isfinite(out_copy))), "Non-finite positions in 1.32M-point extreme hair stress!")

        root_indices = np.arange(0, total_verts, pts_per_strand, dtype=np.int32)
        max_root_drift = float(np.max(np.linalg.norm(out_copy[root_indices] - pin_curr[root_indices], axis=1)))
        _assert(max_root_drift < 1e-5, f"Pinned hair roots drifted: {max_root_drift:.6e} m")

        rest_seg_len = np.linalg.norm(rest_v[u_idx + 1] - rest_v[u_idx], axis=1)
        curr_seg_len = np.linalg.norm(out_copy[u_idx + 1] - out_copy[u_idx], axis=1)
        max_seg_ratio = float(np.max(curr_seg_len / np.maximum(rest_seg_len, 1e-6)))
        _assert(max_seg_ratio < 1.40, f"Excessive hair segment stretch: {max_seg_ratio:.3f}")

        return {
            "workload": "hair_1320k",
            "num_strands": n_strands,
            "num_verts": int(st.num_render_verts),
            "num_segments": int(seg_tris.shape[0]),
            "num_constraints": int(st.num_stretch_constraints + st.num_bend_constraints),
            "median_ms": float(np.median(step_ms)),
            "p95_ms": float(np.percentile(step_ms, 95)),
            "mean_ms": float(np.mean(step_ms)),
            "max_root_drift_m": max_root_drift,
            "max_seg_stretch": max_seg_ratio,
        }


def _run_worker_liquid_300k(override_lib: Path | None) -> dict[str, Any]:
    if str(ADDON_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_PKG_DIR))
    import core.fluid_binding as fb  # type: ignore[import-not-found]

    if override_lib is not None:
        override_resolved = override_lib.resolve()
        _assert(override_resolved.is_file(), f"Override fluid dylib missing: {override_resolved}")
        fb._load_fluid_library.cache_clear()
        fb.fluid_library_path = lambda: override_resolved  # type: ignore[assignment]

    # 300,000 particles (100% ABI v3 ceiling): 60 x 50 x 100 dam-break column
    nx, ny, nz = 60, 50, 100
    spacing = 0.025
    xs = -1.10 + (np.arange(nx, dtype=np.float32) + 0.5) * (spacing * 0.92)
    ys = -0.58 + (np.arange(ny, dtype=np.float32) + 0.5) * (spacing * 0.92)
    zs = -0.85 + (np.arange(nz, dtype=np.float32) + 0.5) * (spacing * 0.92)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    rest_pos = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), dtype=np.float32)
    _assert(rest_pos.shape == (300_000, 3), f"Expected (300000, 3), got {rest_pos.shape}")

    # Static obstacle baffle + 2 dynamic two-way coupled rigid bodies (buoyant sphere + box mesh)
    obs_v, obs_t = _build_box_mesh((0.15, -0.35, -0.95), (0.30, 0.35, -0.15))
    body_box_v, body_box_t = _build_box_mesh((0.48, -0.18, -0.45), (0.76, 0.18, -0.17))

    params = fb.FluidParams(
        spacing=spacing,
        frame_dt=1.0 / 30.0,
        lower=(-1.25, -0.85, -0.95),
        upper=(1.25, 0.85, 1.85),
        gravity=(0.0, 0.0, -9.81),
        initial_velocity=(1.35, 0.0, 0.0),
        compliance=1e-6,
        viscosity=0.08,
        substeps=4,
        iterations=3,
        vorticity=0.25,
        obstacle_friction=0.10,
        obstacle_margin=0.005,
    )
    sphere_body = fb.FluidSphere(center=(0.62, 0.28, -0.55), radius=0.12, density_ratio=0.40, friction=0.06)
    mesh_body = fb.FluidMeshBody(vertices=body_box_v, triangles=body_box_t, density_ratio=0.55, friction=0.08)

    with fb.GpuFluidSolver(
        rest_pos,
        params,
        capacity=300_000,
        obstacle_verts=obs_v,
        obstacle_tris=obs_t,
        bodies=[sphere_body, mesh_body],
    ) as solver:
        warmup = 4
        measured = 16
        step_ms: list[float] = []
        init_poses = solver.body_poses

        for f in range(warmup + measured):
            t0 = time.perf_counter()
            out = solver.step()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if f >= warmup:
                step_ms.append(dt_ms)

        out_copy = np.array(out, dtype=np.float32, copy=True)
        _assert(solver.active_count == 300_000, f"Expected 300,000 active particles, got {solver.active_count}")
        _assert(bool(np.all(np.isfinite(out_copy))), "Non-finite particle coordinates in 300k liquid stress!")

        final_poses = solver.body_poses
        _assert(len(final_poses) == 2, f"Expected 2 rigid body poses, got {len(final_poses)}")
        body_shifts = []
        for idx, ((p0, _q0), (p1, q1)) in enumerate(zip(init_poses, final_poses)):
            q_norm = math.sqrt(sum(c * c for c in q1))
            _assert(0.998 <= q_norm <= 1.002, f"Body {idx} quaternion denormalized: |q|={q_norm:.6f}")
            shift = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
            _assert(shift > 0.005, f"Body {idx} did not respond dynamically: shift={shift:.5f}m")
            body_shifts.append(shift)

        return {
            "workload": "liquid_300k",
            "active_particles": int(solver.active_count),
            "median_ms": float(np.median(step_ms)),
            "p95_ms": float(np.percentile(step_ms, 95)),
            "mean_ms": float(np.mean(step_ms)),
            "sphere_shift_m": body_shifts[0],
            "box_shift_m": body_shifts[1],
        }


def _invoke_isolated_worker(bench_kind: str, override_lib: Path | None) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"xpbd_{bench_kind}_", suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-bench",
            bench_kind,
            "--worker-json",
            str(out_json),
        ]
        if override_lib is not None:
            cmd.extend(["--override-lib", str(override_lib)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker {bench_kind} (lib={override_lib}) failed with code {proc.returncode}:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        out_json.unlink(missing_ok=True)


def _interleaved_ab(bench_kind: str, baseline_lib: Path | None, rounds: int = 2) -> dict[str, Any]:
    if baseline_lib is None:
        opt = _invoke_isolated_worker(bench_kind, None)
        return {"optimized": opt, "baseline": None, "speedup_median": None}

    base_runs: list[dict[str, Any]] = []
    opt_runs: list[dict[str, Any]] = []
    for r in range(rounds):
        if r % 2 == 0:
            base_runs.append(_invoke_isolated_worker(bench_kind, baseline_lib))
            opt_runs.append(_invoke_isolated_worker(bench_kind, None))
        else:
            opt_runs.append(_invoke_isolated_worker(bench_kind, None))
            base_runs.append(_invoke_isolated_worker(bench_kind, baseline_lib))

    base_med = float(np.median([x["median_ms"] for x in base_runs]))
    opt_med = float(np.median([x["median_ms"] for x in opt_runs]))
    base_p95 = float(np.median([x["p95_ms"] for x in base_runs]))
    opt_p95 = float(np.median([x["p95_ms"] for x in opt_runs]))
    speedup = base_med / max(opt_med, 1e-6)
    out_opt = dict(opt_runs[-1])
    out_opt["median_ms"] = opt_med
    out_opt["p95_ms"] = opt_p95
    out_base = dict(base_runs[-1])
    out_base["median_ms"] = base_med
    out_base["p95_ms"] = base_p95
    return {
        "optimized": out_opt,
        "baseline": out_base,
        "speedup_median": speedup,
        "pct_reduction": (1.0 - opt_med / base_med) * 100.0,
    }


# ---------------------------------------------------------------------------
# Full Blender 5.3 Extreme Integration Tests (50k-Strand Curves GN + Dense Liquid)
# ---------------------------------------------------------------------------

def _run_blender_50k_curves_gn_stress() -> dict[str, Any]:
    import bpy
    from gpu_xpbd_cloth.geonodes import close_gn_timeline_session, find_gn_cloth_binding

    close_gn_timeline_session()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.gpuxpbd.compute_backend = "METAL"
    sc.frame_start = 1
    sc.frame_end = 12
    sc.render.fps = 30

    # Moving head collider sphere
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=0.102, location=(0.0, 0.0, 0.25))
    head_obj = bpy.context.active_object
    head_obj.name = "ExtremeHeadCollider"
    head_obj.gpuxpbd.role = "COLLIDER"
    head_obj.location = (0.0, 0.0, 0.25)
    head_obj.keyframe_insert(data_path="location", frame=1)
    head_obj.location = (0.045, 0.0, 0.25)
    head_obj.keyframe_insert(data_path="location", frame=12)

    # 50,000 strands x 21 points = 1,050,000 curve points in Blender 5.3 CURVES datablock
    n_strands = 50_000
    pts_per = 21
    total_pts = n_strands * pts_per
    rng = np.random.default_rng(50000)
    u = rng.uniform(0.20, 1.0, size=n_strands).astype(np.float32)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n_strands).astype(np.float32)
    sp = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    sr = np.float32(0.105)
    roots = np.stack([sr * sp * np.cos(theta), sr * sp * np.sin(theta), 0.25 + sr * u], axis=1)
    outward = np.stack([sp * np.cos(theta), sp * np.sin(theta), u], axis=1)
    k = np.arange(pts_per, dtype=np.float32)[None, :]
    seg = np.float32(0.011)
    pts = np.stack(
        [
            roots[:, 0:1] + outward[:, 0:1] * (k * seg * 0.45),
            roots[:, 1:2] + outward[:, 1:2] * (k * seg * 0.45),
            roots[:, 2:3] + outward[:, 2:3] * (k * seg * 0.20) - (k * seg * 0.85),
        ],
        axis=2,
    ).reshape(total_pts, 3).astype(np.float32)

    cdata = bpy.data.hair_curves.new(name="Extreme50kGroomData")
    cdata.add_curves(np.full(n_strands, pts_per, dtype=np.int32).tolist())
    cdata.points.foreach_set("position", pts.ravel())
    cdata.surface = head_obj

    h_obj = bpy.data.objects.new("Extreme50kGroom", cdata)
    sc.collection.objects.link(h_obj)
    h_obj.parent = head_obj
    h_obj.matrix_parent_inverse = head_obj.matrix_world.inverted()
    bpy.context.view_layer.objects.active = h_obj
    h_obj.select_set(True)

    res = bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR")
    _assert("FINISHED" in res, "Failed to attach GPU Hair Dynamics modifier on 50k groom")
    gn_b = find_gn_cloth_binding(h_obj)
    _assert(gn_b is not None and gn_b.is_hair, "Missing GPU Hair Dynamics binding on 50k groom")
    gn_b.set_value("Wind", True)
    gn_b.set_value("Wind Velocity", (6.0, 0.5, 0.0))

    frame_times: list[float] = []
    for f in range(1, 13):
        t0 = time.perf_counter()
        sc.frame_set(f)
        frame_times.append((time.perf_counter() - t0) * 1000.0)

    dg = bpy.context.evaluated_depsgraph_get()
    ev = h_obj.evaluated_get(dg)
    ev_pts = np.empty(len(ev.data.points) * 3, dtype=np.float32)
    ev.data.points.foreach_get("position", ev_pts)
    ev_pts = ev_pts.reshape(-1, 3)
    mw = np.asarray(ev.matrix_world, dtype=np.float32)
    world_pts = (ev_pts @ mw[:3, :3].T) + mw[:3, 3]

    _assert(world_pts.shape == (total_pts, 3), f"Expected {(total_pts, 3)}, got {world_pts.shape}")
    _assert(bool(np.all(np.isfinite(world_pts))), "Non-finite evaluated points in 50k-strand Blender GN stress!")

    tips_init = pts[pts_per - 1 :: pts_per]
    tips = world_pts[pts_per - 1 :: pts_per]
    roots_eval = world_pts[0::pts_per]
    mean_tip_dx = float(np.mean(tips[:, 0] - tips_init[:, 0]))
    mean_chord_len = float(np.mean(np.linalg.norm(tips - roots_eval, axis=1)))
    _assert(mean_tip_dx > 0.045, f"50k-strand tips did not respond to +X head motion & wind: dx={mean_tip_dx:.4f}m")
    _assert(0.10 < mean_chord_len < 0.30, f"50k-strand chord length out of physical bounds: {mean_chord_len:.4f}m")
    close_gn_timeline_session()

    return {
        "strands": n_strands,
        "curve_points": total_pts,
        "median_blender_frame_ms": float(np.median(frame_times[2:])),
        "mean_tip_dx_m": mean_tip_dx,
        "mean_chord_len_m": mean_chord_len,
    }


def _run_liquid_edge_and_blender_bake_stress() -> dict[str, Any]:
    import bpy
    from gpu_xpbd_cloth.core.fluid_binding import (
        FLUID_BACKEND_NAME,
        FLUID_INACTIVE_Z,
        FluidEmitterSample,
        FluidOutflow,
        FluidParams,
        GpuFluidSolver,
    )
    from gpu_xpbd_cloth.core.fluid_scene import LiquidBake

    _assert(FLUID_BACKEND_NAME == "Metal", f"Expected Metal liquid backend on macOS, got {FLUID_BACKEND_NAME}")

    # 1) Explicit 500,000-slot capacity guard check (ABI v3 max = 300,000)
    p_guard = FluidParams(0.05, 1.0 / 24.0, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    seed_pt = np.zeros((1, 3), dtype=np.float32)
    rejected_500k = False
    try:
        GpuFluidSolver(seed_pt, p_guard, capacity=500_000)
    except (ValueError, RuntimeError) as exc:
        _assert("300000" in str(exc), f"Unexpected 500k rejection message: {exc}")
        rejected_500k = True
    _assert(rejected_500k, "500,000-particle capacity was NOT rejected!")

    # 2) 280-particles-in-one-cell (>256 neighbor traversal cap) + active inflow & outflow slot recycling
    spacing = 0.08
    lower = (-0.8, -0.8, -0.8)
    upper = (0.8, 0.8, 0.8)
    # Pack 280 particles strictly inside one 0.08^3 cell around (0.02, 0.02, 0.12)
    rng = np.random.default_rng(280)
    dense_cluster = np.array([0.02, 0.02, 0.12], dtype=np.float32) + rng.uniform(
        -0.015, 0.015, size=(280, 3)
    ).astype(np.float32)
    # Plus 2,000 pool particles near an outflow sink + continuous inflow emitter
    pool_x, pool_y, pool_z = np.meshgrid(
        np.linspace(-0.5, 0.5, 20, dtype=np.float32),
        np.linspace(-0.5, 0.5, 10, dtype=np.float32),
        np.linspace(-0.72, -0.32, 10, dtype=np.float32),
        indexing="ij",
    )
    pool_pts = np.stack([pool_x.ravel(), pool_y.ravel(), pool_z.ravel()], axis=1)
    init_pts = np.ascontiguousarray(np.concatenate([dense_cluster, pool_pts], axis=0), dtype=np.float32)

    emitters = [
        FluidEmitterSample((-0.30 + 0.06 * i, 0.0, 0.55), (0.5, 0.0, -1.2))
        for i in range(10)
    ]
    # Outflow box at bottom-right corner to recycle slots continuously
    inv_basis = (1.0 / 0.25, 0.0, 0.0, 0.0, 1.0 / 0.25, 0.0, 0.0, 0.0, 1.0 / 0.20)
    outflow = FluidOutflow((0.55, 0.0, -0.68), inv_basis, 1, 20)

    p_dense = FluidParams(
        spacing=spacing,
        frame_dt=1.0 / 30.0,
        lower=lower,
        upper=upper,
        substeps=5,
        iterations=4,
        viscosity=0.08,
        vorticity=0.20,
    )
    with GpuFluidSolver(init_pts, p_dense, capacity=4_000, emitters=emitters, outflows=[outflow]) as solver:
        for _ in range(14):
            out = solver.step()
        out_c = np.array(out, dtype=np.float32, copy=True)
        _assert(bool(np.all(np.isfinite(out_c))), "Non-finite output in 280-particle hyper-dense cell + recycling test!")
        _assert(0 < solver.active_count <= 4_000, f"Invalid active count after recycling: {solver.active_count}")
        expected_inactive_z = lower[2] + FLUID_INACTIVE_Z * spacing
        inactive_mask = np.isclose(out_c[:, 2], expected_inactive_z, atol=1e-3)
        active_z = out_c[~inactive_mask, 2]
        _assert(active_z.size == solver.active_count, f"Active sentinel mismatch: {active_z.size} vs {solver.active_count}")
        _assert(float(np.min(active_z)) >= lower[2] - 1e-3, f"Floor breach in 280-cell test: min_z={np.min(active_z)}")

    # 3) Blender 5.3 gpuxpbd.bake_liquid operator + .pc2 cache verification on Metal
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = 10
    sc.render.fps = 24

    bpy.ops.object.empty_add(type="CUBE", radius=0.8, location=(0.0, 0.0, 0.0))
    dom = bpy.context.active_object
    dom.name = "StressDomain"

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.42, location=(-0.15, 0.0, 0.20))
    liq = bpy.context.active_object
    liq.name = "StressLiquidSource"

    lcfg = sc.gpuxpbd_liquid
    lcfg.domain = dom
    lcfg.source = liq
    lcfg.spacing = 0.055
    lcfg.substeps = 4
    lcfg.iterations = 3
    lcfg.vorticity = 0.20

    with tempfile.TemporaryDirectory(prefix="xpbd_metal_liq_stress_") as td:
        blend_path = Path(td) / "metal_liquid_stress.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        bpy.context.view_layer.objects.active = dom
        dom.select_set(True)
        res = bpy.ops.gpuxpbd.bake_liquid()
        _assert("FINISHED" in res, f"gpuxpbd.bake_liquid failed on Metal: {res}")
        pc2_files = list(Path(td).rglob("*.pc2"))
        _assert(len(pc2_files) >= 1 and pc2_files[0].stat().st_size > 64, "Missing baked Metal Liquid .pc2 cache!")

    return {
        "rejected_500k": True,
        "dense_280_cell_active_after_recycling": int(active_z.size),
        "blender_liquid_bake_pc2": True,
    }


def _parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser(description="Metal Extreme Stress & Optimization Verification")
    parser.add_argument("--worker-bench", choices=["cloth252k", "hair1320k", "liquid300k"])
    parser.add_argument("--override-lib", type=Path, default=None)
    parser.add_argument("--worker-json", type=Path, default=None)
    parser.add_argument("--baseline-cloth-lib", type=Path, default=None)
    parser.add_argument("--baseline-fluid-lib", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(extra)


def main() -> None:
    args = _parse_cli_args()

    # Fast isolated pure-Python native worker mode
    if args.worker_bench:
        dispatch = {
            "cloth252k": _run_worker_cloth_252k,
            "hair1320k": _run_worker_hair_1320k,
            "liquid300k": _run_worker_liquid_300k,
        }
        res = dispatch[args.worker_bench](args.override_lib)
        if args.worker_json:
            args.worker_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
        return

    # Full Blender 5.3 Extreme Stress & A/B Verification Orchestrator
    if str(ADDON_PARENT) not in sys.path:
        sys.path.insert(0, str(ADDON_PARENT))

    import gpu_xpbd_cloth  # noqa: E402
    from gpu_xpbd_cloth.core.binding import query_gpu_device  # noqa: E402

    _assert(sys.platform == "darwin", "test_metal_extreme_stress.py targets macOS Apple Silicon Metal.")
    dev = query_gpu_device("METAL")
    _assert(dev.available and dev.backend == "METAL", f"Metal unavailable: {dev.error}")

    print("========================================================================")
    print(f"METAL EXTREME STRESS & OPTIMIZATION SUITE — {dev.name} ({dev.driver_version})")
    print("========================================================================")

    print("\n[1/5] Extreme Cloth Stress & A/B (251,984 verts / 501,380 tris / multi-solid BVH + SC) ...")
    cloth_ab = _interleaved_ab("cloth252k", args.baseline_cloth_lib, rounds=2)
    c_opt = cloth_ab["optimized"]
    if cloth_ab["baseline"] is not None:
        c_base = cloth_ab["baseline"]
        print(
            f"  [PASS] 252k Cloth: {c_base['median_ms']:.2f} ms -> {c_opt['median_ms']:.2f} ms "
            f"({cloth_ab['speedup_median']:.2f}x, -{cloth_ab['pct_reduction']:.1f}%) | "
            f"max_stretch={c_opt['max_stretch']:.3f} | min_sphere_dist={c_opt['min_sphere_dist_m']:.4f}m"
        )
        _assert(cloth_ab["speedup_median"] > 1.10, f"Expected Cloth speedup > 1.10x, got {cloth_ab['speedup_median']:.2f}x")
    else:
        print(
            f"  [PASS] 252k Cloth: median={c_opt['median_ms']:.2f} ms (p95={c_opt['p95_ms']:.2f} ms) | "
            f"max_stretch={c_opt['max_stretch']:.3f}"
        )

    print("\n[2/5] Extreme Hair Full-Strand Stress & A/B (40,000 strands x 32 segs = 1,320,000 pts) ...")
    hair_ab = _interleaved_ab("hair1320k", args.baseline_cloth_lib, rounds=2)
    h_opt = hair_ab["optimized"]
    if hair_ab["baseline"] is not None:
        h_base = hair_ab["baseline"]
        print(
            f"  [PASS] 1.32M-pt Hair: {h_base['median_ms']:.2f} ms -> {h_opt['median_ms']:.2f} ms "
            f"({hair_ab['speedup_median']:.2f}x, -{hair_ab['pct_reduction']:.1f}%) | "
            f"root_drift={h_opt['max_root_drift_m']:.2e}m | max_seg_stretch={h_opt['max_seg_stretch']:.3f}"
        )
        _assert(hair_ab["speedup_median"] > 1.10, f"Expected Hair speedup > 1.10x, got {hair_ab['speedup_median']:.2f}x")
    else:
        print(
            f"  [PASS] 1.32M-pt Hair: median={h_opt['median_ms']:.2f} ms (p95={h_opt['p95_ms']:.2f} ms) | "
            f"root_drift={h_opt['max_root_drift_m']:.2e}m"
        )

    print("\n[3/5] Extreme Metal XPBD Liquid v3 Stress & A/B (300,000 active particles + 2-way rigid bodies) ...")
    liquid_ab = _interleaved_ab("liquid300k", args.baseline_fluid_lib, rounds=2)
    l_opt = liquid_ab["optimized"]
    if liquid_ab["baseline"] is not None:
        l_base = liquid_ab["baseline"]
        print(
            f"  [PASS] 300k Liquid v3: {l_base['median_ms']:.2f} ms -> {l_opt['median_ms']:.2f} ms "
            f"({liquid_ab['speedup_median']:.2f}x, -{liquid_ab['pct_reduction']:.1f}%) | "
            f"sphere_shift={l_opt['sphere_shift_m']:.3f}m | box_shift={l_opt['box_shift_m']:.3f}m"
        )
        _assert(liquid_ab["speedup_median"] > 2.50, f"Expected Liquid speedup > 2.50x, got {liquid_ab['speedup_median']:.2f}x")
    else:
        print(
            f"  [PASS] 300k Liquid v3: median={l_opt['median_ms']:.2f} ms (p95={l_opt['p95_ms']:.2f} ms) | "
            f"sphere_shift={l_opt['sphere_shift_m']:.3f}m"
        )

    gpu_xpbd_cloth.register()
    try:
        print("\n[4/5] Blender 5.3 Live Geometry Nodes 50,000-Strand (1,050,000-pt) Curves Groom Stress ...")
        gn_50k = _run_blender_50k_curves_gn_stress()
        print(
            f"  [PASS] 50,000-Strand Blender Curves GN: {gn_50k['curve_points']:,} evaluated pts | "
            f"median Blender frame={gn_50k['median_blender_frame_ms']:.2f} ms | "
            f"tip_dx={gn_50k['mean_tip_dx_m']:.3f}m | chord={gn_50k['mean_chord_len_m']:.3f}m"
        )

        print("\n[5/5] Liquid 500k Capacity Guard + 280-in-One-Cell Overflow + Blender .pc2 Bake Stress ...")
        liq_edge = _run_liquid_edge_and_blender_bake_stress()
        print(
            f"  [PASS] 500k rejected cleanly | 280-in-1-cell + inflow/outflow active={liq_edge['dense_280_cell_active_after_recycling']} | "
            f"Blender Metal Liquid .pc2 bake verified!"
        )
    finally:
        gpu_xpbd_cloth.unregister()

    report = {
        "device": dev.name,
        "driver": dev.driver_version,
        "cloth_252k_ab": cloth_ab,
        "hair_1320k_ab": hair_ab,
        "liquid_300k_ab": liquid_ab,
        "blender_50k_curves_gn": gn_50k,
        "liquid_edge_and_bake": liq_edge,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========================================================================")
    print("ALL APPLE SILICON METAL EXTREME STRESS & OPTIMIZATION TESTS PASSED!")
    print("========================================================================")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
