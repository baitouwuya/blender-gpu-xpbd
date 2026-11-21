# SPDX-License-Identifier: GPL-2.0-or-later
r"""
Targeted E2E Regression Suite for:
  1. Connected-component `cloth_side` consistency & initial deep closed-collider depenetration
     (straddling sheet vs true wholly-enclosed interior pocket lining).
  2. Coarse-mesh (`25 mm` edge) + thin (`1.8 mm` Silk) intra-garment self-collision
     (scale-aware V-T radius floor + intra-garment segment-triangle E-E/E-T crossing) & dense rest stability.
  3. Heterogeneous multi-garment (`4 mm` dense + `60 mm` coarse) spatial-hash centroid reach & diameter bounds.

Run on native Metal on macOS, or CUDA and Vulkan elsewhere:
  blender -b --factory-startup --python-exit-code 1 --python tests/test_cloth_coarse_and_penetration_e2e.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADDON_PARENT = PROJECT_ROOT / "addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

import gpu_xpbd_cloth  # noqa: E402
from gpu_xpbd_cloth.core.binding import query_gpu_device  # noqa: E402


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def evaluated_world_verts_and_edges(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        n_v = len(me.vertices)
        coords = np.empty(n_v * 3, dtype=np.float32)
        me.vertices.foreach_get("co", coords)
        coords = coords.reshape(n_v, 3)
        mw = np.asarray(ev.matrix_world, dtype=np.float32)
        world_v = (coords @ mw[:3, :3].T) + mw[:3, 3]

        n_e = len(me.edges)
        edges = np.empty(n_e * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", edges)
        edges = edges.reshape(n_e, 2)
        return world_v, edges
    finally:
        ev.to_mesh_clear()


def max_edge_stretch_ratio(rest_v: np.ndarray, cur_v: np.ndarray, edges: np.ndarray) -> float:
    l0 = np.linalg.norm(rest_v[edges[:, 0]] - rest_v[edges[:, 1]], axis=1)
    l1 = np.linalg.norm(cur_v[edges[:, 0]] - cur_v[edges[:, 1]], axis=1)
    valid = l0 > 1e-6
    return float(np.max(l1[valid] / l0[valid])) if np.any(valid) else 1.0


def build_grid_bmesh(bm: bmesh.types.BMesh, nx: int, ny: int, x0: float, x1: float, y0: float, y1: float, z: float):
    verts = [[None] * nx for _ in range(ny)]
    for iy in range(ny):
        vy = y0 + (y1 - y0) * (iy / max(1, ny - 1))
        for ix in range(nx):
            vx = x0 + (x1 - x0) * (ix / max(1, nx - 1))
            verts[iy][ix] = bm.verts.new((vx, vy, z))
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            bm.faces.new((verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]))
    return verts


def test_straddling_penetration_and_pocket_lining(tmpdir: Path, backends: list[str]) -> None:
    print("\n=== [Test 1/3] Straddling Initial Closed-Collider Penetration vs Interior Pocket Lining ===")
    sphere_r = 0.26

    for bk in backends:
        clear_scene()
        sc = bpy.context.scene
        sc.gpuxpbd.compute_backend = bk
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 42, 30

        # Closed UV sphere collider at origin (R = 0.26 m)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=20, radius=sphere_r, location=(0.0, 0.0, 0.0))
        sphere = bpy.context.active_object
        sphere.name = "ClosedSphereCollider"
        sphere.gpuxpbd.role = "COLLIDER"

        # Single cloth object containing TWO disconnected components:
        #   Comp 0: 21x21 drape sheet (50mm edges, [-0.50, +0.50]^2 at Z = +0.14) slicing 120mm deep through the closed sphere!
        #           57 interior vertices start deep inside the closed sphere (down to r = 140mm < 260mm)!
        #   Comp 1: 6x6 interior pocket lining ([-0.06, +0.06] x {0.0} x [-0.04..+0.08]) 100% inside sphere!
        bm = bmesh.new()
        outer_grid = build_grid_bmesh(bm, 21, 21, -0.50, 0.50, -0.50, 0.50, 0.14)

        pocket_verts = [[None] * 6 for _ in range(6)]
        for iz in range(6):
            pz = 0.08 - iz * 0.024
            for ix in range(6):
                px = -0.06 + ix * 0.024
                pocket_verts[iz][ix] = bm.verts.new((px, 0.0, pz))
        for iz in range(5):
            for ix in range(5):
                bm.faces.new((pocket_verts[iz][ix], pocket_verts[iz][ix + 1], pocket_verts[iz + 1][ix + 1], pocket_verts[iz + 1][ix]))

        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        outer_count = 21 * 21
        pocket_top_pins = [pocket_verts[0][ix].index for ix in range(6)]

        me = bpy.data.meshes.new("StraddleAndPocketMesh")
        bm.to_mesh(me)
        bm.free()

        cloth = bpy.data.objects.new("StraddleAndPocketCloth", me)
        sc.collection.objects.link(cloth)
        vg = cloth.vertex_groups.new(name="Pin")
        vg.add(pocket_top_pins, 1.0, "REPLACE")

        cloth.gpuxpbd.role = "CLOTH"
        cloth.gpuxpbd.fabric_preset = "COTTON"
        cloth.gpuxpbd.pin_group = "Pin"
        cloth.gpuxpbd.substeps = 16
        cloth.gpuxpbd.constraint_iters = 4
        cloth.gpuxpbd.enable_body_collision = True
        cloth.gpuxpbd.collision_margin = 0.005
        cloth.gpuxpbd.enable_self_collision = False
        cloth.gpuxpbd.enable_ground = True
        cloth.gpuxpbd.ground_z = -0.35
        cloth.gpuxpbd.custom_cache_path = str(tmpdir / f"straddle_{bk}.pc2")

        rest_v, all_edges = evaluated_world_verts_and_edges(cloth)
        init_r_outer = np.linalg.norm(rest_v[:outer_count], axis=1)
        n_init_inside = int(np.sum(init_r_outer < sphere_r - 0.01))
        assert_true(n_init_inside >= 50, f"Expected >=50 initially penetrating outer vertices, got {n_init_inside}")

        bpy.context.view_layer.objects.active = cloth
        cloth.select_set(True)
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"[{bk}] bake_cache failed: {res}")

        sc.frame_set(42)
        final_v, _ = evaluated_world_verts_and_edges(cloth)
        outer_v = final_v[:outer_count]
        pocket_v = final_v[outer_count:]

        # Vertices resting above the ground plane (-0.35m) drape over the sphere and must all lie outside it!
        draping_mask = outer_v[:, 2] > -0.30
        assert_true(int(np.sum(draping_mask)) >= 120, "Outer sheet should drape over the sphere")
        outer_r = np.linalg.norm(outer_v[draping_mask], axis=1)
        pocket_r = np.linalg.norm(pocket_v, axis=1)
        min_outer_r = float(np.min(outer_r))
        max_pocket_r = float(np.max(pocket_r))

        outer_mask = (all_edges[:, 0] < outer_count) & (all_edges[:, 1] < outer_count)
        pocket_mask = (all_edges[:, 0] >= outer_count) & (all_edges[:, 1] >= outer_count)
        outer_stretch = max_edge_stretch_ratio(rest_v, final_v, all_edges[outer_mask])
        pocket_stretch = max_edge_stretch_ratio(rest_v, final_v, all_edges[pocket_mask])

        print(
            f"  [{bk:6s}] Straddling sheet: init_inside={n_init_inside}, final_min_r={min_outer_r*1000:.1f}mm "
            f"(sphere={sphere_r*1000:.0f}mm), max_stretch={outer_stretch:.3f}x | "
            f"Pocket lining: final_max_r={max_pocket_r*1000:.1f}mm, max_stretch={pocket_stretch:.3f}x"
        )
        assert_true(
            min_outer_r >= sphere_r + 0.002,
            f"[{bk}] Straddling sheet vertices remained trapped inside sphere: min_r={min_outer_r:.4f} < {sphere_r + 0.002:.4f}",
        )
        assert_true(
            outer_stretch < 1.15,
            f"[{bk}] Horizontal zipper-twist overstretch on straddling sheet: max_stretch={outer_stretch:.3f}",
        )
        assert_true(
            max_pocket_r < sphere_r - 0.03 and pocket_stretch < 1.15,
            f"[{bk}] Interior pocket lining was falsely ejected: max_r={max_pocket_r:.4f}, stretch={pocket_stretch:.3f}",
        )


def test_coarse_silk_intra_self_collision(tmpdir: Path, backends: list[str]) -> None:
    print("\n=== [Test 2/3] Coarse 25mm Silk Intra-Garment Self-Collision (V-T Floor + E-E/E-T) & Dense Rest ===")

    for bk in backends:
        # --- (A) Coarse 25mm Silk sheet + half-cell-shifted patch in ONE garment (edges & faces cross mid-gap!) ---
        clear_scene()
        sc = bpy.context.scene
        sc.gpuxpbd.compute_backend = bk
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 36, 30

        bm = bmesh.new()
        # Lower taut trampoline of exact 25mm quads (16x16 = 0.40m x 0.40m) at Z = 0.30m
        low_grid = build_grid_bmesh(bm, 17, 17, -0.20, 0.20, -0.20, 0.20, 0.30)
        low_count = 17 * 17
        # Upper 25mm-quad Silk patch (8x8 = 0.20m x 0.20m) in the SAME garment, shifted by +12.5mm (+0.5 cell!)
        # in both X and Y so vertices sit directly over face centers and edges cross mid-span!
        build_grid_bmesh(bm, 9, 9, -0.0875, 0.1125, -0.0875, 0.1125, 0.335)

        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        low_pins = [
            low_grid[iy][ix].index
            for iy in range(17)
            for ix in range(17)
            if ix in (0, 16) or iy in (0, 16)
        ]

        me = bpy.data.meshes.new("CoarseSilkCrossMesh")
        bm.to_mesh(me)
        bm.free()

        cloth = bpy.data.objects.new("CoarseSilkCross", me)
        sc.collection.objects.link(cloth)
        vg = cloth.vertex_groups.new(name="Pin")
        vg.add(low_pins, 1.0, "REPLACE")

        cloth.gpuxpbd.role = "CLOTH"
        cloth.gpuxpbd.fabric_preset = "SILK"  # 1.8mm thickness on 25mm mesh!
        cloth.gpuxpbd.pin_group = "Pin"
        cloth.gpuxpbd.substeps = 16
        cloth.gpuxpbd.constraint_iters = 4
        cloth.gpuxpbd.enable_self_collision = True
        cloth.gpuxpbd.self_collision_interval = 1
        cloth.gpuxpbd.enable_ground = True
        cloth.gpuxpbd.ground_z = 0.0
        cloth.gpuxpbd.custom_cache_path = str(tmpdir / f"coarse_silk_cross_{bk}.pc2")

        bpy.context.view_layer.objects.active = cloth
        cloth.select_set(True)
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] coarse silk bake failed")

        sc.frame_set(36)
        v_end, _ = evaluated_world_verts_and_edges(cloth)
        low_v = v_end[:low_count]
        up_v = v_end[low_count:]
        low_center_z = float(np.mean(low_v[(np.abs(low_v[:, 0]) < 0.08) & (np.abs(low_v[:, 1]) < 0.08), 2]))
        up_center_min_z = float(np.min(up_v[:, 2]))
        up_min_all_z = up_center_min_z

        # --- (B) Dense 4mm Silk sheet flat rest check (must NOT self-inflate or jitter!) ---
        clear_scene()
        sc = bpy.context.scene
        sc.gpuxpbd.compute_backend = bk
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 20, 30

        bm2 = bmesh.new()
        build_grid_bmesh(bm2, 33, 33, -0.064, 0.064, -0.064, 0.064, 0.002)
        me2 = bpy.data.meshes.new("DenseSilkRest")
        bm2.to_mesh(me2)
        bm2.free()
        dense = bpy.data.objects.new("DenseSilkRest", me2)
        sc.collection.objects.link(dense)
        dense.gpuxpbd.role = "CLOTH"
        dense.gpuxpbd.fabric_preset = "SILK"
        dense.gpuxpbd.substeps = 12
        dense.gpuxpbd.constraint_iters = 3
        dense.gpuxpbd.enable_self_collision = True
        dense.gpuxpbd.enable_ground = True
        dense.gpuxpbd.ground_z = 0.0
        dense.gpuxpbd.custom_cache_path = str(tmpdir / f"dense_rest_{bk}.pc2")

        rest_d, edges_d = evaluated_world_verts_and_edges(dense)
        bpy.context.view_layer.objects.active = dense
        dense.select_set(True)
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] dense rest bake failed")
        sc.frame_set(20)
        end_d, _ = evaluated_world_verts_and_edges(dense)
        dense_stretch = max_edge_stretch_ratio(rest_d, end_d, edges_d)
        dense_z_span = float(np.max(end_d[:, 2]) - np.min(end_d[:, 2]))

        print(
            f"  [{bk:6s}] Coarse 25mm Silk cross: low_z={low_center_z*1000:.1f}mm, "
            f"up_center_min_z={up_center_min_z*1000:.1f}mm, up_all_min_z={up_min_all_z*1000:.1f}mm | "
            f"Dense 4mm rest: stretch={dense_stretch:.4f}x, z_span={dense_z_span*1000:.2f}mm"
        )
        assert_true(
            up_center_min_z > low_center_z - 0.004 and up_min_all_z > 0.08,
            f"[{bk}] Coarse 25mm Silk ribbon fell through lower ribbon! low_z={low_center_z:.4f}, up_center_min_z={up_center_min_z:.4f}",
        )
        assert_true(
            dense_stretch < 1.02 and dense_z_span < 0.003,
            f"[{bk}] Dense 4mm Silk sheet puffed/destabilized at rest: stretch={dense_stretch:.4f}, z_span={dense_z_span:.5f}",
        )


def test_heterogeneous_multigarment_spatial_hash(tmpdir: Path, backends: list[str]) -> None:
    print("\n=== [Test 3/3] Heterogeneous Multi-Garment (4mm Dense vs 60mm Giant-Tri Trampoline) Spatial Hash ===")

    for bk in backends:
        clear_scene()
        sc = bpy.context.scene
        sc.gpuxpbd.compute_backend = bk
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 30, 30

        # Garment A: Coarse 60mm-edge trampoline (7x7 = 98 tris, 0.36m x 0.36m) pinned around border at Z = 0.35m.
        # Triangle centroid-to-corner radius is ~42.4mm!
        bm_c = bmesh.new()
        cg = build_grid_bmesh(bm_c, 7, 7, -0.18, 0.18, -0.18, 0.18, 0.35)
        bm_c.verts.ensure_lookup_table()
        bm_c.verts.index_update()
        c_pins = [
            cg[iy][ix].index
            for iy in range(7)
            for ix in range(7)
            if ix in (0, 6) or iy in (0, 6)
        ]
        me_c = bpy.data.meshes.new("Coarse60mmTrampoline")
        bm_c.to_mesh(me_c)
        bm_c.free()
        tramp = bpy.data.objects.new("GarmentA_Coarse60mm", me_c)
        sc.collection.objects.link(tramp)
        vg_c = tramp.vertex_groups.new(name="Pin")
        vg_c.add(c_pins, 1.0, "REPLACE")
        tramp.gpuxpbd.role = "CLOTH"
        tramp.gpuxpbd.fabric_preset = "DENIM_COAT"
        tramp.gpuxpbd.pin_group = "Pin"
        tramp.gpuxpbd.substeps = 16
        tramp.gpuxpbd.constraint_iters = 4
        tramp.gpuxpbd.enable_self_collision = True
        tramp.gpuxpbd.collide_other_garments = True
        tramp.gpuxpbd.custom_cache_path = str(tmpdir / f"hetero_coarse_{bk}.pc2")

        # Garment B: Dense 4mm patch (61x61 = 7,200 tris, 0.24m x 0.24m) dropping from Z = 0.40m onto Garment A!
        # Global cloth_avg_edge is dominated by 7,320 edges of 4mm (~4.6mm)!
        # Under old `cell_size = min(4 * avg_e, max_tri_reach)` (~18.4mm), 60mm trampoline centroids (42.4mm reach)
        # were >2 cells away, causing missed collisions!
        bm_f = bmesh.new()
        build_grid_bmesh(bm_f, 61, 61, -0.12, 0.12, -0.12, 0.12, 0.40)
        me_f = bpy.data.meshes.new("Dense4mmPatch")
        bm_f.to_mesh(me_f)
        bm_f.free()
        patch = bpy.data.objects.new("GarmentB_Dense4mm", me_f)
        sc.collection.objects.link(patch)
        patch.gpuxpbd.role = "CLOTH"
        patch.gpuxpbd.fabric_preset = "SILK"
        patch.gpuxpbd.substeps = 16
        patch.gpuxpbd.constraint_iters = 4
        patch.gpuxpbd.enable_self_collision = True
        patch.gpuxpbd.collide_other_garments = True
        patch.gpuxpbd.enable_ground = True
        patch.gpuxpbd.ground_z = 0.0
        patch.gpuxpbd.custom_cache_path = str(tmpdir / f"hetero_dense_{bk}.pc2")

        bpy.context.view_layer.objects.active = patch
        patch.select_set(True)
        tramp.select_set(True)
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] hetero multi-garment bake failed")

        sc.frame_set(30)
        v_tramp, _ = evaluated_world_verts_and_edges(tramp)
        v_patch, _ = evaluated_world_verts_and_edges(patch)
        tramp_min_z = float(np.min(v_tramp[:, 2]))
        patch_min_z = float(np.min(v_patch[:, 2]))

        print(
            f"  [{bk:6s}] Heterogeneous 4mm-on-60mm: tramp_min_z={tramp_min_z*1000:.1f}mm, "
            f"dense_patch_min_z={patch_min_z*1000:.1f}mm"
        )
        assert_true(
            patch_min_z >= tramp_min_z - 0.003 and patch_min_z > 0.25,
            f"[{bk}] Dense 4mm patch leaked through coarse 60mm trampoline! patch_min_z={patch_min_z:.4f}, tramp_min_z={tramp_min_z:.4f}",
        )


def main() -> None:
    gpu_xpbd_cloth.register()
    try:
        backends = ["METAL"] if sys.platform == "darwin" else ["CUDA", "VULKAN"]
        for backend in backends:
            info = query_gpu_device(backend)
            assert_true(info.available and info.backend == backend, f"{backend} unavailable: {info.error}")
        with tempfile.TemporaryDirectory(prefix="gpuxpbd_coarse_pen_") as td:
            tmpdir = Path(td)
            test_straddling_penetration_and_pocket_lining(tmpdir, backends)
            test_coarse_silk_intra_self_collision(tmpdir, backends)
            test_heterogeneous_multigarment_spatial_hash(tmpdir, backends)
        print("\n================================================================")
        print(f"ALL 3 COARSE-MESH, PENETRATION & HETEROGENEOUS HASH E2E TESTS PASSED ({' + '.join(backends)})!")
        print("================================================================")
    finally:
        gpu_xpbd_cloth.unregister()


if __name__ == "__main__":
    main()
