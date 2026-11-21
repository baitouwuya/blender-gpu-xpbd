# SPDX-License-Identifier: GPL-2.0-or-later
r"""
End-to-End Verification Suite for GPU XPBD Hair & Fur (`CURVES` / 1D Elastic Rods) on Blender 5.3+.
Covers CUDA + Vulkan Compute parity, 3-vertex rod bending, 4-vertex helical curl torsion,
cylindrical cross-flow wind, Sculpt-mode orphan/zero-length curve resilience, Blender 5.3
native `Quick Fur` -> `GPU Hair Dynamics` 1-click upgrade, `DeformCurvesOnSurface`, and
two-way Hair + Cloth + Body co-simulation with `.pc2` cache baking.

Run via:
  blender.exe -b --factory-startup --python D:\Projects\Blender\gpu-xpbd-cloth\tests\test_hair_e2e.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADDON_PARENT = PROJECT_ROOT / "addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

import gpu_xpbd_cloth  # noqa: E402
from gpu_xpbd_cloth.core.binding import query_gpu_device  # noqa: E402
from gpu_xpbd_cloth.core.diagnostics import StabilityMonitor  # noqa: E402
from gpu_xpbd_cloth.core.hair_guides import build_hair_guide_binding  # noqa: E402
from gpu_xpbd_cloth.core.session import SimulationSession  # noqa: E402
from gpu_xpbd_cloth.geonodes import (  # noqa: E402
    ATTR_PIN,
    GN_SCHEMA_VERSION,
    NG_HAIR_CACHE_BRIDGE,
    NG_HAIR_CARRIER_DEFORM,
    NG_HAIR_DYNAMICS,
    close_gn_timeline_session,
    ensure_gn_carrier_object,
    ensure_gpu_hair_cache_bridge_group,
    find_gn_cloth_binding,
    has_baked_curves_cache,
)
from gpu_xpbd_cloth.locales.zh_hans import TRANSLATIONS  # noqa: E402
from gpu_xpbd_cloth.presets import HAIR_PRESETS  # noqa: E402


def clear_scene() -> None:
    close_gn_timeline_session()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def active_backends() -> List[str]:
    out: List[str] = []
    for bk in ("CUDA", "VULKAN", "METAL"):
        info = query_gpu_device(bk)
        if info.available and info.backend == bk:
            out.append(bk)
    assert_true(len(out) >= 1, "No GPU compute backend available for Hair E2E tests.")
    return out


def create_curves_object(
    name: str,
    strands: Sequence[np.ndarray],
    surface_obj: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Builds a Blender 5.3 `CURVES` object from a list of `(N_i, 3)` float32 world/local arrays."""
    cdata = bpy.data.hair_curves.new(name=f"{name}_data")
    lengths = [int(s.shape[0]) for s in strands]
    cdata.add_curves(lengths)
    all_pts = np.ascontiguousarray(np.vstack(strands), dtype=np.float32)
    cdata.points.foreach_set("position", all_pts.ravel())
    if surface_obj is not None:
        cdata.surface = surface_obj
    obj = bpy.data.objects.new(name, cdata)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def read_evaluated_curves_world(obj: bpy.types.Object) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev_ob = obj.evaluated_get(dg)
    ev_c = ev_ob.data
    n = len(ev_c.points)
    buf = np.empty(n * 3, dtype=np.float32)
    ev_c.points.foreach_get("position", buf)
    pts = buf.reshape((n, 3))
    mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
    return (pts @ mw[:3, :3].T) + mw[:3, 3]


def read_evaluated_mesh_world(obj: bpy.types.Object) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev_ob = obj.evaluated_get(dg)
    ev_m = ev_ob.to_mesh()
    try:
        n = len(ev_m.vertices)
        buf = np.empty(n * 3, dtype=np.float32)
        ev_m.vertices.foreach_get("co", buf)
        pts = buf.reshape((n, 3))
        mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
        return (pts @ mw[:3, :3].T) + mw[:3, 3]
    finally:
        ev_ob.to_mesh_clear()


def test_hair_rod_bending_and_curl_torsion_parity(backends: Sequence[str], tmp_dir: Path) -> None:
    print("\n=== [1/4] Testing 1D Rod Bending Stiffness, 3D Helical Curl Torsion & Backend Parity ===")
    silky_tips: dict[str, np.ndarray] = {}
    curl_radii: dict[str, float] = {}

    # Build a 3D helical curl strand hanging along -Z: 2.5 turns, radius 25 mm, length 220 mm
    n_curl = 22
    theta = np.linspace(0.0, 2.5 * 2.0 * math.pi, n_curl, dtype=np.float32)
    r_rest = 0.025
    helix_pts = np.stack(
        [
            r_rest * np.cos(theta),
            r_rest * np.sin(theta),
            1.0 - np.linspace(0.0, 0.22, n_curl, dtype=np.float32),
        ],
        axis=1,
    )

    # Build a horizontal cantilever lock along +X (10 points, 150 mm long)
    n_cant = 10
    cant_pts = np.stack(
        [
            np.linspace(0.0, 0.15, n_cant, dtype=np.float32),
            np.zeros(n_cant, dtype=np.float32),
            np.ones(n_cant, dtype=np.float32),
        ],
        axis=1,
    )

    for bk in backends:
        # A. Silky cantilever vs Stiff Whisker cantilever (isolating pure 3-point GPU rod bending!)
        tip_z_by_preset: dict[str, float] = {}
        for preset_key in ("SILKY_STRAIGHT", "WHISKERS_BRISTLES"):
            clear_scene()
            scene = bpy.context.scene
            scene.gpuxpbd.compute_backend = bk
            scene.frame_start = 1
            scene.frame_end = 24
            scene.render.fps = 30

            h_obj = create_curves_object(f"Cant_{preset_key}", [cant_pts])
            h_obj.gpuxpbd.role = "HAIR"
            h_obj.gpuxpbd.hair_preset = preset_key
            h_obj.gpuxpbd.hair_root_pin_points = 2  # Clamp root tangent horizontally
            h_obj.gpuxpbd.hair_root_stiffness = 0.0  # Zero root soft-pins to test pure GPU rod bend!
            h_obj.gpuxpbd.hair_shape_retention = 0.0
            h_obj.gpuxpbd.custom_cache_path = str(tmp_dir / f"cant_{preset_key}_{bk}.pc2")

            res = bpy.ops.gpuxpbd.bake_cache()
            assert_true("FINISHED" in res, f"[{bk}] Bake failed for {preset_key}")
            scene.frame_set(24)
            pts_end = read_evaluated_curves_world(h_obj)
            assert_true(bool(np.all(np.isfinite(pts_end))), f"[{bk}] Non-finite positions in {preset_key}")

            seg_lens = np.linalg.norm(pts_end[1:] - pts_end[:-1], axis=1)
            rest_lens = np.linalg.norm(cant_pts[1:] - cant_pts[:-1], axis=1)
            max_stretch = float(np.max(seg_lens / rest_lens))
            assert_true(max_stretch < 1.04, f"[{bk}] Excessive axial stretch {max_stretch:.4f} in {preset_key}")

            tip_z_by_preset[preset_key] = float(pts_end[-1, 2])
            if preset_key == "SILKY_STRAIGHT":
                silky_tips[bk] = pts_end[-1].copy()

        assert_true(
            tip_z_by_preset["WHISKERS_BRISTLES"] > tip_z_by_preset["SILKY_STRAIGHT"] + 0.055,
            f"[{bk}] Expected stiff bristles Z ({tip_z_by_preset['WHISKERS_BRISTLES']:.3f}) >> "
            f"silky hair Z ({tip_z_by_preset['SILKY_STRAIGHT']:.3f})",
        )

        # B. 3D Helical Curl Torsion preservation under gravity (zero shape_retention -> pure rod bend + torsion!)
        clear_scene()
        scene = bpy.context.scene
        scene.gpuxpbd.compute_backend = bk
        scene.frame_start = 1
        scene.frame_end = 20
        scene.render.fps = 30

        c_obj = create_curves_object("HelixCurl", [helix_pts])
        c_obj.gpuxpbd.role = "HAIR"
        c_obj.gpuxpbd.hair_preset = "CURLY_COILS"
        c_obj.gpuxpbd.hair_root_pin_points = 2
        c_obj.gpuxpbd.hair_shape_retention = 0.0
        c_obj.gpuxpbd.bend_compliance = 0.002
        c_obj.gpuxpbd.substeps = 16
        c_obj.gpuxpbd.constraint_iters = 4
        c_obj.gpuxpbd.custom_cache_path = str(tmp_dir / f"helix_{bk}.pc2")

        res_c = bpy.ops.gpuxpbd.bake_cache()
        assert_true("FINISHED" in res_c, f"[{bk}] Helix curl bake failed")
        scene.frame_set(20)
        c_pts = read_evaluated_curves_world(c_obj)
        assert_true(bool(np.all(np.isfinite(c_pts))), f"[{bk}] Non-finite helix curl positions")

        # Measure horizontal curl radius around the strand's mean XY axis on interior points
        xy_center = np.mean(c_pts[3:], axis=0)[:2]
        r_xy = float(np.mean(np.linalg.norm(c_pts[3:, :2] - xy_center, axis=1)))
        curl_radii[bk] = r_xy
        print(
            f"  [{bk:6s}] Silky tip Z={tip_z_by_preset['SILKY_STRAIGHT']:.3f}m | "
            f"Bristle tip Z={tip_z_by_preset['WHISKERS_BRISTLES']:.3f}m | "
            f"Helix curl radius={r_xy*1000:.1f}mm (rest {r_rest*1000:.1f}mm)"
        )
        assert_true(
            r_xy > 0.50 * r_rest,
            f"[{bk}] Helical curl collapsed under gravity: r_xy={r_xy*1000:.2f}mm vs rest {r_rest*1000:.1f}mm",
        )

    if "CUDA" in silky_tips and "VULKAN" in silky_tips:
        diff_mm = float(np.linalg.norm(silky_tips["CUDA"] - silky_tips["VULKAN"])) * 1000.0
        curl_diff_mm = abs(curl_radii["CUDA"] - curl_radii["VULKAN"]) * 1000.0
        print(f"  [Parity] CUDA vs VULKAN tip diff={diff_mm:.2f} mm | curl radius diff={curl_diff_mm:.2f} mm")
        assert_true(diff_mm < 5.0 and curl_diff_mm < 3.0, f"CUDA/VULKAN parity drift: {diff_mm:.2f}mm / {curl_diff_mm:.2f}mm")

    print("  [PASS] 1D rod bending, 3D helical curl torsion, and CUDA/VULKAN parity verified.")


def test_aerodynamic_wind_and_orphan_curve_resilience(backends: Sequence[str]) -> None:
    print("\n=== [2/4] Testing Cylindrical Hair Wind & Sculpt-Mode Orphan/Zero-Length Resilience ===")
    wind_dx: dict[str, float] = {}

    # Include:
    #  - 8 normal hanging strands (12 points each)
    #  - 1 orphan 1-point curve (simulating accidental Sculpt Mode click)
    #  - 1 strand containing a duplicate zero-length control point
    strands: List[np.ndarray] = []
    for i in range(8):
        y = -0.10 + i * 0.028
        zs = 1.0 - np.linspace(0.0, 0.24, 12, dtype=np.float32)
        strands.append(np.stack([np.zeros(12, dtype=np.float32), np.full(12, y, dtype=np.float32), zs], axis=1))
    strands.append(np.array([[0.0, 0.20, 1.0]], dtype=np.float32))  # 1-point orphan curve!
    dup_strand = strands[0].copy()
    dup_strand[:, 1] = 0.25
    dup_strand[5] = dup_strand[4]  # Exact zero-length segment!
    strands.append(dup_strand)

    for bk in backends:
        clear_scene()
        scene = bpy.context.scene
        scene.gpuxpbd.compute_backend = bk
        scene.frame_start = 1
        scene.frame_end = 16
        scene.render.fps = 30

        h_obj = create_curves_object("WindGroom", strands)
        res_add = bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR")
        assert_true("FINISHED" in res_add, f"[{bk}] Failed to add GPU Hair Dynamics modifier")
        gn_b = find_gn_cloth_binding(h_obj)
        assert_true(gn_b is not None and gn_b.is_hair, f"[{bk}] Expected active GPU Hair Dynamics binding")

        gn_b.set_value("Wind", True)
        gn_b.set_value("Wind Velocity", (9.0, 0.0, 0.5))
        gn_b.set_value("Air Drag", 0.85)
        gn_b.set_value("Bendiness", 0.45)
        gn_b.set_value("Root Stiffness", 0.35)

        # Drive automatic Spacebar timeline handler frame-by-frame
        for f in range(1, 17):
            scene.frame_set(f)

        pts = read_evaluated_curves_world(h_obj)
        assert_true(pts.shape[0] == sum(len(s) for s in strands), f"[{bk}] Point count mismatch")
        assert_true(bool(np.all(np.isfinite(pts))), f"[{bk}] Non-finite wind positions")

        # Check orphan 1-point curve at index 8*12 = 96 stayed cleanly at (0, 0.20, 1.0)
        orphan_pt = pts[96]
        assert_true(
            float(np.linalg.norm(orphan_pt - np.array([0.0, 0.20, 1.0]))) < 1e-5,
            f"[{bk}] Orphan 1-point curve drifted: {orphan_pt}",
        )

        # Check tips of the 8 hanging strands blew downstream in +X
        tip_indices = [i * 12 + 11 for i in range(8)]
        mean_dx = float(np.mean(pts[tip_indices, 0]))
        wind_dx[bk] = mean_dx
        print(f"  [{bk:6s}] Messy groom simulated cleanly | Mean wind tip +X deflection = {mean_dx*1000:.1f} mm")
        assert_true(mean_dx > 0.045, f"[{bk}] Hair did not respond to cylindrical wind: dx={mean_dx:.4f}m")
        close_gn_timeline_session()

    if "CUDA" in wind_dx and "VULKAN" in wind_dx:
        wdiff = abs(wind_dx["CUDA"] - wind_dx["VULKAN"]) * 1000.0
        print(f"  [Parity] CUDA vs VULKAN wind tip +X diff = {wdiff:.2f} mm")
        assert_true(wdiff < 8.0, f"CUDA/VULKAN wind parity drift: {wdiff:.2f} mm")

    print("  [PASS] Cylindrical hair wind & orphan/duplicate-point groom resilience verified.")


def test_blender53_quick_fur_upgrade_and_deforming_head(backends: Sequence[str], tmp_dir: Path) -> None:
    print("\n=== [3/4] Testing Blender 5.3 Quick Fur -> 1-Click GPU Upgrade & Deforming Head Surface ===")
    for bk in backends:
        clear_scene()
        scene = bpy.context.scene
        scene.gpuxpbd.compute_backend = bk
        scene.frame_start = 1
        scene.frame_end = 16
        scene.render.fps = 30

        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.14, location=(0.0, 0.0, 0.5))
        head = bpy.context.active_object
        head.name = "CharHead"

        # Add a deforming Shape Key + rigid translation animation on CharHead
        head.shape_key_add(name="Basis", from_mix=False)
        sk_expand = head.shape_key_add(name="CheekPuff", from_mix=False)
        for v_i, v in enumerate(head.data.vertices):
            sk_expand.data[v_i].co = v.co * 1.12
        sk_expand.value = 0.0
        sk_expand.keyframe_insert(data_path="value", frame=1)
        sk_expand.value = 1.0
        sk_expand.keyframe_insert(data_path="value", frame=12)

        head.location = (0.0, 0.0, 0.5)
        head.keyframe_insert(data_path="location", frame=1)
        head.location = (0.18, 0.0, 0.54)
        head.keyframe_insert(data_path="location", frame=12)
        scene.frame_set(1)

        # Generate Blender 5.3 native Quick Fur with built-in CPU Hair Dynamics
        bpy.context.view_layer.objects.active = head
        head.select_set(True)
        bpy.ops.object.quick_fur(density="LOW", length=0.12)
        fur = bpy.context.active_object
        assert_true(fur is not None and fur.type == "CURVES", f"[{bk}] quick_fur did not create CURVES")
        assert_true(
            any(m.type == "NODES" and m.node_group and "Hair Dynamics" in m.node_group.name for m in fur.modifiers),
            f"[{bk}] Expected native Hair Dynamics modifier from quick_fur",
        )

        # 1-click upgrade from native CPU Hair Dynamics -> GPU Hair Dynamics
        res_up = bpy.ops.gpuxpbd.convert_native_hair_gn()
        assert_true("FINISHED" in res_up, f"[{bk}] convert_native_hair_gn failed")
        gn_b = find_gn_cloth_binding(fur)
        assert_true(
            gn_b is not None and gn_b.is_hair and gn_b.cloth_group.name == NG_HAIR_DYNAMICS,
            f"[{bk}] Fur modifier was not upgraded to GPU Hair Dynamics",
        )
        gn_b.set_value("Bendiness", 0.30)
        gn_b.set_value("Root Stiffness", 0.65)
        fur.gpuxpbd.custom_cache_path = str(tmp_dir / f"quick_fur_{bk}.pc2")

        res_bake = bpy.ops.gpuxpbd.bake_cache()
        assert_true("FINISHED" in res_bake, f"[{bk}] Quick Fur GPU bake failed")
        assert_true(gn_b.is_baked_pc2_active(), f"[{bk}] Expected active .pc2 cache on Quick Fur")

        scene.frame_set(16)
        fur_pts = read_evaluated_curves_world(fur)
        head_pts = read_evaluated_mesh_world(head)
        head_center = np.mean(head_pts, axis=0)
        eff_head_r = float(np.mean(np.linalg.norm(head_pts - head_center, axis=1)))

        dists = np.linalg.norm(fur_pts - head_center, axis=1)
        min_ratio = float(np.min(dists)) / eff_head_r
        mean_x_shift = float(np.mean(fur_pts[:, 0]))
        print(
            f"  [{bk:6s}] Quick Fur ({fur_pts.shape[0]} pts): mean X={mean_x_shift:.3f}m (head X=0.180m) | "
            f"min_dist/head_R={min_ratio:.3f}"
        )
        assert_true(mean_x_shift > 0.14, f"[{bk}] Quick Fur did not follow moving/deforming head: mean_x={mean_x_shift:.4f}")
        assert_true(min_ratio > 0.96, f"[{bk}] Quick Fur penetrated head collider: min_ratio={min_ratio:.3f}")

        # Verify Free Cache cleanly restores rest groom
        res_free = bpy.ops.gpuxpbd.free_bake()
        assert_true("FINISHED" in res_free and not gn_b.is_baked_pc2_active(), f"[{bk}] free_bake failed on Quick Fur")

    print("  [PASS] Blender 5.3 Quick Fur 1-click GPU upgrade, surface follow, and BVH scalp collision verified.")


def test_two_way_hair_cloth_body_cosim_and_i18n(backends: Sequence[str], tmp_dir: Path) -> None:
    print("\n=== [4/4] Testing Two-Way Hair + Cloth + Body Co-Simulation & Bilingual UI Coverage ===")
    # Check Simplified Chinese translations for all Hair presets & core UI labels
    for preset_data in HAIR_PRESETS.values():
        assert_true(preset_data["label"] in TRANSLATIONS, f"Missing zh_HANS translation for {preset_data['label']}")
        assert_true(
            preset_data["description"] in TRANSLATIONS,
            f"Missing zh_HANS translation for {preset_data['description']}",
        )
    for key in (
        "Hair / Fur Curves",
        "GPU Hair Dynamics",
        "Switch Native Hair Dynamics to GPU",
        "Root Stiffness",
        "Pinned Root Points",
        "Groom Shape Retention",
        "Root-to-Tip Taper",
        "Follow Surface Mesh",
        "Guide Proxy",
        "Max Guide Curves",
        "Points per Guide",
    ):
        assert_true(key in TRANSLATIONS, f"Missing zh_HANS translation key: {key}")

    for bk in backends:
        cape_z: dict[str, float] = {}
        hair_tip_z: dict[str, float] = {}

        for mode in ("cloth_only", "hair_only", "cosim"):
            clear_scene()
            scene = bpy.context.scene
            scene.gpuxpbd.compute_backend = bk
            scene.frame_start = 1
            scene.frame_end = 22
            scene.render.fps = 30

            # Body shoulder collider offset to the side so it participates in BVH without blocking center sag
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.10, location=(-0.32, 0.0, 0.45))
            body = bpy.context.active_object
            body.name = "BodyPedestal"
            body.gpuxpbd.role = "COLLIDER"

            cape = None
            hair = None

            if mode in ("cloth_only", "cosim"):
                # Light elastic silk net (x in [-0.12, 0.12], y in [-0.10, 0.10] at z=0.62) pinned on left & right
                bm = bmesh.new()
                nx, ny = 11, 9
                grid = [[None] * ny for _ in range(nx)]
                for ix in range(nx):
                    x = -0.12 + ix * (0.24 / (nx - 1))
                    for iy in range(ny):
                        y = -0.10 + iy * (0.20 / (ny - 1))
                        grid[ix][iy] = bm.verts.new((x, y, 0.62))
                for ix in range(nx - 1):
                    for iy in range(ny - 1):
                        bm.faces.new((grid[ix][iy], grid[ix + 1][iy], grid[ix + 1][iy + 1], grid[ix][iy + 1]))
                me = bpy.data.meshes.new("SilkNet_mesh")
                bm.to_mesh(me)
                bm.free()
                cape = bpy.data.objects.new("SilkNet", me)
                scene.collection.objects.link(cape)
                vg = cape.vertex_groups.new(name="Pin")
                pin_ids = [iy for iy in range(ny)] + [(nx - 1) * ny + iy for iy in range(ny)]
                vg.add(pin_ids, 1.0, "REPLACE")

                cape.gpuxpbd.role = "CLOTH"
                cape.gpuxpbd.fabric_preset = "SILK"
                cape.gpuxpbd.stretch_compliance = 0.08
                cape.gpuxpbd.shrink_factor = 1.04
                cape.gpuxpbd.enable_tether = False
                cape.gpuxpbd.damping = 3.0
                cape.gpuxpbd.pin_group = "Pin"
                cape.gpuxpbd.collide_other_garments = True
                cape.gpuxpbd.custom_cache_path = str(tmp_dir / f"cosim_cape_{bk}_{mode}.pc2")

            if mode in ("hair_only", "cosim"):
                # 24 dense locks rooted at (0.0, y, 0.76), angled horizontally to (0.18, y, 0.65) -> swings across x=0!
                h_strands: List[np.ndarray] = []
                for si in range(24):
                    y = -0.0575 + si * 0.005  # 5 mm dense scalp root spacing (verifies zero puffball inflation!)
                    xs = np.linspace(-0.04, 0.12, 12, dtype=np.float32)
                    zs = np.linspace(0.75, 0.635, 12, dtype=np.float32)
                    h_strands.append(np.stack([xs, np.full(12, y, dtype=np.float32), zs], axis=1))
                hair = create_curves_object("PonytailLocks", h_strands)
                hair.gpuxpbd.role = "HAIR"
                hair.gpuxpbd.hair_preset = "SILKY_STRAIGHT"
                hair.gpuxpbd.fabric_density = 1.20
                hair.gpuxpbd.hair_tip_taper = 0.0
                hair.gpuxpbd.hair_root_stiffness = 0.0
                hair.gpuxpbd.hair_shape_retention = 0.0
                hair.gpuxpbd.damping = 2.5
                hair.gpuxpbd.collide_other_garments = True
                hair.gpuxpbd.custom_cache_path = str(tmp_dir / f"cosim_hair_{bk}_{mode}.pc2")

            bpy.context.view_layer.objects.active = hair if hair is not None else cape
            res = bpy.ops.gpuxpbd.bake_cache()
            assert_true("FINISHED" in res, f"[{bk}] Co-sim bake failed ({mode})")
            scene.frame_set(22)

            if cape is not None:
                cape_pts = read_evaluated_mesh_world(cape)
                cape_z[mode] = float(np.mean(cape_pts[(nx // 2 - 1) * ny : (nx // 2 + 2) * ny, 2]))
            if hair is not None:
                assert_true(has_baked_curves_cache(hair), f"[{bk}] Expected active .pc2 cache on N-Panel Hair Curves")
                hair_pts = read_evaluated_curves_world(hair)
                assert_true(bool(np.all(np.isfinite(hair_pts))), f"[{bk}] Non-finite co-sim hair positions")
                tip_ids = [si * 12 + 11 for si in range(24)]
                hair_tip_z[mode] = float(np.mean(hair_pts[tip_ids, 2]))
                if mode == "cosim":
                    y_span = float(np.max(hair_pts[:, 1]) - np.min(hair_pts[:, 1]))

        print(
            f"  [{bk:6s}] Two-Way Co-Sim: Hair tip Z cosim={hair_tip_z['cosim']:.3f}m (alone {hair_tip_z['hair_only']:.3f}m) | "
            f"Silk Z cosim={cape_z['cosim']:.4f}m (alone {cape_z['cloth_only']:.4f}m) | Hair Y-span={y_span:.3f}m"
        )
        assert_true(
            hair_tip_z["cosim"] > hair_tip_z["hair_only"] + 0.015,
            f"[{bk}] Cloth did not support hair: cosim={hair_tip_z['cosim']:.3f} vs alone={hair_tip_z['hair_only']:.3f}",
        )
        assert_true(
            cape_z["cosim"] < cape_z["cloth_only"] - 0.0002,
            f"[{bk}] Hair weight did not depress elastic silk net: cosim={cape_z['cosim']:.4f} vs alone={cape_z['cloth_only']:.4f}",
        )
        assert_true(y_span < 0.16, f"[{bk}] Dense hair strands puffed apart excessively: y_span={y_span:.3f}m")

    print("  [PASS] Two-way Hair + Cloth + Body co-simulation, N-Panel Curves .pc2 cache, and zh_HANS i18n verified.")


def test_guide_proxy_high_density_groom_and_parity(backends: Sequence[str], tmp_dir: Path) -> None:
    print("\n=== [5/5] Testing High-Density Guide-Proxy Groom Skinning, Part-Line Locks & Backend Parity ===")
    rng = np.random.default_rng(20261120)
    n_locks = 12
    fibers_per_lock = 200
    pts_per_fiber = 18
    strands: List[np.ndarray] = []
    lock_ids: List[int] = []
    for lk in range(n_locks):
        ang = (2.0 * math.pi * lk) / n_locks
        root_center = np.array([0.11 * math.cos(ang), 0.11 * math.sin(ang), 0.56], dtype=np.float32)
        out_dir = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float32)
        u = np.linspace(0.0, 1.0, pts_per_fiber, dtype=np.float32)
        for _ in range(fibers_per_lock):
            jitter = rng.normal(0.0, 0.0025, size=3).astype(np.float32)
            jitter[2] *= 0.2
            root_p = root_center + jitter
            curl = 0.004 * np.sin(u * 3.0 * math.pi + float(lk))
            pts = (
                root_p[None, :]
                + u[:, None] * (0.045 * out_dir[None, :] + np.array([[0.0, 0.0, -0.18]], dtype=np.float32))
                + np.stack([curl * (-out_dir[1]), curl * out_dir[0], np.zeros_like(u)], axis=1).astype(np.float32)
            )
            strands.append(pts)
            lock_ids.append(lk)

    end_tips_by_bk: dict[str, np.ndarray] = {}
    for bk in backends:
        clear_scene()
        scene = bpy.context.scene
        scene.gpuxpbd.compute_backend = bk
        scene.frame_start = 1
        scene.frame_end = 18
        scene.render.fps = 30

        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.105, location=(0.0, 0.0, 0.50))
        head = bpy.context.active_object
        head.name = "GuideProxyHead"
        head.gpuxpbd.role = "COLLIDER"

        groom = create_curves_object("DenseBobGroom", strands)
        comp_attr = groom.data.attributes.new("source_component", "INT", "CURVE")
        comp_attr.data.foreach_set("value", np.asarray(lock_ids, dtype=np.int32))
        groom.parent = head
        groom.matrix_parent_inverse = head.matrix_world.inverted()

        # Animate rapid head yaw + pitch nod
        head.rotation_euler = (0.0, 0.0, 0.0)
        head.keyframe_insert(data_path="rotation_euler", frame=1)
        head.rotation_euler = (0.42, 0.0, 1.15)
        head.keyframe_insert(data_path="rotation_euler", frame=10)
        head.rotation_euler = (-0.10, 0.0, 1.65)
        head.keyframe_insert(data_path="rotation_euler", frame=18)
        scene.frame_set(1)

        rest_w = read_evaluated_curves_world(groom)
        bpy.context.view_layer.objects.active = groom
        res_add = bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR")
        assert_true("FINISHED" in res_add, f"[{bk}] add_gn_modifier failed on DenseBobGroom")
        b = find_gn_cloth_binding(groom)
        assert_true(b is not None and b.is_hair, f"[{bk}] Missing GN Hair binding")
        b.set_value("Guide Proxy", True)
        b.set_value("Max Guide Curves", 96)
        b.set_value("Points per Guide", 10)
        b.set_value("Pinned Root Points", 2)
        b.set_value("Root Stiffness", 0.78)
        b.set_value("Shape Retention", 0.08)
        pc2_file = tmp_dir / f"guide_proxy_{bk}.pc2"
        groom.gpuxpbd.custom_cache_path = str(pc2_file)

        res_bake = bpy.ops.gpuxpbd.bake_cache()
        assert_true("FINISHED" in res_bake, f"[{bk}] Guide-Proxy bake failed")
        car = b.get_carrier_object()
        assert_true(car is not None and len(car.data.vertices) == 960, f"[{bk}] Expected 960 guide vertices")
        assert_true(len(car.data.polygons) == n_locks * fibers_per_lock, f"[{bk}] Expected 2400 binding faces")
        # 32-byte PC2 header + 18 frames * 960 verts * 12 bytes = 207,392 bytes (vs 9.33 MB for 43,200 render points!)
        assert_true(pc2_file.stat().st_size == 32 + 18 * 960 * 12, f"[{bk}] Unexpected PC2 size {pc2_file.stat().st_size}")

        # Verify zero rest skinning distortion when carrier holds exact rest world positions
        b.set_value("_Cache Active", False)
        groom.update_tag()
        pre_sim_w = read_evaluated_curves_world(groom)
        rest_err_mm = float(np.max(np.linalg.norm(pre_sim_w - rest_w, axis=1))) * 1000.0
        assert_true(rest_err_mm < 0.01, f"[{bk}] Rest groom error {rest_err_mm:.5f} mm")
        b.set_value("_Cache Active", True)
        groom.update_tag()

        scene.frame_set(18)
        sim_w = read_evaluated_curves_world(groom)
        assert_true(sim_w.shape == (n_locks * fibers_per_lock * pts_per_fiber, 3), f"[{bk}] Skinning point count mismatch")
        assert_true(bool(np.all(np.isfinite(sim_w))), f"[{bk}] Non-finite Guide-Proxy positions")
        tip_ids = np.arange(1, n_locks * fibers_per_lock + 1, dtype=np.int32) * pts_per_fiber - 1
        end_tips_by_bk[bk] = sim_w[tip_ids].copy()

        # Verify intra-lock cohesion (fibers within each 200-fiber lock stay tightly bundled without explosion)
        lock_spreads = [
            float(np.std(sim_w[tip_ids[lk * fibers_per_lock : (lk + 1) * fibers_per_lock]], axis=0).max())
            for lk in range(n_locks)
        ]
        max_spread_mm = max(lock_spreads) * 1000.0
        print(
            f"  [{bk:6s}] 2,400 curves (43,200 pts) -> 96x10 guides | PC2={pc2_file.stat().st_size // 1024} KB | "
            f"max lock tip std={max_spread_mm:.2f} mm"
        )
        assert_true(max_spread_mm < 15.0, f"[{bk}] Lock puffed apart in Guide-Proxy mode: {max_spread_mm:.2f} mm")

        res_free = bpy.ops.gpuxpbd.free_bake()
        assert_true("FINISHED" in res_free and not pc2_file.exists(), f"[{bk}] Free Cache did not clean Guide-Proxy PC2")

    if "CUDA" in end_tips_by_bk and "VULKAN" in end_tips_by_bk:
        pdiff_mm = float(np.mean(np.linalg.norm(end_tips_by_bk["CUDA"] - end_tips_by_bk["VULKAN"], axis=1))) * 1000.0
        print(f"  [Parity] Guide-Proxy CUDA vs VULKAN mean tip diff = {pdiff_mm:.2f} mm")
        assert_true(pdiff_mm < 5.0, f"Guide-Proxy CUDA/VULKAN parity drift: {pdiff_mm:.2f} mm")

    print("  [PASS] High-density Guide-Proxy groom skinning, lock cohesion, and CUDA/VULKAN parity verified.")


def test_carrier_rotation_and_schema_migration(tmp_dir: Path) -> None:
    print("\n=== Carrier tangent, rigid motion, random seeks and saved-schema migration ===")
    clear_scene()
    assert GN_SCHEMA_VERSION == 9
    k = 7
    straight = np.zeros((k, 3), dtype=np.float32)
    straight[:, 2] = np.arange(k, dtype=np.float32) * 0.01
    roots = np.array([[-0.1, 0.0, 0.0], [0.0, 0.11, 0.0], [0.16, -0.04, 0.0]], dtype=np.float32)
    strands = [straight + root + side for root in roots for side in ((0., 0., 0.), (0.043, 0.018, 0.))]
    groom = create_curves_object("OffsetFibers", strands)
    rest = read_evaluated_curves_world(groom)
    assert "FINISHED" in bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR")
    b = find_gn_cloth_binding(groom)
    b.set_value("Live Timeline", False)
    offsets = np.arange(len(strands) + 1, dtype=np.int32) * k
    gb = build_hair_guide_binding(rest, offsets, Matrix.Identity(4), len(roots), k, np.repeat(np.arange(len(roots)), 2))
    carrier = ensure_gn_carrier_object(bpy.context.scene, groom, gb.guide_rest_world, gb.guide_seg_tris, b, gb)
    rest_guides = gb.guide_rest_world
    b.set_value("_Cache Active", True)

    def evaluate(points):
        carrier.data.vertices.foreach_set("co", np.ascontiguousarray(points, dtype=np.float32).ravel())
        carrier.data.update()
        groom.update_tag()
        return read_evaluated_curves_world(groom)

    np.testing.assert_array_equal(evaluate(rest_guides), rest)
    for axis, angle in [((1., 2., -0.75), 1.12), ((0.4, 0.65, 1.), math.pi), ((0., 0., 1.), -1.1)]:
        r = np.asarray(Quaternion(Vector(axis), angle).to_matrix(), dtype=np.float32)
        t = np.array([0.117, -0.083, 0.26], dtype=np.float32)
        err = np.linalg.norm(evaluate(rest_guides @ r.T + t) - (rest @ r.T + t), axis=1).max()
        assert_true(err < 1e-5, f"Rigid carrier motion error: {err:.3g} m (angle={angle})")

    # In this straight fixture every donor sees identical terminal translations and swing.
    # Subtract translation and compare to the old one-segment tangent analytically.
    tips = offsets[1:] - 1
    gs = np.stack((gb.curve_g0, gb.curve_g1, gb.curve_g2), axis=1) + k - 1
    w = np.stack((gb.curve_w0, gb.curve_w1, gb.curve_w2), axis=1)[..., None]
    lever = rest[tips] - (rest_guides[gs] * w).sum(axis=1)
    translation = np.array([0.009, 0, 0], dtype=np.float32)
    frames = {}
    residuals, old_residuals = [], []
    for f in range(1, 10):
        shift = translation * (-1 if f % 2 else 1)
        samples = rest_guides.copy()
        samples[k - 1::k] += shift
        bpy.context.scene.frame_set(f)
        frames[f] = evaluate(samples)
        residuals.append(frames[f][tips] - rest[tips] - shift)
        legacy = Vector((0, 0, 0.01)).rotation_difference(Vector(shift) + Vector((0, 0, 0.01)))
        old_residuals.append(lever @ np.asarray(legacy.to_matrix()).T - lever)

    def peak(samples):
        return float(np.linalg.norm(np.diff(samples, n=3, axis=0), axis=2).max())

    before, after = peak(old_residuals), peak(residuals)
    assert_true(0 < after < 0.6 * before, f"Tip rotation-only delta3 spike {before:.4g} -> {after:.4g} m")
    for f in (5, 2, 9, 1, 7, 5):
        samples = rest_guides.copy()
        samples[k - 1::k] += translation * (-1 if f % 2 else 1)
        bpy.context.scene.frame_set(f)
        np.testing.assert_array_equal(evaluate(samples), frames[f])

    # Opposite secants do not define a swing axis. A tiny perturbation on either
    # side must not send an offset fiber through two different half turns.
    opposed = []
    for dx in (-0.0004, 0.0004):
        shift = np.array([dx, 0., -0.09], np.float32)
        samples = rest_guides.copy()
        samples[k - 1::k] += shift
        opposed.append(evaluate(samples)[tips] - rest[tips] - shift)
    assert np.linalg.norm(opposed[0] - opposed[1], axis=1).max() < 1e-4
    print(f"  Rotation-only peak delta3: {before*1000:.2f} -> {after*1000:.2f} mm")

    def socket_ids(group):
        return {(s.in_out, s.name): s.identifier for s in group.interface.items_tree if s.item_type == "SOCKET"}

    # Save only synthetic fixtures. Verify the registered load_post handler, stable socket IDs,
    # and the active/inactive attribute path, not just the version integer on a new tree.
    bridge = ensure_gpu_hair_cache_bridge_group()
    bridge.use_fake_user = True
    groups = (NG_HAIR_DYNAMICS, NG_HAIR_CACHE_BRIDGE, NG_HAIR_CARRIER_DEFORM)
    expected_sockets = {name: socket_ids(bpy.data.node_groups[name]) for name in groups}
    groom_name, carrier_name = groom.name, carrier.name
    evaluate(rest_guides)
    b.set_value("Pinned Root Points", 2)
    for schema in (7, 8):
        for name in groups:
            bpy.data.node_groups[name]["gpuxpbd_schema"] = schema
            bpy.data.node_groups[name].nodes.new("NodeFrame").label = "Legacy schema marker"
        if schema == 7:
            main = b.cloth_group
            deform = next(n for n in main.nodes if n.type == "GROUP" and n.node_tree.name == NG_HAIR_CARRIER_DEFORM)
            gate = deform.inputs["Rest Groom"].links[0].from_node
            enriched = next(s for s in gate.inputs if s.name == "False" and s.is_linked).links[0].from_socket
            main.links.new(enriched, deform.inputs["Rest Groom"])
            main.nodes.remove(gate)
        path = tmp_dir / f"hair_schema_{schema}.blend"
        assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
        for name in groups:
            group = bpy.data.node_groups[name]
            assert group["gpuxpbd_schema"] == 9 and socket_ids(group) == expected_sockets[name]
            assert not any(n.label == "Legacy schema marker" for n in group.nodes)
        groom, carrier = bpy.data.objects[groom_name], bpy.data.objects[carrier_name]
        b = find_gn_cloth_binding(groom)
        assert b.get_carrier_object() == carrier and b.get_value("Pinned Root Points") == 2
        assert b.get_value("_Cache Active") is True
        for active in (True, False, True):
            b.set_value("_Cache Active", active)
            np.testing.assert_array_equal(evaluate(rest_guides), rest)
            attrs = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.attributes
            assert (ATTR_PIN in attrs) == (not active)
            if not active:
                assert attrs[ATTR_PIN].domain == "POINT"


def test_open_rim_attached_groom(backends: Sequence[str], tmp_dir: Path) -> None:
    print("\n=== Embedded roots on a rapidly spinning open-rim collider ===")
    rings = 48
    radius = 0.1
    theta = np.linspace(0, 2 * math.pi, rings, endpoint=False)
    verts = [(radius * math.cos(a), radius * math.sin(a), z) for z in (-0.1, 0.1) for a in theta]
    faces = [(i, (i + 1) % rings, (i + 1) % rings + rings, i + rings) for i in range(rings)]
    faces.append(tuple(range(rings, 2 * rings)))  # Cap the top; leave the bottom rim open.
    strands = []
    for i, a in enumerate(theta[1::4]):
        # Root and hard-pinned neighbor are both well inside, far from the open rim.
        r = radius + np.array([-0.008, -0.006, -0.0038, 0.0, 0.007, 0.015, 0.022, 0.030, 0.041, 0.050])
        z = np.array([0., 0., 0., 0., -0.005, -0.014, -0.026, -0.041, -0.055, -0.07]) + (i % 3) * 0.012
        strands.append(np.column_stack((r * np.cos(a), r * np.sin(a), z)).astype(np.float32))
    k = len(strands[0])
    tip_ids = np.arange(k - 1, len(strands) * k, k)

    for bk in backends:
        clear_scene()
        scene = bpy.context.scene
        scene.gpuxpbd.compute_backend = bk
        scene.frame_start, scene.frame_end = 1, 40
        scene.render.fps = 30
        mesh = bpy.data.meshes.new("OpenRim")
        mesh.from_pydata(verts, [], faces)
        collider = bpy.data.objects.new("OpenRim", mesh)
        scene.collection.objects.link(collider)
        collider.gpuxpbd.role = "COLLIDER"
        groom = create_curves_object("AttachedStrands", strands)
        groom.parent = collider
        def smoothstep(x):
            x = min(1.0, max(0.0, x))
            return x*x*(3 - 2*x)

        yaw = 0.0
        for f in range(1, scene.frame_end + 1):
            yaw += 0.38 * smoothstep((f - 1) / 8) * smoothstep((32 - f) / 8)
            collider.rotation_euler = (0.05 * math.sin(yaw), 0.0, yaw)
            collider.keyframe_insert(data_path="rotation_euler", frame=f)
        scene.frame_set(1)
        assert "FINISHED" in bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR")
        b = find_gn_cloth_binding(groom)
        for name, value in (("Pinned Root Points", 2), ("Root Stiffness", 0.82), ("Guide Proxy", False),
                            ("Live Timeline", False), ("Stretchiness", 0.01), ("Collision Radius", 0.002),
                            ("Shape Retention", 0.2), ("Substeps", 12), ("Constraint Steps", 5), ("Gravity", False)):
            b.set_value(name, value)
        groom.gpuxpbd.pre_roll_frames = 0
        groom.gpuxpbd.custom_cache_path = str(tmp_dir / f"open_rim_{bk}.pc2")
        with SimulationSession(bpy.context, groom, for_bake=True, f_start=1).open(bpy.context) as sess:
            i = sess.primary_idx
            cd = sess.cloth_datas[i]
            hard = np.flatnonzero(cd.pin_weights >= 0.999)
            selected = np.r_[hard, tip_ids]
            assert len(hard) == 2 * len(strands) and np.max(cd.pin_weights[tip_ids]) < 0.999
            assert sess.solver.get_stats().collider_open_edges > 0
            tip_monitor = StabilityMonitor(
                cd.rest_world_pos[selected], np.empty((0, 3), dtype=np.int32),
                pin_weights=cd.pin_weights[selected], is_hair_curves=True,
            )
            settle = peak_deflection = 0.0
            for f in range(1, scene.frame_end + 1):
                sess.step_bake_frame(bpy.context, f)
                pose = sess.last_world_frames[i]
                tip_monitor.update(f, pose[selected])
                local = pose[tip_ids] @ np.asarray(collider.matrix_world.to_3x3(), dtype=np.float32)
                peak_deflection = max(peak_deflection, float(np.linalg.norm(local - cd.rest_world_pos[tip_ids], axis=1).max()))
                if f == 1:
                    settle = float(np.linalg.norm(pose - cd.rest_world_pos, axis=1).max() * 1000)
            report = sess.monitors[i].finalize()
            tip_report = tip_monitor.finalize()
        print(f"  [{bk}] stretch={report.max_edge_ratio:.3f}x, F1 settle={settle:.3f} mm, "
              f"pin-local tip reversals={tip_report.local_jitter_verts}/{len(strands)}")
        assert_true(report.max_edge_ratio < 1.25, f"[{bk}] Open-rim collider stretched an embedded strand")
        assert_true(settle < 3.5, f"[{bk}] Embedded-root F1 settle: {settle:.2f} mm")
        assert_true(peak_deflection > 0.005, f"[{bk}] The spin did not excite any strand motion")
        assert_true(tip_report.local_jitter_verts <= 1, f"[{bk}] Rapid spin induced tip chatter: {tip_report}")
        assert_true("pin-local jitter" in report.summary, f"[{bk}] Session did not supply the hard pin frame")


def test_pin_local_stability_telemetry() -> None:
    print("\n=== Pin-local jitter telemetry and degenerate pin fallback ===")
    pins = np.array([[0., 0., 0.], [0.06, 0., 0.], [0., 0.1, 0.]], np.float32)
    tips = np.linspace([0.025, -0.025, -0.1], [0.085, 0.1, -0.16], 8, dtype=np.float32)
    rest = np.vstack((pins, tips))
    weights = np.r_[np.ones(len(pins)), np.zeros(len(tips))]
    tris = np.empty((0, 3), np.int32)
    rigid_swing = StabilityMonitor(rest, tris, pin_weights=weights, is_hair_curves=True)
    chatter = StabilityMonitor(rest, tris, pin_weights=weights, is_hair_curves=True)
    world_only = StabilityMonitor(rest, tris)
    cloth = StabilityMonitor(rest, tris, pin_weights=weights)
    collinear = rest.copy()
    collinear[2] = [0.12, 0., 0.]
    degenerate = StabilityMonitor(collinear, tris, pin_weights=weights, is_hair_curves=True)
    too_few = StabilityMonitor(rest, tris, pin_weights=weights * (np.arange(len(rest)) != 1))
    for f in range(1, 24):
        rot = np.asarray(Quaternion(Vector((0.4, 0.3, 1.)), 0.4 * f).to_matrix(), dtype=np.float32)
        pose = rest.copy()
        pose[3:, 1] += 0.03 * math.sin(0.16 * f)  # Large, low-frequency follow-through.
        jump = np.array([(-1)**f * 0.04, 0.15, 0.2], dtype=np.float32)
        world = pose @ rot.T + jump
        rigid_swing.update(f, world)
        world_only.update(f, world)
        cloth.update(f, world)
        # A fast rigid drift hides this 6 mm local reversal in world displacement.
        pose[3:, 0] += (-1)**f * 0.003
        chatter.update(f, pose @ rot.T + [0., 0., 0.08 * f])
        degenerate.update(f, collinear @ rot.T + jump)
        too_few.update(f, world)

    healthy = rigid_swing.finalize()
    legacy = world_only.finalize()
    assert healthy.passed and healthy.local_jitter_verts == 0 and healthy.max_local_jitter_mm == 0.0
    assert healthy.jitter_verts == legacy.jitter_verts > 5
    assert healthy.max_jitter_mm == legacy.max_jitter_mm and not legacy.passed
    assert cloth.finalize().passed == legacy.passed
    noisy = chatter.finalize()
    assert noisy.jitter_verts == 0 and noisy.local_jitter_verts == len(tips) and not noisy.passed
    assert 5.9 < noisy.max_local_jitter_mm < 8.0
    for mon in (degenerate, too_few, world_only):
        report = mon.finalize()
        assert report.local_jitter_verts == 0 and report.max_local_jitter_mm == 0.0
        assert "pin-local" not in report.summary


def main() -> None:
    gpu_xpbd_cloth.register()
    try:
        backends = active_backends()
        print(f"Running GPU XPBD Hair & Fur E2E Suite on backends: {backends}")
        with tempfile.TemporaryDirectory(prefix="gpuxpbd_hair_e2e_") as td:
            tmp_dir = Path(td)
            test_hair_rod_bending_and_curl_torsion_parity(backends, tmp_dir)
            test_aerodynamic_wind_and_orphan_curve_resilience(backends)
            test_blender53_quick_fur_upgrade_and_deforming_head(backends, tmp_dir)
            test_two_way_hair_cloth_body_cosim_and_i18n(backends, tmp_dir)
            test_guide_proxy_high_density_groom_and_parity(backends, tmp_dir)
            test_carrier_rotation_and_schema_migration(tmp_dir)
            test_open_rim_attached_groom(backends, tmp_dir)
            test_pin_local_stability_telemetry()
        print("\n================================================================")
        print("ALL BLENDER 5.3 GPU XPBD HAIR & FUR E2E TESTS PASSED!")
        print("================================================================")
    finally:
        gpu_xpbd_cloth.unregister()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
