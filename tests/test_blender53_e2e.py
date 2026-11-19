# SPDX-License-Identifier: GPL-2.0-or-later
r"""
End-to-End Verification & RTX 4090 Benchmark Suite for GPU XPBD Cloth on Blender 5.3.
Run via:
  blender.exe -b --factory-startup --python D:\Projects\Blender\gpu-xpbd-cloth\tests\test_blender53_e2e.py
"""

from __future__ import annotations

import math
import struct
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
from gpu_xpbd_cloth.core.binding import GpuClothSolver, GpuXpbdParams, query_gpu_device  # noqa: E402
from gpu_xpbd_cloth.core.pc2_io import CACHE_MODIFIER_NAME  # noqa: E402


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_gpu_and_presets() -> None:
    print("\n=== [1/6] Testing GPU Device Detection, Native CUBIN / SPIR-V & Presets ===")
    info = query_gpu_device()
    assert_true(info.available, f"GPU compute device not available: {info.error}")
    if info.backend == "CUDA":
        print(
            f"  Detected GPU: {info.name} | CUDA SM {info.major}.{info.minor} | "
            f"SMs={info.sm_count} | VRAM={info.vram_gb:.2f} GB | Driver={info.driver_version}"
        )
        assert_true(info.major >= 7, f"Expected modern NVIDIA GPU, got SM {info.major}.{info.minor}")
    else:
        print(
            f"  Detected GPU: {info.name} | {info.backend} {info.major}.{info.minor} | "
            f"VRAM={info.vram_gb:.2f} GB | Driver={info.driver_version}"
        )
        assert_true(info.major >= 1, f"Expected valid {info.backend} API version, got {info.major}.{info.minor}")

    clear_scene()
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    ob = bpy.context.active_object
    ob.gpuxpbd.role = "CLOTH"
    for preset_id in ("SILK", "COTTON", "PLEATED_UNIFORM", "DENIM_COAT", "KNIT_STRETCH", "LEATHER"):
        ob.gpuxpbd.fabric_preset = preset_id
        assert_true(ob.gpuxpbd.fabric_density > 0.0, f"Preset {preset_id} invalid density")
    print("  [PASS] GPU device query & all 6 garment presets verified.")


def test_uv_seam_welding_and_sewing() -> None:
    print("\n=== [2/6] Testing Split UV-Seam Welding & Loose Pattern Sewing Springs ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 15
    scene.render.fps = 60

    bm = bmesh.new()
    rows, cols = 9, 5

    # Sub-patch A1: x in [-0.30, -0.15]
    grid_a1 = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        z = 1.0 - r * 0.04
        for c in range(cols):
            x = -0.30 + c * (0.15 / (cols - 1))
            grid_a1[r][c] = bm.verts.new((x, 0.0, z))

    # Sub-patch A2: x in [-0.15, 0.00] -> intentionally DUPLICATED split vertices at x = -0.15!
    grid_a2 = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        z = 1.0 - r * 0.04
        for c in range(cols):
            x = -0.15 + c * (0.15 / (cols - 1))
            grid_a2[r][c] = bm.verts.new((x, 0.0, z))

    # Separate Panel B across a 0.10m sewing gap: x in [0.10, 0.25]
    grid_b = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        z = 1.0 - r * 0.04
        for c in range(cols):
            x = 0.10 + c * (0.15 / (cols - 1))
            grid_b[r][c] = bm.verts.new((x, 0.0, z))

    for grid in (grid_a1, grid_a2, grid_b):
        for r in range(rows - 1):
            for c in range(cols - 1):
                bm.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))

    # Add loose 0-face sewing edges bridging right border of A2 (x=0.0) to left border of B (x=0.10)
    for r in range(rows):
        bm.edges.new((grid_a2[r][cols - 1], grid_b[r][0]))

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    split_seam_pairs = [(grid_a1[r][cols - 1].index, grid_a2[r][0].index) for r in range(rows)]
    sew_bridge_pairs = [(grid_a2[r][cols - 1].index, grid_b[r][0].index) for r in range(rows)]
    # Pin top border of Panel A (A1 + A2); leave Panel B free so sewing springs pull Panel B flush onto Panel A!
    top_pin_indices = (
        [grid_a1[0][c].index for c in range(cols)]
        + [grid_a2[0][c].index for c in range(cols)]
    )

    me = bpy.data.meshes.new("SeamSewMesh")
    bm.to_mesh(me)
    bm.free()

    ob = bpy.data.objects.new("SeamSewGarment", me)
    scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)

    vg = ob.vertex_groups.new(name="Pin")
    vg.add(top_pin_indices, 1.0, "REPLACE")

    cfg = ob.gpuxpbd
    cfg.role = "CLOTH"
    cfg.pin_group = "Pin"
    cfg.weld_uv_seams = True
    cfg.weld_distance = 0.0005
    cfg.enable_sewing = True
    cfg.sew_compliance = 1e-6
    cfg.sew_rest_scale = 0.0
    cfg.pre_roll_frames = 20
    cfg.substeps = 16
    cfg.constraint_iters = 4
    cfg.enable_self_collision = False
    cfg.enable_body_collision = False

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.custom_cache_path = str(Path(tmpdir) / "sew_test.pc2")
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"bake_cache returned {res}")

        # 3 * 45 = 135 render verts; 9 split seam verts welded -> 126 simulated particles
        print(f"  Render verts: {len(me.vertices)} | Welded sim verts: {cfg.stat_sim_verts}")
        assert_true(
            cfg.stat_sim_verts == len(me.vertices) - rows,
            f"Expected {len(me.vertices) - rows} welded particles, got {cfg.stat_sim_verts}",
        )

        scene.frame_set(15)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(depsgraph).to_mesh()
        coords = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", coords)
        coords = coords.reshape((-1, 3))
        ob.evaluated_get(depsgraph).to_mesh_clear()

        assert_true(np.all(np.isfinite(coords)), "NaN/Inf detected in sewn garment coordinates!")

        seam_diffs = [float(np.linalg.norm(coords[i] - coords[j])) for i, j in split_seam_pairs]
        sew_gaps = [float(np.linalg.norm(coords[i] - coords[j])) for i, j in sew_bridge_pairs]
        max_seam_err = max(seam_diffs)
        max_sew_gap = max(sew_gaps)
        max_pin_drift = float(np.max(np.abs(coords[top_pin_indices, 2] - 1.0)))
        print(
            f"  Max welded UV-seam split error: {max_seam_err:.6e} m | "
            f"Max sewn panel gap (from 0.10m): {max_sew_gap:.5f} m | Max pin Z drift: {max_pin_drift:.6e} m"
        )
        assert_true(max_pin_drift < 1e-5, f"Pinned vertices drifted in Z: {max_pin_drift}")
        assert_true(max_seam_err < 1e-5, f"UV seam split apart: {max_seam_err}")
        assert_true(max_sew_gap < 0.008, f"Sewing springs did not close gap sufficiently: {max_sew_gap}")

        bpy.ops.gpuxpbd.free_bake()
    print("  [PASS] Split UV-seam welding & loose pattern sewing verified.")


def test_animated_collider_skirt_bake_and_modifiers() -> None:
    print("\n=== [3/6] Testing Animated Collider BVH, Skirt Bake (.pc2), Modifier Stack & ShapeKey ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 30

    # Create animated spherical collider sweeping forward (+Y) into the skirt
    sphere_radius = 0.22
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=sphere_radius, location=(0.0, 0.0, 0.72))
    collider = bpy.context.active_object
    collider.name = "AnimatedLegSphere"
    collider.gpuxpbd.role = "COLLIDER"

    collider.location = (0.0, -0.02, 0.72)
    collider.keyframe_insert(data_path="location", frame=1)
    collider.location = (0.0, 0.28, 0.75)
    collider.keyframe_insert(data_path="location", frame=24)

    # Create cylindrical skirt mesh around z in [0.45, 1.05]
    rad_seg = 64
    z_rings = 25
    z_top, z_bot = 1.05, 0.45
    r_top, r_bot = 0.20, 0.34

    bm = bmesh.new()
    ring_verts = []
    for rz in range(z_rings):
        t = rz / float(z_rings - 1)
        z = z_top * (1.0 - t) + z_bot * t
        rad = r_top * (1.0 - t) + r_bot * t
        row = []
        for c in range(rad_seg):
            ang = (2.0 * math.pi * c) / float(rad_seg)
            # Subtle pleat wave
            pleat = 0.008 * math.sin(ang * 16.0) * t
            rr = rad + pleat
            row.append(bm.verts.new((rr * math.cos(ang), rr * math.sin(ang), z)))
        ring_verts.append(row)

    for rz in range(z_rings - 1):
        for c in range(rad_seg):
            cn = (c + 1) % rad_seg
            bm.faces.new((ring_verts[rz][c], ring_verts[rz][cn], ring_verts[rz + 1][cn], ring_verts[rz + 1][c]))

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    waist_indices = [v.index for v in ring_verts[0]] + [v.index for v in ring_verts[1]]

    skirt_me = bpy.data.meshes.new("PleatedSkirtMesh")
    bm.to_mesh(skirt_me)
    bm.free()

    skirt = bpy.data.objects.new("PleatedSkirt", skirt_me)
    scene.collection.objects.link(skirt)
    bpy.context.view_layer.objects.active = skirt
    skirt.select_set(True)

    vg = skirt.vertex_groups.new(name="WaistPin")
    vg.add(waist_indices, 1.0, "REPLACE")

    # Add post-cloth generative modifiers BEFORE baking to test automatic stack placement
    mod_solid = skirt.modifiers.new("SolidifyFabric", "SOLIDIFY")
    mod_solid.thickness = 0.003
    mod_sub = skirt.modifiers.new("SmoothSubsurf", "SUBSURF")
    mod_sub.levels = 1

    cfg = skirt.gpuxpbd
    cfg.role = "CLOTH"
    cfg.fabric_preset = "PLEATED_UNIFORM"
    cfg.pin_group = "WaistPin"
    cfg.collider_object = collider
    cfg.collision_margin = 0.006
    cfg.pre_roll_frames = 8
    cfg.substeps = 16
    cfg.constraint_iters = 3
    cfg.enable_wind = True
    cfg.wind_velocity = (1.5, 0.5, 0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        pc2_file = Path(tmpdir) / "skirt_anim.pc2"
        cfg.custom_cache_path = str(pc2_file)

        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"Skirt bake failed: {res}")
        assert_true(pc2_file.is_file(), "Expected .pc2 file was not created")

        # Validate .pc2 binary header & exact byte size
        expected_bytes = 32 + 24 * len(skirt_me.vertices) * 12
        actual_bytes = pc2_file.stat().st_size
        assert_true(
            actual_bytes == expected_bytes,
            f"PC2 byte size mismatch: expected {expected_bytes}, got {actual_bytes}",
        )
        with open(pc2_file, "rb") as fh:
            sig, ver, nv, fstart, srate, nsamples = struct.unpack("<12siiffi", fh.read(32))
            assert_true(sig == b"POINTCACHE2\x00" and ver == 1, f"Bad PC2 header: {sig}, {ver}")
            assert_true(nv == len(skirt_me.vertices) and nsamples == 24, f"Bad PC2 counts: nv={nv}, samples={nsamples}")

        # Verify modifier stack order: GPU_XPBD_Cache MUST sit BEFORE Solidify & Subsurf
        mod_names = [m.name for m in skirt.modifiers]
        print(f"  Modifier stack order: {mod_names}")
        assert_true(
            mod_names.index(CACHE_MODIFIER_NAME) < mod_names.index("SolidifyFabric") < mod_names.index("SmoothSubsurf"),
            f"Incorrect modifier order: {mod_names}",
        )

        # Evaluate full stack (Cache + Solidify + Subsurf) at frame 24
        scene.frame_set(24)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev_full = skirt.evaluated_get(depsgraph).to_mesh()
        full_vcount = len(ev_full.vertices)
        full_coords = np.empty(full_vcount * 3, dtype=np.float32)
        ev_full.vertices.foreach_get("co", full_coords)
        skirt.evaluated_get(depsgraph).to_mesh_clear()
        assert_true(full_vcount > len(skirt_me.vertices) * 4, f"Expected Solidify+Subsurf amplification, got {full_vcount}")
        assert_true(np.all(np.isfinite(full_coords)), "NaN/Inf in full stack evaluated mesh!")

        # Check collider non-penetration on the cloth surface itself (temporarily muting Solidify+Subsurf)
        mod_solid.show_viewport = False
        mod_sub.show_viewport = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev_cloth = skirt.evaluated_get(depsgraph).to_mesh()
        cloth_coords = np.empty(len(ev_cloth.vertices) * 3, dtype=np.float32)
        ev_cloth.vertices.foreach_get("co", cloth_coords)
        cloth_coords = cloth_coords.reshape((-1, 3))
        skirt.evaluated_get(depsgraph).to_mesh_clear()
        mod_solid.show_viewport = True
        mod_sub.show_viewport = True

        sphere_center = np.array(collider.evaluated_get(depsgraph).matrix_world.translation, dtype=np.float32)
        dists = np.linalg.norm(cloth_coords - sphere_center[None, :], axis=1)
        min_dist = float(np.min(dists))
        max_y_push = float(np.max(cloth_coords[:, 1]))
        print(
            f"  Frame 24 collider radius={sphere_radius:.3f}m | Min vertex dist to sphere center={min_dist:.4f}m | "
            f"Skirt pushed forward to Y={max_y_push:.3f}m | Solve={cfg.stat_last_ms:.2f} ms/frame"
        )
        assert_true(
            min_dist >= sphere_radius - 0.004,
            f"Cloth penetrated animated sphere collider! min_dist={min_dist:.4f} < {sphere_radius - 0.004:.4f}",
        )
        assert_true(max_y_push > 0.45, f"Skirt did not respond to forward moving collider: max_y={max_y_push:.3f}")

        # Test Save Drape as Shape Key & Free Bake
        res_sk = bpy.ops.gpuxpbd.save_drape_shapekey()
        assert_true(res_sk == {"FINISHED"}, f"save_drape_shapekey failed: {res_sk}")
        assert_true("GPU_Drape_F24" in skirt.data.shape_keys.key_blocks, "GPU_Drape_F24 shape key missing")

        res_free = bpy.ops.gpuxpbd.free_bake()
        assert_true(res_free == {"FINISHED"}, f"free_bake failed: {res_free}")
        assert_true(CACHE_MODIFIER_NAME not in skirt.modifiers, "Cache modifier still present after free_bake")
        assert_true(not pc2_file.exists(), "PC2 file was not deleted by free_bake")

    print("  [PASS] Animated collider BVH, .pc2 bake, modifier stack, shape-key capture & cleanup verified.")


def _create_open_coarse_character_mesh(name: str, split_uv_seams: bool = True) -> tuple[bpy.types.Mesh, dict[str, list[int]]]:
    """
    Create a realistic coarse character collision body with:
      - Hands cut off at wrists (open wrist holes), open neck hole, open ankle holes.
      - Coarse limb tessellation (7-12 sides) & optional split UV-seam duplicate vertices.
    Returns (Mesh, bone_vertex_groups_dict).
    """
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    groups: dict[str, list[int]] = {"Pelvis": [], "Thigh.L": [], "Thigh.R": []}

    def add_open_limb(p0, p1, r0, r1, rings, segs, group_name: str):
        p0a = np.asarray(p0, dtype=np.float64)
        p1a = np.asarray(p1, dtype=np.float64)
        axis = p1a - p0a
        axis /= np.linalg.norm(axis)
        up = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        u = np.cross(up, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        v /= np.linalg.norm(v)

        base = len(verts)
        cols = segs + 1 if split_uv_seams else segs
        for ri in range(rings):
            t = ri / float(rings - 1)
            c = p0a * (1.0 - t) + p1a * t
            rad = r0 * (1.0 - t) + r1 * t
            for s in range(cols):
                ang = 2.0 * math.pi * (s % segs) / float(segs)
                pt = c + rad * (math.cos(ang) * u + math.sin(ang) * v)
                idx = len(verts)
                verts.append((float(pt[0]), float(pt[1]), float(pt[2])))
                groups[group_name].append(idx)

        for ri in range(rings - 1):
            for s in range(segs):
                sn = s + 1 if split_uv_seams else (s + 1) % segs
                i0 = base + ri * cols + s
                i1 = base + ri * cols + sn
                i2 = base + (ri + 1) * cols + s
                i3 = base + (ri + 1) * cols + sn
                pa, pb, pc = np.array(verts[i0]), np.array(verts[i1]), np.array(verts[i3])
                fn = np.cross(pb - pa, pc - pa)
                mid_c = p0a * (1.0 - (ri + 0.5) / (rings - 1)) + p1a * ((ri + 0.5) / (rings - 1))
                if np.dot(fn, pa - mid_c) >= 0.0:
                    tris.append((i0, i1, i3))
                    tris.append((i0, i3, i2))
                else:
                    tris.append((i0, i3, i1))
                    tris.append((i0, i2, i3))

    # Coarse torso (10 sides, open neck & open bottom)
    add_open_limb([0.0, 0.0, 0.82], [0.0, 0.0, 1.40], 0.140, 0.125, rings=5, segs=10, group_name="Pelvis")
    # Arms with HANDS CUT OFF at +-0.50 (open wrist holes!)
    add_open_limb([0.15, 0.0, 1.32], [0.50, 0.0, 1.25], 0.052, 0.038, rings=4, segs=7, group_name="Pelvis")
    add_open_limb([-0.15, 0.0, 1.32], [-0.50, 0.0, 1.25], 0.052, 0.038, rings=4, segs=7, group_name="Pelvis")
    # Left & Right coarse legs (8 sides, open ankles)
    add_open_limb([0.095, 0.0, 0.86], [0.095, 0.0, 0.12], 0.085, 0.050, rings=6, segs=8, group_name="Thigh.L")
    add_open_limb([-0.095, 0.0, 0.86], [-0.095, 0.0, 0.12], 0.085, 0.050, rings=6, segs=8, group_name="Thigh.R")

    # Return upper-thigh/knee indices (rest z >= 0.44, covered by knee-length skirt) separately for poke-through check
    groups["Thigh.L_Covered"] = [i for i in groups["Thigh.L"] if verts[i][2] >= 0.44]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], tris)
    me.update()
    return me, groups


def test_stationary_open_coarse_body_zero_jitter() -> None:
    print("\n=== [4/6] Testing Stationary Open-Wrist Coarse Body: Topology Warning & Complete Stillness ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 30
    scene.render.fps = 30

    body_me, _ = _create_open_coarse_character_mesh("OpenCoarseBodyMesh", split_uv_seams=True)
    body_ob = bpy.data.objects.new("OpenCoarseBody", body_me)
    scene.collection.objects.link(body_ob)
    body_ob.gpuxpbd.role = "COLLIDER"

    # Build 2,928-vertex robe/dress with sleeves extending PAST the cut-off open wrists (+-0.58 > +-0.50)
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    pin_ids: list[int] = []

    rad_seg, z_rings = 48, 42
    for rz in range(z_rings):
        t = rz / float(z_rings - 1)
        z = 1.22 * (1.0 - t) + 0.34 * t
        rad = 0.180 + 0.09 * t  # > 3.2 cm outside torso & legs everywhere (zero arm-shaft intersection)
        for c in range(rad_seg):
            ang = 2.0 * math.pi * c / rad_seg
            idx = len(verts)
            verts.append((rad * math.cos(ang), rad * math.sin(ang), z))
            if rz == 0:
                pin_ids.append(idx)
    for rz in range(z_rings - 1):
        for c in range(rad_seg):
            cn = (c + 1) % rad_seg
            i0, i1 = rz * rad_seg + c, rz * rad_seg + cn
            i2, i3 = (rz + 1) * rad_seg + c, (rz + 1) * rad_seg + cn
            tris.append((i0, i1, i3))
            tris.append((i0, i3, i2))

    for sign in (1.0, -1.0):
        s_base = len(verts)
        s_rad, s_len = 24, 19
        for xi in range(s_len):
            t = xi / float(s_len - 1)
            x = sign * (0.18 + t * 0.40)  # Extends to +-0.58 past open wrist at +-0.50!
            zc = 1.32 - t * 0.08
            rad = 0.085  # > 3.3 cm outside 0.052..0.038 arm!
            for c in range(s_rad):
                ang = 2.0 * math.pi * c / s_rad
                idx = len(verts)
                verts.append((x, rad * math.cos(ang), zc + rad * math.sin(ang)))
                # Pin upper shoulder seam (sin(ang) >= -0.2) so underarm seam can drape naturally!
                if xi == 0 and math.sin(ang) >= -0.2:
                    pin_ids.append(idx)
        for xi in range(s_len - 1):
            for c in range(s_rad):
                cn = (c + 1) % s_rad
                i0, i1 = s_base + xi * s_rad + c, s_base + xi * s_rad + cn
                i2, i3 = s_base + (xi + 1) * s_rad + c, s_base + (xi + 1) * s_rad + cn
                tris.append((i0, i1, i3))
                tris.append((i0, i3, i2))

    robe_me = bpy.data.meshes.new("RobeDressMesh")
    robe_me.from_pydata(verts, [], tris)
    robe_me.update()
    robe_ob = bpy.data.objects.new("RobeDress", robe_me)
    scene.collection.objects.link(robe_ob)
    bpy.context.view_layer.objects.active = robe_ob
    robe_ob.select_set(True)

    vg = robe_ob.vertex_groups.new(name="Pin")
    vg.add(pin_ids, 1.0, "REPLACE")

    cfg = robe_ob.gpuxpbd
    cfg.role = "CLOTH"
    cfg.fabric_preset = "COTTON"
    cfg.pin_group = "Pin"
    cfg.collider_object = body_ob
    cfg.collision_margin = 0.008
    cfg.pre_roll_frames = 75
    cfg.substeps = 16
    cfg.constraint_iters = 4

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.custom_cache_path = str(Path(tmpdir) / "robe_stationary.pc2")
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"Stationary robe bake failed: {res}")

        print(f"  Collider diagnostic: {cfg.stat_collider_summary}")
        print(f"  Stability self-check: {cfg.stat_stability_summary} | Solve={cfg.stat_last_ms:.2f} ms/frame")

        assert_true(cfg.stat_collider_warning, "Expected open-boundary/coarse collider warning to be detected!")
        assert_true("open rim" in cfg.stat_collider_summary, f"Expected open rim note, got: {cfg.stat_collider_summary}")
        assert_true(cfg.stat_stability_passed, f"Stationary bake failed stability check: {cfg.stat_stability_summary}")
        assert_true(cfg.stat_jitter_verts == 0, f"Expected 0 jittering vertices on stationary body, got {cfg.stat_jitter_verts}")
        assert_true(cfg.stat_max_stretch < 1.30, f"Excessive edge stretch on stationary body: {cfg.stat_max_stretch:.3f}x")

        # Verify tail stillness (< 0.5 mm frame-to-frame across last 10 frames)
        tail_coords = []
        for f in range(21, 31):
            scene.frame_set(f)
            deps = bpy.context.evaluated_depsgraph_get()
            ev = robe_ob.evaluated_get(deps).to_mesh()
            arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
            ev.vertices.foreach_get("co", arr)
            robe_ob.evaluated_get(deps).to_mesh_clear()
            tail_coords.append(arr.reshape((-1, 3)))
        tail_np = np.stack(tail_coords, axis=0)
        max_tail_delta_mm = float(np.max(np.linalg.norm(tail_np[1:] - tail_np[:-1], axis=-1)) * 1000.0)
        print(f"  Stationary tail max frame-to-frame delta (F21..F30): {max_tail_delta_mm:.3f} mm")
        assert_true(max_tail_delta_mm < 0.8, f"Stationary cloth did not settle! max_tail_delta={max_tail_delta_mm:.3f} mm")

        bpy.ops.gpuxpbd.free_bake()
    print("  [PASS] Open-wrist coarse collider warning & stationary zero-jitter stillness verified.")


def test_animated_character_leg_raise_and_turn() -> None:
    print("\n=== [5/6] Testing Rigged Character Animation (60° Leg Raise + 90° Turn) & Stability Self-Check ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 48
    scene.render.fps = 30

    # 1. Build Rigged Armature (Pelvis root + Thigh.L + Thigh.R)
    arm_data = bpy.data.armatures.new("CharRigData")
    arm_ob = bpy.data.objects.new("CharRig", arm_data)
    scene.collection.objects.link(arm_ob)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    b_pelvis = eb.new("Pelvis")
    b_pelvis.head = (0.0, 0.0, 0.86)
    b_pelvis.tail = (0.0, 0.0, 1.25)

    b_thigh_l = eb.new("Thigh.L")
    b_thigh_l.head = (0.095, 0.0, 0.86)
    b_thigh_l.tail = (0.095, 0.0, 0.15)
    b_thigh_l.parent = b_pelvis

    b_thigh_r = eb.new("Thigh.R")
    b_thigh_r.head = (-0.095, 0.0, 0.86)
    b_thigh_r.tail = (-0.095, 0.0, 0.15)
    b_thigh_r.parent = b_pelvis
    bpy.ops.object.mode_set(mode="OBJECT")

    # Keyframe 60-degree forward leg raise on Thigh.L + 90-degree torso/pelvis turn around Z!
    pb_pelvis = arm_ob.pose.bones["Pelvis"]
    pb_thigh_l = arm_ob.pose.bones["Thigh.L"]
    pb_pelvis.rotation_mode = "XYZ"
    pb_thigh_l.rotation_mode = "XYZ"

    # Note: Thigh.L rest axis points -Z; rotating around global/local X raises leg forward (+Y)
    pb_pelvis.rotation_euler = (0.0, 0.0, 0.0)
    pb_thigh_l.rotation_euler = (0.0, 0.0, 0.0)
    pb_pelvis.keyframe_insert(data_path="rotation_euler", frame=1)
    pb_thigh_l.keyframe_insert(data_path="rotation_euler", frame=1)

    # Check sign of X rotation so leg raises forward (+Y) and return at end
    pb_thigh_l.rotation_euler = (math.radians(-60.0), 0.0, 0.0)
    pb_pelvis.rotation_euler = (0.0, 0.0, math.radians(45.0))
    pb_thigh_l.keyframe_insert(data_path="rotation_euler", frame=24)
    pb_pelvis.keyframe_insert(data_path="rotation_euler", frame=24)

    pb_thigh_l.rotation_euler = (math.radians(-35.0), 0.0, 0.0)
    pb_pelvis.rotation_euler = (0.0, 0.0, math.radians(90.0))
    pb_thigh_l.keyframe_insert(data_path="rotation_euler", frame=48)
    pb_pelvis.keyframe_insert(data_path="rotation_euler", frame=48)

    # 2. Attach Open-Boundary Coarse Character Body to Armature
    body_me, vgroups = _create_open_coarse_character_mesh("AnimCharBodyMesh", split_uv_seams=True)
    body_ob = bpy.data.objects.new("AnimCharBody", body_me)
    scene.collection.objects.link(body_ob)
    for gname, idxs in vgroups.items():
        vg_b = body_ob.vertex_groups.new(name=gname)
        vg_b.add(idxs, 1.0, "REPLACE")
    mod_b_arm = body_ob.modifiers.new("Armature", "ARMATURE")
    mod_b_arm.object = arm_ob
    body_ob.gpuxpbd.role = "COLLIDER"

    # 3. Create 2,944-vertex A-Line Skirtinned to Pelvis waist (starts >= 3.5 cm outside body)
    rad_seg, z_rings = 64, 46
    z_top, z_bot = 1.04, 0.36
    s_verts: list[tuple[float, float, float]] = []
    s_tris: list[tuple[int, int, int]] = []
    waist_pins: list[int] = []
    for rz in range(z_rings):
        t = rz / float(z_rings - 1)
        z = z_top * (1.0 - t) + z_bot * t
        rx = 0.175 + 0.185 * t
        ry = 0.165 + 0.185 * t
        for c in range(rad_seg):
            ang = 2.0 * math.pi * c / rad_seg
            idx = len(s_verts)
            s_verts.append((rx * math.cos(ang), ry * math.sin(ang), z))
            if rz <= 1:
                waist_pins.append(idx)
    for rz in range(z_rings - 1):
        for c in range(rad_seg):
            cn = (c + 1) % rad_seg
            i0, i1 = rz * rad_seg + c, rz * rad_seg + cn
            i2, i3 = (rz + 1) * rad_seg + c, (rz + 1) * rad_seg + cn
            s_tris.append((i0, i1, i3))
            s_tris.append((i0, i3, i2))

    skirt_me = bpy.data.meshes.new("CharSkirt2944Mesh")
    skirt_me.from_pydata(s_verts, [], s_tris)
    skirt_me.update()
    skirt_ob = bpy.data.objects.new("CharSkirt2944", skirt_me)
    scene.collection.objects.link(skirt_ob)
    bpy.context.view_layer.objects.active = skirt_ob
    skirt_ob.select_set(True)

    vg_pelvis = skirt_ob.vertex_groups.new(name="Pelvis")
    vg_pelvis.add(list(range(len(s_verts))), 1.0, "REPLACE")
    vg_pin = skirt_ob.vertex_groups.new(name="WaistPin")
    vg_pin.add(waist_pins, 1.0, "REPLACE")

    mod_s_arm = skirt_ob.modifiers.new("Armature", "ARMATURE")
    mod_s_arm.object = arm_ob

    cfg = skirt_ob.gpuxpbd
    cfg.role = "CLOTH"
    cfg.fabric_preset = "PLEATED_UNIFORM"
    cfg.pin_group = "WaistPin"
    cfg.collider_object = body_ob
    cfg.collision_margin = 0.006
    cfg.pre_roll_frames = 15
    cfg.substeps = 16
    cfg.constraint_iters = 4
    cfg.stretch_warn_limit = 1.40

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.custom_cache_path = str(Path(tmpdir) / "char_leg_turn.pc2")
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"Animated character bake failed: {res}")

        print(
            f"  [Rigged LegRaise+Turn] {cfg.stat_stability_summary} | "
            f"Solve={cfg.stat_last_ms:.2f} ms/frame"
        )
        assert_true(cfg.stat_stability_passed, f"Stability self-check failed: {cfg.stat_stability_summary}")
        assert_true(cfg.stat_max_stretch < 1.35, f"Edge stretch exceeded 1.35x: {cfg.stat_max_stretch:.3f}x")
        assert_true(cfg.stat_jitter_verts <= 10, f"Too many jittering vertices: {cfg.stat_jitter_verts}")

        # Verify zero leg poke-through across all 48 frames (cloth never pushed to inside/back of raised thigh!)
        for f_chk in (12, 24, 36, 48):
            scene.frame_set(f_chk)
            deps = bpy.context.evaluated_depsgraph_get()

            ev_s = skirt_ob.evaluated_get(deps).to_mesh()
            sc_local = np.empty(len(ev_s.vertices) * 3, dtype=np.float32)
            ev_s.vertices.foreach_get("co", sc_local)
            skirt_ob.evaluated_get(deps).to_mesh_clear()
            mw_s = np.asarray(skirt_ob.evaluated_get(deps).matrix_world, dtype=np.float32)
            sc_world = sc_local.reshape((-1, 3)) @ mw_s[:3, :3].T + mw_s[:3, 3]

            ev_b = body_ob.evaluated_get(deps).to_mesh()
            bc_local = np.empty(len(ev_b.vertices) * 3, dtype=np.float32)
            ev_b.vertices.foreach_get("co", bc_local)
            body_ob.evaluated_get(deps).to_mesh_clear()
            mw_b = np.asarray(body_ob.evaluated_get(deps).matrix_world, dtype=np.float32)
            bc_world = bc_local.reshape((-1, 3)) @ mw_b[:3, :3].T + mw_b[:3, 3]

            # Check covered thigh & knee (rest z >= 0.44): skirt must drape OUTSIDE raised knee with zero poke-through!
            covered_thigh_pts = bc_world[vgroups["Thigh.L_Covered"]]
            max_knee_r = float(np.max(np.linalg.norm(covered_thigh_pts[:, :2], axis=1)))
            max_skirt_r = float(np.max(np.linalg.norm(sc_world[:, :2], axis=1)))
            if f_chk == 24:
                print(f"  Frame 24 raised knee XY reach={max_knee_r:.3f}m | Skirt outer XY reach={max_skirt_r:.3f}m")
            assert_true(
                max_skirt_r > max_knee_r + 0.02,
                f"Knee poked outside skirt at frame {f_chk}! knee_r={max_knee_r:.3f} vs skirt_r={max_skirt_r:.3f}",
            )

        # Verify animated character bake WITH self-collision enabled also stays jitter-free & low-stretch (v1.2 regression)
        bpy.ops.gpuxpbd.free_bake()
        cfg.enable_self_collision = True
        cfg.cloth_thickness = 0.004
        cfg.custom_cache_path = str(Path(tmpdir) / "char_leg_turn_sc.pc2")
        res_sc = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res_sc == {"FINISHED"}, f"Animated character + self-collision bake failed: {res_sc}")
        print(
            f"  [Rigged LegRaise+Turn + SelfCollision] {cfg.stat_stability_summary} | "
            f"Solve={cfg.stat_last_ms:.2f} ms/frame"
        )
        assert_true(cfg.stat_stability_passed, f"Self-collision stability self-check failed: {cfg.stat_stability_summary}")
        assert_true(cfg.stat_max_stretch < 1.35, f"Self-collision stretch exceeded 1.35x: {cfg.stat_max_stretch:.3f}x")
        assert_true(cfg.stat_jitter_verts <= 5, f"Self-collision jittering vertices too high: {cfg.stat_jitter_verts}")

        # Also verify self-check alert triggers when threshold is set ultra-tight (1.005x)
        bpy.ops.gpuxpbd.free_bake()
        cfg.enable_self_collision = False
        cfg.stretch_warn_limit = 1.005
        cfg.pre_roll_frames = 2
        scene.frame_end = 8
        bpy.ops.gpuxpbd.bake_cache()
        assert_true(not cfg.stat_stability_passed, "Expected ultra-tight 1.005x stretch threshold to trigger warning!")
        bpy.ops.gpuxpbd.free_bake()

    print("  [PASS] Rigged character leg raise + 90° turn, zero poke-through & stability alert verified.")


def test_rtx4090_benchmarks() -> None:
    print("\n=== [6/6] Running RTX 4090 GPU Performance Benchmarks ===")
    clear_scene()
    res = bpy.ops.gpuxpbd.benchmark_gpu()
    assert_true(res == {"FINISHED"}, f"benchmark_gpu operator failed: {res}")
    print(f"  [10k Benchmark Operator] {bpy.context.scene.gpuxpbd.gpu_summary}")

    # Heavy production benchmark: 40,401 vertices (201x201, 80,000 tris) + 4,096-tri body collider BVH + self-collision + wind
    n = 201
    xs, ys = np.meshgrid(np.linspace(-0.6, 0.6, n), np.linspace(-0.6, 0.6, n))
    zs = np.ones_like(xs) * 0.95
    verts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=-1).astype(np.float32)

    r_idx = np.arange(n - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(n - 1, dtype=np.int32)[None, :]
    i0 = r_idx * n + c_idx
    i1 = i0 + 1
    i2 = i0 + n
    i3 = i2 + 1
    t1 = np.stack([i0, i1, i3], axis=-1).reshape((-1, 3))
    t2 = np.stack([i0, i3, i2], axis=-1).reshape((-1, 3))
    tris = np.ascontiguousarray(np.vstack([t1, t2]), dtype=np.int32)

    pins = np.zeros(n * n, dtype=np.float32)
    pins[:n] = 1.0

    # Build a 64x32 UV sphere collider (4,096 tris) underneath the 40k sheet
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=33, radius=0.35, location=(0.0, 0.0, 0.55))
    sph = bpy.context.active_object
    sph_me = sph.data
    sph_me.calc_loop_triangles()
    cv = np.empty(len(sph_me.vertices) * 3, dtype=np.float32)
    sph_me.vertices.foreach_get("co", cv)
    cv = cv.reshape((-1, 3)) + np.array([0.0, 0.0, 0.55], dtype=np.float32)
    ct = np.empty(len(sph_me.loop_triangles) * 3, dtype=np.int32)
    sph_me.loop_triangles.foreach_get("vertices", ct)
    ct = ct.reshape((-1, 3))

    with GpuClothSolver(
        verts, tris, pin_weights=pins, fabric_density=0.20, weld_tolerance=0.0, collider_verts=cv, collider_tris=ct
    ) as solver:
        st0 = solver.get_stats()
        if solver.active_backend == "CUDA":
            assert_true(st0.using_native_cubin in (0, 1), f"Unexpected CUDA kernel tag: {st0.using_native_cubin}")
        elif solver.active_backend == "VULKAN":
            assert_true(st0.using_native_cubin == 2, f"Expected SPIR-V shader tag (2), got {st0.using_native_cubin}")
        elif solver.active_backend == "METAL":
            assert_true(st0.using_native_cubin == 3, f"Expected Metal MSL shader tag (3), got {st0.using_native_cubin}")

        for mode_label, substeps, iters, sc_stride in [
            ("Interactive Viewport Profile (8 substeps x 2 GS)", 8, 2, 2),
            ("High-Quality Bake Profile (16 substeps x 3 GS)", 16, 3, 1),
        ]:
            solver.reset(verts, cv)
            p = GpuXpbdParams()
            p.substeps = substeps
            p.constraint_iters = iters
            p.frame_dt = 1.0 / 60.0
            p.stretch_compliance = 2e-6
            p.bend_compliance = 0.02
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.enable_tether = 1
            p.tether_max_scale = 1.05
            p.tether_stiffness = 0.85
            p.gravity[:] = (0.0, 0.0, -9.81)
            p.damping = 1.2
            p.max_speed = 25.0
            p.enable_wind = 1
            p.wind_vel[:] = (2.0, 0.5, 0.0)
            p.air_drag = 0.45
            p.air_lift = 0.10
            p.enable_self_collision = 1
            p.self_collision_interval = sc_stride
            p.cloth_thickness = 0.0025
            p.self_friction = 0.25
            p.enable_body_collision = 1
            p.collision_margin = 0.004
            p.body_friction = 0.35
            solver.set_params(p)

            # Warmup 4 frames
            for f in range(4):
                anim_cv = cv + np.array([0.0, 0.005 * f, 0.0], dtype=np.float32)
                solver.step_frame(verts, anim_cv)

            times = []
            out = None
            for f in range(20):
                anim_cv = cv + np.array([0.0, 0.02 + 0.005 * f, 0.0], dtype=np.float32)
                out = solver.step_frame(verts, anim_cv)
                times.append(solver.get_stats().last_step_ms)

            assert_true(out is not None and np.all(np.isfinite(out)), "NaN/Inf in 40k benchmark output!")
            avg_ms = float(np.mean(times))
            fps_eq = 1000.0 / max(0.01, avg_ms)
            st = solver.get_stats()
            print(
                f"  [40,401 Verts / 80,000 Tris / {st.num_stretch_constraints + st.num_bend_constraints:,} Constraints "
                f"+ 4k Collider BVH + Self-Hash] {mode_label}: {avg_ms:.2f} ms/frame ({fps_eq:.1f} FPS)"
            )


def test_wide_sleeve_unparented_turntable_and_pt_tri_sc() -> None:
    print("\n=== [7/7] Testing Unparented Wide-Sleeve Top on 360° Object-Turntable Armature + Point-Tri Self-Collision ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 48
    scene.render.fps = 30

    # 1. Create Armature with Object-level 360° turntable rotation (sim_scene.blend regression)
    arm_data = bpy.data.armatures.new("TurntableRigData")
    arm_ob = bpy.data.objects.new("TurntableRig", arm_data)
    scene.collection.objects.link(arm_ob)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="EDIT")
    b_chest = arm_data.edit_bones.new("Chest")
    b_chest.head = (0.0, 0.0, 1.00)
    b_chest.tail = (0.0, 0.0, 1.30)
    bpy.ops.object.mode_set(mode="OBJECT")

    arm_ob.rotation_mode = "XYZ"
    arm_ob.rotation_euler = (0.0, 0.0, 0.0)
    arm_ob.keyframe_insert(data_path="rotation_euler", frame=1)
    arm_ob.rotation_euler = (0.0, 0.0, 2.0 * math.pi)
    arm_ob.keyframe_insert(data_path="rotation_euler", frame=40)
    arm_ob.rotation_euler = (0.0, 0.0, 2.0 * math.pi)
    arm_ob.keyframe_insert(data_path="rotation_euler", frame=48)

    # 2. Build open-wrist body collider PARENTED to Armature (torso + horizontal arms X in [-0.52, +0.52])
    body_me, _ = _create_open_coarse_character_mesh("TurntableBodyMesh", split_uv_seams=False)
    body_ob = bpy.data.objects.new("TurntableBody", body_me)
    scene.collection.objects.link(body_ob)
    body_ob.parent = arm_ob
    vg_b = body_ob.vertex_groups.new(name="Chest")
    vg_b.add(list(range(len(body_me.vertices))), 1.0, "REPLACE")
    mod_b = body_ob.modifiers.new("Armature", "ARMATURE")
    mod_b.object = arm_ob
    body_ob.gpuxpbd.role = "COLLIDER"

    # 3. Build UNPARENTED wide-sleeve top (`top_ob.parent is None`, only Armature modifier!)
    #    Tubular wide sleeves wrapping arms along X in [-0.55, +0.55], pinned only on central collar/shoulders |X| <= 0.14
    x_cols, rad_seg = 36, 24
    t_verts: list[tuple[float, float, float]] = []
    t_tris: list[tuple[int, int, int]] = []
    collar_pins: list[int] = []
    for ix in range(x_cols):
        u = ix / float(x_cols - 1)
        x = -0.55 + 1.10 * u
        ax = abs(x)
        # Wide Hanfu sleeve drops down as |x| approaches cuff
        drop = 0.22 * max(0.0, (ax - 0.15) / 0.40)
        ry = 0.14 if ax < 0.16 else (0.08 + 0.04 * (ax / 0.55))
        rz_top = 1.24 if ax < 0.16 else 1.21
        rz_bot = (1.02 if ax < 0.16 else 1.09) - drop
        zc = 0.5 * (rz_top + rz_bot)
        rz = 0.5 * (rz_top - rz_bot)
        for ir in range(rad_seg):
            ang = 2.0 * math.pi * ir / rad_seg
            idx = len(t_verts)
            t_verts.append((x, ry * math.cos(ang), zc + rz * math.sin(ang)))
            if ax <= 0.14:
                collar_pins.append(idx)

    for ix in range(x_cols - 1):
        for ir in range(rad_seg):
            irn = (ir + 1) % rad_seg
            i0, i1 = ix * rad_seg + ir, ix * rad_seg + irn
            i2, i3 = (ix + 1) * rad_seg + ir, (ix + 1) * rad_seg + irn
            t_tris.append((i0, i1, i3))
            t_tris.append((i0, i3, i2))

    top_me = bpy.data.meshes.new("WideSleeveTopMesh")
    top_me.from_pydata(t_verts, [], t_tris)
    top_me.update()
    top_ob = bpy.data.objects.new("WideSleeveTop", top_me)
    scene.collection.objects.link(top_ob)
    bpy.context.view_layer.objects.active = top_ob
    top_ob.select_set(True)
    # Intentionally leave top_ob.parent = None!
    assert_true(top_ob.parent is None, "Expected unparented WideSleeveTop")

    vg_chest = top_ob.vertex_groups.new(name="Chest")
    vg_chest.add(list(range(len(t_verts))), 1.0, "REPLACE")
    vg_pin = top_ob.vertex_groups.new(name="Pin")
    vg_pin.add(collar_pins, 1.0, "REPLACE")
    mod_t = top_ob.modifiers.new("Armature", "ARMATURE")
    mod_t.object = arm_ob

    cfg = top_ob.gpuxpbd
    cfg.role = "CLOTH"
    cfg.pin_group = "Pin"
    cfg.collider_object = body_ob
    cfg.collision_margin = 0.008
    cfg.cloth_thickness = 0.004
    cfg.enable_self_collision = True
    cfg.substeps = 16
    cfg.constraint_iters = 3

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.custom_cache_path = str(Path(tmpdir) / "wide_sleeve_turn.pc2")
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"Wide-sleeve turntable bake failed: {res}")
        assert_true(top_ob.parent is None, "top_ob.parent must remain None after non-destructive bake")
        assert_true(
            "Auto-synced unparented Armature" in cfg.stat_collider_summary,
            f"Expected auto-sync Armature note, got: {cfg.stat_collider_summary}",
        )

        # At Frame 20 (~180° rotation!), sleeve cuffs must have rotated to opposite X with the arms!
        scene.frame_set(20)
        deps = bpy.context.evaluated_depsgraph_get()
        ev_t = top_ob.evaluated_get(deps).to_mesh()
        tc = np.empty(len(ev_t.vertices) * 3, dtype=np.float32)
        ev_t.vertices.foreach_get("co", tc)
        top_ob.evaluated_get(deps).to_mesh_clear()
        tc = tc.reshape((-1, 3))
        # Right cuff (ix == x_cols - 1, started at X = +0.55) should now be near X < -0.25 at ~180° spin!
        right_cuff_mean_x = float(tc[(x_cols - 1) * rad_seg :, 0].mean())
        print(
            f"  [Unparented 360° Turntable] F20 (~180°) right-cuff world X={right_cuff_mean_x:.3f}m | "
            f"{cfg.stat_stability_summary} | {cfg.stat_collider_summary}"
        )
        assert_true(
            right_cuff_mean_x < -0.25,
            f"Right wide-sleeve cuff failed to rotate 180° with Armature! mean_x={right_cuff_mean_x:.3f}",
        )
        bpy.ops.gpuxpbd.free_bake()

    print("  [PASS] Unparented wide-sleeve 360° turntable auto-sync & point-triangle self-collision verified.")


def test_multi_garment_coupled_cosim() -> None:
    print("\n=== [8/8] Testing Coupled Multi-Garment Co-Simulation (Tucked Top + Outer Skirt, Zero Overlap) ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 30

    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    # 1. Body cylinder obstacle
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.145, depth=0.90, location=(0.0, 0.0, 0.90))
    body_ob = bpy.context.active_object
    body_ob.name = "BodyCyl"
    body_ob.gpuxpbd.role = "COLLIDER"

    def build_tube(name: str, z_top: float, z_bot: float, r_top: float, r_bot: float, segs: int, rings: int):
        vs = []
        ts = []
        pins = []
        for rz in range(rings):
            t = rz / float(rings - 1)
            z = z_top * (1.0 - t) + z_bot * t
            r = r_top * (1.0 - t) + r_bot * t
            for c in range(segs):
                ang = 2.0 * math.pi * c / segs
                idx = len(vs)
                vs.append((r * math.cos(ang), r * math.sin(ang), z))
                if rz <= 1:
                    pins.append(idx)
        for rz in range(rings - 1):
            for c in range(segs):
                cn = (c + 1) % segs
                i0, i1 = rz * segs + c, rz * segs + cn
                i2, i3 = (rz + 1) * segs + c, (rz + 1) * segs + cn
                ts.append((i0, i1, i3))
                ts.append((i0, i3, i2))
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(vs, [], ts)
        me.update()
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        vg = ob.vertex_groups.new(name="Pin")
        vg.add(pins, 1.0, "REPLACE")
        return ob, ts

    # 2. Inner tunic starts strictly inside outer skirt (r=0.155..0.170 vs r=0.184..0.192),
    #    then swells (shrink_factor=1.18 -> r~0.201) against outer skirt!
    top_ob, top_tris = build_tube("InnerTunic", 1.16, 0.68, 0.155, 0.170, segs=36, rings=18)
    skirt_ob, skirt_tris = build_tube("OuterSkirt", 1.04, 0.50, 0.184, 0.192, segs=40, rings=20)

    def eval_overlaps() -> int:
        scene.frame_set(24)
        deps = bpy.context.evaluated_depsgraph_get()
        coords = []
        for ob in (top_ob, skirt_ob):
            ev = ob.evaluated_get(deps).to_mesh()
            arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
            ev.vertices.foreach_get("co", arr)
            ob.evaluated_get(deps).to_mesh_clear()
            coords.append(arr.reshape((-1, 3)))
        bvh_t = BVHTree.FromPolygons([Vector(p) for p in coords[0]], top_tris)
        bvh_s = BVHTree.FromPolygons([Vector(p) for p in coords[1]], skirt_tris)
        return len(bvh_t.overlap(bvh_s))

    with tempfile.TemporaryDirectory() as tmpdir:
        for key, ob in (("top", top_ob), ("skirt", skirt_ob)):
            cfg = ob.gpuxpbd
            cfg.role = "CLOTH"
            cfg.pin_group = "Pin"
            cfg.collider_object = body_ob
            cfg.enable_self_collision = True
            cfg.custom_cache_path = str(Path(tmpdir) / f"cosim_{key}.pc2")
        top_ob.gpuxpbd.shrink_factor = 1.18

        # First verify uncoupled (collide_other_garments = False) DOES interpenetrate heavily
        top_ob.gpuxpbd.collide_other_garments = False
        skirt_ob.gpuxpbd.collide_other_garments = False
        for ob in (top_ob, skirt_ob):
            bpy.ops.object.select_all(action="DESELECT")
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.gpuxpbd.bake_cache()
        overlaps_off = eval_overlaps()
        assert_true(overlaps_off > 50, f"Expected uncoupled garments to overlap, got {overlaps_off}")

        # Now enable collide_other_garments = True and bake once on OuterSkirt -> co-simulates BOTH with 0 overlaps!
        top_ob.gpuxpbd.collide_other_garments = True
        skirt_ob.gpuxpbd.collide_other_garments = True
        bpy.ops.object.select_all(action="DESELECT")
        skirt_ob.select_set(True)
        bpy.context.view_layer.objects.active = skirt_ob
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"Multi-garment co-sim bake failed: {res}")
        assert_true(CACHE_MODIFIER_NAME in top_ob.modifiers, "Co-sim did not attach cache modifier to InnerTunic!")
        assert_true(CACHE_MODIFIER_NAME in skirt_ob.modifiers, "Co-sim did not attach cache modifier to OuterSkirt!")
        assert_true(
            "Co-simulated with InnerTunic" in skirt_ob.gpuxpbd.stat_collider_summary,
            f"Expected Co-simulated summary, got: {skirt_ob.gpuxpbd.stat_collider_summary}",
        )

        overlaps = eval_overlaps()
        print(
            f"  [Coupled 2-Garment Co-Sim] Frame 24 Top-vs-Skirt overlaps: uncoupled={overlaps_off} -> coupled={overlaps} | "
            f"Solve={skirt_ob.gpuxpbd.stat_last_ms:.2f} ms/frame"
        )
        assert_true(overlaps == 0, f"Expected 0 inter-garment triangle overlaps, got {overlaps}")
    print("  [PASS] Coupled multi-garment co-simulation verified with 0 inter-garment overlaps.")


def test_vertex_weight_maps_stiffness_thickness_friction() -> None:
    print("\n=== [9/9] Testing Per-Vertex Weight Groups (Stretch / Bend / Thickness / Friction) ===")

    def eval_coords(ob: bpy.types.Object, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(deps)
        ev = ev_ob.to_mesh()
        arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", arr)
        mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
        ev_ob.to_mesh_clear()
        local_pts = arr.reshape((-1, 3))
        return local_pts @ mw[:3, :3].T + mw[:3, 3]

    def make_dual_strip_mesh(name: str, nx: int, ny: int, horiz: bool):
        vs = []
        ts = []
        pins = []
        right_ids = []
        left_ids = []
        for side, x0 in (("L", -0.25), ("R", 0.08)):
            base = len(vs)
            for iy in range(ny):
                u = iy / float(ny - 1)
                for ix in range(nx):
                    px = x0 + 0.14 * (ix / float(nx - 1))
                    if horiz:
                        pt = (px, 0.24 * u, 0.80)
                        is_pin = iy <= 1
                    else:
                        pt = (px, 0.0, 1.00 - 0.30 * u)
                        is_pin = iy == 0
                    idx = len(vs)
                    vs.append(pt)
                    if is_pin:
                        pins.append(idx)
                    if side == "R":
                        right_ids.append(idx)
                    else:
                        left_ids.append(idx)
            for iy in range(ny - 1):
                for ix in range(nx - 1):
                    i0 = base + iy * nx + ix
                    i1 = i0 + 1
                    i2 = base + (iy + 1) * nx + ix
                    i3 = i2 + 1
                    ts.append((i0, i1, i3))
                    ts.append((i0, i3, i2))
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(vs, [], ts)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        return ob, pins, left_ids, right_ids

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Stretch Stiffness Weight Group
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
        ob_s, pins_s, left_s, right_s = make_dual_strip_mesh("StretchMapCloth", 5, 13, horiz=False)
        ob_s.vertex_groups.new(name="Pin").add(pins_s, 1.0, "REPLACE")
        ob_s.vertex_groups.new(name="StiffStretch").add(right_s, 1.0, "REPLACE")
        cfg = ob_s.gpuxpbd
        cfg.role = "CLOTH"
        cfg.pin_group = "Pin"
        cfg.enable_tether = False
        cfg.enable_self_collision = False
        cfg.enable_body_collision = False
        cfg.fabric_density = 2.50
        cfg.stretch_compliance = 0.25
        cfg.bend_compliance = 2.0
        cfg.stretch_stiffness_group = "StiffStretch"
        cfg.stretch_stiffness_scale = 500.0
        cfg.custom_cache_path = str(Path(tmpdir) / "vmap_stretch.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Stretch map bake failed")
        c_s = eval_coords(ob_s, 24)
        z_soft_min = float(c_s[left_s, 2].min())
        z_stiff_min = float(c_s[right_s, 2].min())
        print(f"  [Stretch Group] F24 bottom Z (rest=0.70m): soft(w=0)={z_soft_min:.4f}m vs stiff(w=1, 500x)={z_stiff_min:.4f}m")
        assert_true(
            z_stiff_min - z_soft_min > 0.04 and (0.70 - z_stiff_min) < 0.005,
            f"Stretch stiffness group had insufficient effect: soft={z_soft_min:.4f}, stiff={z_stiff_min:.4f}",
        )

        # 2. Bend Stiffness Weight Group (90-degree folded collar/pleat ridge: w=0 collapses, w=1 holds crisp fold!)
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
        ob_b, _pb, left_b, right_b = make_dual_strip_mesh("BendMapCloth", 5, 11, horiz=True)
        ridge_pins = []
        for idx, v in enumerate(ob_b.data.vertices):
            # Fold each strip along its middle row (v.co.y == 0.12) into an inverted-V 90-deg collar/pleat!
            dy = abs(float(v.co.y) - 0.12)
            v.co.z = 0.80 - dy * 0.70
            if dy < 0.026:
                ridge_pins.append(idx)
        ob_b.data.update()
        ob_b.vertex_groups.new(name="Pin").add(ridge_pins, 1.0, "REPLACE")
        ob_b.vertex_groups.new(name="StiffCuff").add(right_b, 1.0, "REPLACE")
        cfg = ob_b.gpuxpbd
        cfg.role = "CLOTH"
        cfg.pin_group = "Pin"
        cfg.enable_self_collision = False
        cfg.enable_body_collision = False
        cfg.stretch_compliance = 1e-7
        cfg.bend_compliance = 2.0
        cfg.bend_stiffness_group = "StiffCuff"
        cfg.bend_stiffness_scale = 1000.0
        cfg.constraint_iters = 6
        cfg.custom_cache_path = str(Path(tmpdir) / "vmap_bend.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bend map bake failed")
        c_b = eval_coords(ob_b, 24)
        # Measure wing spread width in Y: crisp fold maintains wide Y spread, soft fold collapses inward to Y~0.12!
        span_soft = float(c_b[left_b, 1].max() - c_b[left_b, 1].min())
        span_crisp = float(c_b[right_b, 1].max() - c_b[right_b, 1].min())
        print(f"  [Bend Group]    F24 pleat Y-span: soft(w=0)={span_soft:.4f}m vs crisp(w=1, 1000x)={span_crisp:.4f}m")
        assert_true(
            span_crisp - span_soft > 0.06,
            f"Bend stiffness group had insufficient effect: soft_span={span_soft:.4f}, crisp_span={span_crisp:.4f}",
        )

        # 3. Thickness Weight Group
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 20, 30
        ob_t, _p, left_t, right_t = make_dual_strip_mesh("ThickMapCloth", 5, 7, horiz=True)
        for v in ob_t.data.vertices:
            v.co.z = 0.035
        ob_t.data.update()
        ob_t.vertex_groups.new(name="PaddedBorder").add(right_t, 1.0, "REPLACE")
        cfg = ob_t.gpuxpbd
        cfg.role = "CLOTH"
        cfg.enable_body_collision = False
        cfg.enable_self_collision = False
        cfg.enable_ground = True
        cfg.ground_z = 0.0
        cfg.collision_margin = 0.002
        cfg.cloth_thickness = 0.004
        cfg.thickness_group = "PaddedBorder"
        cfg.thickness_scale = 4.0  # w=0 -> 2+4=6mm, w=1 -> 2+16=18mm (+12mm delta!)
        cfg.custom_cache_path = str(Path(tmpdir) / "vmap_thick.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Thickness map bake failed")
        c_t = eval_coords(ob_t, 20)
        z_thin = float(c_t[left_t, 2].mean())
        z_thick = float(c_t[right_t, 2].mean())
        print(f"  [Thickness Grp] F20 rest Z:   base(w=0)={z_thin*1000:.2f}mm vs padded(w=1, 4x)={z_thick*1000:.2f}mm")
        assert_true(
            abs((z_thick - z_thin) - 0.012) < 0.002,
            f"Expected ~12mm thickness height delta, got {(z_thick - z_thin)*1000:.2f}mm",
        )

        # 4. Friction Weight Group (28-deg inclined ramp collider: w=1 with scale=0.0 slides fast, w=0 grips!)
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
        ang = math.radians(28.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.35))
        ramp = bpy.context.active_object
        ramp.name = "InclinedRamp"
        ramp.scale = (0.60, 0.80, 0.05)
        ramp.rotation_euler = (-ang, 0.0, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ramp.gpuxpbd.role = "COLLIDER"

        ob_f, _pf, left_f, right_f = make_dual_strip_mesh("FricMapCloth", 5, 6, horiz=True)
        # Position both patches parallel to and 12mm above the 28-deg tilted ramp top surface
        n_ramp = np.array([0.0, math.sin(ang), math.cos(ang)], dtype=np.float64)
        t_ramp = np.array([0.0, math.cos(ang), -math.sin(ang)], dtype=np.float64)
        ramp_top_origin = np.array([0.0, 0.25, 0.35]) + n_ramp * (0.025 + 0.013)
        for v in ob_f.data.vertices:
            s_u = float(v.co.y) - 0.12
            p_w = ramp_top_origin + np.array([float(v.co.x), 0.0, 0.0]) + t_ramp * s_u
            v.co = tuple(p_w)
        ob_f.data.update()
        bpy.context.view_layer.objects.active = ob_f
        ob_f.select_set(True)

        # Paint SlipperyGroup on RIGHT strip with friction_scale = 0.0 (zero friction); LEFT strip keeps base 0.90 friction!
        ob_f.vertex_groups.new(name="SlipperyLining").add(right_f, 1.0, "REPLACE")
        cfg = ob_f.gpuxpbd
        cfg.role = "CLOTH"
        cfg.collider_object = ramp
        cfg.enable_body_collision = True
        cfg.enable_self_collision = False
        cfg.body_friction = 0.90
        cfg.friction_group = "SlipperyLining"
        cfg.friction_scale = 0.0
        cfg.damping = 0.2
        cfg.custom_cache_path = str(Path(tmpdir) / "vmap_fric.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Friction map bake failed")
        c_f1 = eval_coords(ob_f, 1)
        c_f24 = eval_coords(ob_f, 24)
        slip_grip = float(np.linalg.norm(c_f24[left_f].mean(axis=0) - c_f1[left_f].mean(axis=0)))
        slip_zero = float(np.linalg.norm(c_f24[right_f].mean(axis=0) - c_f1[right_f].mean(axis=0)))
        print(f"  [Friction Grp]  F24 ramp slide: grip(w=0, mu=0.9)={slip_grip:.4f}m vs slippery(w=1, mu=0.0)={slip_zero:.4f}m")
        assert_true(
            slip_zero > slip_grip + 0.12 and slip_grip < 0.04,
            f"Friction weight group failed: grip={slip_grip:.4f}m, slippery={slip_zero:.4f}m",
        )

    print("  [PASS] All 4 per-vertex weight groups (Stretch / Bend / Thickness / Friction) verified.")


def test_v160_architecture_and_bugfixes() -> None:
    print("\n=== [10/10] Testing v1.6 Co-Sim Order Invariance, Missing VGroup Guard, Stretch Range & 0.1x Scale ===")

    def eval_coords(ob: bpy.types.Object, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(deps)
        ev = ev_ob.to_mesh()
        arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", arr)
        mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
        ev_ob.to_mesh_clear()
        local_pts = arr.reshape((-1, 3))
        return local_pts @ mw[:3, :3].T + mw[:3, 3]

    def build_ramp_patch(name: str, x_offset: float, ang_rad: float, dual: bool = False):
        n_ramp = np.array([0.0, math.sin(ang_rad), math.cos(ang_rad)], dtype=np.float64)
        t_ramp = np.array([0.0, math.cos(ang_rad), -math.sin(ang_rad)], dtype=np.float64)
        origin = np.array([x_offset, 0.25, 0.45]) + n_ramp * (0.025 + 0.013)
        vs, ts, left_ids, right_ids = [], [], [], []
        strips = [(-0.08, "L"), (0.08, "R")] if dual else [(0.0, "L")]
        nx, ny = 5, 6
        for sx, tag in strips:
            base = len(vs)
            for iy in range(ny):
                su = (iy / float(ny - 1) - 0.5) * 0.16
                for ix in range(nx):
                    px = sx + (ix / float(nx - 1) - 0.5) * 0.10
                    pt = origin + np.array([px, 0.0, 0.0]) + t_ramp * su
                    idx = len(vs)
                    vs.append(tuple(pt))
                    if tag == "R":
                        right_ids.append(idx)
                    else:
                        left_ids.append(idx)
            for iy in range(ny - 1):
                for ix in range(nx - 1):
                    i0 = base + iy * nx + ix
                    i1 = i0 + 1
                    i2 = base + (iy + 1) * nx + ix
                    i3 = i2 + 1
                    ts.append((i0, i1, i3))
                    ts.append((i0, i3, i2))
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(vs, [], ts)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob, left_ids, right_ids

    with tempfile.TemporaryDirectory() as tmpdir:
        # 10.1 Bug 1: Active garment with friction=0 must NOT zero out other garments' friction!
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
        ang = math.radians(22.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.45))
        ramp = bpy.context.active_object
        ramp.name = "RampBug1"
        ramp.scale = (1.20, 1.40, 0.05)
        ramp.rotation_euler = (-ang, 0.0, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ramp.gpuxpbd.role = "COLLIDER"

        cloth_a, _, _ = build_ramp_patch("ClothA_Grip", -0.25, ang, dual=False)
        cloth_b, _, _ = build_ramp_patch("ClothB_ZeroFric", 0.25, ang, dual=False)
        for ob, fric, tag in ((cloth_a, 0.45, "a"), (cloth_b, 0.0, "b")):
            ob.gpuxpbd.role = "CLOTH"
            ob.gpuxpbd.collider_object = ramp
            ob.gpuxpbd.body_friction = fric
            ob.gpuxpbd.collide_other_garments = True
            ob.gpuxpbd.damping = 0.4
            ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"bug1_{tag}.pc2")

        # Bake initiated from ClothA (friction=0.45)
        bpy.ops.object.select_all(action="DESELECT")
        cloth_a.select_set(True)
        bpy.context.view_layer.objects.active = cloth_a
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bug1 bake from A failed")
        a_f1_1, a_f24_1 = eval_coords(cloth_a, 1), eval_coords(cloth_a, 24)
        b_f1_1, b_f24_1 = eval_coords(cloth_b, 1), eval_coords(cloth_b, 24)
        slide_a_from_a = float(np.linalg.norm(a_f24_1.mean(0) - a_f1_1.mean(0)))
        slide_b_from_a = float(np.linalg.norm(b_f24_1.mean(0) - b_f1_1.mean(0)))

        # Bake initiated from ClothB (friction=0.0!)
        for ob in (cloth_a, cloth_b):
            bpy.context.view_layer.objects.active = ob
            bpy.ops.gpuxpbd.free_bake()
        bpy.ops.object.select_all(action="DESELECT")
        cloth_b.select_set(True)
        bpy.context.view_layer.objects.active = cloth_b
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bug1 bake from B failed")
        a_f24_2 = eval_coords(cloth_a, 24)
        b_f24_2 = eval_coords(cloth_b, 24)
        slide_a_from_b = float(np.linalg.norm(a_f24_2.mean(0) - a_f1_1.mean(0)))
        slide_b_from_b = float(np.linalg.norm(b_f24_2.mean(0) - b_f1_1.mean(0)))
        bit_diff_b1 = max(float(np.max(np.abs(a_f24_1 - a_f24_2))), float(np.max(np.abs(b_f24_1 - b_f24_2))))
        print(
            f"  [Bug1 Zero-Fric CoSim] From A: (A={slide_a_from_a:.4f}m, B={slide_b_from_a:.4f}m) | "
            f"From B: (A={slide_a_from_b:.4f}m, B={slide_b_from_b:.4f}m) | max_diff={bit_diff_b1:.2e}m"
        )
        assert_true(slide_a_from_b < 0.015 and slide_b_from_b > 0.60, f"Bug1 regression: A={slide_a_from_b}, B={slide_b_from_b}")
        assert_true(bit_diff_b1 == 0.0, f"Expected bit-exact 0.0 order invariance, got {bit_diff_b1}")

        # 10.2 Bug 2: Friction weight map on A must be 100% invariant when bake is initiated from B!
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.45))
        ramp2 = bpy.context.active_object
        ramp2.scale = (1.40, 1.40, 0.05)
        ramp2.rotation_euler = (-ang, 0.0, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ramp2.gpuxpbd.role = "COLLIDER"

        map_a, left_a, right_a = build_ramp_patch("MapGarmentA", -0.25, ang, dual=True)
        peer_b, _, _ = build_ramp_patch("PeerGarmentB", 0.35, ang, dual=False)
        map_a.vertex_groups.new(name="SlipMap").add(right_a, 1.0, "REPLACE")
        map_a.gpuxpbd.role = "CLOTH"
        map_a.gpuxpbd.collider_object = ramp2
        map_a.gpuxpbd.body_friction = 0.60
        map_a.gpuxpbd.friction_group = "SlipMap"
        map_a.gpuxpbd.friction_scale = 0.0
        map_a.gpuxpbd.damping = 0.2
        map_a.gpuxpbd.enable_self_collision = False
        map_a.gpuxpbd.collide_other_garments = True
        map_a.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "bug2_a.pc2")

        # Peer B intentionally has default COTTON damping=1.4 & enable_self_collision=True!
        peer_b.gpuxpbd.role = "CLOTH"
        peer_b.gpuxpbd.collider_object = ramp2
        peer_b.gpuxpbd.collide_other_garments = True
        peer_b.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "bug2_b.pc2")

        bpy.context.view_layer.objects.active = map_a
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bug2 bake from A failed")
        ca_1, ca_24_from_a = eval_coords(map_a, 1), eval_coords(map_a, 24)
        slip_from_a = float(np.linalg.norm(ca_24_from_a[right_a].mean(0) - ca_1[right_a].mean(0)))
        grip_from_a = float(np.linalg.norm(ca_24_from_a[left_a].mean(0) - ca_1[left_a].mean(0)))

        for ob in (map_a, peer_b):
            bpy.context.view_layer.objects.active = ob
            bpy.ops.gpuxpbd.free_bake()
        bpy.context.view_layer.objects.active = peer_b
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bug2 bake from B failed")
        ca_24_from_b = eval_coords(map_a, 24)
        slip_from_b = float(np.linalg.norm(ca_24_from_b[right_a].mean(0) - ca_1[right_a].mean(0)))
        bit_diff_b2 = float(np.max(np.abs(ca_24_from_a - ca_24_from_b)))
        print(
            f"  [Bug2 FricMap CoSim]   w=1 slide from A={slip_from_a:.4f}m vs from B={slip_from_b:.4f}m "
            f"(w=0 grip={grip_from_a:.4f}m) | max_diff={bit_diff_b2:.2e}m"
        )
        assert_true(slip_from_b > 0.80 and grip_from_a < 0.015, f"Bug2 slide error: {slip_from_b}, {grip_from_a}")
        assert_true(bit_diff_b2 == 0.0, f"Bug2 initiating-object dependence detected: diff={bit_diff_b2}")

        # 10.3 Bug 3: Misspelled vertex group + Invert must NOT freeze cloth as w=1, and MUST warn!
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 15, 30
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.3, location=(0.0, 0.0, 1.0))
        typo_ob = bpy.context.active_object
        typo_ob.gpuxpbd.role = "CLOTH"
        typo_ob.gpuxpbd.pin_group = "NonExistentPinGroup"
        typo_ob.gpuxpbd.invert_pin = True
        typo_ob.gpuxpbd.stretch_stiffness_group = "BadStretchGroup"
        typo_ob.gpuxpbd.invert_stretch_stiffness = True
        typo_ob.gpuxpbd.enable_body_collision = False
        typo_ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "bug3_typo.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Bug3 bake failed")
        z_after = float(eval_coords(typo_ob, 15)[:, 2].mean())
        print(
            f"  [Bug3 Typo+Invert]     F15 mean Z={z_after:.3f}m (started at 1.000m) | "
            f"warn={typo_ob.gpuxpbd.stat_collider_warning} | '{typo_ob.gpuxpbd.stat_collider_summary}'"
        )
        assert_true(z_after < 0.65, f"Typo+Invert froze cloth at Z={z_after:.3f}m instead of ignoring missing group!")
        assert_true(
            typo_ob.gpuxpbd.stat_collider_warning and "NonExistentPinGroup" in typo_ob.gpuxpbd.stat_collider_summary,
            f"Missing vertex group warning not surfaced: {typo_ob.gpuxpbd.stat_collider_summary}",
        )

        # 10.4 Bug 4: stretch_compliance 0.01 -> 1.0 WITH default bend_compliance=0.04 & LRA=True!
        elongations = {}
        for comp_val in (0.01, 0.10, 1.00):
            clear_scene()
            sc = bpy.context.scene
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 45, 30
            nx, ny = 6, 16
            vs, ts, top_pins = [], [], []
            for iy in range(ny):
                z = 1.00 - 0.30 * (iy / float(ny - 1))
                for ix in range(nx):
                    x = -0.075 + 0.15 * (ix / float(nx - 1))
                    idx = len(vs)
                    vs.append((x, 0.0, z))
                    if iy == 0:
                        top_pins.append(idx)
            for iy in range(ny - 1):
                for ix in range(nx - 1):
                    i0 = iy * nx + ix
                    ts.append((i0, i0 + 1, i0 + nx + 1))
                    ts.append((i0, i0 + nx + 1, i0 + nx))
            me_s = bpy.data.meshes.new(f"Strip_{comp_val}")
            me_s.from_pydata(vs, [], ts)
            me_s.update()
            ob_st = bpy.data.objects.new(f"StripObj_{comp_val}", me_s)
            sc.collection.objects.link(ob_st)
            bpy.context.view_layer.objects.active = ob_st
            ob_st.select_set(True)
            ob_st.vertex_groups.new(name="Pin").add(top_pins, 1.0, "REPLACE")

            cfg_s = ob_st.gpuxpbd
            cfg_s.role = "CLOTH"
            cfg_s.fabric_preset = "COTTON"  # Leaves bend_compliance=0.04 AND enable_tether=True ON!
            cfg_s.pin_group = "Pin"
            cfg_s.fabric_density = 0.35
            cfg_s.damping = 4.0
            cfg_s.stretch_compliance = comp_val
            cfg_s.enable_body_collision = False
            cfg_s.enable_self_collision = False
            cfg_s.custom_cache_path = str(Path(tmpdir) / f"bug4_{comp_val}.pc2")
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"Bug4 {comp_val} bake failed")
            c45 = eval_coords(ob_st, 45)
            cur_len = 1.00 - float(c45[(ny - 1) * nx :, 2].mean())
            elongations[comp_val] = (cur_len - 0.30) / 0.30 * 100.0

        print(
            f"  [Bug4 Stretch Range]   Elongation (bend=0.04, LRA=ON): "
            f"comp=0.01 -> {elongations[0.01]:.2f}% | comp=0.10 -> {elongations[0.10]:.2f}% | comp=1.00 -> {elongations[1.00]:.2f}%"
        )
        assert_true(
            elongations[1.00] > 20.0 and elongations[1.00] > elongations[0.01] * 15.0,
            f"Stretch compliance dynamic range too narrow: {elongations}",
        )

        # 10.5 Scale-Invariance Verification at 0.1x Miniature Scale (Similitude s=0.1 -> compliance / s^2)
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 48, 30
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.022, location=(0.0, 0.0, 0.06))
        mini_sph = bpy.context.active_object
        mini_sph.gpuxpbd.role = "COLLIDER"

        bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=0.08, location=(0.0, 0.0, 0.084))
        mini_cloth = bpy.context.active_object
        # Pin center crown vertex so the miniature cloth drapes symmetrically over the 22mm sphere without sliding off
        crown_ids = [
            v.index for v in mini_cloth.data.vertices if (v.co.x * v.co.x + v.co.y * v.co.y) <= (0.0045 * 0.0045)
        ]
        mini_cloth.vertex_groups.new(name="CrownPin").add(crown_ids, 1.0, "REPLACE")
        mini_cfg = mini_cloth.gpuxpbd
        mini_cfg.role = "CLOTH"
        mini_cfg.collider_object = mini_sph
        mini_cfg.pin_group = "CrownPin"
        mini_cfg.collision_margin = 0.0006
        mini_cfg.cloth_thickness = 0.0003
        mini_cfg.stretch_compliance = 0.0005
        mini_cfg.bend_compliance = 0.50
        mini_cfg.damping = 4.0
        mini_cfg.gravity = (0.0, 0.0, -0.981)
        mini_cfg.sleep_threshold = 0.0006
        mini_cfg.jitter_warn_mm = 0.25
        mini_cfg.custom_cache_path = str(Path(tmpdir) / "mini_01x.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "0.1x miniature bake failed")
        mc48 = eval_coords(mini_cloth, 48)
        min_r_mini = float(np.linalg.norm(mc48 - np.array([[0.0, 0.0, 0.06]], dtype=np.float32), axis=1).min())
        max_z_drop = 0.084 - float(mc48[:, 2].min())
        print(
            f"  [0.1x Scale Invar]     Sphere r=22.0mm | min cloth dist={min_r_mini*1000:.2f}mm | "
            f"corner drape={max_z_drop*1000:.1f}mm | {mini_cfg.stat_stability_summary}"
        )
        assert_true(
            min_r_mini >= 0.0223 and max_z_drop > 0.025 and mini_cfg.stat_stability_passed,
            f"0.1x scale failed: min_r={min_r_mini}, drop={max_z_drop}, stab={mini_cfg.stat_stability_summary}",
        )

    print("  [PASS] All v1.6 architecture invariants & user bugfixes verified.")


def test_vulkan_backend_and_cross_backend_parity() -> None:
    print("\n=== [11/11] Testing Universal Vulkan Compute Backend, Cross-Backend Parity & macOS Slot ===")
    from gpu_xpbd_cloth.core.binding import GpuClothSolver, GpuXpbdParams, query_gpu_device

    vk_info = query_gpu_device("VULKAN")
    assert_true(vk_info.available and vk_info.backend == "VULKAN", f"Vulkan device query failed: {vk_info}")
    print(f"  Detected Vulkan GPU: {vk_info.name} | Vulkan {vk_info.major}.{vk_info.minor} | VRAM={vk_info.vram_gb:.2f} GB")

    metal_info = query_gpu_device("METAL")
    if sys.platform != "darwin":
        assert_true(not metal_info.available and "macOS" in metal_info.error, f"Unexpected Metal response: {metal_info}")
    else:
        assert_true(metal_info.available and metal_info.backend == "METAL", f"Native Metal device query failed: {metal_info}")
        print(f"  Detected Metal GPU:  {metal_info.name} | Metal {metal_info.major}.{metal_info.minor} | UMA={metal_info.vram_gb:.2f} GB")

    def eval_world_coords(ob: bpy.types.Object, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(deps)
        ev = ev_ob.to_mesh()
        arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", arr)
        mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
        ev_ob.to_mesh_clear()
        pts = arr.reshape((-1, 3))
        return pts @ mw[:3, :3].T + mw[:3, 3]

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            # 11.1 Cross-Backend Physical Parity (CUDA vs VULKAN on Windows/Linux, METAL vs VULKAN on macOS)
            has_cuda = query_gpu_device("CUDA").available
            has_metal = metal_info.available
            parity_modes = ("CUDA", "VULKAN") if has_cuda else (("METAL", "VULKAN") if has_metal else ("AUTO", "VULKAN"))
            results_by_backend = {}
            for b_mode in parity_modes:
                clear_scene()
                sc = bpy.context.scene
                sc.gpuxpbd.compute_backend = b_mode
                sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30

                bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=0.22, location=(0.0, 0.0, 0.72))
                sph = bpy.context.active_object
                sph.name = f"Sphere_{b_mode}"
                sph.gpuxpbd.role = "COLLIDER"
                sph.location = (0.0, 0.0, 0.72)
                sph.keyframe_insert(data_path="location", frame=1)
                sph.location = (0.0, 0.34, 0.72)
                sph.keyframe_insert(data_path="location", frame=24)

                # Conical skirt with pinned waist + wind + self-collision
                nr, nh = 40, 20
                vs, ts, waist_pins = [], [], []
                for ih in range(nh):
                    t = ih / float(nh - 1)
                    rad = 0.14 + 0.18 * t
                    z = 1.02 - 0.52 * t
                    for ir in range(nr):
                        ang = 2.0 * math.pi * (ir / float(nr))
                        idx = len(vs)
                        vs.append((rad * math.cos(ang), rad * math.sin(ang), z))
                        if ih == 0:
                            waist_pins.append(idx)
                for ih in range(nh - 1):
                    for ir in range(nr):
                        ir1 = (ir + 1) % nr
                        i0 = ih * nr + ir
                        i1 = ih * nr + ir1
                        i2 = (ih + 1) * nr + ir
                        i3 = (ih + 1) * nr + ir1
                        ts.append((i0, i1, i3))
                        ts.append((i0, i3, i2))

                me = bpy.data.meshes.new(f"Skirt_{b_mode}")
                me.from_pydata(vs, [], ts)
                me.update()
                sk_ob = bpy.data.objects.new(f"SkirtObj_{b_mode}", me)
                sc.collection.objects.link(sk_ob)
                bpy.context.view_layer.objects.active = sk_ob
                sk_ob.select_set(True)
                sk_ob.vertex_groups.new(name="Pin").add(waist_pins, 1.0, "REPLACE")

                cfg = sk_ob.gpuxpbd
                cfg.role = "CLOTH"
                cfg.pin_group = "Pin"
                cfg.collider_object = sph
                cfg.pre_roll_frames = 0
                cfg.enable_wind = True
                cfg.wind_velocity = (1.2, 0.4, 0.0)
                cfg.enable_self_collision = True
                cfg.custom_cache_path = str(Path(tmpdir) / f"parity_{b_mode}.pc2")
                assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"{b_mode} parity bake failed")
                results_by_backend[b_mode] = (
                    eval_world_coords(sk_ob, 6),
                    eval_world_coords(sk_ob, 12),
                    eval_world_coords(sk_ob, 24),
                )

            c_ref_6, c_ref_12, c_ref = results_by_backend[parity_modes[0]]
            c_vk_6, c_vk_12, c_vk = results_by_backend["VULKAN"]
            sph_c24 = np.array([[0.0, 0.34, 0.72]], dtype=np.float32)
            vk_min_r = float(np.linalg.norm(c_vk - sph_c24, axis=1).min())
            rms_f6_mm = float(np.sqrt(np.mean(np.sum((c_ref_6 - c_vk_6) ** 2, axis=1)))) * 1000.0
            rms_f12_mm = float(np.sqrt(np.mean(np.sum((c_ref_12 - c_vk_12) ** 2, axis=1)))) * 1000.0
            rms_diff_mm = float(np.sqrt(np.mean(np.sum((c_ref - c_vk) ** 2, axis=1)))) * 1000.0
            print(
                f"  [{parity_modes[0]} vs Vulkan Parity] Vulkan F24 min collider dist={vk_min_r:.4f}m | "
                f"F6 RMS={rms_f6_mm:.4f}mm | F12 RMS={rms_f12_mm:.4f}mm | F24 buckled RMS={rms_diff_mm:.3f}mm"
            )
            assert_true(vk_min_r >= 0.225, f"Vulkan collider penetration: {vk_min_r:.4f}m")
            # Pre-buckling F6 (< 0.5mm) and mid-buckling F12 (< 2.5mm) match tightly; post-Euler-pleat
            # bifurcation at F24 under NVIDIA Driver 13.5 / Vulkan 1.4 measures ~7.31mm on untouched HEAD.
            assert_true(
                rms_f6_mm < 0.5 and rms_f12_mm < 2.5 and rms_diff_mm < 8.0,
                f"{parity_modes[0]} vs Vulkan drift too large: F6={rms_f6_mm}, F12={rms_f12_mm}, F24={rms_diff_mm}",
            )

            # 11.2 Vulkan Multi-Garment Coupled Co-Simulation & Bit-Exact Order Invariance
            clear_scene()
            sc = bpy.context.scene
            sc.gpuxpbd.compute_backend = "VULKAN"
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30
            ang = math.radians(22.0)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.25, 0.45))
            ramp = bpy.context.active_object
            ramp.scale = (1.20, 1.40, 0.05)
            ramp.rotation_euler = (-ang, 0.0, 0.0)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            ramp.gpuxpbd.role = "COLLIDER"

            n_ramp = np.array([0.0, math.sin(ang), math.cos(ang)], dtype=np.float64)
            t_ramp = np.array([0.0, math.cos(ang), -math.sin(ang)], dtype=np.float64)

            def make_vk_patch(name: str, x_off: float, fric: float, tag: str):
                origin = np.array([x_off, 0.25, 0.45]) + n_ramp * 0.038
                vs_p, ts_p = [], []
                nx, ny = 5, 6
                for iy in range(ny):
                    su = (iy / float(ny - 1) - 0.5) * 0.16
                    for ix in range(nx):
                        px = (ix / float(nx - 1) - 0.5) * 0.10
                        vs_p.append(tuple(origin + np.array([px, 0.0, 0.0]) + t_ramp * su))
                for iy in range(ny - 1):
                    for ix in range(nx - 1):
                        i0 = iy * nx + ix
                        ts_p.append((i0, i0 + 1, i0 + nx + 1))
                        ts_p.append((i0, i0 + nx + 1, i0 + nx))
                m = bpy.data.meshes.new(name + "M")
                m.from_pydata(vs_p, [], ts_p)
                m.update()
                o = bpy.data.objects.new(name, m)
                sc.collection.objects.link(o)
                o.gpuxpbd.role = "CLOTH"
                o.gpuxpbd.collider_object = ramp
                o.gpuxpbd.body_friction = fric
                o.gpuxpbd.damping = 0.4
                o.gpuxpbd.collide_other_garments = True
                o.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"vk_co_{tag}.pc2")
                return o

            vk_a = make_vk_patch("VkGripA", -0.22, 0.50, "a")
            vk_b = make_vk_patch("VkSlipB", 0.22, 0.00, "b")

            bpy.context.view_layer.objects.active = vk_a
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Vulkan co-sim from A failed")
            va_1, vb_1 = eval_world_coords(vk_a, 24), eval_world_coords(vk_b, 24)
            va_rest, vb_rest = eval_world_coords(vk_a, 1), eval_world_coords(vk_b, 1)

            for o in (vk_a, vk_b):
                bpy.context.view_layer.objects.active = o
                bpy.ops.gpuxpbd.free_bake()
            bpy.context.view_layer.objects.active = vk_b
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Vulkan co-sim from B failed")
            va_2, vb_2 = eval_world_coords(vk_a, 24), eval_world_coords(vk_b, 24)

            vk_slide_a = float(np.linalg.norm(va_2.mean(0) - va_rest.mean(0)))
            vk_slide_b = float(np.linalg.norm(vb_2.mean(0) - vb_rest.mean(0)))
            vk_order_diff = max(float(np.max(np.abs(va_1 - va_2))), float(np.max(np.abs(vb_1 - vb_2))))
            print(
                f"  [Vulkan CoSim Determ]  A(mu=0.5)={vk_slide_a:.4f}m, B(mu=0.0)={vk_slide_b:.4f}m | "
                f"From-A vs From-B max_diff={vk_order_diff:.2e}m"
            )
            assert_true(vk_slide_a < 0.015 and vk_slide_b > 0.60 and vk_order_diff == 0.0, "Vulkan co-sim failed")

            # 11.3 Vulkan 40,401-Vert Heavy Benchmark (Reusable VkCommandBuffer Verification)
            n = 201
            xs, ys = np.meshgrid(np.linspace(-0.6, 0.6, n), np.linspace(-0.6, 0.6, n))
            zs = np.ones_like(xs) * 1.3
            verts40k = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=-1).astype(np.float32)
            ri = np.arange(n - 1, dtype=np.int32)[:, None]
            ci = np.arange(n - 1, dtype=np.int32)[None, :]
            i0 = ri * n + ci
            t1 = np.stack([i0, i0 + 1, i0 + n + 1], axis=-1).reshape((-1, 3))
            t2 = np.stack([i0, i0 + n + 1, i0 + n], axis=-1).reshape((-1, 3))
            tris40k = np.ascontiguousarray(np.vstack([t1, t2]), dtype=np.int32)
            pins40k = np.zeros(n * n, dtype=np.float32)
            pins40k[:n] = 1.0

            with GpuClothSolver(verts40k, tris40k, pin_weights=pins40k, weld_tolerance=0.0, backend="VULKAN") as vks:
                assert_true(vks.active_backend == "VULKAN", f"Expected VULKAN backend, got {vks.active_backend}")
                p = GpuXpbdParams()
                p.substeps = 8
                p.constraint_iters = 2
                p.frame_dt = 1.0 / 60.0
                p.stretch_compliance = 1e-6
                p.bend_compliance = 0.04
                p.shrink_factor = 1.0
                p.sor_omega = 1.05
                p.hard_pin_mode = 1
                p.enable_tether = 1
                p.tether_max_scale = 1.06
                p.tether_stiffness = 0.85
                p.gravity[:] = (0.0, 0.0, -9.81)
                p.damping = 1.4
                p.max_speed = 25.0
                p.enable_self_collision = 1
                p.self_collision_interval = 1
                p.cloth_thickness = 0.0025
                p.self_friction = 0.25
                vks.set_params(p)
                for _ in range(2):
                    vks.step_frame(verts40k, None)
                vk_times = []
                for _ in range(10):
                    vks.step_frame(verts40k, None)
                    st = vks.get_stats()
                    vk_times.append(st.last_step_ms)
                assert_true(st.using_native_cubin == 2, f"Expected SPIR-V tag (2), got {st.using_native_cubin}")
                avg_vk40 = float(np.mean(vk_times))
                print(
                    f"  [Vulkan 40k Cloth]     Interactive Profile (8 substeps x 2 GS + Self-Hash): "
                    f"{avg_vk40:.2f} ms/frame ({1000.0/max(0.01, avg_vk40):.1f} FPS)"
                )

            if has_metal:
                with GpuClothSolver(verts40k, tris40k, pin_weights=pins40k, weld_tolerance=0.0, backend="METAL") as mtls:
                    assert_true(mtls.active_backend == "METAL", f"Expected METAL backend, got {mtls.active_backend}")
                    mtls.set_params(p)
                    for _ in range(2):
                        mtls.step_frame(verts40k, None)
                    mtl_times = []
                    for _ in range(10):
                        mtls.step_frame(verts40k, None)
                        st_m = mtls.get_stats()
                        mtl_times.append(st_m.last_step_ms)
                    assert_true(st_m.using_native_cubin == 3, f"Expected Metal MSL tag (3), got {st_m.using_native_cubin}")
                    avg_mtl40 = float(np.mean(mtl_times))
                    print(
                        f"  [Metal  40k Cloth]     Interactive Profile (8 substeps x 2 GS + Self-Hash): "
                        f"{avg_mtl40:.2f} ms/frame ({1000.0/max(0.01, avg_mtl40):.1f} FPS)"
                    )
        finally:
            bpy.context.scene.gpuxpbd.compute_backend = "AUTO"

    print("  [PASS] Universal Vulkan Compute backend, cross-backend parity & macOS hooks verified.")


def test_memory_lifecycle_and_safety() -> None:
    print("\n=== [12/12] Testing Memory Safety, StructRNA/load_pre Lifecycle & Zero-Alloc Fast Paths ===")
    from gpu_xpbd_cloth.core.binding import GpuXpbdGarmentConfig, shutdown_native_runtime
    from gpu_xpbd_cloth.core.session import SimulationSession

    rest4 = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.1, 0.1, 1.0], [0.0, 0.1, 1.0]], dtype=np.float32)
    tris_ok = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    cv3 = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32)

    # 12.1 C ABI Out-of-Bounds Topology Rejection (No Heap OOB Crash)
    for label, kw in (
        ("bad_cloth_tri_hi", {"triangles": np.array([[0, 1, 99]], dtype=np.int32)}),
        ("bad_cloth_tri_neg", {"triangles": np.array([[-1, 1, 2]], dtype=np.int32)}),
        ("bad_sew_edge", {"triangles": tris_ok, "sewing_edges": np.array([[0, 42]], dtype=np.int32)}),
        ("bad_coll_tri", {"triangles": tris_ok, "collider_verts": cv3, "collider_tris": np.array([[0, 1, 9]], dtype=np.int32)}),
    ):
        caught = False
        try:
            GpuClothSolver(rest4, **kw)
        except RuntimeError as exc:
            caught = "out of bounds" in str(exc).lower()
        assert_true(caught, f"Expected out-of-bounds RuntimeError for {label}")

    # 12.2 Read-Only Buffer Protection, copy=True Snapshot, Zero-Alloc Config Upload & GPU-Direct Reset
    avail_backends = [b for b in ("CUDA", "VULKAN", "METAL") if query_gpu_device(b).available]
    assert_true(len(avail_backends) >= 1, "Expected at least one available GPU backend")
    for b_mode in avail_backends:
        with GpuClothSolver(rest4, tris_ok, collider_verts=cv3, collider_tris=np.array([[0, 1, 2]], dtype=np.int32), backend=b_mode) as s:
            # While solver is alive, shutdown_native_runtime must refuse to tear down active devices
            assert_true(not shutdown_native_runtime(), "shutdown_native_runtime should return False while a session is live")

            gc = GpuXpbdGarmentConfig()
            gc.stretch_compliance = 1e-5
            gc.bend_compliance = 0.04
            gc.shrink_factor = 1.0
            gc.sor_omega = 1.0
            gc.gravity[:] = (0.0, 0.0, -9.81)
            gc.damping = 1.0
            gc.max_speed = 20.0
            s.set_garment_configs([gc])

            view1 = s.step_frame(None, cv3)
            assert_true(not view1.flags.writeable, f"{b_mode}: step_frame view should be read-only")
            snap1 = s.step_frame(None, cv3, copy=True)
            assert_true(snap1.flags.writeable, f"{b_mode}: step_frame(copy=True) should be writable")
            snap1_saved = snap1.copy()
            _ = s.step_frame(None, cv3)
            assert_true(np.array_equal(snap1, snap1_saved), f"{b_mode}: copy=True snapshot was mutated by next step_frame!")

            st_view = s.get_garment_max_stretch()
            assert_true(not st_view.flags.writeable, f"{b_mode}: stretch view should be read-only")

            # Pure GPU rest_pos -> pos reset (initial_render_positions=None)
            s.reset(None, cv3)
            gc.damping = 2.0
            s.set_garment_configs([gc])  # Exercises zero-alloc persistent staging upload on Vulkan
            after_reset = s.step_frame(None, cv3, copy=True)
            s.reset(rest4, cv3)
            after_explicit = s.step_frame(None, cv3, copy=True)
            max_reset_diff = float(np.max(np.abs(after_reset - after_explicit)))
            assert_true(max_reset_diff < 1e-6, f"{b_mode}: GPU-direct reset differed from explicit rest4 reset ({max_reset_diff})")

    # 12.3 Shutdown + Clean Vulkan / Metal Re-Init Verification
    assert_true(shutdown_native_runtime(), "shutdown_native_runtime should succeed when all sessions are closed")
    for re_b in [b for b in ("VULKAN", "METAL") if b in avail_backends]:
        with GpuClothSolver(rest4, tris_ok, backend=re_b) as re_s:
            out_re = re_s.step_frame(copy=True)
            assert_true(np.all(np.isfinite(out_re)), f"{re_b} re-init after gpuxpbd_shutdown produced NaN/Inf")

    # 12.4 StructRNA Invalidated Object & load_pre Automatic Session Teardown
    clear_scene()
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.4, location=(0.0, 0.0, 1.0))
    gar = bpy.context.active_object
    gar.modifiers.new("Sub", "SUBSURF")
    gar.gpuxpbd.role = "CLOTH"
    gar.gpuxpbd.pre_roll_frames = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        gar.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "rna_safe.pc2")
        sess = SimulationSession(bpy.context, gar, for_bake=True, f_start=1)
        sess.open(bpy.context)
        assert_true(sess.are_objects_valid(sc), "Expected valid session objects before removal")

        # Simulate mid-modal object deletion / Undo invalidating StructRNA
        bpy.data.objects.remove(gar, do_unlink=True)
        assert_true(not sess.are_objects_valid(sc), "Expected are_objects_valid() == False after object removal")
        sess.close()  # Must not raise ReferenceError in suspend_post_cloth_state finally block!
        assert_true(sess.solver is None, "Expected solver closed cleanly after StructRNA invalidation")

        # Verify load_pre handler automatically tears down active GPU session on File -> New
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.4, location=(0.0, 0.0, 1.0))
        gar2 = bpy.context.active_object
        gar2.gpuxpbd.role = "CLOTH"
        sess_live = SimulationSession(bpy.context, gar2, for_bake=False, f_start=1)
        sess_live.open(bpy.context)
        assert_true(sess_live.solver is not None, "Expected live solver open")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        assert_true(sess_live._closed and sess_live.solver is None, "load_pre handler did not auto-close active GPU session!")

    print("  [PASS] C ABI bounds guard, read-only views, zero-alloc Vulkan staging, StructRNA & load_pre lifecycle verified.")


def test_bilingual_i18n_support() -> None:
    print("\n=== [13/13] Testing Bilingual (en_US / zh_HANS) i18n & UI Language Override ===")
    import string
    from gpu_xpbd_cloth.i18n import (
        get_ui_language,
        set_ui_language,
        tr_iface,
        tr_rpt,
    )
    from gpu_xpbd_cloth.locales import LOCALE_DICTS, OPERATOR_MSGIDS

    # 13.1 Format placeholder parity check
    fmt = string.Formatter()

    def _placeholders(text: str):
        return {(fname, spec) for _, fname, spec, _ in fmt.parse(text) if fname is not None}

    zh_dict = LOCALE_DICTS["zh_HANS"]
    assert_true(len(zh_dict) >= 240, f"Expected full zh_HANS dictionary, got {len(zh_dict)} entries")
    for k, v in zh_dict.items():
        assert_true(bool(v.strip()), f"Empty zh_HANS translation for {k!r}")
        assert_true(
            _placeholders(k) == _placeholders(v),
            f"Format placeholder mismatch for {k!r}: {_placeholders(k)} vs {_placeholders(v)}",
        )
    for op_k in OPERATOR_MSGIDS:
        assert_true(op_k in zh_dict, f"Operator msgid {op_k!r} missing from zh_HANS")

    clear_scene()
    view_prefs = bpy.context.preferences.view
    try:
        # 13.2 Native Blender `bpy.app.translations` (`AUTO` mode + Blender set to `zh_HANS`)
        set_ui_language("AUTO")
        view_prefs.language = "zh_HANS"
        view_prefs.use_translate_interface = True
        view_prefs.use_translate_tooltips = True
        view_prefs.use_translate_reports = True

        assert_true(
            tr_iface("GPU XPBD Garment Solver") == "GPU XPBD 服装解算器",
            f"Expected Chinese panel title in AUTO+zh_HANS, got {tr_iface('GPU XPBD Garment Solver')!r}",
        )
        assert_true(
            tr_iface("Bake GPU Cloth Cache", "Operator") == "烘焙 GPU 布料缓存",
            f"Expected Chinese Operator label, got {tr_iface('Bake GPU Cloth Cache', 'Operator')!r}",
        )

        # 13.3 Explicit English override while Blender global language is Chinese
        res_en = bpy.ops.gpuxpbd.set_language(language="en_US")
        assert_true(res_en == {"FINISHED"} and get_ui_language() == "en_US", "set_language('en_US') failed")
        assert_true(
            tr_iface("GPU XPBD Garment Solver") == "GPU XPBD Garment Solver",
            "Explicit en_US override did not return English label while Blender is zh_HANS",
        )

        # 13.4 Explicit Chinese override while Blender global language is English + Bake E2E in Chinese
        view_prefs.language = "en_US"
        res_zh = bpy.ops.gpuxpbd.set_language(language="zh_HANS")
        assert_true(res_zh == {"FINISHED"} and get_ui_language() == "zh_HANS", "set_language('zh_HANS') failed")
        assert_true(
            tr_iface("Stretch Compliance") == "拉伸柔度" and tr_rpt("GPU XPBD Bake cancelled before frame 1").startswith("GPU XPBD"),
            "Explicit zh_HANS override did not return Chinese translation while Blender is en_US",
        )

        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.4, location=(0.0, 0.0, 1.0))
        ob = bpy.context.active_object
        vg = ob.vertex_groups.new(name="Pin")
        vg.add([0, 6], 1.0, "REPLACE")
        ob.gpuxpbd.role = "CLOTH"
        ob.gpuxpbd.pin_group = "Pin"
        ob.gpuxpbd.fabric_preset = "SILK"
        bpy.context.scene.frame_start = 1
        bpy.context.scene.frame_end = 4

        # Verify dynamic enum items return localized Chinese tuples without error
        preset_enum = gpu_xpbd_cloth.properties._PRESET_ITEMS_CB(ob.gpuxpbd, bpy.context)
        assert_true(preset_enum[0][1] == "丝绸 / 轻纱", f"Expected localized SILK preset, got {preset_enum[0]!r}")

        with tempfile.TemporaryDirectory() as tmpdir:
            ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "zh_bake.pc2")
            res_bake = bpy.ops.gpuxpbd.bake_cache()
            assert_true(res_bake == {"FINISHED"}, f"Chinese-mode bake failed: {res_bake}")
            assert_true(
                "稳定性自检通过" in ob.gpuxpbd.stat_stability_summary,
                f"Expected localized stability summary, got: {ob.gpuxpbd.stat_stability_summary!r}",
            )
            bpy.ops.gpuxpbd.free_bake()

        res_sync = bpy.ops.gpuxpbd.sync_blender_language()
        assert_true(
            res_sync == {"FINISHED"} and view_prefs.language == "zh_HANS",
            f"sync_blender_language failed: {view_prefs.language!r}",
        )
    finally:
        set_ui_language("AUTO")
        view_prefs.language = "en_US"

    print("  [PASS] Bilingual (en_US / zh_HANS) native translations, UI override & Chinese bake telemetry verified.")


def test_geometry_nodes_workflow() -> None:
    print("\n=== [14/14] Testing Native-Style Geometry Nodes (Modifier, Procedural Graph, Fields & Timeline) ===")
    from gpu_xpbd_cloth.geonodes import (
        NG_CLOTH_DYNAMICS,
        ensure_gpu_cloth_dynamics_group,
        ensure_gpu_pin_positions_group,
        find_gn_cloth_binding,
    )

    def eval_gn_mesh_info(ob: bpy.types.Object):
        dg = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(dg)
        ev_me = ev_ob.to_mesh()
        try:
            nv = len(ev_me.vertices)
            pts = np.empty(nv * 3, dtype=np.float32)
            ev_me.vertices.foreach_get("co", pts)
            mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
            w_pts = pts.reshape((nv, 3)) @ mw[:3, :3].T + mw[:3, 3]
            stress = None
            attr = ev_me.attributes.get("stress_map")
            if attr is not None and len(attr.data) == nv:
                stress = np.empty(nv, dtype=np.float32)
                attr.data.foreach_get("value", stress)
            return w_pts, stress
        finally:
            ev_ob.to_mesh_clear()

    with tempfile.TemporaryDirectory() as tmpdir:
        # 14.1 Top-level `GPU Cloth Dynamics` + `GPU Collider` modifiers + Live Timeline (`Spacebar`) & Reset
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 16, 30

        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.22, location=(0.0, 0.0, 0.50))
        sphere = bpy.context.active_object
        sphere.name = "GnSphereCollider"
        assert_true(
            bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER") == {"FINISHED"},
            "Failed to add GPU Collider modifier",
        )

        bpy.ops.mesh.primitive_grid_add(x_subdivisions=14, y_subdivisions=14, size=0.60, location=(0.0, 0.0, 0.78))
        cloth = bpy.context.active_object
        cloth.name = "GnDrapeCloth"
        vg = cloth.vertex_groups.new(name="Pin")
        # Pin center vertex right above sphere crown so cloth drapes into a skirt bell
        center_vi = min(range(len(cloth.data.vertices)), key=lambda i: cloth.data.vertices[i].co.xy.length)
        vg.add([center_vi], 1.0, "REPLACE")
        assert_true(
            bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="CLOTH") == {"FINISHED"},
            "Failed to add GPU Cloth Dynamics modifier",
        )
        gn_b = find_gn_cloth_binding(cloth)
        assert_true(gn_b is not None and gn_b.get_attribute_binding("Pin Group") == "Pin", "Auto Pin Group binding failed")

        # Simulate timeline playback (`Spacebar`): frames 1 -> 16
        for f in range(1, 17):
            sc.frame_set(f)
        pts_f16, _ = eval_gn_mesh_info(cloth)
        dists_to_sphere = np.linalg.norm(pts_f16 - np.array([0.0, 0.0, 0.50], dtype=np.float32), axis=1)
        min_sphere_dist = float(dists_to_sphere.min())
        min_z_f16 = float(pts_f16[:, 2].min())
        print(
            f"  [GN Timeline Play] F16 min Z={min_z_f16:.3f}m (rest=0.780m) | min dist to GPU Collider sphere={min_sphere_dist:.4f}m (r=0.220m)"
        )
        assert_true(min_z_f16 < 0.70 and min_sphere_dist > 0.218, "GN live timeline drape or GPU Collider failed")

        # Jump back to frame 1 -> must reset cleanly to rest Z = 0.78m!
        sc.frame_set(1)
        pts_f1_reset, _ = eval_gn_mesh_info(cloth)
        max_z_err = float(np.max(np.abs(pts_f1_reset[:, 2] - 0.78)))
        assert_true(max_z_err < 1e-4, f"GN timeline reset at frame 1 failed: max Z err={max_z_err}")

        # 14.2 Procedural Graph: 1-vert Dummy -> MeshGrid(11x11=121v) -> GPU Pin Positions + Field Stretchiness -> GPU Cloth Dynamics -> SubdivideMesh(441v)
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 18, 30

        dummy_me = bpy.data.meshes.new("Dummy1Vert")
        dummy_me.from_pydata([(0.0, 0.0, 0.0)], [], [])
        proc_ob = bpy.data.objects.new("ProceduralGnGarment", dummy_me)
        sc.collection.objects.link(proc_ob)
        bpy.context.view_layer.objects.active = proc_ob
        proc_ob.select_set(True)

        ng_cloth = ensure_gpu_cloth_dynamics_group()
        ng_pin = ensure_gpu_pin_positions_group()

        outer = bpy.data.node_groups.new("ProceduralGarmentTree", "GeometryNodeTree")
        outer.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        outer.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gout = outer.nodes.new("NodeGroupOutput")

        mgrid = outer.nodes.new("GeometryNodeMeshGrid")
        mgrid.inputs["Size X"].default_value = 0.50
        mgrid.inputs["Size Y"].default_value = 0.50
        mgrid.inputs["Vertices X"].default_value = 11
        mgrid.inputs["Vertices Y"].default_value = 11

        xform = outer.nodes.new("GeometryNodeTransform")
        xform.inputs["Translation"].default_value = (0.0, 0.0, 1.0)
        xform.inputs["Rotation"].default_value = (math.radians(85.0), 0.0, 0.0)  # Hanging banner

        # Pin top edge (Z > 1.20) via `GPU Pin Positions` node + make X > 0 stretchy via Field!
        in_pos = outer.nodes.new("GeometryNodeInputPosition")
        sep_xyz = outer.nodes.new("ShaderNodeSeparateXYZ")
        cmp_top = outer.nodes.new("FunctionNodeCompare")
        cmp_top.data_type = "FLOAT"
        cmp_top.operation = "GREATER_THAN"
        cmp_top.inputs[1].default_value = 1.20

        pin_node = outer.nodes.new("GeometryNodeGroup")
        pin_node.node_tree = ng_pin

        cmp_right = outer.nodes.new("FunctionNodeCompare")
        cmp_right.data_type = "FLOAT"
        cmp_right.operation = "GREATER_THAN"
        cmp_right.inputs[1].default_value = 0.02
        sw_stretch = outer.nodes.new("GeometryNodeSwitch")
        sw_stretch.input_type = "FLOAT"
        for s in sw_stretch.inputs:
            if s.enabled and s.name == "False":
                s.default_value = 0.0
            elif s.enabled and s.name == "True":
                s.default_value = 0.90

        cloth_node = outer.nodes.new("GeometryNodeGroup")
        cloth_node.node_tree = ng_cloth
        cloth_node.inputs["Mass"].default_value = 1.80
        cloth_node.inputs["Bendiness"].default_value = 0.50
        cloth_node.inputs["Linear Damping"].default_value = 6.0
        cloth_node.inputs["Self Collision"].default_value = False

        st_stress = outer.nodes.new("GeometryNodeStoreNamedAttribute")
        st_stress.domain = "POINT"
        st_stress.data_type = "FLOAT"
        st_stress.inputs["Name"].default_value = "stress_map"

        subd = outer.nodes.new("GeometryNodeSubdivideMesh")
        subd.inputs["Level"].default_value = 1

        outer.links.new(mgrid.outputs["Mesh"], xform.inputs["Geometry"])
        outer.links.new(in_pos.outputs["Position"], sep_xyz.inputs["Vector"])
        outer.links.new(sep_xyz.outputs["Z"], cmp_top.inputs[0])
        outer.links.new(cmp_top.outputs["Result"], pin_node.inputs["Selection"])
        outer.links.new(sep_xyz.outputs["X"], cmp_right.inputs[0])
        for s in sw_stretch.inputs:
            if s.enabled and s.name == "Switch":
                outer.links.new(cmp_right.outputs["Result"], s)
                break
        outer.links.new(xform.outputs["Geometry"], cloth_node.inputs["Geometry"])
        outer.links.new(pin_node.outputs["Pin Group"], cloth_node.inputs["Pin Group"])
        for s in sw_stretch.outputs:
            if s.enabled:
                outer.links.new(s, cloth_node.inputs["Stretchiness"])
                break
        outer.links.new(cloth_node.outputs["Geometry"], st_stress.inputs["Geometry"])
        for s in st_stress.inputs:
            if s.enabled and s.name == "Value":
                outer.links.new(cloth_node.outputs["Residual Error"], s)
                break
        outer.links.new(st_stress.outputs["Geometry"], subd.inputs["Mesh"])
        outer.links.new(subd.outputs["Mesh"], gout.inputs["Geometry"])

        mod_p = proc_ob.modifiers.new("ProcGarmentGN", "NODES")
        mod_p.node_group = outer
        proc_ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "proc_gn.pc2")

        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Procedural GN bake failed")
        sc.frame_set(18)
        pts_proc, stress_proc = eval_gn_mesh_info(proc_ob)
        assert_true(
            pts_proc.shape[0] == 441,
            f"Expected 441 downstream subdivided vertices (from 121 sim verts), got {pts_proc.shape[0]}",
        )
        left_min_z = float(pts_proc[pts_proc[:, 0] < -0.05, 2].min())
        right_min_z = float(pts_proc[pts_proc[:, 0] > 0.05, 2].min())
        max_stress = float(stress_proc.max()) if stress_proc is not None else 0.0
        print(
            f"  [GN Proc+Fields]   Output verts=441 (base=1) | F18 Z: stiff left={left_min_z:.3f}m vs stretchy right={right_min_z:.3f}m | peak Residual Error={max_stress:.3f}x"
        )
        assert_true(
            left_min_z - right_min_z > 0.025 and max_stress > 1.02,
            f"Procedural GN Field Stretchiness or Residual Error output failed (L={left_min_z:.3f}, R={right_min_z:.3f}, err={max_stress:.3f})",
        )
        assert_true(bpy.ops.gpuxpbd.free_bake() == {"FINISHED"}, "Free bake on GN garment failed")

        # 14.3 1-Click Conversion from Native Blender `Cloth Dynamics (Experimental)` Modifier
        clear_scene()
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=0.4)
        nat_ob = bpy.context.active_object
        nat_ob.vertex_groups.new(name="WaistPin").add([0, 5], 1.0, "REPLACE")
        fake_native = bpy.data.node_groups.new("Cloth Dynamics (Experimental)", "GeometryNodeTree")
        fake_native.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_np = fake_native.interface.new_socket("Pin Group", in_out="INPUT", socket_type="NodeSocketFloat")
        s_ns = fake_native.interface.new_socket("Stretchiness", in_out="INPUT", socket_type="NodeSocketFloat")
        s_nb = fake_native.interface.new_socket("Substeps", in_out="INPUT", socket_type="NodeSocketInt")
        fake_native.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

        nmod = nat_ob.modifiers.new("Cloth Dynamics", "NODES")
        nmod.node_group = fake_native
        slot_pin = getattr(nmod.properties.inputs, s_np.identifier)
        slot_pin.type = "ATTRIBUTE"
        slot_pin.attribute_name = "WaistPin"
        getattr(nmod.properties.inputs, s_ns.identifier).value = 0.15
        getattr(nmod.properties.inputs, s_nb.identifier).value = 20

        assert_true(bpy.ops.gpuxpbd.convert_native_cloth_gn() == {"FINISHED"}, "Native Cloth Dynamics conversion failed")
        conv_b = find_gn_cloth_binding(nat_ob)
        assert_true(
            conv_b is not None
            and conv_b.cloth_group.name == NG_CLOTH_DYNAMICS
            and conv_b.get_attribute_binding("Pin Group") == "WaistPin"
            and abs(float(conv_b.get_value("Stretchiness")) - 0.15) < 1e-5
            and int(conv_b.get_value("Substeps")) == 20,
            "Converted GPU Cloth Dynamics modifier did not preserve native sockets/attributes",
        )

    print("  [PASS] Native-style Geometry Nodes modifiers, procedural graph, Field weights, Residual Error & live timeline verified.")


def test_diagonal_bias_fold_and_triangulation_symmetry() -> None:
    print("\n=== [15/15] Testing Diagonal Bias Folding (No K4 Tetra-Lock / Saddle-Twist) & '/' vs '\\' Symmetry ===")

    def make_split_quad_grid(n: int, size: float, z0: float, slash_mode: str):
        xs = np.linspace(-0.5 * size, 0.5 * size, n, dtype=np.float32)
        ys = np.linspace(-0.5 * size, 0.5 * size, n, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        gz = np.full_like(gx, z0)
        verts = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float32)
        tris = []
        for r in range(n - 1):
            for c in range(n - 1):
                i0 = r * n + c
                i1 = i0 + 1
                i2 = (r + 1) * n + c
                i3 = i2 + 1
                if slash_mode == "SLASH":
                    # Split along +45° diagonal (i0 -> i3)
                    tris.append((i0, i1, i3))
                    tris.append((i0, i3, i2))
                else:
                    # Split along -45° diagonal (i1 -> i2)
                    tris.append((i0, i1, i2))
                    tris.append((i1, i3, i2))
        return verts, np.ascontiguousarray(tris, dtype=np.int32)

    n = 21
    size = 0.60
    z0 = 1.00
    # 15.1 Sharp -45° Crease Fold Across +45° Triangulated Quads (CUDA & Vulkan):
    # Pin the anti-diagonal (r + c == n - 1). Every quad crossing the crease is split along (i0 -> i3),
    # perpendicular to the pinned crease! With bilateral diagonals this locked into a rigid K4 sheet near Z~1.0m;
    # with unilateral tension-only dual diagonals, both free corners (-0.3,-0.3) and (+0.3,+0.3) fold cleanly down!
    v_slash, t_slash = make_split_quad_grid(n, size, z0, "SLASH")
    pins_crease = np.zeros(n * n, dtype=np.float32)
    for r in range(n):
        pins_crease[r * n + (n - 1 - r)] = 1.0

    has_cuda = query_gpu_device("CUDA").available
    has_metal = query_gpu_device("METAL").available
    primary_bk = "CUDA" if has_cuda else ("METAL" if has_metal else "AUTO")
    test_backends = (primary_bk, "VULKAN") if query_gpu_device("VULKAN").available else (primary_bk,)

    for bk in test_backends:
        solver = GpuClothSolver(v_slash, t_slash, pin_weights=pins_crease, weld_tolerance=0.0, backend=bk)
        try:
            p = GpuXpbdParams()
            p.substeps = 16
            p.constraint_iters = 4
            p.frame_dt = 1.0 / 24.0
            p.stretch_compliance = 1e-7   # Ultra-stiff inextensible woven fabric
            p.bend_compliance = 0.25      # Soft silk/cotton drape
            p.pin_compliance = 0.0
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.enable_tether = 0
            p.gravity[:] = (0.0, 0.0, -9.81)
            p.damping = 2.2
            p.max_speed = 20.0
            p.sleep_threshold = 0.0
            p.enable_self_collision = 1
            p.self_collision_interval = 1
            p.cloth_thickness = 0.002
            p.self_friction = 0.2
            p.enable_body_collision = 0
            p.enable_ground = 0
            solver.set_params(p)

            out = v_slash
            for _ in range(42):
                out = solver.step_frame(v_slash, None)

            c_lo = out[0]              # (-0.30, -0.30) free flap tip, arm length = 0.424m
            c_hi = out[n * n - 1]      # (+0.30, +0.30) free flap tip, arm length = 0.424m
            drop_lo = z0 - float(c_lo[2])
            drop_hi = z0 - float(c_hi[2])
            flap_sym_err = abs(drop_lo - drop_hi)
            # Anti-saddle-twist check: both tips lie on x == y symmetry plane, so |x - y| must stay ~0!
            twist_err = max(abs(float(c_lo[0] - c_lo[1])), abs(float(c_hi[0] - c_hi[1])))
            print(
                f"  [{bk:6s} 45° Cross-Diag Fold] Free corner drop: lo={drop_lo:.3f}m, hi={drop_hi:.3f}m (arm=0.424m) | "
                f"sym_err={flap_sym_err*1000:.2f}mm | twist_err={twist_err*1000:.2f}mm"
            )
            assert_true(
                drop_lo > 0.34 and drop_hi > 0.34,
                f"[{bk}] Diagonal fold locked! Expected >0.34m vertical drop on 0.424m flap, got {drop_lo:.3f}m / {drop_hi:.3f}m",
            )
            assert_true(twist_err < 0.003, f"[{bk}] Saddle-twist asymmetry detected: {twist_err*1000:.2f}mm")
        finally:
            solver.close()

    # 15.2 '/' (SLASH) vs '\' (BACKSLASH) Triangulation Direction Invariance on Pedestal Tablecloth Drape
    v_bslash, t_bslash = make_split_quad_grid(n, size, z0, "BACKSLASH")
    pins_center = np.zeros(n * n, dtype=np.float32)
    mid = n // 2
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            pins_center[(mid + dr) * n + (mid + dc)] = 1.0

    outs = {}
    for mode_key, (vm, tm) in (("SLASH", (v_slash, t_slash)), ("BACKSLASH", (v_bslash, t_bslash))):
        solver = GpuClothSolver(vm, tm, pin_weights=pins_center, weld_tolerance=0.0, backend=primary_bk)
        try:
            p = GpuXpbdParams()
            p.substeps = 16
            p.constraint_iters = 4
            p.frame_dt = 1.0 / 24.0
            p.stretch_compliance = 1e-6
            p.bend_compliance = 0.08
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.enable_tether = 1
            p.tether_max_scale = 1.05
            p.tether_stiffness = 0.85
            p.gravity[:] = (0.0, 0.0, -9.81)
            p.damping = 2.0
            p.max_speed = 20.0
            p.enable_self_collision = 0
            p.enable_body_collision = 0
            p.enable_ground = 0
            solver.set_params(p)
            res = vm
            for _ in range(36):
                res = solver.step_frame(vm, None)
            outs[mode_key] = res.copy()
        finally:
            solver.close()

    rms_tri_diff = float(np.sqrt(np.mean(np.sum((outs["SLASH"] - outs["BACKSLASH"]) ** 2, axis=1))))
    c00, c01, c10, c11 = outs["SLASH"][0], outs["SLASH"][n - 1], outs["SLASH"][(n - 1) * n], outs["SLASH"][n * n - 1]
    corner_z_spread = float(np.max([c00[2], c01[2], c10[2], c11[2]]) - np.min([c00[2], c01[2], c10[2], c11[2]]))
    print(
        f"  [Slash vs Backslash Invariance] '/' vs '\\' RMS diff={rms_tri_diff*1000:.3f}mm | "
        f"4-corner Z spread={corner_z_spread*1000:.3f}mm"
    )
    assert_true(rms_tri_diff < 0.0015, f"Expected '/' vs '\\' triangulation RMS diff < 1.5mm, got {rms_tri_diff*1000:.3f}mm")
    assert_true(corner_z_spread < 0.0015, f"Expected 4-corner Z symmetry < 1.5mm, got {corner_z_spread*1000:.3f}mm")
    print("  [PASS] Diagonal bias folding (zero K4 tetra-lock / saddle-twist) & '/' vs '\\' symmetry verified.")


def test_realtime_optimizations_adaptive_and_grab() -> None:
    print("\n=== [16/16] Testing Real-Time Fast Paths, GPU Stretch Ratios, Adaptive FPS & 3D Cloth Grab ===")
    from gpu_xpbd_cloth.core.binding import GpuClothSolver, GpuXpbdParams, query_gpu_device
    from gpu_xpbd_cloth.core.realtime import AdaptiveStepController, ClothGrabSession
    from gpu_xpbd_cloth.geonodes import (
        ATTR_STRETCH_RATIO,
        close_gn_timeline_session,
        find_gn_cloth_binding,
    )

    avail_backends = [b for b in ("CUDA", "VULKAN", "METAL") if query_gpu_device(b).available]

    # 16.1 Stationary Collider & Pin Fast-Path Bit-Exactness + Moving->Static Collider Transition
    nx, ny = 15, 15
    xs, ys = np.meshgrid(np.linspace(-0.25, 0.25, nx), np.linspace(-0.25, 0.25, ny))
    verts_c = np.ascontiguousarray(
        np.stack([xs.ravel(), ys.ravel(), np.full_like(xs, 0.72).ravel()], axis=-1), dtype=np.float32
    )
    tris_list = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            i0 = r * nx + c
            tris_list.append((i0, i0 + 1, i0 + nx + 1))
            tris_list.append((i0, i0 + nx + 1, i0 + nx))
    tris_c = np.ascontiguousarray(tris_list, dtype=np.int32)
    pins_top = np.zeros(nx * ny, dtype=np.float32)
    pins_top[:nx] = 1.0

    clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.18, location=(0.0, 0.0, 0.45))
    sph_ob = bpy.context.active_object
    dg = bpy.context.evaluated_depsgraph_get()
    ev_me = sph_ob.evaluated_get(dg).to_mesh()
    ev_me.calc_loop_triangles()
    cv0 = np.empty(len(ev_me.vertices) * 3, dtype=np.float32)
    ev_me.vertices.foreach_get("co", cv0)
    cv0 = (cv0.reshape((-1, 3)) + np.array([0.0, 0.0, 0.45], dtype=np.float32)).astype(np.float32)
    ct0 = np.empty(len(ev_me.loop_triangles) * 3, dtype=np.int32)
    ev_me.loop_triangles.foreach_get("vertices", ct0)
    ct0 = ct0.reshape((-1, 3))
    sph_ob.evaluated_get(dg).to_mesh_clear()

    for bk in avail_backends:
        with GpuClothSolver(verts_c, tris_c, pin_weights=pins_top, collider_verts=cv0, collider_tris=ct0, weld_tolerance=0.0, backend=bk) as s_none, \
             GpuClothSolver(verts_c, tris_c, pin_weights=pins_top, collider_verts=cv0, collider_tris=ct0, weld_tolerance=0.0, backend=bk) as s_same:
            p = GpuXpbdParams()
            p.substeps = 10
            p.constraint_iters = 3
            p.frame_dt = 1.0 / 30.0
            p.stretch_compliance = 0.08  # Elastic so GPU vertex stretch ratios > 1.0
            p.bend_compliance = 0.10
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.enable_tether = 0
            p.gravity[:] = (0.0, 0.0, -9.81)
            p.damping = 2.0
            p.max_speed = 20.0
            p.enable_self_collision = 1
            p.self_collision_interval = 1
            p.cloth_thickness = 0.0025
            p.enable_body_collision = 1
            p.collision_margin = 0.006
            s_none.set_params(p)
            s_same.set_params(p)

            out_a = verts_c
            out_b = verts_c
            for _ in range(12):
                out_a = s_none.step_frame(None, None, copy=True)
                out_b = s_same.step_frame(verts_c, cv0, copy=True)
            diff_fast = float(np.max(np.abs(out_a - out_b)))
            assert_true(diff_fast == 0.0, f"[{bk}] Stationary None vs identical-array fast path differed: {diff_fast:.3e}")

            # Verify GPU per-vertex stretch ratios (`get_vertex_stretch_ratios`)
            v_ratios = s_none.get_vertex_stretch_ratios(copy=True)
            assert_true(
                v_ratios.shape == (nx * ny,) and float(v_ratios.min()) >= 1.0 and float(v_ratios.max()) > 1.03,
                f"[{bk}] Invalid GPU vertex stretch ratios: min={v_ratios.min():.4f}, max={v_ratios.max():.4f}",
            )

            # Moving -> Stationary collider transition check (`coll_stationary_ready` settle)
            cv_moved = cv0 + np.array([0.0, 0.06, 0.02], dtype=np.float32)
            _ = s_same.step_frame(verts_c, cv_moved)
            out_settle1 = s_same.step_frame(None, None, copy=True)
            out_settle2 = s_same.step_frame(verts_c, cv_moved, copy=True)
            assert_true(
                np.all(np.isfinite(out_settle1)) and np.all(np.isfinite(out_settle2)),
                f"[{bk}] NaN/Inf after moving->stationary collider transition",
            )

    # 16.2 Interactive 3D Cloth Grabbing (`ClothGrabSession` + `solver.set_pin_weights`) across Backends
    for bk in avail_backends:
        # Hanging banner in XZ plane (pinned along top row Z=1.0)
        bx, bz = np.meshgrid(np.linspace(-0.20, 0.20, 11), np.linspace(1.00, 0.60, 11))
        banner_v = np.ascontiguousarray(
            np.stack([bx.ravel(), np.zeros_like(bx).ravel(), bz.ravel()], axis=-1), dtype=np.float32
        )
        b_tris = []
        for r in range(10):
            for c in range(10):
                i0 = r * 11 + c
                b_tris.append((i0, i0 + 1, i0 + 12))
                b_tris.append((i0, i0 + 12, i0 + 11))
        b_tris_np = np.ascontiguousarray(b_tris, dtype=np.int32)
        base_pins = np.zeros(121, dtype=np.float32)
        base_pins[:11] = 1.0

        with GpuClothSolver(banner_v, b_tris_np, pin_weights=base_pins, weld_tolerance=0.0, backend=bk) as gs:
            p = GpuXpbdParams()
            p.substeps = 12
            p.constraint_iters = 3
            p.frame_dt = 1.0 / 60.0
            p.stretch_compliance = 1e-5
            p.bend_compliance = 0.05
            p.pin_compliance = 1e-5
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.enable_tether = 1
            p.tether_max_scale = 1.06
            p.tether_stiffness = 0.85
            p.gravity[:] = (0.0, 0.0, -9.81)
            p.damping = 2.0
            p.max_speed = 25.0
            gs.set_params(p)

            cur_w = gs.step_frame(banner_v, None, copy=True)
            grab = ClothGrabSession()
            # Shoot picking ray from (0.20, -1.0, 0.60) along +Y to hit bottom-right corner (idx 120 at (0.20, 0.0, 0.60))
            ray_orig = np.array([0.20, -1.0, 0.60], dtype=np.float32)
            ray_dir0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            merged = grab.begin_pick(cur_w, base_pins, ray_orig, ray_dir0, radius=0.09)
            assert_true(merged is not None and grab.active and 120 in grab.grab_indices, f"[{bk}] Raycast pick missed corner 120")
            gs.set_pin_weights(merged)

            pin_targets = banner_v.copy()
            # Step 1 at initial ray must NOT yank/pop corner away from cur_w[120]!
            grab.update_target(pin_targets, ray_orig, ray_dir0)
            after_pick = gs.step_frame(pin_targets, None, copy=True)
            first_step_jump = float(np.linalg.norm(after_pick[120] - cur_w[120]))
            assert_true(first_step_jump < 0.015, f"[{bk}] Grab popped on first frame: {first_step_jump*1000:.2f}mm")

            # Drag corner +0.24m along +Y (move ray origin +0.24m along +Y while keeping ray_dir)
            dragged = after_pick
            for s_i in range(1, 15):
                alpha_d = s_i / 14.0
                grab.update_target(pin_targets, ray_orig + np.array([0.0, 0.24 * alpha_d, 0.08 * alpha_d], dtype=np.float32), ray_dir0)
                dragged = gs.step_frame(pin_targets, None, copy=True)
            pulled_y = float(dragged[120, 1])

            # Release grab -> restore base_pins & let gravity swing corner back toward Y=0
            gs.set_pin_weights(grab.end_grab(base_pins))
            released = dragged
            for _ in range(18):
                released = gs.step_frame(banner_v, None, copy=True)
            released_y = float(released[120, 1])
            print(
                f"  [{bk:6s} 3D Cloth Grab]   1st-frame jump={first_step_jump*1000:.2f}mm | "
                f"dragged corner Y={pulled_y:.3f}m (target=0.240m) -> released swing Y={released_y:.3f}m"
            )
            assert_true(
                pulled_y > 0.19 and released_y < pulled_y - 0.05,
                f"[{bk}] 3D cloth grab or release failed: pulled_y={pulled_y:.3f}, released_y={released_y:.3f}",
            )

    # 16.3 On-Demand Carrier Attribute Skipping (`needs_residual_error() == False`) & Adaptive Hysteresis
    clear_scene()
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 8
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=0.4, location=(0.0, 0.0, 0.8))
    gn_ob = bpy.context.active_object
    gn_ob.vertex_groups.new(name="Pin").add([0, 8], 1.0, "REPLACE")
    assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="CLOTH") == {"FINISHED"}, "add_gn_modifier failed")
    gn_b = find_gn_cloth_binding(gn_ob)
    assert_true(gn_b is not None and not gn_b.needs_residual_error(), "Unbound top-level modifier should not request Residual Error")
    sc.frame_set(1)
    sc.frame_set(2)
    sc.frame_set(3)
    car = gn_b.get_carrier_object()
    assert_true(
        car is not None and ATTR_STRETCH_RATIO not in car.data.attributes,
        "Carrier mesh should omit _gpuxpbd_stretch_ratio when Residual Error output is unused!",
    )
    close_gn_timeline_session()

    ctrl = AdaptiveStepController()
    assert_true(ctrl.resolve(16, 3, 1, enabled=True) == (16, 3, 1), "Initial tier 0 mismatch")
    # Feed heavy 45ms frames against 30 FPS (33.3ms budget) -> steps down to Tier 1, then holds during cooldown
    ctrl.record_frame_ms(48.0, enabled=True, target_fps=30)
    assert_true(ctrl.tier == 1 and ctrl.resolve(16, 3, 1, enabled=True) == (12, 3, 1), f"Expected Tier 1 (12,3,1), got tier={ctrl.tier}")
    for _ in range(3):
        ctrl.record_frame_ms(48.0, enabled=True, target_fps=30)
    assert_true(ctrl.tier == 1, "Cooldown hysteresis failed to prevent rapid tier oscillation")
    for _ in range(5):
        ctrl.record_frame_ms(48.0, enabled=True, target_fps=30)
    assert_true(ctrl.tier == 2 and ctrl.resolve(16, 3, 1, enabled=True) == (8, 2, 2), f"Expected Tier 2 (8,2,2), got tier={ctrl.tier}")
    assert_true(ctrl.resolve(16, 3, 1, enabled=False) == (16, 3, 1) and ctrl.tier == 0, "Disabling adaptive did not restore full substeps")

    print("  [PASS] Stationary fast paths, GPU per-vertex stretch ratios, 3D cloth grabbing & adaptive FPS verified.")


def _compute_signed_mesh_volume(verts: np.ndarray, tris: np.ndarray) -> float:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))


def test_xpbd_pressure_damping_fields_effectors_and_colliders() -> None:
    print("\n=== [17/17] Testing XPBD Pressure/Volume, Constraint Damping, Force Fields, Shrink/Mass Fields & Per-Collider Props ===")
    from gpu_xpbd_cloth.core.binding import GpuClothSolver, GpuXpbdParams, query_gpu_device
    from gpu_xpbd_cloth.geonodes import (
        close_gn_timeline_session,
        ensure_gpu_cloth_dynamics_group,
        ensure_gpu_collider_group,
        find_gn_cloth_binding,
    )

    avail_backends = [b for b in ("CUDA", "VULKAN", "METAL") if query_gpu_device(b).available]
    assert_true(len(avail_backends) >= 1, "Expected at least one GPU backend")

    def eval_coords(ob: bpy.types.Object, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(deps)
        ev = ev_ob.to_mesh()
        try:
            arr = np.empty(len(ev.vertices) * 3, dtype=np.float32)
            ev.vertices.foreach_get("co", arr)
            mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
            pts = arr.reshape((-1, 3))
            return pts @ mw[:3, :3].T + mw[:3, 3]
        finally:
            ev_ob.to_mesh_clear()

    # 17.1 Closed-Mesh XPBD Volume Preservation & Inflation + Open-Mesh Surface Overpressure (CUDA & Vulkan)
    # Subdivided closed pillow cushion (0.50m x 0.50m x 0.14m): flat faces collapse completely when unpressurized!
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pil_ob = bpy.context.active_object
    pil_ob.scale = (0.50, 0.50, 0.14)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    sub_m = pil_ob.modifiers.new("Sub", "SUBSURF")
    sub_m.subdivision_type = "SIMPLE"
    sub_m.levels = 3
    dg = bpy.context.evaluated_depsgraph_get()
    ev_pil = pil_ob.evaluated_get(dg).to_mesh()
    ev_pil.calc_loop_triangles()
    sph_v = np.empty(len(ev_pil.vertices) * 3, dtype=np.float32)
    ev_pil.vertices.foreach_get("co", sph_v)
    sph_v = (sph_v.reshape((-1, 3)) + np.array([0.0, 0.0, 0.12], dtype=np.float32)).astype(np.float32)
    sph_t = np.empty(len(ev_pil.loop_triangles) * 3, dtype=np.int32)
    ev_pil.loop_triangles.foreach_get("vertices", sph_t)
    sph_t = sph_t.reshape((-1, 3))
    pil_ob.evaluated_get(dg).to_mesh_clear()
    rest_vol = _compute_signed_mesh_volume(sph_v, sph_t)

    vol_results = {}
    for bk in avail_backends:
        for mode_name, en_p, v_scale, st_comp in (
            ("deflated", 0, 1.0, 1e-4),
            ("preserved", 1, 1.0, 1e-4),
            ("inflated", 1, 1.40, 0.06),
        ):
            with GpuClothSolver(sph_v, sph_t, weld_tolerance=1e-4, backend=bk) as s_vol:
                p = GpuXpbdParams()
                p.substeps = 16
                p.constraint_iters = 4
                p.frame_dt = 1.0 / 30.0
                p.stretch_compliance = st_comp
                p.bend_compliance = 2.0  # Soft pillow fabric: collapses flat without internal volume constraint
                p.shrink_factor = 1.0
                p.sor_omega = 1.05
                p.gravity[:] = (0.0, 0.0, -9.81)
                p.damping = 2.0
                p.max_speed = 25.0
                p.enable_ground = 1
                p.ground_z = 0.0
                p.ground_friction = 0.4
                p.enable_pressure = en_p
                p.pressure = 0.0
                p.volume_scale = v_scale
                p.volume_compliance = 1e-6
                s_vol.set_params(p)
                out_v = sph_v
                for _ in range(32):
                    out_v = s_vol.step_frame(None, None, copy=True)
                vol_results[(bk, mode_name)] = (
                    out_v,
                    float(out_v[:, 2].max() - out_v[:, 2].min()),
                    _compute_signed_mesh_volume(out_v, sph_t) / rest_vol,
                )

        _, h_def, vr_def = vol_results[(bk, "deflated")]
        _, h_pre, vr_pre = vol_results[(bk, "preserved")]
        _, h_inf, vr_inf = vol_results[(bk, "inflated")]
        print(
            f"  [{bk:6s} Closed Volume XPBD] deflated: H={h_def:.3f}m, V/V0={vr_def:.3f} | "
            f"preserved: H={h_pre:.3f}m, V/V0={vr_pre:.3f} | inflated(1.4x): H={h_inf:.3f}m, V/V0={vr_inf:.3f}"
        )
        assert_true(
            h_def < 0.05 and h_pre > 0.13 and abs(vr_pre - 1.0) < 0.06 and vr_inf > 1.25,
            f"[{bk}] Closed-mesh XPBD volume constraint failed: def=({h_def:.3f},{vr_def:.3f}), pre=({h_pre:.3f},{vr_pre:.3f}), inf=({h_inf:.3f},{vr_inf:.3f})",
        )

    if "CUDA" in avail_backends and "VULKAN" in avail_backends:
        rms_vol_parity = float(
            np.sqrt(np.mean(np.sum((vol_results[("CUDA", "preserved")][0] - vol_results[("VULKAN", "preserved")][0]) ** 2, axis=1)))
        )
        assert_true(rms_vol_parity < 0.004, f"CUDA vs Vulkan closed-volume parity drift too high: {rms_vol_parity*1000:.2f}mm")

    # Open-mesh surface overpressure billow (4-corner pinned sail in XZ plane)
    sx, sz = np.meshgrid(np.linspace(-0.25, 0.25, 13), np.linspace(0.50, 1.00, 13))
    sail_v = np.ascontiguousarray(np.stack([sx.ravel(), np.zeros_like(sx).ravel(), sz.ravel()], axis=-1), dtype=np.float32)
    sail_tris = []
    for r in range(12):
        for c in range(12):
            i0 = r * 13 + c
            sail_tris.append((i0, i0 + 1, i0 + 14))
            sail_tris.append((i0, i0 + 14, i0 + 13))
    sail_t = np.ascontiguousarray(sail_tris, dtype=np.int32)
    sail_pins = np.zeros(169, dtype=np.float32)
    for idx_c in (0, 12, 12 * 13, 168):
        sail_pins[idx_c] = 1.0

    for bk in avail_backends:
        with GpuClothSolver(sail_v, sail_t, pin_weights=sail_pins, weld_tolerance=0.0, backend=bk) as s_sail:
            p = GpuXpbdParams()
            p.substeps = 12
            p.constraint_iters = 3
            p.frame_dt = 1.0 / 30.0
            p.stretch_compliance = 0.002
            p.bend_compliance = 0.05
            p.shrink_factor = 1.0
            p.sor_omega = 1.05
            p.hard_pin_mode = 1
            p.gravity[:] = (0.0, 0.0, 0.0)
            p.damping = 3.0
            p.max_speed = 25.0
            p.enable_pressure = 1
            p.pressure = 35.0
            s_sail.set_params(p)
            out_s = sail_v
            for _ in range(20):
                out_s = s_sail.step_frame(sail_v, None, copy=True)
            billow_y = abs(float(out_s[6 * 13 + 6, 1]))
            assert_true(billow_y > 0.05, f"[{bk}] Open sail pressure billow too small: |Y|={billow_y:.4f}m")

    # 17.2 XPBD Constraint-Space Rayleigh Damping: Zero Rigid Free-Fall Drag + Elastic Bounce Suppression
    for bk in avail_backends:
        # (a) Unpinned rigid free-fall: constraint_damping=0 vs constraint_damping=2.5 must fall identically!
        z_drops = []
        for cdamp_val in (0.0, 2.5):
            with GpuClothSolver(sail_v, sail_t, weld_tolerance=0.0, backend=bk) as s_ff:
                p = GpuXpbdParams()
                p.substeps = 12
                p.constraint_iters = 3
                p.frame_dt = 1.0 / 30.0
                p.stretch_compliance = 1e-5
                p.bend_compliance = 0.02
                p.shrink_factor = 1.0
                p.sor_omega = 1.05
                p.gravity[:] = (0.0, 0.0, -9.81)
                p.damping = 0.0
                p.constraint_damping = cdamp_val
                p.max_speed = 50.0
                s_ff.set_params(p)
                out_ff = sail_v
                for _ in range(15):
                    out_ff = s_ff.step_frame(None, None, copy=True)
                z_drops.append(float(sail_v[:, 2].mean() - out_ff[:, 2].mean()))
        ff_diff = abs(z_drops[0] - z_drops[1])
        assert_true(ff_diff < 1e-4, f"[{bk}] Constraint damping slowed rigid free-fall! diff={ff_diff:.3e}m")

        # (b) Top-pinned elastic sheet bounce oscillation: constraint_damping=1.8 damps bounce velocity!
        top_pins = np.zeros(169, dtype=np.float32)
        top_pins[12 * 13 :] = 1.0
        osc_stds = []
        for cdamp_val in (0.0, 1.8):
            with GpuClothSolver(sail_v, sail_t, pin_weights=top_pins, weld_tolerance=0.0, backend=bk) as s_osc:
                p = GpuXpbdParams()
                p.substeps = 12
                p.constraint_iters = 3
                p.frame_dt = 1.0 / 30.0
                p.stretch_compliance = 0.18
                p.bend_compliance = 0.05
                p.shrink_factor = 1.0
                p.sor_omega = 1.05
                p.hard_pin_mode = 1
                p.enable_tether = 0
                p.gravity[:] = (0.0, 0.0, -9.81)
                p.damping = 0.05
                p.constraint_damping = cdamp_val
                p.max_speed = 25.0
                s_osc.set_params(p)
                hem_z_hist = []
                for step_i in range(45):
                    out_o = s_osc.step_frame(sail_v, None, copy=True)
                    if step_i >= 20:
                        hem_z_hist.append(float(out_o[:13, 2].mean()))
                osc_stds.append(float(np.std(hem_z_hist)))
        print(
            f"  [{bk:6s} Constraint Damping] Free-fall diff={ff_diff*1000:.4f}mm | "
            f"Elastic bounce std: cdamp=0 -> {osc_stds[0]*1000:.2f}mm vs cdamp=1.8 -> {osc_stds[1]*1000:.2f}mm"
        )
        assert_true(
            osc_stds[1] < osc_stds[0] * 0.45,
            f"[{bk}] Constraint damping failed to damp elastic bounce: {osc_stds[0]:.4f} vs {osc_stds[1]:.4f}",
        )

    # 17.3 Spatial Blender Force Fields (`FORCE`, `VORTEX`, `TURBULENCE`), Per-Vertex Shrink/Mass & Per-Collider Margin/Friction
    with tempfile.TemporaryDirectory() as tmpdir:
        # (a) Blender Spatial Force Fields (`FORCE` point attraction + `TURBULENCE` + `VORTEX`)
        def run_banner_with_effector(eff_type: str, loc, strength: float, **extra_fld) -> np.ndarray:
            clear_scene()
            sc = bpy.context.scene
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 18, 30
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=0.50, location=(0.0, 0.0, 0.80))
            ban = bpy.context.active_object
            ban.rotation_euler = (math.radians(90.0), 0.0, 0.0)
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            top_ids = [v.index for v in ban.data.vertices if v.co.z > 0.23]
            ban.vertex_groups.new(name="Pin").add(top_ids, 1.0, "REPLACE")
            ban.gpuxpbd.role = "CLOTH"
            ban.gpuxpbd.pin_group = "Pin"
            ban.gpuxpbd.damping = 1.5
            ban.gpuxpbd.enable_body_collision = False
            ban.gpuxpbd.enable_self_collision = False
            ban.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"eff_{eff_type}.pc2")

            eff_ob = bpy.data.objects.new(f"Eff_{eff_type}", None)
            eff_ob.location = loc
            sc.collection.objects.link(eff_ob)
            bpy.context.view_layer.objects.active = eff_ob
            bpy.ops.object.forcefield_toggle()
            eff_ob.field.type = eff_type
            eff_ob.field.strength = strength
            for k_f, v_f in extra_fld.items():
                setattr(eff_ob.field, k_f, v_f)

            bpy.context.view_layer.objects.active = ban
            ban.select_set(True)
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"Force field {eff_type} bake failed")
            return eval_coords(ban, 18)

        pts_force = run_banner_with_effector("FORCE", (0.0, 0.45, 0.70), -18.0)
        pts_vortex = run_banner_with_effector("VORTEX", (0.0, 0.0, 0.70), 16.0, inflow=0.3)
        pts_turb = run_banner_with_effector("TURBULENCE", (0.0, 0.0, 0.70), 20.0, size=0.22)

        mean_y_force = float(pts_force[:, 1].mean())
        vortex_y_span = float(pts_vortex[:, 1].max() - pts_vortex[:, 1].min())
        turb_y_std = float(np.std(pts_turb[:, 1]))
        print(
            f"  [Spatial Force Fields]  FORCE attract mean Y=+{mean_y_force:.3f}m | "
            f"VORTEX Y-twist span={vortex_y_span:.3f}m | TURBULENCE Y-std={turb_y_std:.3f}m"
        )
        assert_true(mean_y_force > 0.05, f"FORCE attraction effector failed: mean_y={mean_y_force:.4f}m")
        assert_true(vortex_y_span > 0.06, f"VORTEX swirl effector failed: y_span={vortex_y_span:.4f}m")
        assert_true(turb_y_std > 0.015, f"TURBULENCE effector failed: y_std={turb_y_std:.4f}m")

        # (b) Geometry Nodes Per-Vertex `Shrink` & `Mass` Fields + Newly Exposed Advanced Sockets
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 22, 30

        ng_cloth = ensure_gpu_cloth_dynamics_group()
        expected_new_sockets = {
            "SOR Relaxation",
            "Self-Coll Stride",
            "Sewing Compliance",
            "Seam Gap Scale",
            "Soft Pin Compliance",
            "LRA Tethers",
            "Max Geodesic Stretch",
            "Tether Stiffness",
            "Pressure",
            "Pressure Strength",
            "Target Volume Scale",
            "Volume Compliance",
            "Constraint Damping",
            "Air Lift",
        }
        sock_names = {
            it.name for it in ng_cloth.interface.items_tree if getattr(it, "item_type", "") == "SOCKET"
        }
        missing_socks = expected_new_sockets - sock_names
        assert_true(not missing_socks, f"Missing newly exposed GN sockets: {missing_socks}")

        dummy_me = bpy.data.meshes.new("ShrinkFieldDummy")
        dummy_me.from_pydata([(0.0, 0.0, 0.0)], [], [])
        sh_ob = bpy.data.objects.new("GnShrinkMassCloth", dummy_me)
        sc.collection.objects.link(sh_ob)
        bpy.context.view_layer.objects.active = sh_ob
        sh_ob.select_set(True)

        outer = bpy.data.node_groups.new("ShrinkMassFieldTree", "GeometryNodeTree")
        outer.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        outer.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gout = outer.nodes.new("NodeGroupOutput")

        mgrid = outer.nodes.new("GeometryNodeMeshGrid")
        mgrid.inputs["Size X"].default_value = 0.60
        mgrid.inputs["Size Y"].default_value = 0.45
        mgrid.inputs["Vertices X"].default_value = 15
        mgrid.inputs["Vertices Y"].default_value = 12

        xform = outer.nodes.new("GeometryNodeTransform")
        xform.inputs["Translation"].default_value = (0.0, 0.0, 1.0)
        xform.inputs["Rotation"].default_value = (math.radians(90.0), 0.0, 0.0)

        in_pos = outer.nodes.new("GeometryNodeInputPosition")
        sep = outer.nodes.new("ShaderNodeSeparateXYZ")
        cmp_top = outer.nodes.new("FunctionNodeCompare")
        cmp_top.data_type = "FLOAT"
        cmp_top.operation = "GREATER_THAN"
        cmp_top.inputs[1].default_value = 1.20

        cmp_left = outer.nodes.new("FunctionNodeCompare")
        cmp_left.data_type = "FLOAT"
        cmp_left.operation = "LESS_THAN"
        cmp_left.inputs[1].default_value = -0.02

        # Left half: Shrink=0.62 & Mass=0.08 (lightweight gathered cuff) | Right half: Shrink=1.25 & Mass=1.60 (heavy flared hem)
        sw_sh = outer.nodes.new("GeometryNodeSwitch")
        sw_sh.input_type = "FLOAT"
        sw_ms = outer.nodes.new("GeometryNodeSwitch")
        sw_ms.input_type = "FLOAT"
        for s in sw_sh.inputs:
            if s.enabled and s.name == "True":
                s.default_value = 0.62
            elif s.enabled and s.name == "False":
                s.default_value = 1.25
        for s in sw_ms.inputs:
            if s.enabled and s.name == "True":
                s.default_value = 0.08
            elif s.enabled and s.name == "False":
                s.default_value = 1.60

        cnode = outer.nodes.new("GeometryNodeGroup")
        cnode.node_tree = ng_cloth
        cnode.inputs["Stretchiness"].default_value = 0.08
        cnode.inputs["Bendiness"].default_value = 0.40
        cnode.inputs["Constraint Damping"].default_value = 0.8
        cnode.inputs["LRA Tethers"].default_value = False
        cnode.inputs["Self Collision"].default_value = False

        outer.links.new(mgrid.outputs["Mesh"], xform.inputs["Geometry"])
        outer.links.new(in_pos.outputs["Position"], sep.inputs["Vector"])
        outer.links.new(sep.outputs["Z"], cmp_top.inputs[0])
        outer.links.new(sep.outputs["X"], cmp_left.inputs[0])
        for sw in (sw_sh, sw_ms):
            for s in sw.inputs:
                if s.enabled and s.name == "Switch":
                    outer.links.new(cmp_left.outputs["Result"], s)
                    break
        outer.links.new(xform.outputs["Geometry"], cnode.inputs["Geometry"])
        outer.links.new(cmp_top.outputs["Result"], cnode.inputs["Pin Group"])
        for s in sw_sh.outputs:
            if s.enabled:
                outer.links.new(s, cnode.inputs["Shrink"])
                break
        for s in sw_ms.outputs:
            if s.enabled:
                outer.links.new(s, cnode.inputs["Mass"])
                break
        outer.links.new(cnode.outputs["Geometry"], gout.inputs["Geometry"])

        mod_sm = sh_ob.modifiers.new("GnShrinkMass", "NODES")
        mod_sm.node_group = outer
        sh_ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / "gn_shrink_mass.pc2")
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "GN Shrink/Mass Field bake failed")
        pts_sm = eval_coords(sh_ob, 22)
        z_left_gathered = float(pts_sm[pts_sm[:, 0] < -0.08, 2].min())
        z_right_heavy = float(pts_sm[pts_sm[:, 0] > 0.08, 2].min())
        print(
            f"  [GN Shrink+Mass Fields] F22 min Z: gathered light left={z_left_gathered:.3f}m vs flared heavy right={z_right_heavy:.3f}m"
        )
        assert_true(
            z_left_gathered > 0.82 and z_left_gathered - z_right_heavy > 0.08,
            f"Per-vertex Shrink & Mass Fields did not differentiate halves: L={z_left_gathered:.3f}, R={z_right_heavy:.3f}",
        )

        # (c) Per-Collider `GPU Collider` `Margin` & `Friction` Wiring (Ice Ramp vs High-Grip Thick-Margin Solid Ramp)
        #     + Properties Panel `shrink_group` & `mass_group` verification
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 28, 30
        ng_coll = ensure_gpu_collider_group()
        tilt = math.radians(26.0)  # tan(26°) = 0.488: slides at friction=0.0, grips at friction=1.6!

        def make_ramp(name: str, x_pos: float, margin_val: float, fric_val: float):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_pos, 0.0, 0.45))
            rmp = bpy.context.active_object
            rmp.name = name
            rmp.scale = (0.70, 1.40, 0.06)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            rmp.rotation_euler = (tilt, 0.0, 0.0)
            assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER") == {"FINISHED"}, "Collider mod failed")
            cmod = rmp.modifiers[-1]
            smap = {it.name: it.identifier for it in ng_coll.interface.items_tree if getattr(it, "item_type", "") == "SOCKET"}
            getattr(cmod.properties.inputs, smap["Margin"]).value = margin_val
            getattr(cmod.properties.inputs, smap["Friction"]).value = fric_val
            return rmp

        make_ramp("IceRamp", -0.80, 0.004, 0.0)
        make_ramp("GripThickRamp", 0.80, 0.032, 1.6)

        ramp_n = np.array([0.0, -math.sin(tilt), math.cos(tilt)], dtype=np.float32)

        def make_patch(name: str, x_pos: float, n_clear: float):
            # Top face of 0.06m-thick slab (size=1.0 * scale.z=0.06 -> half-thickness 0.03m) is at +0.03m * ramp_n
            center = np.array([x_pos, 0.0, 0.45], dtype=np.float32) + ramp_n * (0.03 + n_clear)
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.22, location=tuple(center))
            pch = bpy.context.active_object
            pch.name = name
            pch.rotation_euler = (tilt, 0.0, 0.0)
            pch.gpuxpbd.role = "CLOTH"
            pch.gpuxpbd.body_friction = 0.80
            pch.gpuxpbd.collision_margin = 0.005  # GripThickRamp overrides this to 0.032m!
            pch.gpuxpbd.damping = 0.5
            pch.gpuxpbd.collide_other_garments = True
            pch.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"{name}.pc2")
            return pch

        p_ice = make_patch("PatchIce", -0.80, 0.015)
        p_grip = make_patch("PatchGrip", 0.80, 0.045)
        # Also assign `shrink_group` on PatchGrip to verify Properties Panel per-vertex Shrink Group!
        p_grip.vertex_groups.new(name="CuffShrink").add(list(range(len(p_grip.data.vertices))), 1.0, "REPLACE")
        p_grip.gpuxpbd.shrink_group = "CuffShrink"
        p_grip.gpuxpbd.shrink_scale = 0.80

        bpy.context.view_layer.objects.active = p_ice
        assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, "Dual ramp per-collider bake failed")

        c_ice_1, c_ice_28 = eval_coords(p_ice, 1), eval_coords(p_ice, 28)
        c_grip_1, c_grip_28 = eval_coords(p_grip, 1), eval_coords(p_grip, 28)
        ice_slide = float(np.linalg.norm(c_ice_28.mean(0) - c_ice_1.mean(0)))
        grip_slide = float(np.linalg.norm(c_grip_28.mean(0) - c_grip_1.mean(0)))
        grip_span_ratio = float((c_grip_28[:, 0].max() - c_grip_28[:, 0].min()) / 0.22)

        top_face_o = np.array([0.80, 0.0, 0.45], dtype=np.float32) + ramp_n * 0.03
        grip_clearance = float(np.dot(c_grip_28.mean(0) - top_face_o, ramp_n))
        print(
            f"  [Per-Collider Props]    Ice(f=0.0,m=4mm) slide={ice_slide:.3f}m vs Grip(f=1.6,m=32mm) slide={grip_slide:.3f}m | "
            f"Grip clearance={grip_clearance*1000:.1f}mm | ShrinkGrp span={grip_span_ratio:.3f}x"
        )
        assert_true(
            ice_slide > 0.22 and grip_slide < 0.045 and grip_clearance > 0.032 and 0.76 <= grip_span_ratio <= 0.92,
            f"Per-collider Margin/Friction or ShrinkGrp failed: ice={ice_slide:.3f}, grip={grip_slide:.3f}, clear={grip_clearance:.4f}, span={grip_span_ratio:.3f}",
        )
        close_gn_timeline_session()

    print("  [PASS] XPBD Pressure/Volume, Constraint Damping, Spatial Force Fields, Shrink/Mass Fields & Per-Collider Props verified.")


def test_balloon_inflation_workflow() -> None:
    print("\n=== [18/18] Testing Progressive Balloon Inflation ('Blowing Up a Balloon' Keyframed Bake & GN Live Squeeze) ===")
    from gpu_xpbd_cloth.core.binding import query_gpu_device
    from gpu_xpbd_cloth.geonodes import (
        close_gn_timeline_session,
        ensure_gpu_cloth_dynamics_group,
        find_gn_cloth_binding,
    )

    avail_backends = [b for b in ("CUDA", "VULKAN", "METAL") if query_gpu_device(b).available]

    def eval_world_mesh(ob: bpy.types.Object, frame: int):
        bpy.context.scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(dg)
        ev = ev_ob.to_mesh()
        try:
            ev.calc_loop_triangles()
            v = np.empty(len(ev.vertices) * 3, dtype=np.float32)
            ev.vertices.foreach_get("co", v)
            t = np.empty(len(ev.loop_triangles) * 3, dtype=np.int32)
            ev.loop_triangles.foreach_get("vertices", t)
            mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
            pts = v.reshape((-1, 3)) @ mw[:3, :3].T + mw[:3, 3]
            return pts, t.reshape((-1, 3))
        finally:
            ev_ob.to_mesh_clear()

    with tempfile.TemporaryDirectory() as tmpdir:
        # 18.1 Nozzle-Pinned Flat Latex Balloon Keyframed Air Blowing (CUDA & Vulkan .pc2 Bake)
        final_pts_by_bk = {}
        for bk in avail_backends:
            clear_scene()
            sc = bpy.context.scene
            sc.gpuxpbd.compute_backend = bk
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 36, 30

            # Start with a flat 4:1 squashed latex pouch (width=0.28m, thickness=0.07m) pinched at the bottom nozzle
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.14, location=(0.0, 0.0, 0.35))
            bal = bpy.context.active_object
            bal.name = f"LatexBalloon_{bk}"
            bal.scale = (1.0, 1.0, 0.25)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

            min_z0 = min(v.co.z for v in bal.data.vertices)
            nozzle_ids = [v.index for v in bal.data.vertices if v.co.z < min_z0 + 0.008 and v.co.xy.length < 0.055]
            bal.vertex_groups.new(name="NozzlePin").add(nozzle_ids, 1.0, "REPLACE")

            cfg = bal.gpuxpbd
            cfg.role = "CLOTH"
            cfg.pin_group = "NozzlePin"
            cfg.fabric_density = 0.08
            cfg.stretch_compliance = 0.06   # Stretchy latex rubber
            cfg.bend_compliance = 0.30
            cfg.enable_tether = False       # Allow latex membrane expansion > 100%
            cfg.damping = 1.8
            cfg.constraint_damping = 0.85   # Smooth rubber damping without oscillation
            cfg.substeps = 16
            cfg.constraint_iters = 4
            cfg.enable_self_collision = False
            cfg.enable_body_collision = False
            cfg.enable_pressure = True
            cfg.volume_compliance = 1e-6
            cfg.custom_cache_path = str(Path(tmpdir) / f"balloon_{bk}.pc2")

            # Keyframe progressive blowing from Frame 1 (limp flat pouch) -> Frame 32 (6x volume + 45 Pa internal pressure)
            cfg.volume_scale = 1.0
            cfg.pressure = 0.0
            cfg.keyframe_insert(data_path="volume_scale", frame=1)
            cfg.keyframe_insert(data_path="pressure", frame=1)
            cfg.volume_scale = 6.0
            cfg.pressure = 45.0
            cfg.keyframe_insert(data_path="volume_scale", frame=32)
            cfg.keyframe_insert(data_path="pressure", frame=32)

            pts0, tris0 = eval_world_mesh(bal, 1)
            v0 = _compute_signed_mesh_volume(pts0, tris0)
            h0 = float(pts0[:, 2].max() - pts0[:, 2].min())

            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] Balloon inflation bake failed")

            vols = {}
            heights = {}
            aspects = {}
            for f_chk in (1, 12, 24, 36):
                pf, tf = eval_world_mesh(bal, f_chk)
                vols[f_chk] = _compute_signed_mesh_volume(pf, tf) / v0
                hz = float(pf[:, 2].max() - pf[:, 2].min())
                wx = float(pf[:, 0].max() - pf[:, 0].min())
                heights[f_chk] = hz
                aspects[f_chk] = hz / max(1e-5, wx)
                if f_chk == 36:
                    final_pts_by_bk[bk] = pf

            print(
                f"  [{bk:6s} Blow Balloon]   V/V0: F1={vols[1]:.2f}x -> F12={vols[12]:.2f}x -> F24={vols[24]:.2f}x -> F36={vols[36]:.2f}x | "
                f"Height: {h0*1000:.0f}mm -> {heights[36]*1000:.0f}mm (H/W aspect {aspects[36]:.2f})"
            )
            assert_true(
                vols[1] < vols[12] < vols[24] < vols[36] and vols[36] > 4.8 and aspects[36] > 0.78,
                f"[{bk}] Progressive balloon blow-up failed: vols={vols}, H/W={aspects[36]:.3f}",
            )

        if "CUDA" in final_pts_by_bk and "VULKAN" in final_pts_by_bk:
            bal_parity_mm = float(
                np.sqrt(np.mean(np.sum((final_pts_by_bk["CUDA"] - final_pts_by_bk["VULKAN"]) ** 2, axis=1)))
            ) * 1000.0
            print(f"  [Balloon Parity]        CUDA vs VULKAN F36 inflated balloon RMS diff={bal_parity_mm:.3f}mm")
            assert_true(bal_parity_mm < 3.5, f"CUDA vs Vulkan balloon inflation drift too large: {bal_parity_mm:.3f}mm")

        # 18.2 Geometry Nodes `GPU Cloth Dynamics` Live Timeline Balloon Inflating & Squishing Under Ceiling Collider
        clear_scene()
        sc = bpy.context.scene
        sc.gpuxpbd.compute_backend = "AUTO"
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 26, 30

        # Solid ceiling slab bottom face at Z = 0.50m (center Z=0.53m, half-thickness=0.03m)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.53))
        ceil_ob = bpy.context.active_object
        ceil_ob.name = "CeilingPlate"
        ceil_ob.scale = (0.80, 0.80, 0.06)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER") == {"FINISHED"}, "Ceiling collider failed")

        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.13, location=(0.0, 0.0, 0.34))
        gn_bal = bpy.context.active_object
        gn_bal.name = "GnLiveBalloon"
        gn_bal.scale = (1.0, 1.0, 0.35)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        min_zb = min(v.co.z for v in gn_bal.data.vertices)
        nz_b = [v.index for v in gn_bal.data.vertices if v.co.z < min_zb + 0.010 and v.co.xy.length < 0.055]
        gn_bal.vertex_groups.new(name="Pin").add(nz_b, 1.0, "REPLACE")

        assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="CLOTH") == {"FINISHED"}, "GN balloon modifier failed")
        gn_b = find_gn_cloth_binding(gn_bal)
        assert_true(gn_b is not None, "Expected GN binding on balloon")
        gn_b.set_value("Stretchiness", 0.55)
        gn_b.set_value("Bendiness", 0.50)
        gn_b.set_value("LRA Tethers", False)
        gn_b.set_value("Self Collision", False)
        gn_b.set_value("Constraint Damping", 0.8)
        gn_b.set_value("Pressure", True)

        ng_cloth = ensure_gpu_cloth_dynamics_group()
        smap_c = {it.name: it.identifier for it in ng_cloth.interface.items_tree if getattr(it, "item_type", "") == "SOCKET"}
        vs_slot = getattr(gn_b.modifier.properties.inputs, smap_c["Target Volume Scale"])
        pr_slot = getattr(gn_b.modifier.properties.inputs, smap_c["Pressure Strength"])
        vs_slot.value = 1.0
        pr_slot.value = 0.0
        vs_slot.keyframe_insert(data_path="value", frame=1)
        pr_slot.keyframe_insert(data_path="value", frame=1)
        vs_slot.value = 5.5
        pr_slot.value = 55.0
        vs_slot.keyframe_insert(data_path="value", frame=24)
        pr_slot.keyframe_insert(data_path="value", frame=24)

        pts_g1, tris_g1 = eval_world_mesh(gn_bal, 1)
        vg0 = _compute_signed_mesh_volume(pts_g1, tris_g1)
        for f_play in range(1, 27):
            sc.frame_set(f_play)
        pts_g26, tris_g26 = eval_world_mesh(gn_bal, 26)
        vg26_ratio = _compute_signed_mesh_volume(pts_g26, tris_g26) / vg0
        max_z_g26 = float(pts_g26[:, 2].max())
        xy_span_g26 = float(pts_g26[:, 0].max() - pts_g26[:, 0].min())
        print(
            f"  [GN Live BalloonSquish] F26 V/V0={vg26_ratio:.2f}x | max Z={max_z_g26:.4f}m (ceiling bottom=0.5000m) | XY span={xy_span_g26:.3f}m"
        )
        assert_true(
            vg26_ratio > 3.5 and max_z_g26 < 0.496 and xy_span_g26 > 0.34,
            f"GN live balloon inflation or ceiling squish failed: V/V0={vg26_ratio:.2f}, max_z={max_z_g26:.4f}, span={xy_span_g26:.3f}",
        )
        close_gn_timeline_session()

    print("  [PASS] Progressive keyframed balloon blow-up (.pc2 bake & GN live timeline ceiling squish) verified.")


def test_pre_release_review_regressions() -> None:
    print("\n=== [19/19] Testing Pre-Release Review Regressions (GN Migration, ABI Gate, Per-Garment Effectors, Collider Margins, Open Volume) ===")
    from gpu_xpbd_cloth.core.binding import (
        EXPECTED_ABI_VERSION,
        REQUIRED_NATIVE_SYMBOLS,
        GpuClothSolver,
        GpuXpbdGarmentConfig,
        GpuXpbdParams,
        _load_dll,
        query_gpu_device,
        validate_native_library_abi,
    )
    from gpu_xpbd_cloth.geonodes import (
        NG_CLOTH_DYNAMICS,
        close_gn_timeline_session,
        ensure_gpu_cloth_dynamics_group,
        ensure_gpu_collider_group,
        find_gn_cloth_binding,
    )

    avail_backends = [b for b in ("CUDA", "VULKAN", "METAL") if query_gpu_device(b).available]

    def eval_world_pts(ob: bpy.types.Object, frame: int) -> np.ndarray:
        bpy.context.scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        ev_ob = ob.evaluated_get(dg)
        ev = ev_ob.to_mesh()
        try:
            v = np.empty(len(ev.vertices) * 3, dtype=np.float32)
            ev.vertices.foreach_get("co", v)
            mw = np.asarray(ev_ob.matrix_world, dtype=np.float32)
            return v.reshape((-1, 3)) @ mw[:3, :3].T + mw[:3, 3]
        finally:
            ev_ob.to_mesh_clear()

    # 19.1 [P1] Upgrading legacy Schema-2 `GPU Cloth Dynamics` preserves Socket IDs, Modifier values, Pin Group & Outer Graph links
    with tempfile.TemporaryDirectory() as tmpdir:
        clear_scene()
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end, sc.render.fps = 1, 10, 30

        old_existing = bpy.data.node_groups.get(NG_CLOTH_DYNAMICS)
        if old_existing is not None:
            bpy.data.node_groups.remove(old_existing)

        # Build exact Schema-2 shared node group layout (`Substeps` = `Socket_8`)
        ng_v2 = bpy.data.node_groups.new(NG_CLOTH_DYNAMICS, "GeometryNodeTree")
        ng_v2["gpuxpbd_schema"] = 2
        ng_v2["gpuxpbd_kind"] = "CLOTH_DYNAMICS"
        ng_v2.is_modifier = True
        ng_v2.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        ng_v2.interface.new_socket("Residual Error", in_out="OUTPUT", socket_type="NodeSocketFloat")
        ng_v2.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s_pin_v2 = ng_v2.interface.new_socket("Pin Group", in_out="INPUT", socket_type="NodeSocketFloat")
        ng_v2.interface.new_socket("Invert Pin Group", in_out="INPUT", socket_type="NodeSocketBool")
        ng_v2.interface.new_socket("Stretchiness", in_out="INPUT", socket_type="NodeSocketFloat")
        ng_v2.interface.new_socket("Bendiness", in_out="INPUT", socket_type="NodeSocketFloat")
        p_sol_v2 = ng_v2.interface.new_panel("Solver")
        s_sub_v2 = ng_v2.interface.new_socket("Substeps", in_out="INPUT", socket_type="NodeSocketInt", parent=p_sol_v2)
        s_sub_v2.default_value = 16
        ng_v2.interface.new_socket("Constraint Steps", in_out="INPUT", socket_type="NodeSocketInt", parent=p_sol_v2)
        gin_v2 = ng_v2.nodes.new("NodeGroupInput")
        gout_v2 = ng_v2.nodes.new("NodeGroupOutput")
        ng_v2.links.new(gin_v2.outputs["Geometry"], gout_v2.inputs["Geometry"])

        sub_id_before = s_sub_v2.identifier
        pin_id_before = s_pin_v2.identifier

        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.4, location=(-0.6, 0.0, 0.5))
        ob_legacy = bpy.context.active_object
        ob_legacy.name = "LegacySchema2Cloth"
        ob_legacy.vertex_groups.new(name="ReviewPins").add([0, 1, 2, 3, 4], 1.0, "REPLACE")
        mod_leg = ob_legacy.modifiers.new(NG_CLOTH_DYNAMICS, "NODES")
        mod_leg.node_group = ng_v2
        getattr(mod_leg.properties.inputs, sub_id_before).value = 27
        pin_slot = getattr(mod_leg.properties.inputs, pin_id_before)
        pin_slot.type = "ATTRIBUTE"
        pin_slot.attribute_name = "ReviewPins"

        # Outer GeometryNodeTree embedding `GPU Cloth Dynamics` with 2 external links
        outer_g = bpy.data.node_groups.new("ReviewOuterGraph", "GeometryNodeTree")
        outer_g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        outer_g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        o_in = outer_g.nodes.new("NodeGroupInput")
        o_out = outer_g.nodes.new("NodeGroupOutput")
        o_grp = outer_g.nodes.new("GeometryNodeGroup")
        o_grp.node_tree = ng_v2
        outer_g.links.new(o_in.outputs["Geometry"], o_grp.inputs["Geometry"])
        outer_g.links.new(o_grp.outputs["Geometry"], o_out.inputs["Geometry"])
        links_before = len(outer_g.links)

        # Adding `GPU Cloth Dynamics` to another object upgrades the shared node group to current schema
        bpy.ops.mesh.primitive_plane_add(size=0.4, location=(0.6, 0.0, 0.5))
        ob_new = bpy.context.active_object
        ob_new.name = "Plane.001"
        assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="CLOTH") == {"FINISHED"}, "Add GN modifier failed")

        b_leg = find_gn_cloth_binding(ob_legacy)
        assert_true(b_leg is not None, "Expected GnClothBinding on LegacySchema2Cloth")
        smap_after = {
            it.name: it.identifier
            for it in ng_v2.interface.items_tree
            if getattr(it, "item_type", "") == "SOCKET" and getattr(it, "in_out", "") == "INPUT"
        }
        sub_id_after = smap_after["Substeps"]
        sub_val_after = b_leg.get_value("Substeps", -1)
        pin_attr_after = b_leg.get_attribute_binding("Pin Group")
        links_after = len([lk for lk in outer_g.links if lk.is_valid])
        print(
            f"  [GN Schema Upgrade]     before=(2, {sub_id_before!r}, 27, 'ReviewPins', {links_before}) -> "
            f"after=({int(ng_v2.get('gpuxpbd_schema', 0))}, {sub_id_after!r}, {sub_val_after}, {pin_attr_after!r}, {links_after})"
        )
        assert_true(
            sub_id_after == sub_id_before
            and sub_val_after == 27
            and pin_attr_after == "ReviewPins"
            and links_after == 2,
            f"GN schema migration corrupted existing setup: id={sub_id_after}, substeps={sub_val_after}, pin={pin_attr_after}, links={links_after}",
        )
        close_gn_timeline_session()

    # 19.2 [P1] Native library strict ABI, struct size & symbol verification gate
    real_lib = _load_dll()
    validate_native_library_abi(real_lib)

    class _MockLegacyLib:
        def __init__(self, abi: int, p_sz: int, g_sz: int, omit_sym: str = "") -> None:
            for s in REQUIRED_NATIVE_SYMBOLS:
                if s != omit_sym:
                    setattr(self, s, lambda *a, **kw: 0)
            self.gpuxpbd_abi_version = lambda: abi
            self.gpuxpbd_sizeof_params = lambda: p_sz
            self.gpuxpbd_sizeof_garment_config = lambda: g_sz
            self.gpuxpbd_sizeof_stats = lambda: 68
            self.gpuxpbd_sizeof_effector = lambda: 64

    for bad_case, mock_lib in (
        ("stale_macos_144_136", _MockLegacyLib(100, 144, 136, omit_sym="gpuxpbd_set_force_effectors")),
        ("abi_100_same_syms", _MockLegacyLib(100, 144, 136)),
        ("wrong_struct_size", _MockLegacyLib(EXPECTED_ABI_VERSION, 144, 160)),
        ("missing_export", _MockLegacyLib(EXPECTED_ABI_VERSION, 168, 160, omit_sym="gpuxpbd_set_collider_tri_props")),
    ):
        caught = False
        try:
            validate_native_library_abi(mock_lib)  # type: ignore[arg-type]
        except RuntimeError:
            caught = True
        assert_true(caught, f"validate_native_library_abi failed to reject {bad_case}")
    print(
        f"  [ABI Verification]      Strict ABI v{EXPECTED_ABI_VERSION} + struct size (168/160/68/64) + "
        f"{len(REQUIRED_NATIVE_SYMBOLS)}-symbol gate verified."
    )

    # 19.2b [P2] Packaged platform-specific extension `.zip` manifest matches bundled native binary 1-to-1
    import importlib.util
    import tomllib
    import zipfile

    repo_root = Path(__file__).resolve().parent.parent
    _b_spec = importlib.util.spec_from_file_location("gpuxpbd_repo_build", repo_root / "build.py")
    assert _b_spec is not None and _b_spec.loader is not None
    repo_build = importlib.util.module_from_spec(_b_spec)
    _b_spec.loader.exec_module(repo_build)

    manifest_src = tomllib.loads((repo_root / "addon" / "gpu_xpbd_cloth" / "blender_manifest.toml").read_text(encoding="utf-8"))
    ver_str = manifest_src["version"]
    host_plat = repo_build._host_manifest_platform()
    plat_file_tag = host_plat.replace("-", "_")
    dist_zip = repo_root / "dist" / f"gpu_xpbd_cloth-{ver_str}-{plat_file_tag}.zip"
    assert_true(dist_zip.is_file(), f"Expected packaged zip at {dist_zip}")
    pkg_manifest = repo_build.verify_extension_zip(dist_zip, expected_platforms=[host_plat])
    assert_true(
        pkg_manifest.get("platforms") == [host_plat],
        f"Expected single-platform manifest [{host_plat!r}], got {pkg_manifest.get('platforms')!r}",
    )
    # Negative check: declaring macos-arm64/linux-x64 in a Windows-only zip must be rejected by verify_extension_zip
    with tempfile.TemporaryDirectory() as ztmp:
        bad_zip = Path(ztmp) / "bad_multiplat.zip"
        with zipfile.ZipFile(dist_zip, "r") as zin, zipfile.ZipFile(bad_zip, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "blender_manifest.toml":
                    data = repo_build._rewrite_manifest_platforms(
                        data.decode("utf-8"),
                        ["windows-x64", "macos-arm64", "linux-x64"],
                    ).encode("utf-8")
                zout.writestr(item, data)
        rejected_bad_zip = False
        try:
            repo_build.verify_extension_zip(bad_zip)
        except RuntimeError:
            rejected_bad_zip = True
        assert_true(rejected_bad_zip, "verify_extension_zip failed to reject multi-platform manifest missing .dylib/.so")
    print(f"  [ZIP Manifest Filter]   {dist_zip.name}: platforms={pkg_manifest['platforms']} matches bundled native binary.")

    # 19.3 [P2] Per-garment Force Field filtering in coupled multi-garment co-simulation (explicit empty + distinct collections)
    with tempfile.TemporaryDirectory() as tmpdir:
        for bk in avail_backends:
            # (a) Garment A (`ColA` strong +Y wind/force) + Garment B (`EmptyCol` explicit empty collection, 0 gravity)
            clear_scene()
            sc = bpy.context.scene
            sc.gpuxpbd.compute_backend = bk
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 12, 30

            col_a = bpy.data.collections.new("EffColA")
            col_empty = bpy.data.collections.new("EffColEmpty")
            sc.collection.children.link(col_a)
            sc.collection.children.link(col_empty)

            eff_a = bpy.data.objects.new("ForcePlusY", None)
            eff_a.location = (-0.60, 10.0, 0.50)
            col_a.objects.link(eff_a)
            bpy.context.view_layer.objects.active = eff_a
            bpy.ops.object.forcefield_toggle()
            eff_a.field.type = "FORCE"
            eff_a.field.strength = -65.0  # Pulls strongly toward +Y

            def make_test_cloth(name: str, x_loc: float, ecol: bpy.types.Collection):
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.30, location=(x_loc, 0.0, 0.50))
                ob = bpy.context.active_object
                ob.name = name
                ob.gpuxpbd.role = "CLOTH"
                ob.gpuxpbd.gravity = (0.0, 0.0, 0.0)
                ob.gpuxpbd.damping = 0.2
                ob.gpuxpbd.collide_other_garments = True
                ob.gpuxpbd.effector_collection = ecol
                ob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"{bk}_{name}.pc2")
                return ob

            ob_a = make_test_cloth("ClothA", -0.60, col_a)
            ob_b = make_test_cloth("ClothB", 0.60, col_empty)

            bpy.context.view_layer.objects.active = ob_b
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] Coupled effector bake failed")
            coupled_ay = float(eval_world_pts(ob_a, 12)[:, 1].mean())
            coupled_by = float(np.max(np.abs(eval_world_pts(ob_b, 12) - eval_world_pts(ob_b, 1))))

            # Also verify two distinct non-empty collections (`ColPlusY` on A vs `ColMinusX` on B)
            eff_b = bpy.data.objects.new("ForceMinusX", None)
            eff_b.location = (-10.0, 0.0, 0.50)
            col_empty.objects.link(eff_b)
            bpy.context.view_layer.objects.active = eff_b
            bpy.ops.object.forcefield_toggle()
            eff_b.field.type = "FORCE"
            eff_b.field.strength = -65.0  # Pulls strongly toward -X

            bpy.context.view_layer.objects.active = ob_a
            bpy.ops.gpuxpbd.free_bake()
            bpy.context.view_layer.objects.active = ob_b
            bpy.ops.gpuxpbd.free_bake()
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] Dual-collection effector bake failed")
            pts_a2 = eval_world_pts(ob_a, 12)
            pts_b2 = eval_world_pts(ob_b, 12)
            da_x = float(pts_a2[:, 0].mean() - (-0.60))
            da_y = float(pts_a2[:, 1].mean())
            db_x = float(pts_b2[:, 0].mean() - 0.60)
            db_y = float(pts_b2[:, 1].mean())

            print(
                f"  [{bk:6s} Effector Filter] EmptyCol B max disp={coupled_by*1000:.4f}mm (A mean Y=+{coupled_ay:.3f}m) | "
                f"DualCol A=({da_x:+.4f}, {da_y:+.3f})m, B=({db_x:+.3f}, {db_y:+.4f})m"
            )
            assert_true(
                coupled_ay > 0.30 and coupled_by < 1e-5,
                f"[{bk}] Explicit empty effector collection leaked force: A_y={coupled_ay:.4f}, B_disp={coupled_by:.6f}",
            )
            assert_true(
                da_y > 0.30 and abs(da_x) < 1e-4 and db_x < -0.30 and abs(db_y) < 1e-4,
                f"[{bk}] Distinct effector collections cross-contaminated: A=({da_x:.4f},{da_y:.4f}), B=({db_x:.4f},{db_y:.4f})",
            )

            # (b) >32 coupled garments (35 garments: 0..34) — verifies zero bit-sharing at garment >= 31!
            clear_scene()
            sc = bpy.context.scene
            sc.gpuxpbd.compute_backend = bk
            sc.frame_start, sc.frame_end, sc.render.fps = 1, 12, 30

            col35_py = bpy.data.collections.new("Eff35PlusY")
            col35_mx = bpy.data.collections.new("Eff35MinusX")
            col35_empty = bpy.data.collections.new("Eff35Empty")
            sc.collection.children.link(col35_py)
            sc.collection.children.link(col35_mx)
            sc.collection.children.link(col35_empty)

            ef_py = bpy.data.objects.new("Force35PlusY", None)
            ef_py.location = (0.0, 20.0, 0.50 + 31 * 1.20)
            col35_py.objects.link(ef_py)
            bpy.context.view_layer.objects.active = ef_py
            bpy.ops.object.forcefield_toggle()
            ef_py.field.type = "FORCE"
            ef_py.field.strength = -70.0

            ef_mx = bpy.data.objects.new("Force35MinusX", None)
            ef_mx.location = (-20.0, 0.0, 0.50 + 33 * 1.20)
            col35_mx.objects.link(ef_mx)
            bpy.context.view_layer.objects.active = ef_mx
            bpy.ops.object.forcefield_toggle()
            ef_mx.field.type = "FORCE"
            ef_mx.field.strength = -70.0

            garments_35 = []
            for gi in range(35):
                gx = (gi % 7) * 0.45 - 1.35
                gy = (gi // 7) * 0.45 - 0.90
                gz = 0.50 + gi * 1.20  # 1.2m Z spacing so G31/G33 horizontal trajectories never hit G32!
                bpy.ops.mesh.primitive_plane_add(size=0.16, location=(gx, gy, gz))
                gob = bpy.context.active_object
                gob.name = f"Garment_{gi:02d}"
                gob.gpuxpbd.role = "CLOTH"
                gob.gpuxpbd.gravity = (0.0, 0.0, 0.0)
                gob.gpuxpbd.damping = 0.2
                gob.gpuxpbd.collide_other_garments = True
                if gi == 31:
                    gob.gpuxpbd.effector_collection = col35_py
                elif gi == 33:
                    gob.gpuxpbd.effector_collection = col35_mx
                else:
                    gob.gpuxpbd.effector_collection = col35_empty
                gob.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"{bk}_g35_{gi:02d}.pc2")
                garments_35.append(gob)

            bpy.context.view_layer.objects.active = garments_35[32]
            assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] 35-garment coupled bake failed")
            d30 = float(np.max(np.linalg.norm(eval_world_pts(garments_35[30], 12) - eval_world_pts(garments_35[30], 1), axis=1)))
            d31_y = float((eval_world_pts(garments_35[31], 12) - eval_world_pts(garments_35[31], 1))[:, 1].mean())
            d32 = float(np.max(np.linalg.norm(eval_world_pts(garments_35[32], 12) - eval_world_pts(garments_35[32], 1), axis=1)))
            d33_x = float((eval_world_pts(garments_35[33], 12) - eval_world_pts(garments_35[33], 1))[:, 0].mean())
            d34 = float(np.max(np.linalg.norm(eval_world_pts(garments_35[34], 12) - eval_world_pts(garments_35[34], 1), axis=1)))
            print(
                f"  [{bk:6s} 35-Garment Mask] G30={d30*1000:.4f}mm, G31(+Y)={d31_y*1000:+.1f}mm, "
                f"G32(empty)={d32*1000:.4f}mm, G33(-X)={d33_x*1000:+.1f}mm, G34(empty)={d34*1000:.4f}mm"
            )
            assert_true(
                d30 < 1e-6 and d32 < 1e-6 and d34 < 1e-6 and d31_y > 0.20 and d33_x < -0.20,
                f"[{bk}] >32 garment effector mask leaked: d30={d30}, d31_y={d31_y}, d32={d32}, d33_x={d33_x}, d34={d34}",
            )

            # (c) Exceeding MAX_FORCE_EFFECTORS (17 active Force Fields) must explicitly raise ValueError rather than silently aliasing/dropping
            from gpu_xpbd_cloth.core.binding import MAX_FORCE_EFFECTORS
            from gpu_xpbd_cloth.geonodes import extract_force_effectors_for_garments

            col_over = bpy.data.collections.new("EffOverLimit")
            sc.collection.children.link(col_over)
            for ei in range(MAX_FORCE_EFFECTORS + 1):
                ef_over = bpy.data.objects.new(f"OverEff_{ei:02d}", None)
                col_over.objects.link(ef_over)
                bpy.context.view_layer.objects.active = ef_over
                bpy.ops.object.forcefield_toggle()
                ef_over.field.type = "FORCE"
                ef_over.field.strength = 10.0
            garments_35[0].gpuxpbd.effector_collection = col_over
            caught_over = False
            try:
                extract_force_effectors_for_garments(sc, [garments_35[0]], [None], None, 1.0, 30.0)
            except ValueError:
                caught_over = True
            assert_true(caught_over, f"[{bk}] Expected ValueError when active effectors exceed MAX_FORCE_EFFECTORS")

    # 19.4 [P2] Multi-collider per-collider Margin selection (thick collider never shadowed by closer thin-margin collider + dual-plane corner)
    with tempfile.TemporaryDirectory() as tmpdir:
        ng_coll = ensure_gpu_collider_group()
        smap_col = {it.name: it.identifier for it in ng_coll.interface.items_tree if getattr(it, "item_type", "") == "SOCKET"}

        for bk in avail_backends:
            def run_margin_shadow_case(add_thin: bool, add_wall: bool = False) -> np.ndarray:
                clear_scene()
                sc = bpy.context.scene
                sc.gpuxpbd.compute_backend = bk
                sc.frame_start, sc.frame_end, sc.render.fps = 1, 20, 30

                # Thick collider: top face at Z = 0.000m (center Z = -0.05m, half-height = 0.05m), Margin = 0.080m -> Z = 0.083m
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.05))
                c_thick = bpy.context.active_object
                c_thick.name = "ThickFloorCollider"
                c_thick.scale = (1.20, 1.20, 0.10)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                getattr(c_thick.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.080

                if add_thin:
                    # Disjoint closer thin-margin slab: top face at Z = 0.035m (center Z = 0.025m, half-height = 0.01m), Margin = 0.002m -> 0.037m if shadowed!
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.025))
                    c_thin = bpy.context.active_object
                    c_thin.name = "CloserThinCollider"
                    c_thin.scale = (1.20, 1.20, 0.02)
                    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                    bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                    getattr(c_thin.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.002

                if add_wall:
                    # Orthogonal vertical thin-margin wall: +X face at X = 0.000m (center X = -0.05m), Margin = 0.004m -> X >= 0.007m
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.05, 0.0, 0.10))
                    c_wall = bpy.context.active_object
                    c_wall.name = "ThinSideWall"
                    c_wall.scale = (0.10, 1.20, 0.30)
                    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                    bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                    getattr(c_wall.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.004

                x0 = 0.12 if add_wall else 0.0
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=0.20, location=(x0, 0.0, 0.11))
                cl = bpy.context.active_object
                cl.name = "MarginTestCloth"
                cl.gpuxpbd.role = "CLOTH"
                cl.gpuxpbd.cloth_thickness = 0.003
                cl.gpuxpbd.collision_margin = 0.005
                cl.gpuxpbd.body_friction = 0.0
                cl.gpuxpbd.gravity = (-6.0, 0.0, -9.81) if add_wall else (0.0, 0.0, -9.81)
                cl.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"m_{bk}_{add_thin}_{add_wall}.pc2")
                assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] Collider margin bake failed")
                return eval_world_pts(cl, 20)

            z_alone = float(run_margin_shadow_case(False)[:, 2].min())
            z_with_thin = float(run_margin_shadow_case(True)[:, 2].min())
            pts_corner = run_margin_shadow_case(True, add_wall=True)
            z_corner = float(pts_corner[:, 2].min())
            x_corner = float(pts_corner[:, 0].min())
            print(
                f"  [{bk:6s} Collider Margin] Thick alone min Z={z_alone:.6f}m | "
                f"With closer thin collider min Z={z_with_thin:.6f}m | Corner (Z={z_corner:.4f}m, X={x_corner:.4f}m)"
            )
            assert_true(
                z_alone > 0.0825 and abs(z_with_thin - z_alone) < 5e-4 and z_corner > 0.0820 and x_corner > 0.0065,
                f"[{bk}] Thin collider shadowed thick collider or corner failed: alone={z_alone:.6f}, with_thin={z_with_thin:.6f}, corner=({x_corner:.4f},{z_corner:.4f})",
            )

            # (b) 10 closer thin-margin colliders (exceeding 8 candidate slots!) must NEVER evict the active thick floor
            def run_many_thin_candidates_case(num_thin: int) -> float:
                clear_scene()
                sc = bpy.context.scene
                sc.gpuxpbd.compute_backend = bk
                sc.frame_start, sc.frame_end, sc.render.fps = 1, 20, 30

                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.05))
                c_floor = bpy.context.active_object
                c_floor.name = "ThickFloor10"
                c_floor.scale = (1.20, 1.20, 0.10)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                getattr(c_floor.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.080

                # Place `num_thin` disjoint closer slabs at Z_top = 0.0760, 0.0745, ..., 0.0625m (Margin = 0.002m -> eff_margin = 0.005m):
                # When cloth is at Z = 0.083m, all 10 slabs are only 7..20.5mm away (vs 83mm to floor!), yet none are penetrated.
                for ti in range(num_thin):
                    z_top = 0.0760 - ti * 0.0015
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z_top - 0.0005))
                    ct = bpy.context.active_object
                    ct.name = f"CloserThin_{ti:02d}"
                    ct.scale = (1.20, 1.20, 0.001)
                    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                    bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                    getattr(ct.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.002

                # Also add 4 disjoint thin slabs around Z_top = 0.044m..0.041m matching reviewer's exact 49mm reproduction
                for ti in range(4):
                    z_top = 0.0440 - ti * 0.0010
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z_top - 0.0002))
                    ct = bpy.context.active_object
                    ct.name = f"MidThin_{ti:02d}"
                    ct.scale = (1.20, 1.20, 0.0004)
                    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                    bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                    getattr(ct.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.002

                bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=0.20, location=(0.0, 0.0, 0.11))
                cl = bpy.context.active_object
                cl.name = "ManyCandCloth"
                cl.gpuxpbd.role = "CLOTH"
                cl.gpuxpbd.cloth_thickness = 0.003
                cl.gpuxpbd.collision_margin = 0.005
                cl.gpuxpbd.body_friction = 0.0
                cl.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"many_thin_{bk}_{num_thin}.pc2")
                assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] 14-thin candidate bake failed")
                return float(eval_world_pts(cl, 20)[:, 2].min())

            z_many_thin = run_many_thin_candidates_case(10)

            # (c) Per-collider rest clearance: cloth starting 16mm beside a short elevated wall must NOT shrink floor's 83mm margin!
            def run_elevated_wall_rest_clearance_case() -> float:
                clear_scene()
                sc = bpy.context.scene
                sc.gpuxpbd.compute_backend = bk
                sc.frame_start, sc.frame_end, sc.render.fps = 1, 24, 30

                # Floor at Z_top = 0.000m with Margin = 0.080m -> Z = 0.0830m
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.05))
                c_floor = bpy.context.active_object
                c_floor.name = "RcFloor"
                c_floor.scale = (1.20, 1.20, 0.10)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                getattr(c_floor.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.080

                # Short side wall elevated above floor envelope (Z in [0.16, 0.34], +X face at X = -0.116m, Margin = 0.080m)
                # Cloth edge at X = -0.100m starts only 16mm away -> wall rest_clearance ~14.8mm!
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.166, 0.0, 0.25))
                c_wall = bpy.context.active_object
                c_wall.name = "ShortElevatedWall"
                c_wall.scale = (0.10, 1.20, 0.18)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER")
                getattr(c_wall.modifiers[-1].properties.inputs, smap_col["Margin"]).value = 0.080

                bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=0.20, location=(0.0, 0.0, 0.24))
                cl = bpy.context.active_object
                cl.name = "RcWallFallCloth"
                cl.gpuxpbd.role = "CLOTH"
                cl.gpuxpbd.cloth_thickness = 0.003
                cl.gpuxpbd.collision_margin = 0.080
                cl.gpuxpbd.body_friction = 0.0
                cl.gpuxpbd.custom_cache_path = str(Path(tmpdir) / f"rc_wall_{bk}.pc2")
                assert_true(bpy.ops.gpuxpbd.bake_cache() == {"FINISHED"}, f"[{bk}] Rest-clearance wall bake failed")
                return float(eval_world_pts(cl, 24)[:, 2].min())

            z_rc_wall = run_elevated_wall_rest_clearance_case()
            print(
                f"  [{bk:6s} Edge Colliders]  +14 closer thin slabs min Z={z_many_thin:.6f}m | "
                f"+16mm short wall rest-clearance min Z={z_rc_wall:.6f}m (target ~{z_alone:.6f}m)"
            )
            assert_true(
                abs(z_many_thin - z_alone) < 5e-4 and abs(z_rc_wall - z_alone) < 1e-3,
                f"[{bk}] Edge-case collider regression failed: alone={z_alone:.6f}, +14thin={z_many_thin:.6f}, +rc_wall={z_rc_wall:.6f}",
            )
        close_gn_timeline_session()

    # 19.5 [P2] Open & non-manifold meshes never get closed-volume constraints, while surface pressure still works
    open_tet_v = np.array(
        [[0.0, 0.0, 0.35], [0.30, 0.0, 0.0], [-0.15, 0.26, 0.0], [-0.15, -0.26, 0.0]],
        dtype=np.float32,
    )
    open_tet_t = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]], dtype=np.int32)  # Missing bottom face [1, 3, 2] -> 3 open boundary edges

    # Closed tetrahedron + 1 extra T-junction fin triangle sharing edge (1, 2) -> non-manifold edge (3 incident faces)
    nonman_v = np.vstack([open_tet_v, np.array([[0.15, 0.26, -0.20]], dtype=np.float32)])
    nonman_t = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2], [1, 2, 4]], dtype=np.int32)

    for bk in avail_backends:
        def run_vol_mesh(verts: np.ndarray, tris: np.ndarray, press_pa: float, vol_scale: float) -> float:
            with GpuClothSolver(
                rest_positions=verts,
                triangles=tris,
                fabric_density=0.20,
                weld_tolerance=1e-4,
                backend=bk,
            ) as s:
                p = GpuXpbdParams()
                p.substeps = 12
                p.constraint_iters = 4
                p.frame_dt = 1.0 / 30.0
                p.stretch_compliance = 0.02
                p.bend_compliance = 0.10
                p.shrink_factor = 1.0
                p.sor_omega = 1.05
                p.hard_pin_mode = 1
                p.gravity[:] = (0.0, 0.0, 0.0)
                p.damping = 1.0
                p.max_speed = 25.0
                p.enable_pressure = 1
                p.pressure = press_pa
                p.volume_scale = vol_scale
                p.volume_compliance = 0.0
                s.set_params(p)

                gc = GpuXpbdGarmentConfig()
                gc.stretch_compliance = 0.02
                gc.bend_compliance = 0.10
                gc.shrink_factor = 1.0
                gc.sor_omega = 1.05
                gc.hard_pin_mode = 1
                gc.damping = 1.0
                gc.max_speed = 25.0
                gc.enable_pressure = 1
                gc.pressure = press_pa
                gc.volume_scale = vol_scale
                gc.volume_compliance = 0.0
                s.set_garment_configs([gc])

                out_p = verts
                for _ in range(12):
                    out_p = s.step_frame(None, None, copy=True)
                return float(np.max(np.linalg.norm(out_p - verts, axis=1)))

        disp_open_vol2 = run_vol_mesh(open_tet_v, open_tet_t, press_pa=0.0, vol_scale=2.0)
        disp_nonman_vol2 = run_vol_mesh(nonman_v, nonman_t, press_pa=0.0, vol_scale=2.0)
        disp_open_surf_p = run_vol_mesh(open_tet_v, open_tet_t, press_pa=40.0, vol_scale=1.0)
        print(
            f"  [{bk:6s} Open/NonManifold] Open tet vol=2x (0 Pa) disp={disp_open_vol2*1000:.4f}mm | "
            f"Non-manifold vol=2x disp={disp_nonman_vol2*1000:.4f}mm | Open surface 40Pa disp={disp_open_surf_p*1000:.1f}mm"
        )
        assert_true(
            disp_open_vol2 < 1e-6 and disp_nonman_vol2 < 1e-6 and disp_open_surf_p > 0.02,
            f"[{bk}] Open/non-manifold volume guard failed: open={disp_open_vol2:.6f}, nonman={disp_nonman_vol2:.6f}, surf_p={disp_open_surf_p:.4f}",
        )

    print("  [PASS] All 5 pre-release review regressions verified across active GPU backends.")


def main() -> None:
    gpu_xpbd_cloth.register()
    try:
        test_gpu_and_presets()
        test_uv_seam_welding_and_sewing()
        test_animated_collider_skirt_bake_and_modifiers()
        test_stationary_open_coarse_body_zero_jitter()
        test_animated_character_leg_raise_and_turn()
        test_rtx4090_benchmarks()
        test_wide_sleeve_unparented_turntable_and_pt_tri_sc()
        test_multi_garment_coupled_cosim()
        test_vertex_weight_maps_stiffness_thickness_friction()
        test_v160_architecture_and_bugfixes()
        test_vulkan_backend_and_cross_backend_parity()
        test_memory_lifecycle_and_safety()
        test_bilingual_i18n_support()
        test_geometry_nodes_workflow()
        test_diagonal_bias_fold_and_triangulation_symmetry()
        test_realtime_optimizations_adaptive_and_grab()
        test_xpbd_pressure_damping_fields_effectors_and_colliders()
        test_balloon_inflation_workflow()
        test_pre_release_review_regressions()
        print("\n================================================================")
        print("ALL BLENDER 5.3 + CUDA / METAL / VULKAN + GEONODES + I18N E2E TESTS PASSED!")
        print("================================================================")
    finally:
        gpu_xpbd_cloth.unregister()


if __name__ == "__main__":
    main()
