# SPDX-License-Identifier: GPL-2.0-or-later
"""Headless Blender 5.3 E2E verification for Phase 2B Unified XPBD Multi-Physics World.

Run via:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
      --python-exit-code 1 --python tests/test_blender53_unified_world_e2e.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import bmesh
import bpy
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADDON_PARENT = PROJECT_ROOT / "addon"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

import gpu_xpbd_cloth  # noqa: E402
from gpu_xpbd_cloth.core.fluid_scene import DISPLAY_MODIFIER  # noqa: E402
from gpu_xpbd_cloth.core.pc2_io import CACHE_MODIFIER_NAME  # noqa: E402
from gpu_xpbd_cloth.core.world_binding import (  # noqa: E402
    XPBD_WORLD_ABI_VERSION,
    load_world_library,
    query_world_device,
)
from gpu_xpbd_cloth.core.world_session import (  # noqa: E402
    WETNESS_ATTR_NAME,
    WORLD_LIQUID_OBJ_NAME,
    active_world_session_count,
)
from gpu_xpbd_cloth.i18n import tr_iface  # noqa: E402
from gpu_xpbd_cloth.locales.zh_hans import TRANSLATIONS as ZH_TRANSLATIONS  # noqa: E402


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_hanging_cloth(scene: bpy.types.Scene, name: str = "HangingDrape", nx: int = 11, ny: int = 11) -> bpy.types.Object:
    bm = bmesh.new()
    grid = []
    for j in range(ny):
        row = []
        z = 0.25 + 0.65 * j / (ny - 1)
        for i in range(nx):
            x = -0.35 + 0.70 * i / (nx - 1)
            row.append(bm.verts.new((x, 0.0, z)))
        grid.append(row)
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    top_indices = [grid[ny - 1][i].index for i in range(nx)]
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    vg = obj.vertex_groups.new(name="Pin")
    vg.add(top_indices, 1.0, "REPLACE")
    obj.gpuxpbd.role = "CLOTH"
    obj.gpuxpbd.pin_group = "Pin"
    obj.gpuxpbd.hard_pin_mode = True
    obj.gpuxpbd.stretch_compliance = 1e-5
    obj.gpuxpbd.bend_compliance = 1e-3
    obj.gpuxpbd.constraint_damping = 0.15
    obj.gpuxpbd.enable_self_collision = False
    obj.gpuxpbd.enable_body_collision = True
    return obj


def make_box_mesh(scene: bpy.types.Scene, name: str, center, half_size) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co.x *= half_size[0]
        v.co.y *= half_size[1]
        v.co.z *= half_size[2]
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = center
    scene.collection.objects.link(obj)
    return obj


def make_domain_empty(scene: bpy.types.Scene, name: str, center, half_size) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = "CUBE"
    obj.empty_display_size = 1.0
    obj.location = center
    obj.scale = half_size
    scene.collection.objects.link(obj)
    return obj


def build_coupled_scene(scene: bpy.types.Scene, frame_end: int = 18):
    scene.frame_start = 1
    scene.frame_end = frame_end
    scene.render.fps = 60
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)

    domain = make_domain_empty(scene, "WorldDomain", (0.0, 0.0, 0.70), (0.90, 0.90, 0.70))
    cloth = make_hanging_cloth(scene, "WaterfallCloth", nx=11, ny=11)

    # Waterfall fluid source aimed in +y toward the hanging cloth at y=0
    fluid_src = make_box_mesh(scene, "WaterfallSource", (0.0, -0.14, 0.66), (0.22, 0.14, 0.18))
    fluid_src.gpuxpbd.role = "FLUID_SOURCE"
    fluid_src["gpuxpbd_initial_velocity"] = (0.0, 2.2, -0.3)

    # Dynamic 6-DOF rigid body mesh falling and interacting near the scene
    rigid = make_box_mesh(scene, "DynamicRigidBox", (0.45, 0.15, 0.75), (0.10, 0.10, 0.10))
    rigid.gpuxpbd.role = "RIGID_DYNAMIC"
    rigid.gpuxpbd.rigid_density_ratio = 0.6
    rigid.gpuxpbd.rigid_friction = 0.25

    # Animated obstacle collider below cloth/fluid (moving up slightly over frames)
    collider = make_box_mesh(scene, "AnimatedFloorCollider", (0.0, 0.0, 0.04), (0.85, 0.85, 0.03))
    collider.gpuxpbd.role = "COLLIDER"
    collider.gpuxpbd.collider_enabled = True
    collider.location = (0.0, 0.0, 0.04)
    collider.keyframe_insert(data_path="location", frame=1)
    collider.location = (0.0, 0.0, 0.10)
    collider.keyframe_insert(data_path="location", frame=frame_end)

    # Blender native Wind force field blowing in +Y (rotate local +Z -> +Y via -90 deg around X)
    bpy.ops.object.effector_add(
        type="WIND",
        location=(0.0, -0.60, 0.55),
        rotation=(-math.pi * 0.5, 0.0, 0.0),
    )
    wind = bpy.context.active_object
    wind.name = "SceneWind"
    wind.field.strength = 4.0

    wcfg = scene.xpbd_world
    wcfg.backend = "AUTO"
    wcfg.substeps = 4
    wcfg.solver_iterations = 4
    wcfg.fluid_domain = domain
    wcfg.fluid_spacing = 0.045
    wcfg.fluid_rest_density = 6.0
    wcfg.fluid_compliance = 0.01
    wcfg.fluid_viscosity = 0.08
    wcfg.fluid_vorticity = 0.15
    wcfg.fluid_pair_separation = 0.5
    wcfg.enable_fluid_cloth = True
    wcfg.enable_fluid_hair = True
    wcfg.enable_cloth_rigid = True
    wcfg.enable_hair_rigid = True
    wcfg.fluid_cloth_drag = 2.5
    wcfg.wetness_rate = 6.0
    wcfg.wetness_mass_scale = 2.0

    return {
        "domain": domain,
        "cloth": cloth,
        "fluid_src": fluid_src,
        "rigid": rigid,
        "collider": collider,
        "wind": wind,
    }


def test_1_registration_i18n_and_abi() -> None:
    print("\n=== [1/3] Registration, English & zh_hans i18n, and Unified World ABI v10000 ===")
    gpu_xpbd_cloth.register()
    try:
        lib = load_world_library()
        assert_true(int(lib.xpbd_world_abi_version()) == XPBD_WORLD_ABI_VERSION, "ABI mismatch")
        dinfo = query_world_device("AUTO")
        assert_true(dinfo.available, f"World device unavailable: {dinfo.error}")
        assert_true(hasattr(bpy.context.scene, "xpbd_world"), "Scene.xpbd_world missing")
        assert_true(hasattr(bpy.ops.gpuxpbd, "bake_unified_world"), "bake_unified_world operator missing")
        assert_true(hasattr(bpy.ops.gpuxpbd, "toggle_unified_live"), "toggle_unified_live operator missing")

        # Verify bilingual English & Simplified Chinese translations
        bpy.context.preferences.view.language = "zh_HANS"
        for key in (
            "Unified XPBD World",
            "Bake Unified World",
            "Live Unified Playback",
            "Fluid <-> Cloth",
            "Cloth <-> 6-DOF Rigid",
            "Wetness Mass Scale",
            "6-DOF Rigid Body",
        ):
            assert_true(key in ZH_TRANSLATIONS, f"Missing zh_hans translation key: {key}")
            zh = tr_iface(key)
            assert_true(zh == ZH_TRANSLATIONS[key] and zh != key, f"zh_hans lookup failed for {key}: got {zh!r}")

        bpy.context.preferences.view.language = "en_US"
        assert_true(tr_iface("Unified XPBD World") == "Unified XPBD World", "en_US fallback failed")

        # Verify clean unregister + re-register cycle
        gpu_xpbd_cloth.unregister()
        assert_true(not hasattr(bpy.types.Scene, "xpbd_world"), "Scene.xpbd_world not cleaned on unregister")
        gpu_xpbd_cloth.register()
        assert_true(hasattr(bpy.types.Scene, "xpbd_world"), "Scene.xpbd_world missing after re-register")
        print(
            f"  [PASS] Registered/unregistered cleanly (EN + zh_HANS); "
            f"ABI v{dinfo.abi_version} | {dinfo.device_name} | {dinfo.backend} (UMA={dinfo.uma_zero_copy})"
        )
    except Exception:
        raise


def test_2_coupled_bake_e2e() -> None:
    print("\n=== [2/3] Full Multi-Physics Coupled Bake E2E (Waterfall + Cloth + 6-DOF Rigid + Collider + Wind) ===")
    clear_scene()
    scene = bpy.context.scene
    objs = build_coupled_scene(scene, frame_end=18)
    cloth = objs["cloth"]
    rigid = objs["rigid"]
    rigid_start_z = float(rigid.location.z)

    with tempfile.TemporaryDirectory(prefix="xpbd_world_bake_") as tmpdir:
        blend_path = Path(tmpdir) / "coupled_scene.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

        res = bpy.ops.gpuxpbd.bake_unified_world()
        assert_true(res == {"FINISHED"}, f"bake_unified_world failed: {res}")

        # 1. Verify Cloth .pc2 cache & visible deflection
        cmod = cloth.modifiers.get(CACHE_MODIFIER_NAME)
        assert_true(cmod is not None and cmod.type == "MESH_CACHE", "Cloth MESH_CACHE modifier missing")
        pc2_abs = Path(bpy.path.abspath(cmod.filepath))
        assert_true(pc2_abs.is_file() and pc2_abs.stat().st_size > 32, f"Cloth .pc2 missing/empty: {pc2_abs}")

        peak_y = 0.0
        for f in (6, 10, 14, 18):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev_cloth = cloth.evaluated_get(dg)
            me = ev_cloth.to_mesh()
            try:
                co = np.empty(len(me.vertices) * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                pts = co.reshape((-1, 3))
                assert_true(bool(np.all(np.isfinite(pts))), f"Non-finite cloth vertices at frame {f}")
                peak_y = max(peak_y, float(pts[:, 1].max()))
            finally:
                ev_cloth.to_mesh_clear()
        assert_true(peak_y > 0.03, f"Cloth was not visibly deflected by waterfall/wind: peak_y={peak_y:.4f}m")

        # 2. Verify xpbd_wetness float attribute populated (> 0)
        wet_attr = cloth.data.attributes.get(WETNESS_ATTR_NAME)
        assert_true(wet_attr is not None and wet_attr.data_type == "FLOAT", "xpbd_wetness attribute missing on cloth")
        wet_vals = np.empty(len(wet_attr.data), dtype=np.float32)
        wet_attr.data.foreach_get("value", wet_vals)
        assert_true(bool(np.all(np.isfinite(wet_vals))), "Non-finite wetness values")
        max_wet = float(wet_vals.max())
        assert_true(max_wet > 0.05, f"Expected xpbd_wetness > 0.05 on soaked cloth, got {max_wet:.4f}")

        # 3. Verify 6-DOF Rigid Body keyframed & moved smoothly
        assert_true(
            rigid.animation_data is not None and rigid.animation_data.action is not None,
            "6-DOF rigid body action/keyframes missing after bake",
        )
        scene.frame_set(18)
        rigid_end_loc = rigid.location.copy()
        rigid_end_quat = rigid.rotation_quaternion.copy()
        assert_true(all(math.isfinite(v) for v in (*rigid_end_loc, *rigid_end_quat)), "Non-finite rigid pose")
        rigid_dz = abs(float(rigid_end_loc.z) - rigid_start_z)
        assert_true(rigid_dz > 0.05, f"6-DOF rigid body barely moved during bake: dz={rigid_dz:.4f}m")

        # 4. Verify OpenVDB Liquid Display object + .pc2 cache + non-empty evaluated mesh
        liq_obj = bpy.data.objects.get(WORLD_LIQUID_OBJ_NAME)
        assert_true(liq_obj is not None, f"Missing '{WORLD_LIQUID_OBJ_NAME}' baked liquid object")
        l_cache = liq_obj.modifiers.get(CACHE_MODIFIER_NAME)
        l_disp = liq_obj.modifiers.get(DISPLAY_MODIFIER)
        assert_true(l_cache is not None and l_disp is not None, "Liquid MESH_CACHE or OpenVDB Display modifier missing")
        l_pc2 = Path(bpy.path.abspath(l_cache.filepath))
        assert_true(l_pc2.is_file() and l_pc2.stat().st_size > 32, f"Liquid .pc2 missing/empty: {l_pc2}")

        scene.frame_set(10)
        dg = bpy.context.evaluated_depsgraph_get()
        ev_liq = liq_obj.evaluated_get(dg)
        lme = ev_liq.to_mesh()
        try:
            liq_verts = len(lme.vertices)
            liq_polys = len(lme.polygons)
            assert_true(liq_verts > 0 and liq_polys > 0, f"OpenVDB liquid surface mesh is empty: V={liq_verts}, F={liq_polys}")
            lco = np.empty(liq_verts * 3, dtype=np.float32)
            lme.vertices.foreach_get("co", lco)
            assert_true(bool(np.all(np.isfinite(lco))), "Non-finite OpenVDB liquid vertices")
        finally:
            ev_liq.to_mesh_clear()

        print(
            f"  [PASS] Unified Bake E2E: cloth_peak_y={peak_y:.4f}m, max_wetness={max_wet:.3f}, "
            f"rigid_dz={rigid_dz:.4f}m, OpenVDB_liquid=(V={liq_verts}, F={liq_polys}), 0 NaN/Inf"
        )


def test_3_realtime_timeline_playback_and_cleanup() -> None:
    print("\n=== [3/3] Realtime Timeline Playback (Frames 1 -> 12) & load_pre Session Teardown ===")
    clear_scene()
    scene = bpy.context.scene
    objs = build_coupled_scene(scene, frame_end=14)
    cloth = objs["cloth"]
    rigid = objs["rigid"]

    scene.frame_set(1)
    init_cloth = np.empty(len(cloth.data.vertices) * 3, dtype=np.float32)
    cloth.data.vertices.foreach_get("co", init_cloth)
    init_cloth = init_cloth.reshape((-1, 3))
    init_rigid_loc = rigid.location.copy()

    res = bpy.ops.gpuxpbd.toggle_unified_live()
    assert_true(res == {"FINISHED"} and scene.xpbd_world.live_playback, f"toggle_unified_live failed: {res}")
    assert_true(active_world_session_count() == 1, f"Expected 1 active world session, got {active_world_session_count()}")

    liq_obj = bpy.data.objects.get(WORLD_LIQUID_OBJ_NAME)
    assert_true(liq_obj is not None, "Live XPBD World Liquid object not created")

    liq_centroids = []
    cloth_max_disp = 0.0
    for f in range(2, 13):
        scene.frame_set(f)
        cur_cloth = np.empty(len(cloth.data.vertices) * 3, dtype=np.float32)
        cloth.data.vertices.foreach_get("co", cur_cloth)
        cur_cloth = cur_cloth.reshape((-1, 3))
        assert_true(bool(np.all(np.isfinite(cur_cloth))), f"Non-finite live cloth at frame {f}")
        disp = float(np.linalg.norm(cur_cloth - init_cloth, axis=1).max())
        cloth_max_disp = max(cloth_max_disp, disp)

        if f in (2, 12):
            dg = bpy.context.evaluated_depsgraph_get()
            ev_liq = liq_obj.evaluated_get(dg)
            lme = ev_liq.to_mesh()
            try:
                assert_true(len(lme.vertices) > 0, f"Empty live OpenVDB liquid mesh at frame {f}")
                lco = np.empty(len(lme.vertices) * 3, dtype=np.float32)
                lme.vertices.foreach_get("co", lco)
                lpts = lco.reshape((-1, 3))
                assert_true(bool(np.all(np.isfinite(lpts))), f"Non-finite live liquid mesh at frame {f}")
                liq_centroids.append(lpts.mean(axis=0))
            finally:
                ev_liq.to_mesh_clear()

    rigid_disp = float((rigid.location - init_rigid_loc).length)
    liq_shift = float(np.linalg.norm(liq_centroids[-1] - liq_centroids[0]))
    wet_attr = cloth.data.attributes.get(WETNESS_ATTR_NAME)
    assert_true(wet_attr is not None, "Live wetness attribute missing")
    wvals = np.empty(len(wet_attr.data), dtype=np.float32)
    wet_attr.data.foreach_get("value", wvals)
    live_max_wet = float(wvals.max())

    assert_true(cloth_max_disp > 0.03 and cloth_max_disp < 1.2, f"Live cloth deformation out of physical bounds: disp={cloth_max_disp:.4f}m")
    # Verify pinned top row stayed locked to initial positions
    top_mask = init_cloth[:, 2] > 0.89
    pin_drift = float(np.linalg.norm(cur_cloth[top_mask] - init_cloth[top_mask], axis=1).max())
    assert_true(pin_drift < 1e-3, f"Pinned cloth top edge drifted during live playback: drift={pin_drift:.5f}m")
    assert_true(rigid_disp > 0.05, f"Live rigid body did not move: disp={rigid_disp:.4f}m")
    assert_true(liq_shift > 0.02, f"Live OpenVDB liquid did not move: shift={liq_shift:.4f}m")
    assert_true(live_max_wet > 0.05, f"Live wetness did not accumulate: max_wet={live_max_wet:.4f}")

    # Verify load_pre handler tears down active session cleanly with 0 leaks
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert_true(
        active_world_session_count() == 0,
        f"Expected 0 active world sessions after read_factory_settings, got {active_world_session_count()}",
    )
    print(
        f"  [PASS] Realtime Live Playback (1->12): cloth_disp={cloth_max_disp:.4f}m, "
        f"rigid_disp={rigid_disp:.4f}m, liq_shift={liq_shift:.4f}m, live_wet={live_max_wet:.3f}, "
        f"load_pre_leaks=0"
    )


def main() -> int:
    try:
        test_1_registration_i18n_and_abi()
        test_2_coupled_bake_e2e()
        test_3_realtime_timeline_playback_and_cleanup()
        print("\n=== ALL BLENDER 5.3 UNIFIED XPBD WORLD E2E GATES PASSED ===")
        return 0
    finally:
        try:
            gpu_xpbd_cloth.unregister()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
