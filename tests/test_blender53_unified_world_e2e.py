# SPDX-License-Identifier: GPL-2.0-or-later
"""Comprehensive 6-Stage Headless Blender 5.3 E2E Verification for Unified GPU XPBD World v1.0.

Run via:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
      --python-exit-code 1 --python tests/test_blender53_unified_world_e2e.py
"""

from __future__ import annotations

import importlib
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

import gpu_xpbd_world  # noqa: E402
from gpu_xpbd_world.core.fluid_scene import DISPLAY_MODIFIER  # noqa: E402
from gpu_xpbd_world.core.pc2_io import CACHE_MODIFIER_NAME  # noqa: E402
from gpu_xpbd_world.core.world_binding import (  # noqa: E402
    XPBD_CAP_CLOTH_PLASTICITY,
    XPBD_CAP_CLOTH_TEARING,
    XPBD_CAP_COSSERAT_HAIR,
    XPBD_CAP_RIGID_JOINTS,
    XPBD_CAP_SOFT_BODY,
    XPBD_WORLD_ABI_VERSION,
    load_world_library,
    query_world_device,
)
from gpu_xpbd_world.core.world_session import (  # noqa: E402
    RESIDUAL_ATTR_NAME,
    WETNESS_ATTR_NAME,
    WORLD_LIQUID_OBJ_NAME,
    XPBDWorldSession,
    active_world_session_count,
    get_live_world_session,
)
from gpu_xpbd_world.geonodes import (  # noqa: E402
    ATTR_STRETCH_RATIO,
    close_gn_timeline_session,
    find_gn_cloth_binding,
)
from gpu_xpbd_world.i18n import tr_iface  # noqa: E402
from gpu_xpbd_world.locales.zh_hans import TRANSLATIONS as ZH_TRANSLATIONS  # noqa: E402


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def clear_scene() -> None:
    close_gn_timeline_session()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_active(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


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


def make_sphere_mesh(scene: bpy.types.Scene, name: str, center, radius: float) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=radius)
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


def make_hair_curves(
    scene: bpy.types.Scene,
    name: str = "TestGroom",
    num_strands: int = 24,
    pts_per_strand: int = 8,
    head_center=(0.0, 0.0, 0.50),
    head_radius: float = 0.18,
    strand_len: float = 0.32,
) -> bpy.types.Object:
    curves_data = bpy.data.hair_curves.new(name=name)
    # Blender 5.3 Hair Curves ID API: add_curves([n_pts, ...])
    lengths = [pts_per_strand] * num_strands
    curves_data.add_curves(lengths)
    total_pts = num_strands * pts_per_strand
    pos = np.empty((total_pts, 3), dtype=np.float32)
    cx, cy, cz = head_center
    for s in range(num_strands):
        az = 2.0 * math.pi * (s / num_strands)
        el = 0.35 + 0.35 * ((s % 3) / 2.0)  # upper hemisphere
        nx = math.cos(el) * math.cos(az)
        ny = math.cos(el) * math.sin(az)
        nz = math.sin(el)
        # Outward tangent direction so gravity makes tips visibly bend down
        for k in range(pts_per_strand):
            t = k / (pts_per_strand - 1)
            r = head_radius + 0.01 + t * strand_len
            idx = s * pts_per_strand + k
            pos[idx, 0] = cx + nx * r
            pos[idx, 1] = cy + ny * r
            pos[idx, 2] = cz + nz * (head_radius + 0.01) + t * 0.05
    curves_data.points.foreach_set("position", pos.ravel())
    obj = bpy.data.objects.new(name, curves_data)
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

    fluid_src = make_box_mesh(scene, "WaterfallSource", (0.0, -0.14, 0.66), (0.22, 0.14, 0.18))
    fluid_src.gpuxpbd.role = "FLUID_SOURCE"
    fluid_src["gpuxpbd_initial_velocity"] = (0.0, 2.2, -0.3)

    rigid = make_box_mesh(scene, "DynamicRigidBox", (0.45, 0.15, 0.75), (0.10, 0.10, 0.10))
    rigid.gpuxpbd.role = "RIGID_DYNAMIC"
    rigid.gpuxpbd.rigid_density_ratio = 0.6
    rigid.gpuxpbd.rigid_friction = 0.25

    collider = make_box_mesh(scene, "AnimatedFloorCollider", (0.0, 0.0, 0.04), (0.85, 0.85, 0.03))
    collider.gpuxpbd.role = "COLLIDER"
    collider.gpuxpbd.collider_enabled = True
    collider.location = (0.0, 0.0, 0.04)
    collider.keyframe_insert(data_path="location", frame=1)
    collider.location = (0.0, 0.0, 0.10)
    collider.keyframe_insert(data_path="location", frame=frame_end)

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


def stage_1_registration_i18n_abi_and_zero_legacy() -> None:
    print("\n=== [1/6] Registration, EN & zh_hans i18n, Zero Legacy Imports, ABI v10000 & Benchmark ===")
    # Verify ALL legacy modules are permanently deleted
    for forbidden in (
        "gpu_xpbd_world.core.binding",
        "gpu_xpbd_world.core.fluid_binding",
        "gpu_xpbd_world.core.session",
        "gpu_xpbd_world.fluid",
    ):
        try:
            importlib.import_module(forbidden)
            raise AssertionError(f"Legacy module still importable: {forbidden}")
        except ModuleNotFoundError:
            pass

    gpu_xpbd_world.register()
    lib = load_world_library()
    assert_true(int(lib.xpbd_world_abi_version()) == XPBD_WORLD_ABI_VERSION, "ABI mismatch")
    dinfo = query_world_device("AUTO")
    assert_true(dinfo.available, f"World device unavailable: {dinfo.error}")
    assert_true(hasattr(bpy.context.scene, "xpbd_world"), "Scene.xpbd_world missing")
    assert_true(not hasattr(bpy.context.scene, "gpuxpbd_liquid"), "Legacy Scene.gpuxpbd_liquid should not exist")
    assert_true(hasattr(bpy.ops.gpuxpbd, "bake_unified_world"), "bake_unified_world operator missing")
    assert_true(hasattr(bpy.ops.gpuxpbd, "toggle_unified_live"), "toggle_unified_live operator missing")
    assert_true(hasattr(bpy.ops.gpuxpbd, "quick_setup_world_entity"), "quick_setup_world_entity missing")

    # Verify bilingual English & Simplified Chinese translations
    bpy.context.preferences.view.language = "zh_HANS"
    for key in (
        "Unified GPU XPBD World",
        "Bake Unified World",
        "Live Unified Playback",
        "Fluid <-> Cloth",
        "Cloth <-> 6-DOF Rigid",
        "Wetness Mass Scale",
        "6-DOF Rigid Body",
        "Quick Setup Helpers",
    ):
        assert_true(key in ZH_TRANSLATIONS, f"Missing zh_hans translation key: {key}")
        zh = tr_iface(key)
        assert_true(zh == ZH_TRANSLATIONS[key] and zh != key, f"zh_hans lookup failed for {key}: got {zh!r}")

    bpy.context.preferences.view.language = "en_US"
    assert_true(tr_iface("Unified GPU XPBD World") == "Unified GPU XPBD World", "en_US fallback failed")

    # Verify v1.0 GPU Benchmark operator runs cleanly on libgpu_xpbd_world
    res_bench = bpy.ops.gpuxpbd.benchmark_gpu()
    assert_true(res_bench == {"FINISHED"}, f"benchmark_gpu failed: {res_bench}")
    assert_true("v10000" in bpy.context.scene.xpbd_world.stat_backend_summary, "Benchmark summary missing v10000")

    # Verify clean unregister + re-register cycle
    gpu_xpbd_world.unregister()
    assert_true(not hasattr(bpy.types.Scene, "xpbd_world"), "Scene.xpbd_world not cleaned on unregister")
    gpu_xpbd_world.register()
    assert_true(hasattr(bpy.types.Scene, "xpbd_world"), "Scene.xpbd_world missing after re-register")
    print(
        f"  [PASS] Stage 1: Zero legacy modules, EN+zh_HANS OK, "
        f"ABI v{dinfo.abi_version} | {dinfo.device_name} | {dinfo.backend} (UMA={dinfo.uma_zero_copy})"
    )


def stage_2_cloth_presets_geonodes_and_stability() -> None:
    print("\n=== [2/6] Cloth + Fabric Presets + GeoNodes (GPU Cloth Dynamics / Collider) + Stability Monitor ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 12
    scene.render.fps = 60

    # Horizontal cloth pinned at two opposite corners, draping over a sphere collider
    bm = bmesh.new()
    nx, ny = 12, 12
    grid = []
    for j in range(ny):
        row = []
        y = -0.35 + 0.70 * j / (ny - 1)
        for i in range(nx):
            x = -0.35 + 0.70 * i / (nx - 1)
            row.append(bm.verts.new((x, y, 0.75)))
        grid.append(row)
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    pin_idx = [grid[0][0].index, grid[0][nx - 1].index]
    me = bpy.data.meshes.new("GNClothSheet")
    bm.to_mesh(me)
    bm.free()

    cloth = bpy.data.objects.new("GNClothSheet", me)
    scene.collection.objects.link(cloth)
    vg = cloth.vertex_groups.new(name="Pin")
    vg.add(pin_idx, 1.0, "REPLACE")
    cloth.gpuxpbd.pin_group = "Pin"
    cloth.gpuxpbd.fabric_preset = "SILK"
    assert_true(cloth.gpuxpbd.fabric_preset == "SILK", "Fabric preset assignment failed")

    sphere = make_sphere_mesh(scene, "GNSphereCollider", (0.0, 0.0, 0.45), radius=0.18)
    set_active(sphere)
    assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER") == {"FINISHED"}, "Add GPU Collider failed")
    assert_true(sphere.gpuxpbd.role == "COLLIDER", "GPU Collider role not set")

    set_active(cloth)
    assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="CLOTH") == {"FINISHED"}, "Add GPU Cloth Dynamics failed")
    gn_bind = find_gn_cloth_binding(cloth)
    assert_true(gn_bind is not None, "GPU Cloth Dynamics binding missing")
    gn_bind.set_value("Body Collider", sphere)
    gn_bind.set_value("Substeps", 6)

    # 1. Step Live GN Timeline frames 1 -> 9
    scene.frame_set(1)
    init_z = 0.75
    min_z_seen = init_z
    for f in range(2, 10):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = cloth.evaluated_get(dg)
        em = ev.to_mesh()
        try:
            co = np.empty(len(em.vertices) * 3, dtype=np.float32)
            em.vertices.foreach_get("co", co)
            pts = co.reshape((-1, 3))
            assert_true(bool(np.all(np.isfinite(pts))), f"Non-finite GN cloth at frame {f}")
            min_z_seen = min(min_z_seen, float(pts[:, 2].min()))
        finally:
            ev.to_mesh_clear()

    gn_drop = init_z - min_z_seen
    assert_true(gn_drop > 0.03, f"GN live cloth barely drooped: drop={gn_drop:.4f}m")
    car = gn_bind.get_carrier_object()
    assert_true(car is not None, "GN carrier object missing after live step")
    close_gn_timeline_session()

    # 2. Run .pc2 bake + StabilityMonitor + Residual Error verification
    with tempfile.TemporaryDirectory(prefix="xpbd_gn_cloth_") as tmpdir:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmpdir) / "gn_cloth.blend"))
        set_active(cloth)
        res = bpy.ops.gpuxpbd.bake_cache()
        assert_true(res == {"FINISHED"}, f"bake_cache failed: {res}")

        cmod = car.modifiers.get(CACHE_MODIFIER_NAME) or cloth.modifiers.get(CACHE_MODIFIER_NAME)
        assert_true(cmod is not None and cmod.type == "MESH_CACHE", "Baked MESH_CACHE missing")
        pc2_file = Path(bpy.path.abspath(cmod.filepath))
        assert_true(pc2_file.is_file() and pc2_file.stat().st_size > 32, f".pc2 file missing: {pc2_file}")
        assert_true(bool(cloth.gpuxpbd.stat_stability_summary), "StabilityMonitor summary missing")
        assert_true(bool(cloth.gpuxpbd.stat_collider_summary), "Collider topology summary missing")
        res_attr = cloth.data.attributes.get(RESIDUAL_ATTR_NAME) or car.data.attributes.get(ATTR_STRETCH_RATIO)
        assert_true(res_attr is not None, "Residual error attribute missing on baked cloth/carrier")

        print(
            f"  [PASS] Stage 2: GN live_drop={gn_drop:.4f}m, .pc2={pc2_file.stat().st_size}B, "
            f"stability='{cloth.gpuxpbd.stat_stability_summary}'"
        )


def stage_3_hair_curves_guide_proxy_and_gn() -> None:
    print("\n=== [3/6] Hair Curves + Groom Guide-Proxy + GPU Hair Dynamics E2E ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 12
    scene.render.fps = 60

    head = make_sphere_mesh(scene, "ScalpHeadCollider", (0.0, 0.0, 0.50), radius=0.18)
    set_active(head)
    assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="COLLIDER") == {"FINISHED"}, "Head collider add failed")

    groom = make_hair_curves(scene, "ProxyGroom", num_strands=24, pts_per_strand=8)
    groom.gpuxpbd.hair_preset = "WAVY_LOCKS"
    groom.gpuxpbd.hair_use_guide_proxy = True
    groom.gpuxpbd.hair_max_guide_curves = 8
    groom.gpuxpbd.hair_guide_points = 8
    groom.gpuxpbd.collider_object = head

    set_active(groom)
    assert_true(bpy.ops.gpuxpbd.add_gn_modifier(modifier_kind="HAIR") == {"FINISHED"}, "Add GPU Hair Dynamics failed")
    hbind = find_gn_cloth_binding(groom)
    assert_true(hbind is not None and hbind.is_hair, "GPU Hair Dynamics binding missing")
    hbind.set_value("Substeps", 6)
    hbind.set_value("Guide Proxy", True)
    hbind.set_value("Max Guide Curves", 8)
    hbind.set_value("Guide Points", 8)

    scene.frame_set(1)
    dg0 = bpy.context.evaluated_depsgraph_get()
    c0 = groom.evaluated_get(dg0).data
    p0 = np.empty(len(c0.points) * 3, dtype=np.float32)
    c0.points.foreach_get("position", p0)
    p0 = p0.reshape((-1, 3))

    max_tip_disp = 0.0
    max_root_drift = 0.0
    for f in range(2, 11):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cf = groom.evaluated_get(dg).data
        pf = np.empty(len(cf.points) * 3, dtype=np.float32)
        cf.points.foreach_get("position", pf)
        pf = pf.reshape((-1, 3))
        assert_true(bool(np.all(np.isfinite(pf))), f"Non-finite hair points at frame {f}")
        roots_f = pf[0::8]
        roots_0 = p0[0::8]
        tips_f = pf[7::8]
        tips_0 = p0[7::8]
        max_root_drift = max(max_root_drift, float(np.linalg.norm(roots_f - roots_0, axis=1).max()))
        max_tip_disp = max(max_tip_disp, float(np.linalg.norm(tips_f - tips_0, axis=1).max()))

    close_gn_timeline_session()
    assert_true(max_root_drift < 0.01, f"Hair roots drifted excessively: {max_root_drift:.4f}m")
    assert_true(max_tip_disp > 0.015, f"Hair tips barely moved under gravity: {max_tip_disp:.4f}m")
    print(
        f"  [PASS] Stage 3: Hair Groom Guide-Proxy (24 strands -> 8 guides) | "
        f"tip_disp={max_tip_disp:.4f}m, root_drift={max_root_drift:.5f}m, 0 NaN/Inf"
    )


def stage_4_liquid_dynamic_obstacle_force_rigid_openvdb() -> None:
    print("\n=== [4/6] Liquid + Rotating Dynamic Obstacle + Force Fields + 6-DOF Rigid + OpenVDB E2E ===")
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 16
    scene.render.fps = 60

    domain = make_domain_empty(scene, "LiquidDomain", (0.0, 0.0, 0.55), (0.85, 0.85, 0.55))
    src = make_box_mesh(scene, "TankWater", (0.0, 0.0, 0.32), (0.35, 0.35, 0.22))
    src.gpuxpbd.role = "FLUID_SOURCE"

    # Animated rotating paddle obstacle sweeping through the tank
    paddle = make_box_mesh(scene, "RotatingPaddle", (0.0, 0.0, 0.30), (0.28, 0.04, 0.20))
    paddle.gpuxpbd.role = "COLLIDER"
    paddle.gpuxpbd.collider_enabled = True
    paddle.rotation_euler = (0.0, 0.0, 0.0)
    paddle.keyframe_insert(data_path="rotation_euler", frame=1)
    paddle.rotation_euler = (0.0, 0.0, math.radians(75.0))
    paddle.keyframe_insert(data_path="rotation_euler", frame=16)

    # 6-DOF dynamic rigid body floating/falling in the water
    buoy = make_box_mesh(scene, "FloatingCube", (0.24, 0.24, 0.62), (0.09, 0.09, 0.09))
    buoy.gpuxpbd.role = "RIGID_DYNAMIC"
    buoy.gpuxpbd.rigid_density_ratio = 0.55
    buoy_start_z = float(buoy.location.z)

    # Blender Vortex Force Field
    bpy.ops.object.effector_add(type="VORTEX", location=(0.0, 0.0, 0.30))
    vortex = bpy.context.active_object
    vortex.field.strength = 3.0

    w = scene.xpbd_world
    w.backend = "AUTO"
    w.substeps = 4
    w.solver_iterations = 4
    w.fluid_domain = domain
    w.fluid_spacing = 0.05

    with tempfile.TemporaryDirectory(prefix="xpbd_liquid_paddle_") as tmpdir:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmpdir) / "liquid_paddle.blend"))
        res = bpy.ops.gpuxpbd.bake_unified_world()
        assert_true(res == {"FINISHED"}, f"Stage 4 bake_unified_world failed: {res}")

        assert_true(buoy.animation_data is not None and buoy.animation_data.action is not None, "Buoy action missing")
        buoy_dz = 0.0
        for f in range(2, 17):
            scene.frame_set(f)
            buoy_dz = max(buoy_dz, abs(float(buoy.location.z) - buoy_start_z))
        assert_true(buoy_dz > 0.04, f"6-DOF rigid body barely moved: peak_dz={buoy_dz:.4f}m")

        liq_obj = bpy.data.objects.get(WORLD_LIQUID_OBJ_NAME)
        assert_true(liq_obj is not None, "OpenVDB liquid object missing")
        centroids = []
        last_v, last_f = 0, 0
        for f in (1, 14):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = liq_obj.evaluated_get(dg)
            me = ev.to_mesh()
            try:
                last_v, last_f = len(me.vertices), len(me.polygons)
                assert_true(last_v > 0 and last_f > 0, f"Empty OpenVDB surface at frame {f}")
                co = np.empty(last_v * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                pts = co.reshape((-1, 3))
                assert_true(bool(np.all(np.isfinite(pts))), f"Non-finite liquid mesh at frame {f}")
                centroids.append(pts.mean(axis=0))
            finally:
                ev.to_mesh_clear()

        liq_shift = float(np.linalg.norm(centroids[1] - centroids[0]))
        assert_true(liq_shift > 0.015, f"Liquid barely moved under rotating obstacle/vortex: shift={liq_shift:.4f}m")
        print(
            f"  [PASS] Stage 4: Rotating paddle + Vortex + 6-DOF Rigid (dz={buoy_dz:.4f}m) + "
            f"OpenVDB (V={last_v}, F={last_f}, shift={liq_shift:.4f}m), 0 NaN/Inf"
        )


def stage_5_full_multiphysics_coupled_bake() -> None:
    print("\n=== [5/6] Full Multi-Physics Coupled Bake E2E (Waterfall + Cloth + 6-DOF Rigid + Collider + Wind) ===")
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

        wet_attr = cloth.data.attributes.get(WETNESS_ATTR_NAME)
        assert_true(wet_attr is not None and wet_attr.data_type == "FLOAT", "xpbd_wetness attribute missing on cloth")
        wet_vals = np.empty(len(wet_attr.data), dtype=np.float32)
        wet_attr.data.foreach_get("value", wet_vals)
        assert_true(bool(np.all(np.isfinite(wet_vals))), "Non-finite wetness values")
        max_wet = float(wet_vals.max())
        assert_true(max_wet > 0.05, f"Expected xpbd_wetness > 0.05 on soaked cloth, got {max_wet:.4f}")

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
            f"  [PASS] Stage 5: cloth_peak_y={peak_y:.4f}m, max_wetness={max_wet:.3f}, "
            f"rigid_dz={rigid_dz:.4f}m, OpenVDB=(V={liq_verts}, F={liq_polys}), 0 NaN/Inf"
        )


def stage_6_realtime_playback_live_drape_and_load_pre() -> None:
    print("\n=== [6/6] Realtime Unified Timeline Playback (1->12), Live Grab/ShapeKey & load_pre Teardown ===")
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
    cur_cloth = init_cloth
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

    assert_true(cloth_max_disp > 0.03 and cloth_max_disp < 1.2, f"Live cloth disp out of bounds: {cloth_max_disp:.4f}m")
    top_mask = init_cloth[:, 2] > 0.89
    pin_drift = float(np.linalg.norm(cur_cloth[top_mask] - init_cloth[top_mask], axis=1).max())
    assert_true(pin_drift < 1e-3, f"Pinned cloth top edge drifted: {pin_drift:.5f}m")
    assert_true(rigid_disp > 0.05, f"Live rigid body did not move: disp={rigid_disp:.4f}m")
    assert_true(liq_shift > 0.02, f"Live OpenVDB liquid did not move: shift={liq_shift:.4f}m")
    assert_true(live_max_wet > 0.05, f"Live wetness did not accumulate: max_wet={live_max_wet:.4f}")

    # Verify Ctrl+LMB grab pin-override hook & Save Drape to Shape Key operator
    live_sess = get_live_world_session(scene)
    assert_true(live_sess is not None, "Live world session lookup failed")
    grab_targets = np.empty((cur_cloth.shape[0], 4), dtype=np.float32)
    grab_targets[:, :3] = cur_cloth
    grab_targets[:, 3] = 0.0
    grab_targets[0, 1] += 0.15
    grab_targets[0, 3] = 1.0
    live_sess.set_cloth_pin_override(cloth, grab_targets)
    live_sess.step_frame(bpy.context.evaluated_depsgraph_get(), frame=13)
    live_sess.clear_cloth_pin_overrides()

    set_active(cloth)
    assert_true(bpy.ops.gpuxpbd.save_drape_shapekey() == {"FINISHED"}, "save_drape_shapekey failed")
    assert_true(cloth.data.shape_keys is not None and len(cloth.data.shape_keys.key_blocks) >= 2, "Shape key not created")

    # Verify load_pre handler tears down active session cleanly with 0 leaks
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert_true(
        active_world_session_count() == 0,
        f"Expected 0 active world sessions after read_factory_settings, got {active_world_session_count()}",
    )
    print(
        f"  [PASS] Stage 6: Live Playback (1->12): cloth_disp={cloth_max_disp:.4f}m, "
        f"rigid_disp={rigid_disp:.4f}m, liq_shift={liq_shift:.4f}m, live_wet={live_max_wet:.3f}, "
        f"grab_hook+shapekey=OK, load_pre_leaks=0"
    )


def stage_7_phase3_unified_world() -> None:
    print("\n=== [7/7] Phase 3 Soft Body, Joints, Cloth Tearing, Cosserat Hair & UI ===")
    clear_scene()
    scene = bpy.context.scene

    soft = make_box_mesh(scene, "Phase3 Soft", (0.0, 0.0, 1.25), (0.28, 0.28, 0.28))
    soft.gpuxpbd.role = "SOFT_BODY"
    # Valid 5-tet decomposition of Blender's binary-XYZ cube (central tet 0-3-5-6 + 4 corners)
    soft["xpbd_tet_indices"] = [0, 1, 3, 5, 0, 2, 3, 6, 0, 4, 5, 6, 3, 5, 6, 7, 0, 3, 5, 6]
    soft.gpuxpbd.soft_tet_resolution = 6

    body_a = make_box_mesh(scene, "Phase3 Body A", (-0.45, 0.0, 1.0), (0.16, 0.16, 0.16))
    body_b = make_box_mesh(scene, "Phase3 Body B", (0.45, 0.0, 1.0), (0.16, 0.16, 0.16))
    body_a.gpuxpbd.role = "RIGID_DYNAMIC"
    body_b.gpuxpbd.role = "RIGID_DYNAMIC"
    joint = bpy.data.objects.new("Phase3 Hinge", None)
    joint.empty_display_type = "ARROWS"
    joint.location = (-0.45, 0.0, 1.0)
    scene.collection.objects.link(joint)
    joint.gpuxpbd.role = "RIGID_JOINT"
    joint.gpuxpbd.joint_type = "HINGE"
    joint.gpuxpbd.joint_body_a = body_a
    joint.gpuxpbd.joint_body_b = None
    joint_ball = bpy.data.objects.new("Phase3 Ball Joint", None)
    joint_ball.empty_display_type = "ARROWS"
    joint_ball.location = (0.0, 0.0, 1.0)
    scene.collection.objects.link(joint_ball)
    joint_ball.gpuxpbd.role = "RIGID_JOINT"
    joint_ball.gpuxpbd.joint_type = "BALL"
    joint_ball.gpuxpbd.joint_body_a = body_a
    joint_ball.gpuxpbd.joint_body_b = body_b
    joint_ball.gpuxpbd.joint_breakable = True
    joint_ball.gpuxpbd.joint_break_force = 1e6
    joint_ball.gpuxpbd.joint_break_torque = 1e6

    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=10, y_segments=8, size=0.9)
    for vertex in bm.verts:
        vertex.co = (vertex.co.x, 0.0, vertex.co.y)
    me = bpy.data.meshes.new("Phase3 Tear Cloth")
    bm.to_mesh(me)
    bm.free()
    cloth = bpy.data.objects.new("Phase3 Tear Cloth", me)
    cloth.location = (0.0, 0.0, 1.65)
    scene.collection.objects.link(cloth)
    pin = cloth.vertex_groups.new(name="Pin")
    pin.add([v.index for v in me.vertices if v.co.z > 0.44], 1.0, "REPLACE")
    cloth.gpuxpbd.role = "CLOTH"
    cloth.gpuxpbd.pin_group = "Pin"
    cloth.gpuxpbd.cloth_enable_plasticity = True
    cloth.gpuxpbd.cloth_enable_tearing = True
    cloth.gpuxpbd.cloth_enable_topology_split = True
    cloth.gpuxpbd.cloth_tear_stretch_threshold = 1.05
    cloth.gpuxpbd.cloth_max_tears_per_frame = 128

    hair = make_hair_curves(scene, "Phase3 Cosserat Hair", num_strands=8, pts_per_strand=6, head_center=(0.0, 0.0, 0.65))
    hair.gpuxpbd.role = "HAIR"
    hair.gpuxpbd.hair_enable_cosserat = True
    hair.gpuxpbd.hair_cosserat_twist_compliance = 1e-6

    session = None
    try:
        session = XPBDWorldSession(bpy.context, mode="LIVE", frame_start=1, frame_end=3)
        required = XPBD_CAP_SOFT_BODY | XPBD_CAP_RIGID_JOINTS | XPBD_CAP_CLOTH_PLASTICITY | XPBD_CAP_CLOTH_TEARING | XPBD_CAP_COSSERAT_HAIR
        assert_true((session.phase3_caps & required) == required, f"Phase 3 capability mask incomplete: 0x{session.phase3_caps:X}")
        assert_true(len(session.soft_bodies) == 1, "Soft body was not registered")
        assert_true(len(session.rigid_joints) == 2, "Hinge/ball rigid joints were not registered")
        assert_true(len(session._cosserat) == 1, "Cosserat hair was not configured")
        session.step_frame(bpy.context.evaluated_depsgraph_get(), frame=1, substeps_override=1, iters_override=2)
        session.step_frame(bpy.context.evaluated_depsgraph_get(), frame=2, substeps_override=1, iters_override=2)

        soft_pos = session.client.read_positions(session.soft_bodies[0].entity_id)
        assert_true(np.isfinite(soft_pos).all(), "Soft body output contains non-finite positions")
        assert_true(float(np.mean(soft_pos[:, 2])) < 1.35, "Soft body did not respond to gravity")
        soft_data = session.soft_bodies[0].mesh_data
        if soft_pos.shape[0] == soft_data.positions_world.shape[0]:
            def tet_volume_sum(points):
                t = points[soft_data.tet_indices]
                return float(np.abs(np.linalg.det(t[:, 1:] - t[:, :1])).sum() / 6.0)
            rest_volume = tet_volume_sum(soft_data.positions_world)
            current_volume = tet_volume_sum(soft_pos[:, :3])
            assert_true(0.35 < current_volume / max(rest_volume, 1e-8) < 1.8, "Soft body volume changed outside tolerance")

        for joint_rec in session.rigid_joints:
            joint_state = session.client.read_rigid_joint_state(joint_rec.entity_id)
            assert_true(np.isfinite(np.asarray(joint_state.applied_impulse)).all(), "Rigid joint state contains non-finite impulse")
            assert_true(int(joint_state.broken) == 0, "Unexpected rigid joint break under high threshold")

        info_before = session.client.get_entity_topology_info(session.cloths[0].entity_id)
        session.step_frame(bpy.context.evaluated_depsgraph_get(), frame=3, substeps_override=1, iters_override=2)
        info_after = session.client.get_entity_topology_info(session.cloths[0].entity_id)
        assert_true(int(info_after.topology_epoch) >= int(info_before.topology_epoch), "Cloth topology epoch regressed")
        if int(info_after.topology_epoch) > int(info_before.topology_epoch):
            assert_true(len(cloth.data.vertices) == int(info_after.render_vertex_count), "Torn cloth mesh vertex split was not applied")

        for key in ("Tet Soft Body", "6-DOF Rigid Joint", "Cloth Plasticity & Tearing", "Cosserat Twist Hair", "Create Soft Body Drop"):
            assert_true(key in ZH_TRANSLATIONS, f"Missing Phase 3 zh_hans translation: {key}")
        assert_true(hasattr(bpy.types.Object, "gpuxpbd"), "Object Phase 3 property registration missing")
        assert_true(hasattr(bpy.types.Scene, "xpbd_world"), "World property registration missing")
        print(
            f"  [PASS] Stage 7: caps=0x{session.phase3_caps:X}, soft={len(session.soft_bodies)}, "
            f"joints={len(session.rigid_joints)}, cosserat={len(session._cosserat)}, "
            f"topology_epoch={int(info_after.topology_epoch)}"
        )
    finally:
        if session is not None:
            session.close()


def main() -> int:
    try:
        stage_1_registration_i18n_abi_and_zero_legacy()
        stage_2_cloth_presets_geonodes_and_stability()
        stage_3_hair_curves_guide_proxy_and_gn()
        stage_4_liquid_dynamic_obstacle_force_rigid_openvdb()
        stage_5_full_multiphysics_coupled_bake()
        stage_6_realtime_playback_live_drape_and_load_pre()
        stage_7_phase3_unified_world()
        print("\n=== ALL 7 BLENDER 5.3 UNIFIED XPBD WORLD E2E STAGES PASSED ===")
        return 0
    finally:
        try:
            gpu_xpbd_world.unregister()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
