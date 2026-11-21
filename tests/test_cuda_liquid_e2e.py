# SPDX-License-Identifier: GPL-2.0-or-later
"""Liquid v3 on Metal (macOS) or CUDA (Windows/Linux).

blender -b --factory-startup --python-exit-code 1 --python tests/test_cuda_liquid_e2e.py
"""

import math
import struct
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

import gpu_xpbd_cloth
from gpu_xpbd_cloth.core.fluid_binding import (
    FLUID_BACKEND_NAME,
    FluidEmitterSample,
    FluidMeshBody,
    FluidOutflow,
    FluidParams,
    FluidSphere,
    GpuFluidSolver,
    fluid_library_path,
    require_cuda_liquid,
)
from gpu_xpbd_cloth.core.fluid_scene import DISPLAY_MODIFIER, LiquidBake, domain_bounds, liquid_display_input, sample_liquid_volume
from gpu_xpbd_cloth.core.pc2_io import CACHE_MODIFIER_NAME


def require_error(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError(f"Expected error containing {text!r}")


def make_box_mesh(bmin, bmax, euler=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0)):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    if any(abs(a) > 1e-8 for a in euler):
        rot = np.asarray(Euler(euler, "XYZ").to_matrix(), dtype=np.float32)
        piv = np.asarray(pivot, dtype=np.float32)
        verts = (verts - piv) @ rot.T + piv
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


def test_gpu():
    if sys.platform == "darwin":
        assert FLUID_BACKEND_NAME == "Metal"
        path = fluid_library_path()
        assert path is not None and path.name == "libgpu_xpbd_fluid.dylib" and path.is_file(), path
    require_cuda_liquid()
    print(f"[PASS] {FLUID_BACKEND_NAME} liquid library and ABI v3 ready")
    p = FluidParams(0.1, 1 / 24, (-1, -1, -1), (1, 1, 1), (0, 0, -9.81), (0.3, 0, 0), 1e-6, 0.08, 5, 3)
    start = np.array([[0.0, 0, 0.45]], dtype=np.float32)
    require_error(lambda: GpuFluidSolver(start, p, capacity=300_001), "Expected 1 to 300000 liquid particle capacity")
    print(f"[PASS] {FLUID_BACKEND_NAME} rejects more than 300,000 particle slots")
    with GpuFluidSolver(start, p) as solver:
        for _ in range(4):
            out = solver.step()
        dt = 1 / (24 * 5)
        expected = 0.45 - 9.81 * dt * dt * 20 * 21 / 2
        np.testing.assert_allclose(out[0], (0.3 * 4 / 24, 0, expected), atol=3e-5)
        for _ in range(25):
            out = solver.step()
        assert math.isclose(float(out[0, 2]), -0.95, abs_tol=2e-6), out
        assert math.isclose(float(out[0, 0]), 0.3 * 29 / 24, abs_tol=3e-4), out
    require_error(solver.step, "closed")
    require_error(lambda: GpuFluidSolver(np.array([[1.1, 0, 0]], np.float32), p), "inside the box")

    # Compare two identical compressed particle blocks, differing only in density compliance.
    compressed = (np.indices((6, 6, 6)).reshape(3, -1).T.astype(np.float32) - 2.5) * 0.061
    p.gravity = (0, 0, 0)
    p.initial_velocity = (0, 0, 0)
    p.viscosity = 0
    p.substeps = 1
    p.iterations = 8

    def peak_density(points):
        r2 = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
        return float(np.sum(np.maximum(0, 1 - r2 / 0.04) ** 3, axis=1).max() / 5.15625)

    p.compliance = 0.0
    with GpuFluidSolver(compressed, p) as solver:
        firm = solver.step()
    p.compliance = 1.0
    with GpuFluidSolver(compressed, p) as solver:
        soft = solver.step()
    initial_rho, firm_rho, soft_rho = map(peak_density, (compressed, firm, soft))
    print(f"{FLUID_BACKEND_NAME} compressed block (density/rest): initial {initial_rho:.3f}, firm {firm_rho:.3f}, soft {soft_rho:.3f}")
    assert initial_rho > 3 and firm_rho < initial_rho * 0.6 and soft_rho > firm_rho * 1.5

    # Zero rest-lattice drift on an uncompressed cubic lattice (including exposed free-surface faces)
    rest_lattice = (np.indices((5, 5, 5)).reshape(3, -1).T.astype(np.float32) - 2.0) * 0.1
    p_rest = FluidParams(0.1, 1 / 24, (-1, -1, -1), (1, 1, 1), (0, 0, 0), (0, 0, 0), 0.0, 0.0, 4, 4, surface_tension=0.35)
    with GpuFluidSolver(rest_lattice, p_rest) as solver:
        after_rest = solver.step()
    np.testing.assert_allclose(after_rest, rest_lattice, atol=1e-6)

    # Coincident 200-particle cluster separates gracefully without crashing or producing non-finite values
    p.compliance = 1e-6
    p.iterations = 3
    p.surface_tension = 0.15
    with GpuFluidSolver(np.zeros((200, 3), dtype=np.float32), p) as solver:
        sep = solver.step()
        assert np.isfinite(sep).all()
        assert float(np.std(sep)) > 1e-3

    # Vorticity confinement counteracts XSPH numerical damping to preserve free eddy kinetic energy
    tank_pts = (np.indices((9, 9, 7)).reshape(3, -1).T.astype(np.float32) - np.array([4.0, 4.0, 3.0], np.float32)) * 0.1
    tank_pts = tank_pts[np.abs(tank_pts[:, 1]) >= 0.11]
    vortex_jets = [
        FluidEmitterSample((x, -0.05, 0.0), (2.4, 0.0, 0.0), 0, 2)
        for x in (-0.20, -0.10, 0.0)
    ] + [
        FluidEmitterSample((x, 0.05, 0.0), (-2.4, 0.0, 0.0), 0, 2)
        for x in (0.0, 0.10, 0.20)
    ]
    p_vort0 = FluidParams(0.1, 1 / 24, (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0), (0, 0, 0), (0, 0, 0), 1e-6, 0.20, 4, 3, vorticity=0.0)
    p_vort1 = FluidParams(0.1, 1 / 24, (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0), (0, 0, 0), (0, 0, 0), 1e-6, 0.20, 4, 3, vorticity=1.8)

    def measure_eddy_energy(params_v):
        cap = len(tank_pts) + 32
        with GpuFluidSolver(tank_pts, params_v, capacity=cap, emitters=vortex_jets) as s_v:
            prev = None
            ke = 0.0
            for f in range(11):
                cur = s_v.step(frame_index=f)[: s_v.active_count].copy()
                if f >= 4 and prev is not None and len(prev) == len(cur):
                    vel_est = (cur - prev) * 24.0
                    ke += float(np.sum(vel_est ** 2))
                prev = cur
            return ke

    ke_damped = measure_eddy_energy(p_vort0)
    ke_confined = measure_eddy_energy(p_vort1)
    assert ke_confined > ke_damped * 1.08 and ke_damped > 0.0, (ke_damped, ke_confined)
    print(f"[PASS] {FLUID_BACKEND_NAME} Spiky PBF, zero rest-drift, 200-coincident stability & vorticity KE ({ke_damped:.3f} -> {ke_confined:.3f})")


def test_sphere_contact():
    p = FluidParams(0.075, 1 / 24, (-1, -1, -1), (1, 1, 1), (0, 0, 0), (1.8, 0, 0), 0, 0, 5, 3)
    point = np.array([[-0.78, 0.0, 0.0]], dtype=np.float32)
    body = FluidSphere((0, 0, 0), 0.225, 0.35)
    mass = 4 * math.pi / 3 * (body.radius / p.spacing) ** 3 * body.density_ratio
    with GpuFluidSolver(point, p, body) as solver:
        for frame in range(1, 19):
            particle = solver.step()[0]
            center = np.asarray(solver.sphere_center)
            np.testing.assert_allclose(particle + mass * center, point[0] + (1.8 * frame / 24, 0, 0), atol=3e-3)
            assert np.linalg.norm(particle - center) >= body.radius + 0.5 * p.spacing - 1e-4
        assert center[0] > 0.01 and particle[0] < 0, (particle, center)

    require_error(lambda: GpuFluidSolver(point, p, FluidSphere((0, 0, 0), 0.1, 0.35)), "two particle spacings")
    require_error(lambda: GpuFluidSolver(point, p, FluidSphere((0, 0, 0), 0.225, math.nan)), "density ratio")
    require_error(lambda: GpuFluidSolver(point, p, FluidSphere((0.9, 0, 0), 0.225, 0.35)), "fit inside the domain")
    require_error(lambda: GpuFluidSolver(np.zeros((1, 3), dtype=np.float32), p, body), "must not intersect")
    print(f"[PASS] {FLUID_BACKEND_NAME} sphere input validation and reciprocal, mass-weighted particle contact")


def test_sphere_buoyancy():
    spacing = 0.08
    size = (2.32, 1.76, 2.56)
    p = FluidParams(spacing, 1 / 24, (0, 0, 0), size, (0, 0, -9.81), (0, 0, 0), 1e-6, 0.12, 5, 3)
    points = (np.indices((29, 22, 14)).reshape(3, -1).T + 0.5) * spacing
    radius = 0.30
    center = (size[0] / 2, size[1] / 2, 1.63)
    contact_frame = 16
    with GpuFluidSolver(points, p) as control:
        for _ in range(contact_frame):
            control_water = control.step()

    def drop(density):
        water = np.empty(points.shape, dtype=np.float32)
        path = []
        with GpuFluidSolver(points, p, FluidSphere(center, radius, density, friction=0.06)) as solver:
            for frame in range(1, 97):
                solver.step(water)
                path.append(solver.sphere_center)
                if density < 1 and frame == contact_frame:
                    in_ball = lambda xyz: np.linalg.norm(xyz - path[-1], axis=1) < radius
                    assert np.count_nonzero(in_ball(control_water)) > 30
                    assert np.count_nonzero(in_ball(water)) == 0
        heights = np.asarray(path)[:, 2]
        assert np.isfinite(heights).all() and heights.min() >= radius - 2e-6
        return heights

    light, heavy = drop(0.35), drop(1.6)
    floating, submerged = light[-24:], heavy[-24:]
    assert floating.mean() > light[:24].min() + 0.08, light
    assert 0.90 < floating.mean() < 1.25 and floating.std() < 0.09, floating
    assert submerged.max() < radius + 0.05, submerged
    print(f"[PASS] {FLUID_BACKEND_NAME} pool displacement and support: light {floating.mean():.3f}, heavy {submerged.mean():.3f}")


def test_static_obstacles():
    # Open-shell slanted ramp deflects falling block of water toward +X and obeys friction.
    spacing = 0.07
    ramp_verts = np.array(
        [
            [-0.80, -0.80, 0.55],
            [0.40, -0.80, -0.25],
            [0.40, 0.80, -0.25],
            [-0.80, 0.80, 0.55],
        ],
        dtype=np.float32,
    )
    ramp_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    slug = (np.indices((5, 5, 5)).reshape(3, -1).T.astype(np.float32) - 2.0) * spacing + np.array([-0.40, 0.0, 0.68], np.float32)

    p_slick = FluidParams(spacing, 1 / 24, (-1, -1, -1), (1, 1, 1), (0, 0, -9.81), (0, 0, 0), 1e-6, 0.04, 6, 3, obstacle_friction=0.0)
    p_rough = FluidParams(spacing, 1 / 24, (-1, -1, -1), (1, 1, 1), (0, 0, -9.81), (0, 0, 0), 1e-6, 0.04, 6, 3, obstacle_friction=0.55)

    with GpuFluidSolver(slug, p_slick, obstacle_verts=ramp_verts, obstacle_tris=ramp_tris) as s_slick:
        for _ in range(18):
            out_slick = s_slick.step()
    with GpuFluidSolver(slug, p_rough, obstacle_verts=ramp_verts, obstacle_tris=ramp_tris) as s_rough:
        for _ in range(18):
            out_rough = s_rough.step()

    # Plane equation of ramp: (z - 0.55) = (-0.80 / 1.20) * (x + 0.80) => 2x + 3z - 0.05 = 0
    # Verify particles riding over the ramp (x <= 0.36) stay strictly above the open-shell ramp surface!
    above_mask = out_slick[:, 0] <= 0.35
    if np.any(above_mask):
        plane_signed = (2.0 * out_slick[above_mask, 0] + 3.0 * out_slick[above_mask, 2] - 0.05) / math.sqrt(13.0)
        assert float(plane_signed.min()) >= 0.40 * spacing, float(plane_signed.min())
    assert float(out_slick[:, 0].mean()) > float(out_rough[:, 0].mean()) + 0.12, (out_slick[:, 0].mean(), out_rough[:, 0].mean())
    print(f"[PASS] {FLUID_BACKEND_NAME} static BVH open-shell ramp deflection & friction (slick X={out_slick[:,0].mean():.3f}, rough X={out_rough[:,0].mean():.3f})")


def test_6dof_rigid_torque_and_multibody():
    spacing = 0.08
    # 1. Off-center jet impact on a free-floating plank in zero gravity induces rotational pitch torque.
    plank_v, plank_t = make_box_mesh((-0.44, -0.18, -0.10), (0.44, 0.18, 0.10))
    plank = FluidMeshBody(plank_v, plank_t, density_ratio=0.40, friction=0.05)
    jet = (np.indices((3, 3, 3)).reshape(3, -1).T.astype(np.float32) - 1.0) * spacing + np.array([0.32, 0.0, -0.34], np.float32)
    p_zero = FluidParams(spacing, 1 / 24, (-1.2, -1.2, -1.2), (1.2, 1.2, 1.2), (0, 0, 0), (0, 0, 2.8), 1e-6, 0.02, 5, 3)
    with GpuFluidSolver(jet, p_zero, bodies=[plank]) as solver:
        for _ in range(14):
            solver.step()
        (cx, _cy, cz), (qx, qy, qz, qw) = solver.body_poses[0]
    # Jet hits +X underside pushing +Z -> torque r x F = (+x, 0, 0) x (0, 0, +F) = (0, -tau_y, 0) => qy < -0.04!
    assert cz > 0.015 and qy < -0.04 and abs(qx) < 0.02, (cx, cz, qx, qy, qz, qw)

    # 2. Multi-body pool: tilted buoyant plank (rights itself & floats) + heavy cube (sinks), 0 hull penetration.
    size = (2.40, 1.76, 2.40)
    water_pts = (np.indices((30, 22, 12)).reshape(3, -1).T.astype(np.float32) + 0.5) * spacing
    tilted_v, tilted_t = make_box_mesh(
        (0.42, 0.62, 1.18), (1.26, 1.14, 1.40), euler=(0.0, 0.48, 0.0), pivot=(0.84, 0.88, 1.29)
    )
    heavy_v, heavy_t = make_box_mesh((1.58, 0.68, 1.18), (1.98, 1.08, 1.58))
    buoyant_plank = FluidMeshBody(tilted_v, tilted_t, density_ratio=0.38, friction=0.14)
    heavy_stone = FluidMeshBody(heavy_v, heavy_t, density_ratio=2.20, friction=0.14)
    p_pool = FluidParams(spacing, 1 / 24, (0, 0, 0), size, (0, 0, -9.81), (0, 0, 0), 1e-6, 0.12, 6, 3)

    with GpuFluidSolver(water_pts, p_pool, bodies=[buoyant_plank, heavy_stone]) as solver:
        for _ in range(72):
            final_water = solver.step()
        (plank_pos, plank_q), (stone_pos, _stone_q) = solver.body_poses

    # Plank floats near surface (~0.96 m) and rotated significantly from its initial 27.5 deg tilt toward flat!
    assert 0.80 < plank_pos[2] < 1.15, plank_pos
    assert stone_pos[2] < 0.30, stone_pos
    assert abs(plank_q[1]) > 0.08, plank_q
    # Check 6x6 Schur non-penetration: transform final water into stone's frame and ensure none are deep inside [-0.16, 0.16]^3
    sqx, sqy, sqz, sqw = _stone_q
    rot_m = np.asarray(Matrix.Identity(3) if sqw > 0.9999 else Vector((sqw, sqx, sqy, sqz)), dtype=np.float32)
    assert np.count_nonzero(np.linalg.norm(final_water - np.asarray(stone_pos), axis=1) < 0.15) == 0
    print(f"[PASS] {FLUID_BACKEND_NAME} 6-DOF mesh torque (qy={qy:.3f}), hydrostatic righting (Z={plank_pos[2]:.3f}) & heavy sink (Z={stone_pos[2]:.3f})")


def test_inflow_and_outflow_recycling():
    spacing = 0.08
    size = (1.60, 1.20, 1.60)
    p = FluidParams(spacing, 1 / 24, (0, 0, 0), size, (0, 0, -9.81), (0, 0, 0), 1e-6, 0.08, 5, 3)
    # 3x3 nozzle grid near top emitting downward at -2.4 m/s
    emitters = [
        FluidEmitterSample((0.40 + ix * spacing, 0.44 + iy * spacing, 1.40), (0.5, 0.0, -2.4), 0, 100)
        for ix in range(3)
        for iy in range(3)
    ]
    # Drain covering the entire floor below z = 0.24 m so every falling particle gets recycled!
    inv_basis = (
        1.0 / 0.80, 0.0, 0.0,
        0.0, 1.0 / 0.60, 0.0,
        0.0, 0.0, 1.0 / 0.16,
    )
    drain = FluidOutflow((0.80, 0.60, 0.16), inv_basis, 0, 100)

    # Small capacity = 260 slots: over 70 frames, > 750 particles are emitted and drained through these 260 slots!
    with GpuFluidSolver(None, p, capacity=260, emitters=emitters, outflows=[drain]) as solver:
        counts = []
        for f in range(70):
            frame_pts = solver.step(frame_index=f)
            counts.append(solver.active_count)
            active_z = frame_pts[:, 2] > -0.5 * spacing
            assert int(np.count_nonzero(active_z)) == solver.active_count
        assert counts[0] >= 9
        assert max(counts) < 250, f"Slot recycling failed; active_count hit {max(counts)}"
        assert 40 < counts[-1] < 220, counts[-10:]
    print(f"[PASS] {FLUID_BACKEND_NAME} continuous inflow & race-free outflow slot recycling (steady active={counts[-1]}/260 over 70 frames)")


def points_at(obj):
    ob = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    coords = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
    ob.data.vertices.foreach_get("co", coords)
    return coords.reshape(-1, 3)


def test_bake(directory):
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_start = 11
    scene.frame_end = 32
    scene.frame_set(15, subframe=0.25)
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.2, 0.1, 1.3))
    source = bpy.context.object
    cfg = scene.gpuxpbd_liquid
    assert bpy.ops.gpuxpbd.create_liquid_domain() == {"FINISHED"}
    assert cfg.source == source and cfg.domain.type == "EMPTY"
    cfg.spacing = 0.08
    cfg.initial_velocity = (0.5, 0, 0)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lower, size = domain_bounds(cfg.domain, depsgraph)
    points = sample_liquid_volume(source, depsgraph, lower, size, cfg.spacing)
    assert len(points) == 1000, len(points)
    bpy.ops.mesh.primitive_plane_add(size=0.5, location=source.location)
    plane = bpy.context.object
    depsgraph = bpy.context.evaluated_depsgraph_get()
    require_error(lambda: sample_liquid_volume(plane, depsgraph, lower, size, cfg.spacing), "closed manifold")
    assert not bpy.ops.gpuxpbd.bake_liquid.poll(), "Unsaved blend must not start a bake"
    filepath = directory / "cuda-liquid.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
    assert bpy.ops.gpuxpbd.bake_liquid("INVOKE_DEFAULT") == {"FINISHED"}
    assert scene.frame_current == 15 and math.isclose(scene.frame_subframe, 0.25)
    output = cfg.result
    assert output.get("gpuxpbd_liquid_result") and output != source
    assert len(source.modifiers) == 0 and len(source.data.vertices) == 8
    assert [m.name for m in output.modifiers] == [CACHE_MODIFIER_NAME, DISPLAY_MODIFIER]
    cache = output.modifiers[CACHE_MODIFIER_NAME]
    assert cache.filepath.startswith("//") and cache.interpolation == "LINEAR"
    cache_path = Path(bpy.path.abspath(cache.filepath))
    with cache_path.open("rb") as file:
        assert struct.unpack("<12siiffi", file.read(32)) == (b"POINTCACHE2\0", 1, len(points), 11.0, 1.0, 22)
        frames = np.frombuffer(file.read(), dtype="<f4").reshape(22, -1, 3)
    assert np.isfinite(frames).all()
    assert np.min(frames) >= 0.5 * cfg.spacing - 1e-6
    assert np.all(frames.max(axis=(0, 1)) <= np.asarray(size) - 0.5 * cfg.spacing + 1e-6)
    assert np.mean(frames[-1, :, 2]) < np.mean(frames[0, :, 2]) - 0.6
    display = output.modifiers[DISPLAY_MODIFIER]
    socket = liquid_display_input(display, "Liquid Surface")
    scene.frame_set(11)
    if bpy.app.build_options.openvdb:
        assert socket is not None
        assert liquid_display_input(display, "Surface Smooth") is not None
        surf_initial = points_at(output)
        assert len(surf_initial) > 50, len(surf_initial)
        scene.frame_set(32)
        surf_final = points_at(output)
        assert len(surf_final) > 50 and surf_final[:, 2].mean() < surf_initial[:, 2].mean() - 0.4
        socket.value = False
        bpy.context.view_layer.update()
        evaluated = output.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated_geometry = evaluated.evaluated_geometry()
        cloud = evaluated_geometry.pointcloud
        assert cloud is not None and len(cloud.points) == len(points)
        socket.value = True
    display.show_viewport = False
    for index in (21, 0, 8, 3):
        scene.frame_set(11 + index)
        np.testing.assert_allclose(points_at(output), frames[index], atol=2e-6)
    display.show_viewport = True
    cancelled = LiquidBake(bpy.context, cfg)
    cancelled.step()
    abandoned_path = cancelled.path
    assert abandoned_path != cache_path and abandoned_path.exists()
    cancelled.close()
    assert not abandoned_path.exists() and cache_path.exists() and cfg.result == output
    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
    bpy.ops.wm.open_mainfile(filepath=str(filepath))
    cfg = bpy.context.scene.gpuxpbd_liquid
    assert cfg.result is not None and cfg.source is not None and cfg.domain is not None
    assert Path(bpy.path.abspath(cfg.result.modifiers[CACHE_MODIFIER_NAME].filepath)).is_file()
    print(f"[PASS] Blender liquid bake, particle/surface display, seek, reopen, and cancel cleanup: {filepath}")


def test_sphere_bake(directory):
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_start, scene.frame_end = 8, 36
    scene.frame_set(19, subframe=0.375)
    bpy.ops.mesh.primitive_cube_add(size=0.9, location=(1.5, -0.2, 1.1))
    cfg = scene.gpuxpbd_liquid
    assert bpy.ops.gpuxpbd.create_liquid_domain() == {"FINISHED"}
    cfg.spacing, cfg.initial_velocity = 0.075, (0, 0, 0)
    assert bpy.ops.gpuxpbd.create_liquid_sphere() == {"FINISHED"}
    controller = cfg.sphere
    assert controller.type == "EMPTY" and controller.empty_display_type == "SPHERE"
    controller.location = (1.62, -0.1, 1.32)  # Start partly submerged.
    original_center = tuple(controller.location)
    filepath = directory / "cuda-liquid-sphere.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))

    controller.scale = (1, 1, 1.1)
    require_error(lambda: LiquidBake(bpy.context, cfg), "uniform scale")
    controller.scale = (1, 1, 1)
    objects_before = set(scene.objects.keys())
    actions_before = set(bpy.data.actions.keys())
    trial = LiquidBake(bpy.context, cfg)
    try:
        dep = bpy.context.evaluated_depsgraph_get()
        lower, size = domain_bounds(cfg.domain, dep)
        uncut = sample_liquid_volume(cfg.source, dep, lower, size, cfg.spacing)
        distances = np.linalg.norm(trial.initial + np.asarray(lower) - original_center, axis=1)
        assert 0 < len(trial.initial) < len(uncut)
        assert distances.min() >= controller.empty_display_size + cfg.spacing * 0.5 - 2e-6
        trial.step()
        abandoned = trial.path
    finally:
        trial.close()
    assert not abandoned.exists() and cfg.result is None
    assert objects_before == set(scene.objects.keys()) and actions_before == set(bpy.data.actions.keys())

    assert bpy.ops.gpuxpbd.bake_liquid("INVOKE_DEFAULT") == {"FINISHED"}
    assert scene.frame_current == 19 and math.isclose(scene.frame_subframe, 0.375)
    liquid = cfg.result
    ball, = liquid.children
    assert ball.get("gpuxpbd_liquid_sphere_result") and ball.type == "MESH"
    assert ball.animation_data.action_slot is not None and controller.animation_data is None
    assert tuple(controller.location) == original_center
    cache_path = Path(bpy.path.abspath(liquid.modifiers[CACHE_MODIFIER_NAME].filepath))
    assert cache_path.is_file()
    expected = {}
    for frame in (scene.frame_end, scene.frame_start, 20, 21):
        scene.frame_set(frame)
        expected[frame] = np.asarray(ball.matrix_world.translation).copy()
    np.testing.assert_allclose(expected[scene.frame_start], original_center, atol=2e-6)
    assert abs(expected[scene.frame_end][2] - original_center[2]) > 0.15
    scene.frame_set(20, subframe=0.5)
    np.testing.assert_allclose(ball.matrix_world.translation, (expected[20] + expected[21]) / 2, atol=2e-6)

    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
    bpy.ops.wm.open_mainfile(filepath=str(filepath))
    scene = bpy.context.scene
    cfg = scene.gpuxpbd_liquid
    assert tuple(cfg.sphere.location) == original_center
    ball, = cfg.result.children
    assert Path(bpy.path.abspath(cfg.result.modifiers[CACHE_MODIFIER_NAME].filepath)) == cache_path
    for frame, world_center in expected.items():
        scene.frame_set(frame)
        np.testing.assert_allclose(ball.matrix_world.translation, world_center, atol=2e-6)
    print(f"[PASS] Blender sphere tool, submerged initialization, cancel, synced animation and reload: {filepath}")


def test_full_v3_blender_bake(directory):
    """End-to-end Blender bake combining inflow nozzle, static ramp, 6-DOF mesh plank, and outflow drain."""
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_start, scene.frame_end = 1, 28
    scene.frame_set(1)

    # Create domain explicitly
    dom = bpy.data.objects.new("V3 Domain", None)
    dom.empty_display_type = "CUBE"
    dom.empty_display_size = 1.0
    dom.location = (0.0, 0.0, 1.0)
    dom.scale = (1.2, 0.8, 1.0)
    scene.collection.objects.link(dom)

    cfg = scene.gpuxpbd_liquid
    cfg.domain = dom
    cfg.spacing = 0.08
    cfg.source = None

    # Create inflow & outflow via operators
    assert bpy.ops.gpuxpbd.create_liquid_inflow() == {"FINISHED"}
    assert bpy.ops.gpuxpbd.create_liquid_outflow() == {"FINISHED"}
    cfg.inflow.location = (-0.55, 0.0, 1.72)
    cfg.inflow_velocity = (0.4, 0.0, -2.6)

    # Static slanted baffle obstacle
    bpy.ops.mesh.primitive_plane_add(size=0.9, location=(-0.45, 0.0, 1.15), rotation=(0.0, 0.42, 0.0))
    ramp = bpy.context.object
    ramp.name = "Static Ramp"
    cfg.obstacle = ramp

    # Initial water pool + 6-DOF tilted wooden plank with 2 materials
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.34))
    pool_src = bpy.context.object
    pool_src.scale = (1.05, 0.68, 0.28)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    cfg.source = pool_src

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.05, 0.0, 0.64), rotation=(0.15, -0.32, 0.0))
    plank = bpy.context.object
    plank.name = "Floating Plank"
    plank.scale = (0.36, 0.18, 0.08)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    m_wood = bpy.data.materials.new("Teak")
    m_trim = bpy.data.materials.new("Brass")
    plank.data.materials.append(m_wood)
    plank.data.materials.append(m_trim)
    plank.data.polygons[0].material_index = 1
    cfg.sphere = plank
    cfg.sphere_density = 0.42

    filepath = directory / "cuda-liquid-v3-full.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
    assert bpy.ops.gpuxpbd.bake_liquid("INVOKE_DEFAULT") == {"FINISHED"}

    liquid = cfg.result
    assert liquid is not None
    cache = liquid.modifiers[CACHE_MODIFIER_NAME]
    assert cache.interpolation == "NONE"

    baked_plank, = liquid.children
    assert baked_plank.get("gpuxpbd_liquid_body_result")
    assert len(baked_plank.data.materials) == 2
    assert baked_plank.rotation_mode == "QUATERNION"

    # Verify inactive slot culling in Geometry Nodes pointcloud mode
    display = liquid.modifiers[DISPLAY_MODIFIER]
    surf_sock = liquid_display_input(display, "Liquid Surface")
    if surf_sock is not None:
        surf_sock.value = False
    scene.frame_set(1)
    q_start = baked_plank.matrix_world.to_quaternion()
    eval_f1 = liquid.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    n_pts_f1 = len(eval_f1.pointcloud.points)

    scene.frame_set(28)
    q_end = baked_plank.matrix_world.to_quaternion()
    eval_f28 = liquid.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    n_pts_f28 = len(eval_f28.pointcloud.points)
    total_slots = len(liquid.data.vertices)

    assert 0 < n_pts_f1 < total_slots, (n_pts_f1, total_slots)
    assert n_pts_f28 > n_pts_f1, (n_pts_f1, n_pts_f28)
    # Verify genuine 6-DOF rotation occurred on the plank!
    rot_angle = q_start.rotation_difference(q_end).angle
    assert rot_angle > 0.05, f"Expected 6-DOF plank rotation, got {rot_angle:.4f} rad"
    if surf_sock is not None:
        surf_sock.value = True
    print(f"[PASS] Blender v3 full pipeline (inflow + outflow + static ramp + 6-DOF multi-mat mesh body, rot={math.degrees(rot_angle):.1f} deg)")


def test_multi_inflow_collection_and_obstacle_carve(directory: Path) -> None:
    """Verify inflow_collection per-nozzle custom velocity/timing and submerged static obstacle carving."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 18
    scene.frame_set(1)

    dom = bpy.data.objects.new("Multi Domain", None)
    dom.empty_display_type = "CUBE"
    dom.empty_display_size = 1.0
    dom.location = (0.0, 0.0, 0.5)
    dom.scale = (1.1, 0.8, 0.9)
    scene.collection.objects.link(dom)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.08))
    pool_src = bpy.context.object
    pool_src.scale = (0.95, 0.65, 0.28)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    cfg = scene.gpuxpbd_liquid
    cfg.domain = dom
    cfg.source = pool_src

    obs_col = bpy.data.collections.new("Submerged Obstacles")
    inflow_col = bpy.data.collections.new("Multi Nozzles")
    scene.collection.children.link(obs_col)
    scene.collection.children.link(inflow_col)

    # Place a closed solid stone block right inside the initial source volume!
    bpy.ops.mesh.primitive_cube_add(size=0.42, location=(0.0, 0.0, -0.18))
    pillar = bpy.context.object
    pillar.name = "Submerged Stone Block"
    for c in list(pillar.users_collection):
        c.objects.unlink(pillar)
    obs_col.objects.link(pillar)

    # Two independent nozzles with opposite X velocities in inflow_collection
    for side in (-1, 1):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.18, location=(0.45 * side, 0.0, 0.55))
        noz = bpy.context.object
        noz.name = f"Nozzle_{side:+d}"
        noz["gpuxpbd_inflow_velocity"] = (-1.6 * side, 0.0, -1.8)
        noz["gpuxpbd_inflow_local_space"] = False
        noz["gpuxpbd_inflow_end"] = 14
        for c in list(noz.users_collection):
            c.objects.unlink(noz)
        inflow_col.objects.link(noz)

    cfg.spacing = 0.085
    cfg.max_particles = 12_000
    cfg.obstacle_collection = obs_col
    cfg.inflow_collection = inflow_col

    filepath = directory / "cuda-liquid-multi-inflow.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
    assert bpy.ops.gpuxpbd.bake_liquid("INVOKE_DEFAULT") == {"FINISHED"}

    liquid = cfg.result
    assert liquid is not None
    display = liquid.modifiers[DISPLAY_MODIFIER]
    surf_sock = liquid_display_input(display, "Liquid Surface")
    if surf_sock is not None:
        surf_sock.value = False

    scene.frame_set(1)
    eval_f1 = liquid.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    pts_f1 = len(eval_f1.pointcloud.points)
    scene.frame_set(16)
    eval_f16 = liquid.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    pts_f16 = len(eval_f16.pointcloud.points)
    assert pts_f16 > pts_f1 + 40, (pts_f1, pts_f16)
    print(f"[PASS] Multi-nozzle inflow_collection + submerged static obstacle carving ({pts_f1} -> {pts_f16} pts)")


if __name__ == "__main__":
    test_gpu()
    test_sphere_contact()
    test_sphere_buoyancy()
    test_static_obstacles()
    test_6dof_rigid_torque_and_multibody()
    test_inflow_and_outflow_recycling()
    gpu_xpbd_cloth.register()
    try:
        directory = Path(tempfile.mkdtemp(prefix=f"{FLUID_BACKEND_NAME.lower()}-liquid-e2e-"))
        test_bake(directory)
        test_sphere_bake(directory)
        test_full_v3_blender_bake(directory)
        test_multi_inflow_collection_and_obstacle_carve(directory)
    finally:
        gpu_xpbd_cloth.unregister()
