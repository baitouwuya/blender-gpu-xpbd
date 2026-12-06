# SPDX-License-Identifier: GPL-2.0-or-later
"""Exercise Schema 11 proxy binding and the evaluated Blender 5.3 deformer."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import bpy
from mathutils import Matrix
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

import gpu_xpbd_cloth  # noqa: E402
from gpu_xpbd_cloth import geonodes as gn  # noqa: E402
from gpu_xpbd_cloth.core.extractor import (  # noqa: E402
    HairGuideTopologyError,
    _sample_hair_pins,
    extract_cloth_topology,
    transform_points,
)
from gpu_xpbd_cloth.core.hair_guides import (  # noqa: E402
    ATTR_COHERENT_GROUP,
    ATTR_HAIR_BIND_U,
    ATTR_STRUCTURE_ID,
    ATTR_STRUCTURE_MOUNT,
    HairGuideSource,
    build_hair_guide_binding,
    hair_cohesion_links,
    sample_guide_local_from_curves_points,
)


from gpu_xpbd_cloth.core.world_binding import (  # noqa: E402
    XPBD_FORCE_DIRECTIONAL,
    XPBD_FORCE_HAIR_WIND,
    XPBD_FORCE_MASK_CLOTH,
    XPBD_FORCE_MASK_HAIR,
)
from gpu_xpbd_cloth.core.world_session import _extract_force_fields  # noqa: E402


TOL_M = 1e-5


def assert_positions(actual, expected, label, tolerance=TOL_M):
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    error = np.linalg.norm(actual - expected, axis=-1).max()
    assert error < tolerance, f"{label}: max error {error * 1000:.7f} mm"
    return float(error)


def attr(data, name, type_, domain, values, member="value"):
    attribute = data.attributes.new(name, type_, domain)
    attribute.data.foreach_set(member, np.ascontiguousarray(values).ravel())
    return attribute


def new_curves(name, points, bind_u=None, locks=None, *, poly=False, cyclic=False):
    n, count, _ = points.shape
    curves = bpy.data.hair_curves.new(name)
    curves.add_curves([count] * n)
    curves.points.foreach_set("position", np.ascontiguousarray(points, dtype=np.float32).ravel())
    if bind_u is not None:
        attr(curves, ATTR_HAIR_BIND_U, "FLOAT", "POINT", np.broadcast_to(bind_u, (n, count)).astype(np.float32))
    if locks is not None:
        attr(curves, "lock_id", "INT", "CURVE", np.asarray(locks, dtype=np.int32))
    obj = bpy.data.objects.new(name, curves)
    bpy.context.scene.collection.objects.link(obj)
    if poly:
        tree_name = "Test Cyclic Poly Splines" if cyclic else "Test Poly Splines"
        tree = bpy.data.node_groups.get(tree_name)
        if tree is None:
            tree = bpy.data.node_groups.new(tree_name, "GeometryNodeTree")
            for direction in ("INPUT", "OUTPUT"):
                tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
            group_in = tree.nodes.new("NodeGroupInput")
            group_out = tree.nodes.new("NodeGroupOutput")
            convert = tree.nodes.new("GeometryNodeCurveSplineType")
            convert.spline_type = "POLY"
            tree.links.new(group_in.outputs["Geometry"], convert.inputs["Curve"])
            geometry = convert.outputs["Curve"]
            if cyclic:
                set_cyclic = tree.nodes.new("GeometryNodeSetSplineCyclic")
                set_cyclic.inputs["Cyclic"].default_value = True
                tree.links.new(geometry, set_cyclic.inputs["Curve"])
                geometry = set_cyclic.outputs["Curve"]
            tree.links.new(geometry, group_out.inputs["Geometry"])
        obj.modifiers.new(tree.name, "NODES").node_group = tree
    return obj


def dynamics(obj, *, guide_points=12, pins=1, follow_surface=False, bridge=False):
    if bridge:
        cfg = obj.gpuxpbd
        cfg.role = "HAIR"
        cfg.hair_max_guide_curves = 64
        cfg.hair_guide_points = guide_points
        cfg.hair_root_pin_points = pins
        cfg.hair_deform_on_surface = follow_surface
        gn.ensure_curves_cache_modifier(obj, active=False)
        return gn.find_hair_stage(obj)
    mod = obj.modifiers.new(gn.NG_HAIR_DYNAMICS, "NODES")
    mod.node_group = gn.ensure_gpu_hair_dynamics_group()
    binding = gn.find_hair_stage(obj)
    for name, value in (("Live Timeline", False), ("Max Guide Curves", 64), ("Points per Guide", guide_points),
                        ("Pinned Root Points", pins), ("Deform on Surface", follow_surface)):
        binding.set_value(name, value)
    obj.update_tag()
    return binding


def read_positions(obj, *, world=False):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    positions = np.empty((len(evaluated.data.points), 3), np.float32)
    evaluated.data.points.foreach_get("position", positions.ravel())
    return transform_points(positions, evaluated.matrix_world) if world else positions


def extract(obj, **kwargs):
    return extract_cloth_topology(obj, bpy.context.evaluated_depsgraph_get(), **kwargs)


def attach(obj, binding, data):
    carrier = gn.ensure_gn_carrier_object(
        bpy.context.scene, obj, data.rest_world_pos, data.triangles, binding, data.guide_binding, data.hair_stage,
    )
    binding.ensure_cache_active(True)
    obj.update_tag()
    return carrier


def pins_current(obj, data):
    result, changed = _sample_hair_pins(obj, data.hair_stage, data.guide_binding, None, None, force_eval=True)
    assert changed
    return result


def rigid(angle, translation):
    return Matrix.Translation(translation) @ Matrix.Rotation(angle, 4, (0.31, -0.62, 0.73))


def stretch_z(carrier, data, distance):
    k = data.guide_binding.guide_points
    live = data.rest_world_pos.reshape(-1, k, 3).copy()
    live[:, :, 2] += distance
    gn.update_gn_carrier_frame(carrier, live.reshape(-1, 3))


def test_stations_and_rigid():
    roots = np.array([(i * 0.002, j * 0.002, 0.0) for i in range(9) for j in range(9)], dtype=np.float32)
    u = np.array([0, 0, 0, .03, .15, .25, .30, .78, .92, 1], dtype=np.float32)
    heights = .32 * u
    heights[:2] = [-.028, -.013]
    authored = roots[:, None] + np.column_stack((np.zeros_like(u), np.zeros_like(u), heights))
    obj = new_curves("Embedded nonuniform knots", authored, u, poly=True)
    binding = dynamics(obj, guide_points=17)
    data = extract(obj)
    gb = data.guide_binding
    assert gb is not None and gb.num_guides == 64
    assert np.array_equal(gb.src_i0[::gb.guide_points], gb.guide_curve_indices * len(u) + 2)
    slot = np.linspace(0, 1, gb.guide_points)
    guide_points = gb.guide_base_local.reshape(gb.num_guides, gb.guide_points, 3)
    assert_positions(guide_points[:, :, 2], np.broadcast_to(.32 * slot, guide_points.shape[:2]), "uniform authored slots")
    assert np.all(data.pin_weights[::gb.guide_points] == 1.0)
    carrier = attach(obj, binding, data)
    assert carrier.data.attributes[gn.ATTR_GUIDE_BIND_LOCAL].data_type == "FLOAT_VECTOR"
    assert carrier.data.attributes[gn.ATTR_GUIDE_BIND_LOCAL].domain == "POINT"
    rest = authored.reshape(-1, 3)
    error = assert_positions(read_positions(obj), rest, "embedded rest")

    # A nonlinear displacement along straight guides isolates the station weights.
    profile = .16 * slot**2
    stretch_z(carrier, data, profile)
    expected = authored.copy()
    expected[:, :, 2] += np.interp(u, slot, profile)
    assert_positions(read_positions(obj), expected.reshape(-1, 3), "authored station skinning")
    assert_positions(read_positions(obj).reshape(authored.shape)[:, :3], authored[:, :3], "embedded prefix pins")

    max_error = 0.0
    for angle in np.linspace(0, math.tau, 19):
        motion = rigid(angle, (.42 * math.sin(angle), .18, -.3))
        obj.matrix_world = motion
        gn.update_gn_carrier_frame(carrier, transform_points(data.rest_world_pos, motion))
        max_error = max(max_error, assert_positions(read_positions(obj, world=True), transform_points(rest, motion), "360-degree spin"))
    print(f"[PASS] authored station alignment, embedded pins, rest {error * 1000:.6f} mm, spin {max_error * 1000:.6f} mm")


def test_implicit_arc():
    knots = np.array([0, .029, .069, .137, .197, .314, .39], dtype=np.float32)
    strand = np.column_stack((knots * 0, knots * 0, knots))
    points = np.repeat(strand[None], 66, axis=0)
    points[:, :, 0] = np.linspace(-.05, .05, len(points))[:, None]
    obj = new_curves("Uneven physical arc", points, poly=True)
    binding = dynamics(obj, guide_points=11, bridge=True)
    data = extract(obj)
    gb = data.guide_binding
    stations = knots / knots[-1]
    np.testing.assert_allclose(gb.render_bind_u.reshape(-1, len(knots))[0], stations, atol=1e-7)
    np.testing.assert_allclose(gb.guide_base_local.reshape(-1, 11, 3)[0, :, 2], np.linspace(0, knots[-1], 11), atol=1e-7)
    carrier = attach(obj, binding, data)
    slot = np.linspace(0, 1, gb.guide_points)
    profile = .22 * slot**2
    stretch_z(carrier, data, profile)
    expected = points.copy()
    expected[:, :, 2] += np.interp(stations, slot, profile)
    assert_positions(read_positions(obj), expected.reshape(-1, 3), "arc-addressed skinning")

    # The target and the donor are evaluated on Blender's actual Catmull-Rom knots.
    coil = points[:2].copy()
    coil[:, :, 1] = [0, .04, -.03, .002, -.079, .12, 0]
    target = new_curves("Spline factor target", coil)
    donor = new_curves("Spline factor donor", coil[:1])
    ext = dynamics(target)
    target.gpuxpbd.guide_curves_object = donor
    spline_data = extract(target)
    expected_chord = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coil[0], axis=0), axis=1))]
    factors = spline_data.guide_binding.render_bind_u[:len(knots)]
    assert np.max(np.abs(factors - expected_chord / expected_chord[-1])) > 0.003
    assert not any("Spline Factor Probe" in item.name for item in bpy.data.objects)
    spline_carrier = attach(target, ext, spline_data)
    assert_positions(read_positions(target), coil.reshape(-1, 3), "Catmull-Rom external guide rest")
    motion = rigid(2.42, (.04, .08, -.2))
    donor.matrix_world = motion
    gn.update_gn_carrier_frame(spline_carrier, pins_current(target, spline_data))
    assert_positions(read_positions(target), transform_points(coil.reshape(-1, 3), motion), "isolated curved guide roll")

    square = np.array([[[0, 0, 0], [.1, 0, 0], [.1, .1, 0], [0, .1, 0]]], dtype=np.float32)
    target = new_curves("Cyclic arc target", square, poly=True, cyclic=True)
    donor = new_curves("Cyclic arc donor", square, poly=True, cyclic=True)
    binding = dynamics(target, guide_points=9)
    target.gpuxpbd.guide_curves_object = donor
    loop_data = extract(target)
    np.testing.assert_allclose(loop_data.guide_binding.render_bind_u, [0, .25, .5, .75])
    np.testing.assert_allclose(loop_data.base_local_pos[7:], [[0, .05, 0], [0, 0, 0]], atol=1e-7)
    attach(target, binding, loop_data)
    assert_positions(read_positions(target), square.reshape(-1, 3), "cyclic guide rest")
    print("[PASS] implicit arc-length skinning, cyclic wrap, and native spline factors on an independent donor")


def create_animated_surface():
    mesh = bpy.data.meshes.new("Scalp triangle")
    vertices = np.array([(-.4, -.4, 0), (.8, -.4, 0), (-.4, .8, 0)], dtype=np.float32)
    mesh.from_pydata(vertices, [], [(0, 1, 2)])
    uv_map = mesh.uv_layers.new(name="ScalpUV")
    for uv, co in zip(uv_map.data, ((0, 0), (1, 0), (0, 1))):
        uv.uv = co
    surface = bpy.data.objects.new("Animated scalp", mesh)
    bpy.context.scene.collection.objects.link(surface)
    surface.add_rest_position_attribute = True
    surface.shape_key_add(name="Basis")
    shape = surface.shape_key_add(name="Posed scalp")
    motion = rigid(1.13, (.28, -.16, .31))
    shape.data.foreach_set("co", transform_points(vertices, motion).ravel())
    shape.value = 0.0
    shape.keyframe_insert(data_path="value", frame=1)
    shape.value = 1.0
    shape.keyframe_insert(data_path="value", frame=2)
    return surface, uv_map.name, motion


def coil_points(count=149):
    u = np.linspace(0, 1, count, dtype=np.float32)
    angle = math.tau * (4.4 * u + .22 * u**2)
    radius = .013 + .006 * np.sin(3.5 * math.pi * u)**2
    offsets = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), .38 * u))
    offsets -= offsets[:1]
    return u, offsets


def tangent_curvature(spines):
    tangents = np.diff(spines, axis=1)
    tangents /= np.linalg.norm(tangents, axis=-1, keepdims=True)
    return np.diff(tangents, axis=1)


def test_coil_animated_surface():
    scene = bpy.context.scene
    surface, uv_name, motion = create_animated_surface()
    scene.frame_set(1)
    u, coil = coil_points()
    roots = np.array([(i * .004, j * .004, 0.0) for i in range(9) for j in range(9)], dtype=np.float32)
    groom_transform = Matrix.Diagonal((-1.18, .71, 1.25, 1.0))
    points = roots[:, None] + coil
    obj = new_curves("Curled attached groom", points, u)
    obj.matrix_world = groom_transform
    obj.data.surface = surface
    obj.data.surface_uv_map = uv_name
    roots_world = transform_points(roots, groom_transform)
    attr(obj.data, "surface_uv_coordinate", "FLOAT2", "CURVE", (roots_world[:, :2] + .4) / 1.2, "vector")
    binding = dynamics(obj, guide_points=33, pins=3, follow_surface=True)
    raw = extract(obj)
    obj.gpuxpbd.hair_guide_spine_smoothing = 1.0
    assert binding.get_value(gn.HAIR_SPINE_SMOOTHING) == 1.0
    data = extract(obj)
    gb = data.guide_binding
    before, after = (v.base_local_pos.reshape(-1, gb.guide_points, 3) for v in (raw, data))
    assert np.array_equal(raw.guide_binding.guide_curve_indices, gb.guide_curve_indices)
    assert np.array_equal(before[:, :3], after[:, :3]) and np.array_equal(before[:, -1], after[:, -1])
    raw_var, smooth_var = [np.var(tangent_curvature(p)[:, 3:-1]) for p in (before, after)]
    assert smooth_var < raw_var * .12, (raw_var, smooth_var)
    assert np.min(np.diff(after[:, -4:, 2], axis=1)) > 0.0  # No outward/backtracking tip hook.
    assert np.array_equal(pins_current(obj, data), data.rest_world_pos)
    carrier = attach(obj, binding, data)
    assert gn.ATTR_GUIDE_BIND_WORLD in carrier.data.attributes
    bind_world = data.hair_stage.target_bind_world
    rest_error = assert_positions(read_positions(obj, world=True), bind_world, "smoothed coil rest")
    assert_positions(read_positions(obj), points.reshape(-1, 3), "smoothed coil local rest")

    # The animated mesh changes the raw groom in local space while the groom object stays put.
    scene.frame_set(2)
    with gn.suspend_gn_post_cloth_for_sample(binding):
        surface_only = read_positions(obj, world=True)
    assert np.linalg.norm(surface_only - bind_world, axis=1).max() > .2
    assert_positions(surface_only, transform_points(bind_world, motion), "animated scalp fixture")
    pins = pins_current(obj, data)
    assert_positions(pins, transform_points(data.rest_world_pos, motion), "affine fairing commutes with scalp motion")
    gn.update_gn_carrier_frame(carrier, pins)
    surface_error = assert_positions(read_positions(obj, world=True), surface_only, "no double surface transform")

    # Stretch the posed spines along their longitudinal axis, with global swing restored
    # by comparing in the scalp's bind frame. The authored turns should survive smoothly.
    extension = .056 * np.linspace(0, 1, gb.guide_points)**2
    posed = data.rest_world_pos.reshape(-1, gb.guide_points, 3).copy()
    posed[:, :, 2] += extension
    gn.update_gn_carrier_frame(carrier, transform_points(posed.reshape(-1, 3), motion))
    unposed = transform_points(read_positions(obj, world=True), motion.inverted()).reshape(points.shape)
    expected = bind_world.reshape(points.shape).copy()
    expected[:, :, 2] += np.interp(u, np.linspace(0, 1, gb.guide_points), extension)
    assert_positions(unposed, expected, "stretch and swing coil detail", tolerance=.004)
    turns = tangent_curvature(unposed)
    assert np.quantile(np.linalg.norm(turns - tangent_curvature(expected), axis=-1), .99) < .12
    print(f"[PASS] coil curvature variance {smooth_var / raw_var:.3e}x, rest {rest_error * 1000:.6f} mm, "
          f"animated-surface error {surface_error * 1000:.6f} mm")


def expose_wide_predicate():
    """Measure the GN fallback predicate before the legacy-only gate."""
    tree = bpy.data.node_groups[gn.NG_HAIR_CARRIER_DEFORM]
    output = next(node for node in tree.nodes if node.bl_idname == "NodeGroupOutput")
    target_input = output.inputs["Geometry"]
    original = target_input.links[0].from_socket
    predicate = next(node for node in tree.nodes if node.label == "Wide Root Reference Needed")
    tangents = next(node for node in tree.nodes if node.bl_idname == "GeometryNodeCaptureAttribute"
                    and node.outputs.get("Input Tangent") is not None)
    stats = tree.nodes.new("GeometryNodeAttributeStatistic")
    stats.domain = "POINT"
    stats.data_type = "FLOAT"
    tree.links.new(tangents.outputs["Geometry"], stats.inputs["Geometry"])
    tree.links.new(predicate.outputs[0], stats.inputs["Attribute"])
    store = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store.domain = "POINT"
    store.data_type = "FLOAT"
    store.inputs["Name"].default_value = "test_wide_count"
    tree.links.new(original, store.inputs["Geometry"])
    tree.links.new(stats.outputs["Sum"], store.inputs["Value"])
    tree.links.new(store.outputs["Geometry"], target_input)
    return tree, target_input, original, stats, store


def test_dense_dome():
    polar, azimuth = np.meshgrid(np.linspace(.15, 1.2, 6), np.arange(24) * (math.tau / 24))
    dirs = np.column_stack((np.sin(polar).ravel() * np.cos(azimuth).ravel(),
                            np.sin(polar).ravel() * np.sin(azimuth).ravel(), np.cos(polar).ravel()))
    # Duplicate each cranial root with a near neighbor to defeat nearest-root selection.
    dirs = np.repeat(dirs, 2, axis=0)
    heights = np.linspace(.14, .31, 13)
    points = (dirs[:, None] * heights[None, :, None]).astype(np.float32)
    points[1::2, :, 1] += .00006
    obj = new_curves("Dense cranial cap", points, poly=True)
    binding = dynamics(obj, guide_points=12)
    binding.set_value("Max Guide Curves", len(points) - 1)
    data = extract(obj)
    carrier = attach(obj, binding, data)
    tree, target_input, original, stats, store = expose_wide_predicate()
    try:
        for angle in np.linspace(0, math.tau, 13):
            motion = rigid(angle, (.15, -.03, .12))
            obj.matrix_world = motion
            gn.update_gn_carrier_frame(carrier, transform_points(data.rest_world_pos, motion))
            expected = transform_points(points.reshape(-1, 3), motion)
            assert_positions(read_positions(obj, world=True), expected, "dense cap spin")
            curves = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            assert curves.attributes["test_wide_count"].data[0].value == 0.0
    finally:
        tree.nodes.remove(store)
        tree.nodes.remove(stats)
        tree.links.new(original, target_input)
    print(f"[PASS] zero wide-reference fallbacks on {len(points)} cranial strands through 360 degrees")


def test_external_and_invalidation():
    u, helix = coil_points(83)
    donor_points = helix[None] + np.array([[[.07, .02, .04]], [[-.08, -.06, .02]]], dtype=np.float32)
    donor_u = u**1.32
    donor = new_curves("Locked external donor", donor_points, donor_u, locks=[7, 2])
    donor.matrix_world = rigid(.41, (-.11, -.03, .23))
    donor_bind_matrix = donor.matrix_world.copy()
    target_points = helix[None] + np.array([[[.01, -.08, .01]], [[.01, .04, .03]], [[.05, .10, .12]]], dtype=np.float32)
    target = new_curves("Locked target", target_points, u, locks=[2, 7, 2])
    target.matrix_world = rigid(.25, (.14, .12, -.05)) @ Matrix.Diagonal((-1.2, .83, 1.15, 1.0))
    binding = dynamics(target, guide_points=29, pins=2)
    target.gpuxpbd.guide_curves_object = donor
    assert binding.get_value(gn.HAIR_SOURCE) == donor
    target.gpuxpbd.hair_guide_spine_smoothing = .75
    data = extract(target)
    gb = data.guide_binding
    assert gb.uses_external_source and gb.spine_smoothing == .75 and gb.num_guides == 2
    assert np.array_equal(gb.guide_curve_indices[gb.curve_g0 // gb.guide_points], [1, 0, 1])
    assert np.array_equal(pins_current(target, data), data.rest_world_pos)
    source_z = sample_guide_local_from_curves_points(donor_points.reshape(-1, 3), gb.src_i0, gb.src_i1, gb.src_alpha)
    expected_z = np.interp(np.linspace(0, 1, gb.guide_points), donor_u, donor_points[1, :, 2])
    np.testing.assert_allclose(source_z[:gb.guide_points, 2], expected_z, atol=2e-7)
    carrier = attach(target, binding, data)
    assert binding.get_value(gn.HAIR_BOUND_SOURCE) == donor
    assert binding.get_value(gn.HAIR_BIND_REFERENCE) is not None
    assert_positions(read_positions(target), target_points.reshape(-1, 3), "external donor rest")
    motion = rigid(2.1, (.24, .08, -.13))
    donor.matrix_world = motion @ donor_bind_matrix
    pins = pins_current(target, data)
    gn.update_gn_carrier_frame(carrier, pins)
    assert_positions(read_positions(target, world=True), transform_points(data.hair_stage.target_bind_world, motion), "donor rigid pose")

    edited = donor_u.copy()
    edited[15] = (edited[15] + edited[16]) * .5
    donor.data.attributes[ATTR_HAIR_BIND_U].data.foreach_set("value", np.tile(edited, 2))
    donor.data.update_tag()
    try:
        pins_current(target, data)
    except HairGuideTopologyError as exc:
        assert "stations" in str(exc)
    else:
        raise AssertionError("Editing donor binding stations failed to invalidate pins")
    assert target.get(gn.HAIR_INVALIDATED) and not binding.get_value("_Cache Active")

    # Rebinding captures the new stations. Changing the N-panel smoothing retires the cache.
    data = extract(target)
    attach(target, binding, data)
    target.gpuxpbd.hair_guide_spine_smoothing = .35
    assert not binding.get_value("_Cache Active") and target.get(gn.HAIR_INVALIDATED)
    assert abs(binding.get_value(gn.HAIR_SPINE_SMOOTHING) - .35) < 1e-6
    data = extract(target)
    attach(target, binding, data)
    binding.set_value(gn.HAIR_SPINE_SMOOTHING, .2)
    target.update_tag()
    gn._verify_cached_hair(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), frame_sample=True)
    assert target.get(gn.HAIR_INVALIDATED) and not binding.get_value("_Cache Active")
    data = extract(target)
    carrier = attach(target, binding, data)
    carrier.data.attributes.remove(carrier.data.attributes[gn.ATTR_GUIDE_BIND_SPACE])
    gn._verify_cached_hair(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), frame_sample=True)
    assert target.get(gn.HAIR_INVALIDATED) and not binding.get_value("_Cache Active")

    target.gpuxpbd.guide_curves_object = None
    assert binding.get_value(gn.HAIR_SOURCE) is None
    target.gpuxpbd.guide_curves_object = donor
    donor.data.attributes.remove(donor.data.attributes["lock_id"])
    try:
        extract(target)
    except HairGuideTopologyError as exc:
        assert "lock_id" in str(exc)
    else:
        raise AssertionError("A donor without the target lock namespace was accepted")
    print("[PASS] external donor lock namespace, authored stations, smooth pins, and cache invalidation")


def test_coherent_groups():
    u = np.linspace(0, 1, 17, dtype=np.float32)
    guides = np.zeros((3, len(u), 3), dtype=np.float32)
    guides[:, :, 0] = np.array([-.015, .02, .10])[:, None]
    guides[:, :, 2] = -.23 * u
    donor = new_curves("Braid guide candidates", guides, u, locks=[3, 4, 9])
    attr(donor.data, ATTR_COHERENT_GROUP, "INT", "CURVE", [1, 1, 0])

    fibers = guides.copy()
    fibers[:2, :, 0] = .01 * np.cos(4 * np.pi * u)[None] * np.array([[1.0], [-1.0]])
    fibers[:2, :, 1] = .01 * np.sin(4 * np.pi * u)[None] * np.array([[1.0], [-1.0]])
    target = new_curves("Cross-lock braid fibers", fibers, u, locks=[3, 4, 9])
    attr(target.data, ATTR_COHERENT_GROUP, "INT", "CURVE", [1, 1, 0])
    binding = dynamics(target, guide_points=17, pins=2)
    target.gpuxpbd.guide_curves_object = donor
    data = extract(target)
    gb = data.guide_binding
    assert gb.uses_external_source and gb.num_guides == 3
    np.testing.assert_array_equal(gb.guide_coherent_groups[gb.curve_g0 // gb.guide_points], [1, 1, 0])
    assert hair_cohesion_links(gb) is not None
    carrier = attach(target, binding, data)
    assert_positions(read_positions(target), fibers.reshape(-1, 3), "coherent bind pose")
    live = data.rest_world_pos.copy().reshape(-1, gb.guide_points, 3)
    plait_slots = np.flatnonzero(gb.guide_coherent_groups == 1)
    live[plait_slots, :, 1] += .08 * u[None, :]**2
    gn.update_gn_carrier_frame(carrier, live.reshape(-1, 3))
    deformed = read_positions(target).reshape(fibers.shape)
    np.testing.assert_allclose(np.linalg.norm(deformed[0] - deformed[1], axis=-1), .02, atol=1e-4)
    assert np.linalg.norm((deformed - fibers)[0, -1]) > .06
    assert_positions(deformed[2], fibers[2], "loose lock independent of braid motion")
    print("[PASS] multi-guide coherent plait partitions, cohesion links, and preserved cross-section under bending")


def test_tied_partitions_and_links():
    n, k = 8, 12
    group = np.repeat([0, 1, 2, 3], 2).astype(np.int32)
    lock = np.zeros(n, dtype=np.int32)
    offsets = np.arange(n + 1) * k
    u = np.tile(np.linspace(0., 1., k, dtype=np.float32), (n, 1))
    u[group > 0] = np.maximum(0., (u[group > 0] - u[0, 3]) / (1. - u[0, 3]))
    p = np.zeros((n, k, 3), dtype=np.float32)
    p[:, :, 0] = np.linspace(0., .6, k)
    p[:, :, 1] = np.arange(n)[:, None] * .009
    p[:, :, 2] = -np.linspace(0., 1., k)**2
    pts = p.reshape(-1, 3)
    keep = group != 3
    source = HairGuideSource(p[keep].reshape(-1, 3), np.arange(keep.sum() + 1) * k,
                             lock_ids=lock[keep], bind_u=u[keep].ravel(), tie_groups=group[keep])
    with np.testing.assert_raises_regex(ValueError, 'No complete'):
        build_hair_guide_binding(pts, offsets, np.eye(4), n, k, lock, bind_u=u.ravel(),
                                 tie_groups=group, donors=source)
    gb = build_hair_guide_binding(pts, offsets, np.eye(4), n, k, lock, bind_u=u.ravel(), tie_groups=group)
    for slot in (gb.curve_g0, gb.curve_g1, gb.curve_g2):
        np.testing.assert_array_equal(gb.guide_tie_groups[slot // k], group)
    src_first = gb.src_i0[::k] - offsets[gb.guide_curve_indices]
    np.testing.assert_array_equal(src_first, np.where(gb.guide_tie_groups > 0, 3, 0))
    pairs, compliance, slack = hair_cohesion_links(gb)
    np.testing.assert_array_equal(gb.guide_tie_groups[pairs[:, 0] // k], gb.guide_tie_groups[pairs[:, 1] // k])
    assert np.all(gb.guide_tie_groups[pairs.ravel() // k] > 0)
    assert np.all((pairs % k > 0) & (pairs % k < k - 1))
    assert compliance.max() > 4 * compliance.min() and slack.max() > slack.min()
    assert np.bincount(pairs.ravel()).max() <= 4
    print('[PASS] tied donor partitions, actual collar samples and compliant guide graph')


def test_structure_spine_gather():
    """Partial wraps contribute only inside their interval and share the full spine."""
    k = 8
    offsets = np.arange(7, dtype=np.int32) * k
    station = np.tile(np.linspace(0, 1, k, dtype=np.float32), (6, 1))
    station[:3, :2] = 0
    station[1] *= .62
    points = np.zeros((6, k, 3), dtype=np.float32)
    points[..., 0] = np.linspace(0, 1, k)
    points[..., 1] = np.array([-.02, .02, 12, 0, .03, .4])[:, None]
    points[3:, :, 2] = -1
    points[5, :, 2] = -1.1
    labels = np.array([1, 1, 0, 0, 0, 0], np.int32)
    structures = np.array([1, 1, 1, 2, 2, 3], np.int32)
    locks = np.arange(6, dtype=np.int32)
    source = HairGuideSource(points.reshape(-1, 3), offsets, lock_ids=locks,
                            bind_u=station.ravel(), tie_groups=labels, structure_ids=structures)
    gb = build_hair_guide_binding(source.points, offsets, np.eye(4), 6, k, locks, donors=source,
                                  bind_u=station.ravel(), tie_groups=labels, structure_ids=structures)
    assert gb.num_guides == 3
    assert hair_cohesion_links(gb) is None
    np.testing.assert_array_equal(gb.guide_structure_ids[gb.curve_g0 // k], structures)
    np.testing.assert_array_equal(gb.curve_w0, 1)
    np.testing.assert_array_equal(gb.curve_w1 + gb.curve_w2, 0)
    np.testing.assert_array_equal(gb.guide_base_local, gb.sample_spines(source.points))
    spine = gb.guide_base_local.reshape(3, k, 3)[0]
    np.testing.assert_allclose(spine[0], (1 / 7, 0, 0), atol=1e-7)
    np.testing.assert_allclose(spine[-1], (1, -.02, 0), atol=1e-7)
    transform = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=np.float32)
    translation = np.array([5., -2., 3.], dtype=np.float32)
    moved = gb.sample_spines(source.points @ transform + translation)
    np.testing.assert_allclose(moved, gb.guide_base_local @ transform + translation, atol=1e-6)
    print('[PASS] sculpted spines, shared frames, partial wraps, and affine pin sampling')


def test_sculpted_transport_and_hold():
    u = np.linspace(0, 1, 41, dtype=np.float32)
    fibers = np.zeros((3, len(u), 3), dtype=np.float32)
    fibers[:2, :, 0] = np.array([1., -1.])[:, None] * .012 * np.cos(4 * np.pi * u)
    fibers[:2, :, 1] = np.array([1., -1.])[:, None] * .012 * np.sin(4 * np.pi * u)
    fibers[2, :, 1] = .12
    fibers[:, :, 2] = -.60 * u
    target = new_curves("Sculpted wraps and held coil", fibers, u, locks=[1, 2, 3])
    attr(target.data, ATTR_STRUCTURE_ID, "INT", "CURVE", [1, 1, 2])
    attr(target.data, ATTR_STRUCTURE_MOUNT, "INT", "CURVE", [5, 5, -1])
    hold = np.zeros(fibers.shape[:2], dtype=np.float32)
    hold[:2, :3] = 1.
    hold[2] = 1.
    attr(target.data, "xpbd_surface_hold", "FLOAT", "POINT", hold)
    binding = dynamics(target, guide_points=17, pins=2)
    binding.set_value("Guide Proxy", True)
    data = extract(target)
    carrier = attach(target, binding, data)
    assert_positions(read_positions(target), fibers.reshape(-1, 3), "sculpted bind")
    rotation = Matrix.Rotation(.96, 4, 'Y')
    live = transform_points(data.rest_world_pos, rotation)
    gn.update_gn_carrier_frame(carrier, live)
    posed = read_positions(target).reshape(fibers.shape)
    rigid = transform_points(fibers[:2].reshape(-1, 3), rotation).reshape(fibers[:2].shape)
    assert_positions(posed[:2, :6].reshape(-1, 3), fibers[:2, :6].reshape(-1, 3), "sculpted collar")
    assert_positions(posed[:2, -12:].reshape(-1, 3), rigid[:, -12:].reshape(-1, 3), "rigid sculpted detail")
    assert_positions(posed[2], fibers[2], "fully held coil")
    stretch = np.linalg.norm(np.diff(posed, axis=1), axis=-1) / np.linalg.norm(np.diff(fibers, axis=1), axis=-1)
    assert stretch.max() <= 1.4001, stretch.max()
    print("[PASS] shared sculpted rotation, sampled collar, bounded release, and fully held coil")


def test_schema_migration():
    assert gn.HAIR_GN_SCHEMA_VERSION == 11 and gn.ATTR_HAIR_BIND_U == ATTR_HAIR_BIND_U
    roots = np.linspace(-.04, .04, 65, dtype=np.float32)
    knots = np.array([0, .05, .4, .7, 1], dtype=np.float32)
    points = np.zeros((len(roots), len(knots), 3), dtype=np.float32)
    points[:, :, 0] = roots[:, None]
    points[:, :, 2] = .3 * knots
    saved = []
    for schema, external in ((7, False), (8, False), (9, False), (10, False), (10, True)):
        obj = new_curves(f"Schema {schema} saved groom", points, knots, poly=True)
        binding = dynamics(obj, guide_points=9, bridge=schema == 8)
        binding.modifier.node_group = binding.cloth_group.copy()
        binding = gn.find_hair_stage(obj)
        # Blender rebuilds modifier inputs when joining a copied tree.
        if binding.is_hair:
            binding.set_value("Live Timeline", False)
            binding.set_value("Max Guide Curves", 64)
            binding.set_value("Points per Guide", 9)
            binding.set_value("Deform on Surface", False)
        donor = new_curves("Legacy external guide", points[::64], knots, poly=True) if external else None
        if donor is not None:
            obj.gpuxpbd.guide_curves_object = donor
        data = extract(obj)
        carrier = attach(obj, binding, data)
        group = binding.cloth_group
        saved_socket = "_Cache Carrier"
        identifier = gn._socket_id_map(group)[saved_socket]
        for name in (gn.ATTR_GUIDE_BIND_LOCAL, gn.ATTR_GUIDE_BIND_SPACE, gn.ATTR_RENDER_HAS_BIND_U):
            carrier.data.attributes.remove(carrier.data.attributes[name])
        del carrier.data["gpuxpbd_target_binding_fields"]
        del carrier.data["gpuxpbd_source_binding_fields"]
        if schema == 10:
            carrier.data[gn.HAIR_STAGE_KEY] = gn.hair_stage_key(binding, donor, schema=schema)
        else:
            del carrier.data[gn.HAIR_STAGE_KEY]
            carrier.data.attributes.remove(carrier.data.attributes["_gpuxpbd_checked"])
        reference = binding.get_value(gn.HAIR_BIND_REFERENCE)
        reference.data.attributes.remove(reference.data.attributes[gn.ATTR_RENDER_BIND_U])
        if donor is None:
            binding.set_value(gn.HAIR_BIND_REFERENCE, None)
        old_sockets = [item for item in group.interface.items_tree
                       if item.name in (gn.HAIR_SPINE_SMOOTHING, gn.HAIR_CAPTURE_STATIONS)]
        for item in old_sockets:
            group.interface.remove(item)
        group["gpuxpbd_schema"] = schema
        gn._migrate_saved_hair_dynamics()
        assert group["gpuxpbd_schema"] == 11
        assert gn._socket_id_map(group)[saved_socket] == identifier
        assert binding.get_value(saved_socket) == carrier and binding.get_value("_Cache Active")
        assert binding.hair_guide_options()[-1] == 0.0
        gn._verify_cached_hair(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), frame_sample=True)
        assert_positions(read_positions(obj), points.reshape(-1, 3), f"legacy Schema {schema} rest")
        slot = np.linspace(0, 1, data.guide_binding.guide_points)
        stretch_z(carrier, data, .12 * slot**2)
        expected = points.copy()
        expected[:, :, 2] += np.interp(np.linspace(0, 1, len(knots)), slot, .12 * slot**2)
        assert_positions(read_positions(obj), expected.reshape(-1, 3), f"legacy Schema {schema} index playback")
        saved.append((schema, obj, group, expected.reshape(-1, 3)))

    # Exercise the load_post handler with actual serialized legacy carrier meshes and groups.
    objects = []
    for schema, obj, group, expected in saved:
        group["gpuxpbd_schema"] = schema
        for item in list(group.interface.items_tree):
            if item.name in (gn.HAIR_SPINE_SMOOTHING, gn.HAIR_CAPTURE_STATIONS):
                group.interface.remove(item)
        objects.append((schema, obj.name, expected))
    with tempfile.TemporaryDirectory(prefix="xpbd_hair_migration_") as folder:
        blend = str(Path(folder) / "legacy_hair_proxies.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False)
        for schema, name, expected in objects:
            obj = bpy.data.objects[name]
            binding = gn.find_hair_stage(obj)
            assert binding.cloth_group["gpuxpbd_schema"] == 11
            assert binding.get_value("_Cache Active") and not obj.get(gn.HAIR_INVALIDATED)
            assert_positions(read_positions(obj), expected, f"reopened Schema {schema} carrier")
    print("[PASS] Schema 7–10 migration, preserved sockets, and legacy internal/external index-cache playback")


def test_directional_wind_routing():
    scene = bpy.context.scene
    points = np.array([[[0, 0, 0], [0, 0, .1], [0, 0, .2], [0, 0, .3]]], dtype=np.float32)
    obj = new_curves("Wind routing groom", points)
    binding = dynamics(obj)
    bpy.ops.object.effector_add(type="WIND", rotation=(0, math.pi / 2, 0))
    wind = bpy.context.active_object
    wind.field.strength = -.46
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        for fields in (
            _extract_force_fields(scene, dg),
            gn.extract_world_force_fields(scene, [obj], [binding], dg, 1, 30),
        ):
            assert len(fields) == 2
            hair, other = fields
            assert hair.type == XPBD_FORCE_HAIR_WIND and hair.flags == XPBD_FORCE_MASK_HAIR
            assert other.type == XPBD_FORCE_DIRECTIONAL and not other.flags & XPBD_FORCE_MASK_HAIR
            assert other.flags & XPBD_FORCE_MASK_CLOTH
            assert math.isclose(hair.strength, .45, abs_tol=1e-6)
            assert math.isclose(other.strength, .0025, abs_tol=1e-6)
            for field in fields:
                np.testing.assert_allclose(tuple(field.direction), (-.46, 0, 0), atol=1e-6)
        wind["gpuxpbd_force_mask"] = XPBD_FORCE_MASK_HAIR
        hair, = _extract_force_fields(scene, dg)
        assert hair.type == XPBD_FORCE_HAIR_WIND and hair.flags == XPBD_FORCE_MASK_HAIR
    finally:
        bpy.data.objects.remove(wind, do_unlink=True)
        bpy.data.objects.remove(obj, do_unlink=True)
    print("[PASS] signed Blender WIND and hair/cloth phase isolation in both simulation entry points")


def test_invalid_stations():
    points = np.array([[0, 0, 0], [0, 0, .1], [0, 0, .2], [0, 0, .3]], dtype=np.float32)
    for invalid in ([0, .25, .2, 1], [0, .25, np.nan, 1], [0, .25, .7, .9]):
        try:
            build_hair_guide_binding(points, np.array([0, 4]), np.eye(4), bind_u=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid donor stations: {invalid}")


def main():
    assert bpy.app.version[:2] == (5, 3), bpy.app.version_string
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gpu_xpbd_cloth.register()
    test_invalid_stations()
    test_directional_wind_routing()
    test_stations_and_rigid()
    test_implicit_arc()
    test_coil_animated_surface()
    test_dense_dome()
    test_external_and_invalidation()
    test_coherent_groups()
    test_tied_partitions_and_links()
    test_structure_spine_gather()
    test_sculpted_transport_and_hold()
    test_schema_migration()
    print("=== ALL BLENDER 5.3 HAIR GUIDE PROXY TESTS PASSED ===")


if __name__ == "__main__":
    main()
