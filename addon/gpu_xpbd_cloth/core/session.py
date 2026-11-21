# SPDX-License-Identifier: GPL-2.0-or-later
"""
Unified GPU Cloth, Hair & Multi-Garment Simulation Session (Blender 5.3+ v0.2.5).
Shared by both Timeline Cache Baking (synchronous & modal) and Real-Time Live Drape:
  - Canonical order-independent multi-garment discovery & per-garment GPU material configs
  - Native C++ per-garment UV-seam welding (eliminates duplicate Python KDTree welding)
  - Automatic unparented-Armature transform sync & missing vertex-group diagnostics
  - GPU-reduced peak stretch telemetry feeding O(V) StabilityMonitor
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import weakref

import bpy
import numpy as np

from .binding import GpuClothSolver, GpuXpbdGarmentConfig, GpuXpbdParams
from .diagnostics import BakeStabilityReport, StabilityMonitor, analyze_collider_topology
from ..i18n import tr_iface
from .extractor import (
    ClothMeshData,
    ColliderSet,
    build_collider_set,
    extract_cloth_topology,
    gather_collider_objects,
    is_rna_alive,
    sample_cloth_skinned_world_positions_ex,
    suspend_post_cloth_state,
    update_collider_world_verts_ex,
    world_to_local_points,
)
from .pc2_io import (
    CACHE_MODIFIER_NAME,
    LIVE_SHAPEKEY_NAME,
    POST_CLOTH_MODIFIER_TYPES,
    Pc2StreamWriter,
    default_cache_path_for_object,
    ensure_mesh_cache_modifier,
)
from .realtime import AdaptiveStepController


def scene_fps(scene: bpy.types.Scene) -> float:
    base = float(scene.render.fps_base) if scene.render.fps_base > 0 else 1.0
    return float(scene.render.fps) / base


def resolve_pc2_path(obj: bpy.types.Object) -> Path:
    cfg = obj.gpuxpbd
    if cfg.custom_cache_path.strip():
        p = Path(bpy.path.abspath(cfg.custom_cache_path.strip()))
        if p.suffix.lower() != ".pc2":
            p = p.with_suffix(".pc2")
        return p
    return default_cache_path_for_object(obj)


def discover_coupled_garments(
    scene: bpy.types.Scene,
    primary_obj: bpy.types.Object,
) -> List[bpy.types.Object]:
    """
    Deterministically discovers all coupled Cloth Garment objects in canonical `(name, ptr)` order.
    Guarantees 100% bit-identical co-simulation regardless of which garment is active when starting Bake/Live.
    """
    from ..geonodes import find_gn_cloth_binding, is_internal_carrier

    prim_gn = find_gn_cloth_binding(primary_obj)
    if prim_gn is not None:
        if not bool(prim_gn.get_value("Self Collision", True)):
            return [primary_obj]
    elif not primary_obj.gpuxpbd.collide_other_garments:
        return [primary_obj]

    cands: List[bpy.types.Object] = []
    seen = set()
    for ob in [primary_obj] + list(scene.objects):
        if (
            ob is None
            or ob.type not in ("MESH", "CURVES")
            or is_internal_carrier(ob)
            or (ob != primary_obj and ob.hide_get())
            or ob.as_pointer() in seen
        ):
            continue
        ob_gn = find_gn_cloth_binding(ob)
        is_coupled_gn = ob_gn is not None and bool(ob_gn.get_value("Self Collision", True))
        is_coupled_std = (
            ob_gn is None
            and getattr(ob, "gpuxpbd", None) is not None
            and ob.gpuxpbd.role in ("CLOTH", "HAIR")
            and ob.gpuxpbd.collide_other_garments
        )
        if is_coupled_gn or is_coupled_std:
            seen.add(ob.as_pointer())
            cands.append(ob)

    cands.sort(key=lambda o: (o.name, o.as_pointer()))
    return cands


@dataclass
class BakeFinalizeSummary:
    total_frames: int
    avg_step_ms: float
    primary_stability: BakeStabilityReport
    has_any_warning: bool
    warning_summary: str
    primary_pc2_path: Path
    num_garments: int


_ACTIVE_SESSIONS: "weakref.WeakSet[SimulationSession]" = weakref.WeakSet()


def has_active_sessions() -> bool:
    return bool(_ACTIVE_SESSIONS)


def close_all_active_sessions() -> int:
    """Safely closes any active Bake / Live Drape / GN Timeline GPU sessions."""
    from ..geonodes import close_gn_timeline_session

    close_gn_timeline_session()
    closed = 0
    for sess in list(_ACTIVE_SESSIONS):
        try:
            sess.close()
            closed += 1
        except Exception:
            pass
    _ACTIVE_SESSIONS.clear()
    return closed


def _has_groom_geometry_users(
    groom: bpy.types.Object, users: dict[bpy.types.ID, set[bpy.types.ID]],
) -> bool:
    """Follow collection membership and distinguish shading links from geometry consumers."""
    pending: List[bpy.types.ID] = [groom]
    seen = set()
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        is_collection = isinstance(item, bpy.types.Collection)
        for user in users[item]:
            if isinstance(user, bpy.types.Collection):
                members = user.children if is_collection else user.objects
                if members.get(item.name) != item or user.user_of_id(item) != 1:
                    return True
                pending.append(user)
            elif isinstance(user, bpy.types.Scene):
                # user_map attributes master-collection links and weak ViewLayer references to Scene.
                root = user.collection
                if is_collection:
                    # user_of_id also counts the embedded ownership link and layer roots.
                    membership_uses = 1 if item == root else int(root.children.get(item.name) == item)
                    layers = [vl.layer_collection for vl in user.view_layers]
                    while layers:
                        layer = layers.pop()
                        membership_uses += layer.collection == item
                        layers.extend(layer.children)
                else:
                    membership_uses = int(root.objects.get(item.name) == item) + sum(
                        vl.objects.get(item.name) == item for vl in user.view_layers
                    )
                if user.user_of_id(item) != membership_uses:
                    return True
                if item != root:
                    pending.append(root)
            else:
                if is_collection and isinstance(user, bpy.types.Object):
                    ll = user.light_linking
                    ll_uses = int(ll.receiver_collection == item) + int(ll.blocker_collection == item)
                    if ll_uses and user.user_of_id(item) == ll_uses:
                        continue
                return True
    return False


def _restore_groom_viewport(groom: bpy.types.Object, muted_uids: set[int]) -> None:
    # A modal bake can outlive individual modifiers; resolve them from the original object.
    if is_rna_alive(groom):
        for modifier in groom.modifiers:
            if modifier.persistent_uid in muted_uids:
                modifier.show_viewport = True


class SimulationSession:
    """Lifecycle-managed multi-garment GPU XPBD session used by both Bake and Live Drape."""

    def __init__(
        self,
        context: bpy.types.Context,
        primary_obj: bpy.types.Object,
        for_bake: bool,
        f_start: int = 1,
    ) -> None:
        self.scene = context.scene
        self.primary_obj = primary_obj
        self.for_bake = for_bake
        self.f_start = int(f_start)
        self.fps = max(1.0, scene_fps(self.scene))

        self.garment_objs: List[bpy.types.Object] = discover_coupled_garments(self.scene, primary_obj)
        self.primary_idx: int = self.garment_objs.index(primary_obj)
        self.num_garments: int = len(self.garment_objs)
        self.pc2_paths: List[Path] = [resolve_pc2_path(g) for g in self.garment_objs]

        self._stack = ExitStack()
        self.solver: Optional[GpuClothSolver] = None
        self.cloth_datas: List[ClothMeshData] = []
        self.gn_bindings: List[Optional[object]] = []
        self.gn_resolved: List[Optional[object]] = []
        self.gn_carriers: List[Optional[bpy.types.Object]] = []
        self.last_world_frames: List[Optional[np.ndarray]] = []
        self.last_cloth_mws: List[Optional[np.ndarray]] = []
        self.render_slices: List[Tuple[int, int]] = []
        self.orig_mws: List = []
        self.auto_arms: List[Optional[bpy.types.Object]] = []
        self.arm_start_mws: List[Optional[np.ndarray]] = []
        self.arm_moved_flags: List[bool] = []
        self.coll_set: Optional[ColliderSet] = None
        self.coll_buf: Optional[np.ndarray] = None
        self.pin_buf: Optional[np.ndarray] = None
        self.comb_pin: Optional[np.ndarray] = None
        self.local_out_bufs: List[np.ndarray] = []
        self._cloth_scratch_1d: Optional[np.ndarray] = None
        self._coll_scratch_1d: Optional[np.ndarray] = None
        self.adaptive_ctrl: AdaptiveStepController = AdaptiveStepController()
        self.monitors: List[StabilityMonitor] = []
        self.writers: List[Pc2StreamWriter] = []
        self.step_times: List[float] = []
        self._live_step_idx: int = 0
        self._closed = False

    def are_objects_valid(self, scene: Optional[bpy.types.Scene] = None) -> bool:
        """Returns False if Undo, deletion, or .blend reload invalidated any participating StructRNA handle."""
        sc = scene if scene is not None else self.scene
        if not is_rna_alive(sc):
            return False
        try:
            for g in self.garment_objs:
                if not is_rna_alive(g) or sc.objects.get(g.name) != g:
                    return False
            for a in self.auto_arms:
                if a is not None and not is_rna_alive(a):
                    return False
            if self.coll_set is not None:
                for co in self.coll_set.objects:
                    if not is_rna_alive(co):
                        return False
            return True
        except ReferenceError:
            return False

    def open(self, context: bpy.types.Context) -> "SimulationSession":
        from ..geonodes import (
            close_gn_timeline_session,
            ensure_curves_cache_modifier,
            ensure_gn_carrier_object,
            find_gn_cloth_binding,
            resolve_gn_cloth_settings,
            set_curves_cache_active,
        )
        from .pc2_io import remove_mesh_cache_modifier

        close_gn_timeline_session()
        _ACTIVE_SESSIONS.add(self)
        try:
            if self.for_bake:
                self.scene.frame_set(self.f_start)
                context.view_layer.update()

            self.orig_mws = [g.matrix_world.copy() for g in self.garment_objs]
            self.arm_moved_flags = [False] * self.num_garments
            self.gn_bindings = [find_gn_cloth_binding(g) for g in self.garment_objs]
            self.gn_resolved = [None] * self.num_garments
            self.gn_carriers = [None] * self.num_garments
            self.last_world_frames = [None] * self.num_garments
            self.last_cloth_mws = [None] * self.num_garments
            self.adaptive_ctrl.reset()

            if self.for_bake:
                for g, b in zip(self.garment_objs, self.gn_bindings):
                    if b is not None:
                        b.set_value("_Cache Active", False)
                    elif g.type == "CURVES":
                        set_curves_cache_active(g, False)

            init_stack = self._stack if self.for_bake else ExitStack()
            with ExitStack() as temp_live_stack:
                target_stack = init_stack if self.for_bake else temp_live_stack
                self.auto_arms = [
                    target_stack.enter_context(
                        suspend_post_cloth_state(g, mute_armature=False, auto_parent_armature=self.for_bake)
                    )
                    for g in self.garment_objs
                ]
                depsgraph = context.evaluated_depsgraph_get()
                self.arm_start_mws = [
                    np.asarray(a.evaluated_get(depsgraph).matrix_world, dtype=np.float32).copy()
                    if a is not None
                    else None
                    for a in self.auto_arms
                ]

                self.cloth_datas = [
                    extract_cloth_topology(
                        g,
                        depsgraph,
                        pin_group_name=g.gpuxpbd.pin_group,
                        invert_pin=g.gpuxpbd.invert_pin,
                        enable_sewing=g.gpuxpbd.enable_sewing,
                    )
                    for g in self.garment_objs
                ]

                garment_ptrs = {g.as_pointer() for g in self.garment_objs}
                coll_seen = set()
                coll_objs: List[bpy.types.Object] = []
                for g, cd, gn_b in zip(self.garment_objs, self.cloth_datas, self.gn_bindings):
                    b_coll_on = (
                        bool(gn_b.get_value("Surface Collision", True))
                        if (gn_b is not None and gn_b.is_hair)
                        else (True if cd.is_gn_cloth else bool(g.gpuxpbd.enable_body_collision))
                    )
                    if b_coll_on:
                        for co in gather_collider_objects(self.scene, g):
                            if co.as_pointer() not in garment_ptrs and co.as_pointer() not in coll_seen:
                                coll_seen.add(co.as_pointer())
                                coll_objs.append(co)
                coll_objs.sort(key=lambda o: (o.name, o.as_pointer()))
                self.coll_set = build_collider_set(coll_objs, depsgraph)

            # Build combined render-mesh buffers with explicit per-vertex garment_ids
            rest_chunks: List[np.ndarray] = []
            tri_chunks: List[np.ndarray] = []
            sew_chunks: List[np.ndarray] = []
            pin_chunks: List[np.ndarray] = []
            gid_chunks: List[np.ndarray] = []
            densities: List[float] = []
            weld_tols: List[float] = []
            self.render_slices = []

            v_off = 0
            for gi, (g, cd, gn_b) in enumerate(zip(self.garment_objs, self.cloth_datas, self.gn_bindings)):
                nv = cd.rest_world_pos.shape[0]
                rest_chunks.append(cd.rest_world_pos)
                tri_chunks.append(cd.triangles + v_off)
                if cd.sewing_edges.shape[0] > 0:
                    sew_chunks.append(cd.sewing_edges + v_off)
                pin_chunks.append(cd.pin_weights)
                gid_chunks.append(np.full(nv, gi, dtype=np.int32))
                if gn_b is not None and cd.is_gn_cloth:
                    rs = resolve_gn_cloth_settings(
                        gn_b,
                        field_stretch=cd.gn_raw_stretch,
                        field_bend=cd.gn_raw_bend,
                        field_friction=cd.gn_raw_friction,
                        field_radius=cd.gn_raw_radius,
                        field_mass=cd.gn_raw_mass,
                        field_shrink=cd.gn_raw_shrink,
                    )
                    self.gn_resolved[gi] = rs
                    densities.append(float(rs.fabric_density))
                    weld_tols.append(0.0002 if rs.weld_uv_seams else 0.0)
                    car = ensure_gn_carrier_object(
                        self.scene, g, cd.rest_world_pos, cd.triangles, binding=gn_b, guide_binding=cd.guide_binding
                    )
                    if self.for_bake:
                        remove_mesh_cache_modifier(car, delete_file=False)
                    self.gn_carriers[gi] = car
                elif g.type == "CURVES":
                    densities.append(float(g.gpuxpbd.fabric_density))
                    weld_tols.append(0.0)
                    car = ensure_gn_carrier_object(
                        self.scene, g, cd.rest_world_pos, cd.triangles, guide_binding=cd.guide_binding
                    )
                    if self.for_bake:
                        remove_mesh_cache_modifier(car, delete_file=False)
                    ensure_curves_cache_modifier(
                        g,
                        carrier_obj=car,
                        active=False,
                        deform_on_surface=bool(g.gpuxpbd.hair_deform_on_surface),
                    )
                    self.gn_carriers[gi] = car
                else:
                    densities.append(float(g.gpuxpbd.fabric_density))
                    weld_tols.append(float(g.gpuxpbd.weld_distance) if g.gpuxpbd.weld_uv_seams else 0.0)
                if not cd.has_pre_deformers:
                    self.last_cloth_mws[gi] = np.asarray(g.matrix_world, dtype=np.float32).copy()
                self.render_slices.append((v_off, v_off + nv))
                v_off += nv

            if self.for_bake:
                rigid_grooms = [
                    g for g, cd in zip(self.garment_objs, self.cloth_datas)
                    if g.type == "CURVES" and not cd.has_pre_deformers
                    and (g.field is None or g.field.type == "NONE")
                ]
                if rigid_grooms:
                    # Audit the fixed bake inputs once, including indirect GN collection users.
                    users = bpy.data.user_map(subset=[
                        *rigid_grooms, *bpy.data.collections, *(s.collection for s in bpy.data.scenes),
                    ])
                    for groom in rigid_grooms:
                        if _has_groom_geometry_users(groom, users):
                            continue
                        muted_uids: set[int] = set()
                        self._stack.callback(_restore_groom_viewport, groom, muted_uids)
                        for modifier in groom.modifiers:
                            if modifier.show_viewport:
                                modifier.show_viewport = False
                                muted_uids.add(modifier.persistent_uid)

            comb_rest = np.ascontiguousarray(np.vstack(rest_chunks), dtype=np.float32)
            comb_tris = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.int32)
            comb_sew = (
                np.ascontiguousarray(np.vstack(sew_chunks), dtype=np.int32)
                if sew_chunks
                else np.empty((0, 2), dtype=np.int32)
            )
            comb_pin = np.ascontiguousarray(np.concatenate(pin_chunks), dtype=np.float32)
            comb_gids = np.ascontiguousarray(np.concatenate(gid_chunks), dtype=np.int32)

            def _concat_vmap(attr: str) -> Optional[np.ndarray]:
                if not any(getattr(cd, attr) is not None for cd in self.cloth_datas):
                    return None
                out = np.ones(v_off, dtype=np.float32)
                for (r0, r1), cd in zip(self.render_slices, self.cloth_datas):
                    arr = getattr(cd, attr)
                    if arr is not None:
                        out[r0:r1] = arr
                return out

            self.solver = self._stack.enter_context(
                GpuClothSolver(
                    rest_positions=comb_rest,
                    triangles=comb_tris,
                    sewing_edges=comb_sew,
                    pin_weights=comb_pin,
                    collider_verts=self.coll_set.world_verts,
                    collider_tris=self.coll_set.triangles,
                    stretch_compliance_mult=_concat_vmap("stretch_comp_mult"),
                    bend_compliance_mult=_concat_vmap("bend_comp_mult"),
                    thickness_mult=_concat_vmap("thickness_mult"),
                    friction_mult=_concat_vmap("friction_mult"),
                    shrink_mult=_concat_vmap("shrink_mult"),
                    mass_mult=_concat_vmap("mass_mult"),
                    collider_tri_props=(
                        self.coll_set.tri_props if self.coll_set.tri_props.size > 0 else None
                    ),
                    garment_ids=comb_gids,
                    garment_densities=densities,
                    garment_weld_tols=weld_tols,
                    backend=self.scene.gpuxpbd.compute_backend,
                )
            )

            self.comb_pin = comb_pin
            self.pin_buf = comb_rest.copy()
            self.coll_buf = (
                self.coll_set.world_verts.copy() if self.coll_set.world_verts.size > 0 else None
            )
            max_gv = max((cd.sample_point_count for cd in self.cloth_datas if cd.has_pre_deformers), default=0)
            self._cloth_scratch_1d = np.empty(max_gv * 3, dtype=np.float32) if max_gv > 0 else None
            self.local_out_bufs = [
                np.empty((cd.base_local_pos.shape[0], 3), dtype=np.float32) for cd in self.cloth_datas
            ]
            max_cv = max(self.coll_set.vert_counts, default=0) if self.coll_set else 0
            self._coll_scratch_1d = np.empty(max_cv * 3, dtype=np.float32) if max_cv > 0 else None
            self.sync_parameters()

            if self.for_bake:
                self._run_preroll(comb_rest)
                self.monitors = [
                    StabilityMonitor(
                        rest_world_pos=cd.rest_world_pos,
                        triangles=cd.triangles,
                        start_frame=self.f_start,
                        stretch_warn_limit=g.gpuxpbd.stretch_warn_limit,
                        jitter_threshold_mm=g.gpuxpbd.jitter_warn_mm,
                        use_gpu_stretch=True,
                        # GN garment configs always use hard pins; N-panel garments opt in.
                        pin_weights=cd.pin_weights if cd.is_gn_cloth or g.gpuxpbd.hard_pin_mode else None,
                        is_hair_curves=cd.is_hair_curves,
                    )
                    for g, cd in zip(self.garment_objs, self.cloth_datas)
                ]
                self.writers = [
                    self._stack.enter_context(
                        Pc2StreamWriter(p_path, cd.base_local_pos.shape[0], self.f_start, 1.0)
                    )
                    for p_path, cd in zip(self.pc2_paths, self.cloth_datas)
                ]

            return self
        except Exception:
            self.close()
            raise

    def sync_parameters(self, preroll_step: Optional[Tuple[int, int]] = None) -> None:
        from ..geonodes import extract_force_effectors_for_garments, resolve_gn_cloth_settings

        assert self.solver is not None
        self.fps = max(1.0, scene_fps(self.scene))

        # Refresh live GN scalar tweaks when no per-vertex Field override is active
        substeps_list: List[int] = []
        iters_list: List[int] = []
        intervals_list: List[int] = []
        g_cfgs: List[GpuXpbdGarmentConfig] = []
        first_params: Optional[GpuXpbdParams] = None

        for gi, (g, cd, gn_b) in enumerate(zip(self.garment_objs, self.cloth_datas, self.gn_bindings)):
            if gn_b is not None and cd.is_gn_cloth:
                init_rs = self.gn_resolved[gi]
                rs = resolve_gn_cloth_settings(gn_b)
                if init_rs is not None:
                    if cd.gn_raw_stretch is not None and init_rs.stretch_comp_mult is not None:
                        rs.stretch_compliance = init_rs.stretch_compliance
                    if cd.gn_raw_bend is not None and init_rs.bend_comp_mult is not None:
                        rs.bend_compliance = init_rs.bend_compliance
                    if cd.gn_raw_friction is not None and init_rs.friction_mult is not None:
                        rs.friction = init_rs.friction
                    if cd.gn_raw_radius is not None and init_rs.thickness_mult is not None:
                        rs.cloth_thickness = init_rs.cloth_thickness
                    if cd.gn_raw_mass is not None and init_rs.mass_mult is not None:
                        rs.fabric_density = init_rs.fabric_density
                    if cd.gn_raw_shrink is not None and init_rs.shrink_mult is not None:
                        rs.shrink_factor = init_rs.shrink_factor
                else:
                    self.gn_resolved[gi] = rs
                if first_params is None:
                    first_params = rs.to_c_params(self.fps)
                substeps_list.append(rs.substeps)
                iters_list.append(rs.constraint_iters)
                intervals_list.append(rs.self_collision_interval)
                sew_override = None
                if preroll_step is not None and rs.enable_sewing and g.gpuxpbd.pre_roll_frames > 1:
                    pr_idx, _pr_total = preroll_step
                    prog = min(1.0, float(pr_idx + 1) / float(max(1, g.gpuxpbd.pre_roll_frames)))
                    sew_override = (1.0 - prog) + prog * rs.sew_rest_scale
                g_cfgs.append(rs.to_garment_config(sew_scale_override=sew_override))
            else:
                if first_params is None:
                    first_params = g.gpuxpbd.to_c_params(self.fps)
                substeps_list.append(g.gpuxpbd.substeps)
                iters_list.append(g.gpuxpbd.constraint_iters)
                intervals_list.append(g.gpuxpbd.self_collision_interval)
                sew_override = None
                if preroll_step is not None and g.gpuxpbd.enable_sewing and g.gpuxpbd.pre_roll_frames > 1:
                    pr_idx, _pr_total = preroll_step
                    prog = min(1.0, float(pr_idx + 1) / float(max(1, g.gpuxpbd.pre_roll_frames)))
                    sew_override = (1.0 - prog) + prog * g.gpuxpbd.sew_rest_scale
                g_cfgs.append(g.gpuxpbd.to_garment_config(sew_scale_override=sew_override))

        assert first_params is not None
        base_sub = max(substeps_list)
        base_it = max(iters_list)
        base_sc = min(intervals_list)
        if not self.for_bake and preroll_step is None:
            scfg = getattr(self.scene, "gpuxpbd", None)
            adapt_on = bool(getattr(scfg, "adaptive_realtime", False)) or any(
                bool(getattr(r, "realtime_adaptive", False)) for r in self.gn_resolved if r is not None
            )
            eff_sub, eff_it, eff_sc = self.adaptive_ctrl.resolve(base_sub, base_it, base_sc, adapt_on)
        else:
            eff_sub, eff_it, eff_sc = base_sub, base_it, base_sc

        first_params.substeps = eff_sub
        first_params.constraint_iters = eff_it
        first_params.self_collision_interval = eff_sc
        first_params.frame_dt = 1.0 / max(1.0, self.fps)
        self.solver.set_params(first_params)
        self.solver.set_garment_configs(g_cfgs)
        if preroll_step is not None:
            self.solver.set_force_effectors(
                extract_force_effectors_for_garments(
                    self.scene, self.garment_objs, self.gn_bindings, None, float(self.f_start), self.fps
                )
            )

    def _run_preroll(self, comb_rest: np.ndarray) -> None:
        assert self.solver is not None
        pre_roll = max(g.gpuxpbd.pre_roll_frames for g in self.garment_objs)
        if pre_roll <= 0:
            return
        any_sew_ramp = any(
            g.gpuxpbd.enable_sewing and g.gpuxpbd.pre_roll_frames > 1 for g in self.garment_objs
        )
        for pr in range(pre_roll):
            if any_sew_ramp:
                self.sync_parameters(preroll_step=(pr, pre_roll))
            self.solver.step_frame(comb_rest, self.coll_buf)
        if any_sew_ramp:
            self.sync_parameters(preroll_step=None)

    def format_missing_groups_warning(self, gi: int) -> str:
        missing = self.cloth_datas[gi].missing_vertex_groups
        if not missing:
            return ""
        items = ", ".join(f"{slot}='{name}'" for slot, name in missing)
        return tr_iface("Missing vertex group(s): {items} (ignored)").format(items=items)

    def collect_all_missing_group_warnings(self) -> List[str]:
        msgs: List[str] = []
        for gi, g in enumerate(self.garment_objs):
            w = self.format_missing_groups_warning(gi)
            if w:
                msgs.append(f"{g.name}: {w}")
        return msgs

    def step_bake_frame(self, context: bpy.types.Context, frame: int) -> None:
        from ..geonodes import extract_force_effectors_for_garments

        assert self.solver is not None and self.pin_buf is not None and self.coll_set is not None
        self.scene.frame_set(frame)
        depsgraph = context.evaluated_depsgraph_get()
        self.sync_parameters()
        self.solver.set_force_effectors(
            extract_force_effectors_for_garments(
                self.scene, self.garment_objs, self.gn_bindings, depsgraph, float(frame), self.fps
            )
        )

        for gi, (auto_arm, arm_mw0) in enumerate(zip(self.auto_arms, self.arm_start_mws)):
            if auto_arm is not None and arm_mw0 is not None and not self.arm_moved_flags[gi]:
                cur_mw = np.asarray(auto_arm.evaluated_get(depsgraph).matrix_world, dtype=np.float32)
                if float(np.max(np.abs(cur_mw - arm_mw0))) > 1e-4:
                    self.arm_moved_flags[gi] = True

        any_pins_moved = False
        for gi, ((r0, r1), g, cd) in enumerate(zip(self.render_slices, self.garment_objs, self.cloth_datas)):
            _, moved = sample_cloth_skinned_world_positions_ex(
                g,
                depsgraph,
                cd.base_local_pos,
                cd.has_pre_deformers,
                out=self.pin_buf[r0:r1],
                scratch_1d=self._cloth_scratch_1d,
                last_mw=self.last_cloth_mws[gi],
                guide_binding=cd.guide_binding,
            )
            if moved:
                any_pins_moved = True

        any_coll_moved = False
        if self.coll_set.objects:
            self.coll_buf, any_coll_moved = update_collider_world_verts_ex(
                self.coll_set, depsgraph, self.coll_buf, scratch_1d=self._coll_scratch_1d
            )

        sim_out = self.solver.step_frame(
            self.pin_buf if any_pins_moved else None,
            self.coll_buf if any_coll_moved else None,
        )
        gpu_stretches = self.solver.get_garment_max_stretch()
        st = self.solver.get_stats()
        self.step_times.append(st.last_step_ms)

        for gi, ((r0, r1), mon, wr, omw, lbuf) in enumerate(
            zip(self.render_slices, self.monitors, self.writers, self.orig_mws, self.local_out_bufs)
        ):
            g_world = sim_out[r0:r1]
            mon.update(frame, g_world, gpu_max_edge_ratio=float(gpu_stretches[gi]))
            if self.gn_carriers[gi] is not None:
                wr.append_frame(g_world)
                self.last_world_frames[gi] = g_world.copy()
            else:
                wr.append_frame(world_to_local_points(g_world, omw, out=lbuf))

    def step_live_frame(
        self,
        context: bpy.types.Context,
        grab_override_cb: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Advances 1 interactive frame across all coupled garments, supporting posed Armatures & 3D grabbing."""
        from ..geonodes import extract_force_effectors_for_garments

        assert self.solver is not None and self.pin_buf is not None and self.coll_set is not None
        self.sync_parameters()
        self._live_step_idx += 1
        eff_frame = float(self.scene.frame_current) + float(self._live_step_idx)

        any_pins_moved = False
        any_coll_moved = False
        any_deform = any(cd.has_pre_deformers for cd in self.cloth_datas)
        if any_deform:
            with ExitStack() as sample_stack:
                for g, cd in zip(self.garment_objs, self.cloth_datas):
                    if cd.has_pre_deformers:
                        # Temporarily unmute ARMATURE & mute post-cloth modifiers + live shapekey to sample posed pins
                        for m in g.modifiers:
                            if m.type == "ARMATURE":
                                m.show_viewport = True
                        sample_stack.enter_context(
                            suspend_post_cloth_state(g, mute_armature=False, auto_parent_armature=True)
                        )
                depsgraph = context.evaluated_depsgraph_get()
                for gi, ((r0, r1), g, cd) in enumerate(
                    zip(self.render_slices, self.garment_objs, self.cloth_datas)
                ):
                    _, moved = sample_cloth_skinned_world_positions_ex(
                        g,
                        depsgraph,
                        cd.base_local_pos,
                        cd.has_pre_deformers,
                        out=self.pin_buf[r0:r1],
                        scratch_1d=self._cloth_scratch_1d,
                        last_mw=self.last_cloth_mws[gi],
                        guide_binding=cd.guide_binding,
                    )
                    if moved:
                        any_pins_moved = True
                if self.coll_set.objects:
                    self.coll_buf, any_coll_moved = update_collider_world_verts_ex(
                        self.coll_set, depsgraph, self.coll_buf, scratch_1d=self._coll_scratch_1d
                    )
            # Re-mute ARMATURE on cloth garments so live shape key isn't double-transformed
            for g, cd in zip(self.garment_objs, self.cloth_datas):
                if cd.has_pre_deformers:
                    for m in g.modifiers:
                        if m.type == "ARMATURE":
                            m.show_viewport = False
        else:
            depsgraph = context.evaluated_depsgraph_get()
            for gi, ((r0, r1), g, cd) in enumerate(
                zip(self.render_slices, self.garment_objs, self.cloth_datas)
            ):
                _, moved = sample_cloth_skinned_world_positions_ex(
                    g,
                    depsgraph,
                    cd.base_local_pos,
                    False,
                    out=self.pin_buf[r0:r1],
                    scratch_1d=self._cloth_scratch_1d,
                    last_mw=self.last_cloth_mws[gi],
                    guide_binding=cd.guide_binding,
                )
                if moved:
                    any_pins_moved = True
            if self.coll_set.objects:
                self.coll_buf, any_coll_moved = update_collider_world_verts_ex(
                    self.coll_set, depsgraph, self.coll_buf, scratch_1d=self._coll_scratch_1d
                )

        if grab_override_cb is not None and grab_override_cb(self.pin_buf):
            any_pins_moved = True

        self.solver.set_force_effectors(
            extract_force_effectors_for_garments(
                self.scene,
                self.garment_objs,
                self.gn_bindings,
                context.evaluated_depsgraph_get(),
                eff_frame,
                self.fps,
            )
        )

        sim_out = self.solver.step_frame(
            self.pin_buf if any_pins_moved else None,
            self.coll_buf if any_coll_moved else None,
        )
        st = self.solver.get_stats()
        return sim_out, st.last_step_ms

    def finalize_bake(self, baked_frames: int) -> BakeFinalizeSummary:
        assert self.solver is not None
        final_stats = self.solver.get_stats()
        coll_rep = analyze_collider_topology(final_stats)
        avg_step_ms = float(np.mean(self.step_times)) if self.step_times else final_stats.last_step_ms
        stab_reps = [m.finalize() for m in self.monitors]

        any_warn = False
        for gi, (g, srep, (r0, r1)) in enumerate(
            zip(self.garment_objs, stab_reps, self.render_slices)
        ):
            gcfg = g.gpuxpbd
            notes: List[str] = []
            missing_note = self.format_missing_groups_warning(gi)
            if missing_note:
                notes.append(missing_note)
            if coll_rep.has_collider and coll_rep.summary:
                notes.append(coll_rep.summary)
            if self.num_garments > 1:
                others = [o.name for o in self.garment_objs if o != g]
                notes.append(tr_iface("Co-simulated with {names}").format(names=", ".join(others)))
            if self.arm_moved_flags[gi]:
                notes.append(
                    tr_iface("Auto-synced unparented Armature object transform (tip: parent cloth to Armature)")
                )

            has_g_warn = bool(missing_note) or coll_rep.has_warning or self.arm_moved_flags[gi]
            if has_g_warn:
                any_warn = True

            gcfg.stat_sim_verts = (
                final_stats.num_sim_verts if self.num_garments == 1 else (r1 - r0)
            )
            gcfg.stat_constraints = (
                final_stats.num_stretch_constraints
                + final_stats.num_bend_constraints
                + final_stats.num_sew_constraints
            )
            gcfg.stat_colors = final_stats.num_stretch_colors
            gcfg.stat_last_ms = avg_step_ms
            gcfg.stat_baked_frames = baked_frames

            gcfg.stat_max_stretch = srep.max_edge_ratio
            gcfg.stat_max_stretch_frame = srep.max_edge_frame
            gcfg.stat_jitter_verts = srep.jitter_verts
            gcfg.stat_max_jitter_mm = srep.max_jitter_mm
            gcfg.stat_stability_passed = srep.passed
            gcfg.stat_stability_summary = srep.summary
            gcfg.stat_collider_warning = has_g_warn
            gcfg.stat_collider_summary = " | ".join(notes)

        want_err = [bool(b is not None and b.needs_residual_error()) for b in self.gn_bindings]
        final_vert_ratios = (
            self.solver.get_vertex_stretch_ratios(copy=True) if any(want_err) else None
        )

        # Close solver & flush .pc2 files + restore suspended modifier/parent state BEFORE binding MeshCache
        self.close()

        from ..geonodes import ensure_curves_cache_modifier, update_gn_carrier_frame

        for gi, (g, p_path, (r0, r1)) in enumerate(
            zip(self.garment_objs, self.pc2_paths, self.render_slices)
        ):
            car = self.gn_carriers[gi]
            gn_b = self.gn_bindings[gi]
            if car is not None and gn_b is not None:
                last_w = self.last_world_frames[gi]
                if last_w is not None:
                    ratios = (
                        final_vert_ratios[r0:r1]
                        if (want_err[gi] and final_vert_ratios is not None)
                        else None
                    )
                    update_gn_carrier_frame(car, last_w, ratios)
                ensure_mesh_cache_modifier(car, p_path, self.f_start)
                gn_b.set_value("_Cache Carrier", car)
                gn_b.ensure_cache_active(True)
                g.update_tag()
            elif car is not None and g.type == "CURVES":
                last_w = self.last_world_frames[gi]
                if last_w is not None:
                    update_gn_carrier_frame(car, last_w, None)
                ensure_mesh_cache_modifier(car, p_path, self.f_start)
                ensure_curves_cache_modifier(
                    g,
                    carrier_obj=car,
                    active=True,
                    deform_on_surface=bool(g.gpuxpbd.hair_deform_on_surface),
                )
                g.update_tag()
            else:
                if g.data.shape_keys and LIVE_SHAPEKEY_NAME in g.data.shape_keys.key_blocks:
                    g.data.shape_keys.key_blocks[LIVE_SHAPEKEY_NAME].mute = True
                ensure_mesh_cache_modifier(g, p_path, self.f_start)

        p_idx = self.primary_idx
        p_cfg = self.garment_objs[p_idx].gpuxpbd
        return BakeFinalizeSummary(
            total_frames=baked_frames,
            avg_step_ms=avg_step_ms,
            primary_stability=stab_reps[p_idx],
            has_any_warning=any_warn or p_cfg.stat_collider_warning,
            warning_summary=p_cfg.stat_collider_summary,
            primary_pc2_path=self.pc2_paths[p_idx],
            num_garments=self.num_garments,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            try:
                self._stack.close()
            finally:
                if self.solver is not None:
                    self.solver.close()
                    self.solver = None
                self.auto_arms = []
                self.coll_set = None
        finally:
            _ACTIVE_SESSIONS.discard(self)

    def __enter__(self) -> "SimulationSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
