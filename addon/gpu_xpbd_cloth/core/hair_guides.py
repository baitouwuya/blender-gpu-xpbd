# SPDX-License-Identifier: GPL-2.0-or-later
"""Bind a fixed Curves topology to a fixed-width guide mesh."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from typing import Optional

import numpy as np


DEFAULT_MAX_GUIDES = 1280
DEFAULT_GUIDE_POINTS = 12
ATTR_HAIR_BIND_U = "xpbd_bind_u"
ATTR_COHERENT_GROUP = "xpbd_coherent_group"
MAX_PROXY_GUIDES = 32768  # Modifier and N-panel limit.
LOCK_ATTRIBUTES = (
    "groom_group_id", "groom_id", "clump_id",
    "lock_id", "parting_id", "part_id", "surface_island_id",
)
GUIDE_MASK_ATTRIBUTES = ("groom_guide", "is_guide")


@dataclass(frozen=True, slots=True)
class HairGuideSource:
    """Donor arrays in groom-local space. Lock columns share the target's namespace."""

    points: np.ndarray
    offsets: np.ndarray
    lock_ids: Optional[np.ndarray] = None
    guide_mask: Optional[np.ndarray] = None
    bind_u: Optional[np.ndarray] = None
    arc_u: Optional[np.ndarray] = None  # Blender Spline Parameter at the control points.
    arc_cyclic: Optional[np.ndarray] = None
    coherent_groups: Optional[np.ndarray] = None


@dataclass(frozen=True, slots=True)
class HairGuideBinding:
    num_guides: int
    guide_points: int
    num_render_curves: int
    num_render_points: int
    guide_curve_indices: np.ndarray
    src_i0: np.ndarray
    src_i1: np.ndarray
    src_alpha: np.ndarray
    guide_base_local: np.ndarray
    guide_rest_world: np.ndarray
    guide_seg_tris: np.ndarray
    ref_root_vert: np.ndarray
    # Carrier vertex offsets, not guide ordinals: g0/g1/g2 already include the factor K.
    curve_g0: np.ndarray
    curve_g1: np.ndarray
    curve_g2: np.ndarray
    curve_w0: np.ndarray
    curve_w1: np.ndarray
    curve_w2: np.ndarray
    render_curve_offsets: np.ndarray
    signature: str
    render_bind_u: np.ndarray
    render_has_bind_u: bool
    spine_smoothing: float
    root_pin_points: int
    uses_external_source: bool = False
    clearance_offset_local: Optional[np.ndarray] = None

    def with_bind_clearance(self, local, world):
        """Replace the rest spine and keep its rigid reference offset for animated pins."""
        from dataclasses import replace

        refs = _guide_root_references(world, self.guide_points)
        digest = hashlib.blake2b(world.tobytes(), digest_size=16).hexdigest()
        return replace(self, guide_base_local=local, guide_rest_world=world, ref_root_vert=refs,
                       clearance_offset_local=local - self.guide_base_local,
                       signature=f"{self.signature}:{digest}")


def sample_guide_local_from_curves_points(curves_local_pts, src_i0, src_i1, src_alpha, out=None):
    left = curves_local_pts[src_i0]
    if out is None:
        out = np.empty_like(left)
    np.subtract(curves_local_pts[src_i1], left, out=out)
    out *= src_alpha[:, None]
    out += left
    return out


def downsample_point_attr_to_guides(point_attr, src_i0, src_i1, src_alpha):
    if point_attr is None:
        return None
    left = point_attr[src_i0]
    return left + (point_attr[src_i1] - left) * src_alpha


def _allocate_counts(counts, capacity, importance, remaining):
    """Distribute slots by target population without exceeding donor capacity."""
    active = np.flatnonzero(capacity)
    while remaining:
        shares = remaining * importance[active] / importance[active].sum()
        saturated = shares >= capacity[active]
        if np.any(saturated):
            full = active[saturated]
            counts[full] += capacity[full]
            remaining -= int(capacity[full].sum())
            active = active[~saturated]
            continue
        whole = shares.astype(counts.dtype)
        counts[active] += whole
        remainder = remaining - int(whole.sum())
        counts[active[np.argsort(whole - shares, kind="stable")[:remainder]]] += 1
        break


def _farthest(features: np.ndarray, count: int, preferred: np.ndarray) -> np.ndarray:
    if count == features.shape[0]:
        return np.arange(count, dtype=np.int32)
    chosen = np.empty(count, dtype=np.int32)
    nearest = np.full(features.shape[0], np.inf, dtype=np.float32)
    diff = np.empty_like(features)
    distance = np.empty_like(nearest)
    priority = np.flatnonzero(preferred)
    np.subtract(features, features.mean(axis=0), out=diff)
    d2 = np.einsum("ij,ij->i", diff, diff)
    i = int(priority[np.argmin(d2[priority])]) if priority.size else int(np.argmin(d2))
    for j in range(count):
        chosen[j] = i
        np.subtract(features, features[i], out=diff)
        np.einsum("ij,ij->i", diff, diff, out=distance)
        np.minimum(nearest, distance, out=nearest)
        nearest[i] = -1.0
        i = int(priority[np.argmax(nearest[priority])]) if j + 1 < priority.size else int(np.argmax(nearest))
    return chosen


def _nearest_guides(features, departure, guide_features, guide_departure, groups):
    norms = np.einsum("ij,ij->i", features, features)
    guide_norms = np.einsum("ij,ij->i", guide_features, guide_features)
    index = np.empty((features.shape[0], 3), dtype=np.int32)
    weights = np.zeros(index.shape, dtype=np.float32)
    for members, begin, end in groups:
        k = min(end - begin, 3)
        if k == 1:
            index[members] = begin
            weights[members, 0] = 1.0
            continue
        candidates_f = np.ascontiguousarray(guide_features[begin:end].T)
        candidates_d = np.ascontiguousarray(guide_departure[begin:end].T)
        block = min(4096, max(1, 2_000_000 // (end - begin)))
        for start in range(0, len(members), block):
            ids = members[start:start + block]
            d2 = features[ids] @ candidates_f
            d2 *= -2.0
            d2 += norms[ids, None]
            d2 += guide_norms[begin:end]
            np.maximum(d2, 0.0, out=d2)
            # Equal roots can still have opposing departures within a lock.
            d2 += 4.0 * ((departure[ids] @ candidates_d) < 0.0)
            rows = np.arange(ids.size)
            for j in range(k):
                closest = d2.argmin(axis=1)
                index[ids, j] = begin + closest
                weights[ids, j] = 1.0 / (d2[rows, closest] + 1e-10)
                d2[rows, closest] = np.inf
            index[ids, k:] = index[ids, :1]  # GN still samples zero-weight slots.
            w = weights[ids]
            w /= w.sum(axis=1, keepdims=True)
            if k == 3:
                w[:, 1] = np.minimum(w[:, 1], 1.0 - w[:, 0])
            w[:, k - 1] = 1.0 - w[:, :k - 1].sum(axis=1)
            weights[ids] = w
    return index, weights


def _guide_root_references(guide_pos: np.ndarray, k: int) -> np.ndarray:
    """Choose maximal perpendicular leverage in the same Euclidean space as GN."""
    strands = guide_pos.reshape(-1, k, 3).astype(np.float64)
    roots = strands[:, 0]
    tangent = strands[:, 1] - roots
    norms = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, norms, out=np.zeros_like(tangent), where=norms > 0)
    ref = np.arange(len(roots), dtype=np.int32) * k
    block = min(512, max(1, 500_000 // len(roots)))
    for start in range(0, len(roots), block):
        end = min(start + block, len(roots))
        delta = roots[None] - roots[start:end, None]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        side = np.cross(tangent[start:end, None], delta)
        span2 = np.einsum("ijk,ijk->ij", side, side)
        usable = (span2 > 0) & (span2 > 0.01**2 * d2)
        preferred = usable & (span2 > 0.25**2 * d2)
        eligible = np.where(preferred.any(axis=1, keepdims=True), preferred, usable)
        best = np.where(eligible, span2, -1).argmax(axis=1)
        ref[start:end] = np.where(usable.any(axis=1), best * k, ref[start:end])

    # An isolated or collinear root can still observe roll from a curved spine.
    # Self-reference remains intentional only when even the spine has no lateral baseline.
    missing = np.flatnonzero(ref == np.arange(len(ref)) * k)
    delta = strands[missing] - roots[missing, None]
    side = np.cross(tangent[missing, None], delta)
    span2 = np.einsum("ijk,ijk->ij", side, side)
    d2 = np.einsum("ijk,ijk->ij", delta, delta)
    ref[missing] += np.where(span2 > 0.01**2 * d2, span2, -1).argmax(axis=1)
    return np.repeat(ref, k)


@lru_cache(maxsize=32)
def _spine_fairing_matrix(span: int, strength: float) -> np.ndarray:
    # Three implicit heat steps on the free points, with zero chord residual at both ends.
    weight = strength * (span / 5.0)**2
    off_diagonal = np.full(span - 2, -weight)
    system = np.diag(np.full(span - 1, 1.0 + 2.0 * weight))
    system += np.diag(off_diagonal, -1) + np.diag(off_diagonal, 1)
    return np.linalg.matrix_power(np.linalg.solve(system, np.eye(span - 1)), 3)


def smooth_guide_spines(positions, k: int, root_pin_points: int, strength: float) -> np.ndarray:
    """Fair the deviation from the endpoint chord with fixed, pose-independent weights.

    The pinned prefix and original tip stay bit-identical. The filter approaches the
    fixed tip smoothly instead of smoothing it and snapping it back afterward.
    """
    anchor = min(k, max(1, int(root_pin_points))) - 1
    span = k - 1 - anchor
    if strength == 0.0 or span < 2:
        return positions
    result = positions.copy().reshape(-1, k, 3)
    free = result[:, anchor + 1:-1]
    start = result[:, anchor:anchor + 1].astype(np.float64)
    tip = result[:, -1:].astype(np.float64)
    u = (np.arange(1, span) / span)[None, :, None]
    chord = start + u * (tip - start)
    free[:] = chord + _spine_fairing_matrix(span, strength) @ (free - chord)
    return result.reshape(-1, 3)


def _curve_arrays(points, offsets):
    points = np.asarray(points, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.int32)
    if (points.ndim != 2 or points.shape[1] != 3 or offsets.ndim != 1 or offsets.size < 2
            or offsets[0] != 0 or offsets[-1] != len(points) or np.any(np.diff(offsets) < 1)
            or not np.all(np.isfinite(points))):
        raise ValueError("Invalid Curves point/offset table for hair guide binding.")
    return points, offsets


def _lock_columns(keys, n):
    if keys is None:
        return np.empty((n, 0), dtype=np.int32)
    keys = np.asarray(keys)
    if (keys.ndim not in (1, 2) or keys.shape[0] != n or keys.dtype.kind not in "iu"
            or np.any(keys < -2147483648) or np.any(keys > 2147483647)):
        raise ValueError("Guide lock keys must be signed 32-bit labels for every curve.")
    return (keys[:, None] if keys.ndim == 1 else keys).astype(np.int32, copy=False)


def _authored_rows(mask, n):
    if mask is None:
        return np.zeros(n, dtype=bool)
    mask = np.asarray(mask)
    if mask.shape != (n,) or mask.dtype.kind not in "biu" or np.any((mask != 0) & (mask != 1)):
        raise ValueError("Authored guide masks must be one boolean or binary integer per curve.")
    return mask.astype(bool, copy=True)


def _producer_rows(indices, locks, authored):
    """An in-range number alone cannot prove it indexes this evaluated curve table."""
    indices = np.asarray(indices)
    n = len(locks)
    if indices.shape != (n,) or indices.dtype.kind not in "iu":
        raise ValueError("Guide Index must be an integer map on the evaluated curve domain.")
    rows = np.flatnonzero((indices >= 0) & (indices < n))
    donors = indices[rows]
    verified = (authored[donors] | (indices[donors] == donors)) & (locks[rows] == locks[donors])
    result = np.full(n, -1, dtype=np.int32)
    result[rows[verified]] = donors[verified]
    return result


def _arc_table(points, offsets):
    count = np.diff(offsets)
    edge = np.diff(points, axis=0)
    lengths = np.empty(len(points), dtype=np.float32)
    lengths[0] = 0
    np.einsum("ij,ij->i", edge, edge, out=lengths[1:])
    np.sqrt(lengths, out=lengths)
    lengths[offsets[:-1]] = 0
    if np.all(count == count[0]):
        return np.cumsum(lengths.reshape(-1, count[0]), axis=1, dtype=np.float64).ravel()

    # Restart each prefix sum at its root, even when a tiny guide follows a very long one.
    arc = np.empty(len(points), dtype=np.float64)
    order = np.argsort(count, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(count[order])) + 1, len(count)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        size = count[order[start]]
        block = max(1, 1_000_000 // size)
        for i in range(start, end, block):
            ids = offsets[order[i:min(i + block, end)], None] + np.arange(size, dtype=np.int32)
            arc[ids] = np.cumsum(lengths[ids], axis=1, dtype=np.float64)
    return arc


def _arc_gather(arc, roots, tips, distance):
    """Lower bound within each curve; duplicate-length knots never divide by zero."""
    lo = np.broadcast_to(roots, distance.shape)
    hi = np.broadcast_to(tips, distance.shape)
    while np.any(lo < hi):
        mid = lo + (hi - lo) // 2
        advance = (lo < hi) & (arc[mid] < distance)
        lo, hi = np.where(advance, mid + 1, lo), np.where(advance, hi, mid)
    left = np.where(arc[lo] == distance, lo, np.maximum(lo - 1, roots))
    span = arc[lo] - arc[left]
    alpha = np.divide(distance - arc[left], span, out=np.zeros_like(distance), where=span > 0)
    return left, lo, alpha.astype(np.float32)


def _curve_stations(points, offsets, bind_u, arc_u, arc_cyclic):
    roots, tips = offsets[:-1], offsets[1:] - 1
    cyclic = np.zeros(roots.size, dtype=bool)
    if bind_u is None and arc_cyclic is not None:
        cyclic = np.asarray(arc_cyclic, dtype=bool)
        if cyclic.shape != roots.shape or arc_u is None:
            raise ValueError("Cyclic arc sampling requires Blender spline factors and one cyclic flag per curve.")
    if bind_u is None and arc_u is None:
        arc = _arc_table(points, offsets)
        count = np.diff(offsets)
        segment = np.repeat(arc[tips], count)
        # Match Blender's convention on zero-length splines as well.
        index = np.arange(len(points)) - np.repeat(roots, count)
        fallback = index / np.repeat(np.maximum(count - 1, 1), count)
        u = np.divide(arc, segment, out=fallback, where=segment > 0).astype(np.float32)
    else:
        name = ATTR_HAIR_BIND_U if bind_u is not None else "Spline Parameter"
        u = np.asarray(bind_u if bind_u is not None else arc_u, dtype=np.float32)
        if (u.shape != (len(points),) or not np.all(np.isfinite(u)) or np.any(u[roots] != 0)
                or np.any(u < 0) or np.any(u > 1 + (0 if bind_u is not None else 2e-7))):
            raise ValueError(f"{name} must contain finite POINT stations in [0, 1], starting at 0 on each curve.")
        edge = np.diff(u) < 0
        edge[roots[1:] - 1] = False
        if edge.any():
            raise ValueError(f"{name} must be nondecreasing on each curve.")
        if bind_u is None:
            # An open spline's last factor is mathematically one. Blender may round it.
            open_tips = tips[~cyclic & (tips > roots)]
            if np.any(u[open_tips] < 1.0 - 2e-7):
                raise ValueError("Open spline factors must span [0, 1].")
            u = np.minimum(u, 1.0)
            u[open_tips] = 1.0
    emergence = roots
    if bind_u is not None:
        # Right boundary of the zero run, including arbitrarily long embedded prefixes.
        lo, hi = roots, tips
        while np.any(lo < hi):
            mid = lo + (hi - lo + 1) // 2
            zero = u[mid] == 0.0
            lo, hi = np.where(zero, mid, lo), np.where(zero, hi, mid - 1)
        emergence = np.where(u[tips] > 0, lo, roots)
    return u, emergence, cyclic


def _station_gather(stations, roots, tips, distance, cyclic):
    end = stations[tips, None]
    i0, i1, alpha = _arc_gather(stations, roots[:, None], tips[:, None], np.minimum(distance, end))
    # Blender counts the closing segment in Spline Parameter. Interpolate between
    # the last and first control points when a sample falls beyond the last knot.
    if cyclic.any():
        wraps = cyclic[:, None] & (distance > end)
        i0 = np.where(wraps, tips[:, None], i0)
        i1 = np.where(wraps, roots[:, None], i1)
        np.divide(distance - end, 1.0 - end, out=alpha, where=wraps)
    return i0, i1, alpha


def _strand_features(points, offsets, arc, stations, roots, cyclic):
    tips = offsets[1:] - 1
    length = np.where(stations[tips] > 0, arc[tips] - arc[roots], 0)
    length[cyclic] += np.linalg.norm(points[tips[cyclic]] - points[roots[cyclic]], axis=1)
    sample = _station_gather(stations, roots, tips, (0.25, 0.5, 0.75), cyclic)
    q1, mid, q3 = sample_guide_local_from_curves_points(
        points, *(a.ravel() for a in sample),
    ).reshape(-1, 3, 3).transpose(1, 0, 2)
    root = points[roots]
    tip = points[np.where((stations[tips] > 0) & ~cyclic, tips, roots)]
    directions = np.concatenate((q1 - root, tip - q3), axis=1)
    d = directions.reshape(-1, 2, 3)
    d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), np.float32(1e-12))
    return np.hstack((root, mid, tip)), directions, length


def _resample_guides(offsets, stations, emergence, cyclic, chosen, k):
    roots, tips = emergence[chosen], offsets[chosen + 1] - 1
    u = np.linspace(0.0, 1.0, k)
    i0, i1, alpha = _station_gather(stations, roots, tips, u, cyclic[chosen])
    i0[:, -1] = i1[:, -1] = np.where(cyclic[chosen], roots, tips)
    alpha[:, -1] = 0
    return i0.ravel(), i1.ravel(), alpha.ravel()


def build_hair_guide_binding(
    curves_local_pts: np.ndarray,
    curve_offsets: np.ndarray,
    matrix_world,
    max_guides: int = DEFAULT_MAX_GUIDES,
    guide_points: int = DEFAULT_GUIDE_POINTS,
    lock_ids: Optional[np.ndarray] = None,
    *,
    guide_mask: Optional[np.ndarray] = None,
    guide_curve_index: Optional[np.ndarray] = None,
    root_pin_points: int = 1,
    donors: Optional[HairGuideSource] = None,
    bind_u: Optional[np.ndarray] = None,
    spine_smoothing: float = 0.0,
    arc_u: Optional[np.ndarray] = None,
    arc_cyclic: Optional[np.ndarray] = None,
    coherent_groups: Optional[np.ndarray] = None,
) -> HairGuideBinding:
    """Plan fixed-width guide slots; gather indices address the chosen donor domain.

    The requested budget grows to cover every target lock, up to the proxy limit.
    ``bind_u`` is an authored station table. ``arc_u`` optionally supplies Blender's
    evaluated spline factors in its absence; array-only callers use open polyline arc.
    ``arc_cyclic`` identifies splines whose native arc includes the closing segment.
    Interpolation between known knots uses their control positions, as do animated pins.
    Active donors span the full interval. An external target may end at a partial station.
    """
    points, offsets = _curve_arrays(curves_local_pts, curve_offsets)
    n = len(offsets) - 1
    target_keys = _lock_columns(lock_ids, n)
    k = int(guide_points)
    if max_guides < 1 or not 4 <= k <= 64:
        raise ValueError("Hair guide binding requires a positive budget and 4 to 64 guide points.")
    spine_smoothing = float(spine_smoothing)
    if not 0.0 <= spine_smoothing <= 1.0:
        raise ValueError("Guide Spine Smoothing must be in [0, 1].")
    root_pin_points = min(k, max(1, int(root_pin_points)))
    stations, roots, cyclic = _curve_stations(points, offsets, bind_u, arc_u, arc_cyclic)
    if donors is None:
        source, source_offsets = points, offsets
        source_stations, source_roots, source_cyclic = stations, roots, cyclic
        keys = target_keys
        authored = _authored_rows(guide_mask, n)
    else:
        if guide_mask is not None or guide_curve_index is not None:
            raise ValueError("In-groom guide masks/maps cannot address an external donor table.")
        source, source_offsets = _curve_arrays(donors.points, donors.offsets)
        source_stations, source_roots, source_cyclic = _curve_stations(
            source, source_offsets, donors.bind_u, donors.arc_u, donors.arc_cyclic,
        )
        source_keys = _lock_columns(donors.lock_ids, len(source_offsets) - 1)
        if target_keys.shape[1] != source_keys.shape[1]:
            raise ValueError("Target and external donor lock columns must match.")
        keys = np.concatenate((target_keys, source_keys), axis=0)
        authored = _authored_rows(donors.guide_mask, len(source_offsets) - 1)
    # Positive group IDs share one donor and one guide frame across lock IDs.
    # Group zero keeps the ordinary up-to-three-donor skinning contract.
    if coherent_groups is not None:
        target_groups = _lock_columns(coherent_groups, n).reshape(n)
        if donors is None:
            group_keys = target_groups
        else:
            if donors.coherent_groups is None:
                raise ValueError("External guides must provide the groom's coherent group labels.")
            donor_groups = _lock_columns(donors.coherent_groups, len(source_offsets) - 1).ravel()
            group_keys = np.concatenate((target_groups, donor_groups))
        keys = np.column_stack((group_keys, np.where(group_keys[:, None] > 0, 0, keys)))
    matrix = np.asarray(matrix_world, dtype=np.float32)
    linear = np.ascontiguousarray(matrix[:3, :3].T)
    identity = np.array_equal(linear, np.eye(3, dtype=np.float32))
    metric_points = points if identity else points @ linear
    metric_source = metric_points if donors is None else (source if identity else source @ linear)
    arc = _arc_table(metric_points, offsets)
    source_arc = arc if donors is None else _arc_table(metric_source, source_offsets)
    geom, directions, length = _strand_features(metric_points, offsets, arc, stations, roots, cyclic)
    sg, sd, sl = (geom, directions, length) if donors is None else _strand_features(
        metric_source, source_offsets, source_arc, source_stations, source_roots, source_cyclic,
    )
    source_tips = source_offsets[1:] - 1
    usable = ((source_stations[source_tips] == 1.0) | source_cyclic) & (sl > 0)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    locks = inverse[:n]
    source_locks = locks if donors is None else inverse[n:]
    sizes = np.bincount(locks, minlength=len(unique))
    available = np.bincount(source_locks[usable], minlength=len(unique))
    required = np.flatnonzero(sizes)
    capacity = available[required]
    coherent = unique[required, 0] > 0 if coherent_groups is not None else np.zeros(len(required), bool)
    capacity[coherent] = np.minimum(capacity[coherent], 1)
    if np.any(capacity == 0):
        missing = unique[required[capacity == 0][0]].tolist()
        raise ValueError(f"No complete, nonzero-length hair guide donor spanning [0, 1] for target lock {missing}.")
    if len(required) > MAX_PROXY_GUIDES:
        raise ValueError(f"{len(required)} hair locks exceed the {MAX_PROXY_GUIDES} guide limit.")
    m = min(max(int(max_guides), len(required)), int(capacity.sum()), MAX_PROXY_GUIDES)
    producer = None
    if guide_curve_index is not None:
        producer = _producer_rows(guide_curve_index, locks, authored)
        authored[producer[producer >= 0]] = True
    preferred = np.bincount(source_locks[authored & usable], minlength=len(unique))[required]
    counts = np.ones_like(capacity)
    extra = np.maximum(np.minimum(preferred, capacity) - counts, 0)
    _allocate_counts(counts, extra, preferred, min(m - len(required), int(extra.sum())))
    _allocate_counts(counts, capacity - counts, sizes[required], m - int(counts.sum()))

    center = geom.mean(axis=0)
    scale = max(float(np.linalg.norm(np.ptp(geom, axis=0))), float(length.max()), 1e-8)

    def features(g, d, l):
        g = (g - center) / scale
        g[:, :3] *= 2.0
        log_length = np.log(np.maximum(l / scale, 1e-8)).astype(np.float32)
        return np.column_stack((g, 0.15 * d, 3.0 * log_length))

    target_features = features(geom, directions, length)
    source_features = target_features if donors is None else features(sg, sd, sl)
    members = np.argsort(locks, kind="stable")
    source_ids = np.flatnonzero(usable)
    source_members = source_ids[np.argsort(source_locks[source_ids], kind="stable")]
    bounds = np.r_[0, np.cumsum(sizes)]
    source_bounds = np.r_[0, np.cumsum(available)]
    slots = np.r_[0, np.cumsum(counts)]
    selected = np.empty(m, dtype=np.int32)
    groups = []
    for group, start, end, single in zip(required, slots[:-1], slots[1:], coherent, strict=True):
        ids = source_members[source_bounds[group]:source_bounds[group + 1]]
        if single:
            # Use the donor closest to the robust center of the bundle's rest paths.
            paths = source_features[ids]
            distance = np.sum((paths - np.median(paths, axis=0))**2, axis=1)
            selected[start] = ids[np.argmin(distance)]
        else:
            selected[start:end] = ids[_farthest(source_features[ids], end - start, authored[ids])]
        groups.append((members[bounds[group]:bounds[group + 1]], start, end))
    guide_ids, weights = _nearest_guides(target_features, directions, source_features[selected], sd[selected], groups)
    if donors is None:
        selected_slots = np.full(n, -1, dtype=np.int32)
        selected_slots[selected] = np.arange(m, dtype=np.int32)
        if producer is not None:
            rows = np.flatnonzero(producer >= 0)
            mapped = selected_slots[producer[rows]]
            kept = mapped >= 0
            guide_ids[rows[kept]] = mapped[kept, None]
            weights[rows[kept]] = (1.0, 0.0, 0.0)
        guide_ids[selected] = selected_slots[selected, None]
        weights[selected] = (1.0, 0.0, 0.0)

    src0, src1, alpha = _resample_guides(source_offsets, source_stations, source_roots, source_cyclic, selected, k)
    guide_local = smooth_guide_spines(
        sample_guide_local_from_curves_points(source, src0, src1, alpha), k, root_pin_points, spine_smoothing,
    )
    guide_world = guide_local @ linear + matrix[:3, 3]
    u = (np.arange(m, dtype=np.int32)[:, None] * k + np.arange(k - 1, dtype=np.int32)).ravel()
    segs = np.column_stack((u, u + 1, u + 1))
    ref_roots = _guide_root_references(guide_world, k)
    offsets = offsets.copy()
    g0, g1, g2 = np.ascontiguousarray(guide_ids.T * k)
    w0, w1, w2 = np.ascontiguousarray(weights.T)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(f"{root_pin_points}:{spine_smoothing}:{bind_u is not None}".encode())
    for array in (offsets, source_offsets, stations, src0, src1, alpha, guide_local, guide_world,
                  ref_roots, g0, g1, g2, w0, w1, w2):
        digest.update(array)
    return HairGuideBinding(m, k, n, len(points), selected, src0, src1, alpha, guide_local, guide_world,
                            segs, ref_roots, g0, g1, g2, w0, w1, w2, offsets, f"{k}:{digest.hexdigest()}",
                            stations.copy(), bind_u is not None, spine_smoothing, root_pin_points,
                            uses_external_source=donors is not None)
