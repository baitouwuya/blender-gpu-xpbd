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
ATTR_TIE_GROUP = "xpbd_tie_group"
ATTR_TIE_INDEX = "xpbd_tie_index"
ATTR_TAIL_BIND_U = "xpbd_tail_u"
ATTR_MOTION_LOCK = "xpbd_motion_lock"
ATTR_STRUCTURE_ID = "xpbd_structure_id"
ATTR_STRUCTURE_MOUNT = "xpbd_structure_mount"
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
    tie_groups: Optional[np.ndarray] = None
    structure_ids: Optional[np.ndarray] = None


@dataclass(frozen=True, slots=True)
class StructureGather:
    """Fixed barycentric support of each structure knot in ordered donor Curves."""

    knot: np.ndarray
    i0: np.ndarray
    i1: np.ndarray
    alpha: np.ndarray
    weights: np.ndarray

    def apply(self, source, destination):
        values = sample_guide_local_from_curves_points(source, self.i0, self.i1, self.alpha)
        for axis in range(3):
            reduced = np.bincount(self.knot, self.weights * values[:, axis], minlength=len(destination))
            destination[:, axis] += reduced.astype(destination.dtype)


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
    guide_tie_groups: Optional[np.ndarray] = None
    guide_lock_ids: Optional[np.ndarray] = None
    guide_coherent_groups: Optional[np.ndarray] = None

    guide_structure_ids: Optional[np.ndarray] = None
    structure_gather: Optional[StructureGather] = None

    def sample_spines(self, source):
        sampled = sample_guide_local_from_curves_points(source, self.src_i0, self.src_i1, self.src_alpha)
        return _fit_spines(sampled, source, self.structure_gather, self.guide_structure_ids,
                           self.guide_tie_groups, self.guide_points, self.root_pin_points, self.spine_smoothing)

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
    # On a wide donor lock, points beyond this one-axis radius cannot
    # improve even the current worst distance. Keep original row order for
    # the argmax and its deterministic handling of ties.
    prune = len(features) >= 8192 and count >= 64
    if prune:
        axis = int(np.ptp(features, axis=0).argmax())
        order = np.argsort(features[:, axis], kind="stable")
        coordinate = features[order, axis].astype(np.float64)
        sorted_features = features[order]
        radius = np.inf
    for j in range(count):
        chosen[j] = i
        if j + 1 == count:
            break
        if prune and np.isfinite(radius):
            center = float(features[i, axis])
            lo = coordinate.searchsorted(center - radius, side="left")
            hi = coordinate.searchsorted(center + radius, side="right")
            ids = order[lo:hi]
            delta = diff[:hi - lo]
            local_dist = distance[:hi - lo]
            np.subtract(sorted_features[lo:hi], features[i], out=delta)
            np.einsum("ij,ij->i", delta, delta, out=local_dist)
            nearest[ids] = np.minimum(nearest[ids], local_dist)
        else:
            np.subtract(features, features[i], out=diff)
            np.einsum("ij,ij->i", diff, diff, out=distance)
            np.minimum(nearest, distance, out=nearest)
        nearest[i] = -1.0
        if prune:
            # Allow for coordinate subtraction and squaring in float32.
            radius = np.sqrt(max(float(nearest.max()), 0.0)) * (1.0 + 8 * np.finfo(np.float32).eps)
        i = int(priority[np.argmax(nearest[priority])]) if j + 1 < priority.size else int(np.argmax(nearest))
    return chosen


def _guide_search_leaves(features, guide_features, members, begin, end):
    """Partition a wide lock into spatial leaves with the same cuts on both domains."""
    pending = [(np.arange(begin, end, dtype=np.int32), members)]
    leaves = []
    while pending:
        slots, rows = pending.pop()
        points = guide_features[slots]
        if len(slots) <= 32:
            leaves.append((slots, rows, points.min(axis=0), points.max(axis=0)))
            continue
        axis = int(np.ptp(points, axis=0).argmax())
        mid = len(slots) // 2
        order = np.argpartition(points[:, axis], mid)
        left = features[rows, axis] < points[order[mid], axis]
        pending.append((slots[order[mid:]], rows[~left]))
        pending.append((slots[order[:mid]], rows[left]))
    return leaves


def _nearest_guides(features, departure, guide_features, guide_departure, groups, single_slots, lock_count):
    norms = np.einsum("ij,ij->i", features, features)
    guide_norms = np.einsum("ij,ij->i", guide_features, guide_features)
    index = np.empty((features.shape[0], 3), dtype=np.int32)
    weights = np.zeros(index.shape, dtype=np.float32)
    single = single_slots >= 0
    index[single] = single_slots[single, None]
    weights[single, 0] = 1.0

    def score(ids, f, d, gnorm):
        distance = features[ids] @ f
        distance *= -2.0
        distance += norms[ids, None]
        distance += gnorm
        np.maximum(distance, 0.0, out=distance)
        # Equal roots can still have opposing departures within a lock.
        distance += np.float32(4.0) * ((departure[ids] @ d) < 0.0)
        return distance

    def table(slots):
        return (np.ascontiguousarray(guide_features[slots].T),
                np.ascontiguousarray(guide_departure[slots].T), guide_norms[slots])

    def assign(ids, slots, d2, k):
        if k == 1:
            closest = slots[d2.argmin(axis=1)]
            index[ids] = closest[:, None]
            weights[ids, 0] = 1.0
            return
        rows = np.arange(ids.size)
        for j in range(k):
            closest = d2.argmin(axis=1)
            index[ids, j] = slots[closest]
            weights[ids, j] = 1.0 / (d2[rows, closest] + 1e-10)
            d2[rows, closest] = np.inf
        index[ids, k:] = index[ids, :1]  # GN still samples zero-weight slots.
        w = weights[ids]
        w /= w.sum(axis=1, keepdims=True)
        if k == 3:
            w[:, 1] = np.minimum(w[:, 1], 1.0 - w[:, 0])
        w[:, k - 1] = 1.0 - w[:, :k - 1].sum(axis=1)
        weights[ids] = w

    # One donor per fiber on multi-lock grooms keeps each sub-lock coherent.
    coherent = lock_count >= 32
    for members, begin, end in groups:
        k = 1 if coherent else min(end - begin, 3)
        if end - begin <= 96 or len(members) < 8192:
            slots = np.arange(begin, end, dtype=np.int32)
            candidates = table(slots)
            block = min(4096, max(1, 2_000_000 // len(slots)))
            for start in range(0, len(members), block):
                ids = members[start:start + block]
                assign(ids, slots, score(ids, *candidates), k)
            continue

        leaves = _guide_search_leaves(features, guide_features, members, begin, end)
        lower, upper = np.array([leaf[2] for leaf in leaves]), np.array([leaf[3] for leaf in leaves])
        guide_max_norm = float(guide_norms[begin:end].max())
        for leaf, (slots, rows, _, _) in enumerate(leaves):
            initial = table(slots)
            for start in range(0, len(rows), 512):
                ids = rows[start:start + 512]
                points = features[ids]
                # The kth score in the seed leaf bounds the kth score in the
                # whole lock, including the nonnegative departure penalty.
                seed = score(ids, *initial)
                limit = np.partition(seed, k - 1, axis=1)[:, k - 1].max()
                delta = np.maximum(np.maximum(lower - points.max(axis=0), points.min(axis=0) - upper), 0.)
                bound = np.einsum("ij,ij->i", delta, delta)
                # Include a rounding margin for the float32 dot-product metric.
                slack = 64 * np.finfo(np.float32).eps * (1.0 + guide_max_norm + float(norms[ids].max()))
                nearby = np.flatnonzero(bound <= limit + slack)
                if len(nearby) == 1 and nearby[0] == leaf:
                    order = np.argsort(slots)
                    assign(ids, slots[order], seed[:, order], k)
                else:
                    selected = np.sort(np.concatenate([leaves[i][0] for i in nearby]))
                    assign(ids, selected, score(ids, *table(selected)), k)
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
        valid = usable.any(axis=1)
        ref[start:end] = np.where(valid, best * k, ref[start:end])

        # Try another pinned root even when the roots are nearly collinear.
        # Reuse the distances while this block of pairwise data is resident.
        missing = np.flatnonzero(~valid)
        if missing.size and len(roots) >= 2:
            distance = d2[missing]
            span = span2[missing]
            best = np.where(distance > 0, span + 1e-12 * distance, -1).argmax(axis=1)
            good = span[np.arange(len(missing)), best] > 1e-16
            ref[start + missing[good]] = best[good] * k

    # Where no root provides leverage, use the strand's own interior witness.
    missing = np.flatnonzero(ref == np.arange(len(ref)) * k)
    delta = strands[missing, 1:] - roots[missing, None]
    side = np.cross(tangent[missing, None], delta)
    span2 = np.einsum("ijk,ijk->ij", side, side)
    d2 = np.einsum("ijk,ijk->ij", delta, delta)
    usable = (span2 > 0) & (span2 > 0.01**2 * d2)
    best = np.where(usable, span2, -1).argmax(axis=1)
    good = usable.any(axis=1)
    ref[missing[good]] += 1 + best[good]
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
        # Search only the curves that have an embedded prefix and a free tail.
        embedded = (u[np.minimum(roots + 1, tips)] == 0) & (u[tips] > 0)
        if np.any(embedded):
            lo, hi = roots[embedded], tips[embedded]
            while np.any(lo < hi):
                mid = lo + (hi - lo + 1) // 2
                zero = u[mid] == 0.0
                lo, hi = np.where(zero, mid, lo), np.where(zero, hi, mid - 1)
            emergence = roots.copy()
            emergence[embedded] = lo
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


def _free_curve_lengths(points, offsets, roots, active):
    """Reduce edge lengths directly over each free tail, in bounded point batches."""
    length = np.zeros(len(roots), dtype=np.float64)
    start = 0
    while start < len(roots):
        stop = max(start + 1, np.searchsorted(offsets, offsets[start] + 1_000_000, side="right") - 1)
        a, b = offsets[start], offsets[stop]
        tips = offsets[start + 1:stop + 1] - 1
        keep = active[start:stop] & (roots[start:stop] < tips)
        if np.any(keep):
            edge = np.diff(points[a:b], axis=0)
            lengths = np.empty(b - a, dtype=np.float32)
            np.einsum("ij,ij->i", edge, edge, out=lengths[:-1])
            np.sqrt(lengths[:-1], out=lengths[:-1])
            lengths[-1] = 0
            bounds = np.column_stack((roots[start:stop][keep], tips[keep])).ravel() - a
            length[start:stop][keep] = np.add.reduceat(lengths, bounds, dtype=np.float64)[::2]
        start = stop
    return length


def _strand_features(points, offsets, stations, roots, cyclic):
    tips = offsets[1:] - 1
    length = _free_curve_lengths(points, offsets, roots, stations[tips] > 0)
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


def _structure_gather(points, offsets, u, roots, cyclic, support, k):
    """Reduce sections, including short fibers only where they intersect the section.

    Fit robust weights once in rest space. Both bind and animated surface pins
    evaluate the same affine combination, so rigid motion commutes with fitting.
    """
    columns = []
    stations = np.linspace(0., 1., k)
    for slot, rows in support:
        tips = offsets[rows + 1] - 1
        i0, i1, alpha = _station_gather(u, roots[rows], tips, stations, cyclic[rows])
        active = (u[tips, None] >= stations) | cyclic[rows, None]
        samples = sample_guide_local_from_curves_points(
            points, i0.ravel(), i1.ravel(), alpha.ravel(),
        ).reshape(*active.shape, 3)
        masked = np.where(active[..., None], samples, np.nan)
        center = np.nanmedian(masked, axis=0)
        distance = np.linalg.norm(samples - center, axis=-1)
        scale = np.maximum(np.nanmedian(np.where(active, distance, np.nan), axis=0), 1e-6)
        weight = active / (1 + (distance / (2.5 * scale))**2)
        weight /= weight.sum(axis=0)
        knots = np.broadcast_to(slot * k + np.arange(k), active.shape)
        columns.append(tuple(a[active] for a in (knots, i0, i1, alpha, weight)))
    if not columns:
        return None
    return StructureGather(*(np.concatenate(axis) for axis in zip(*columns, strict=True)))


def _fit_spines(sampled, source, gather, structure, ties, k, root_pins, smoothing):
    if gather is not None:
        sampled.reshape(-1, k, 3)[structure > 0] = 0
        gather.apply(source, sampled)
    result = smooth_guide_spines(sampled, k, root_pins, smoothing)
    if ties is not None:
        tied = ties > 0
        structured = structure > 0 if structure is not None else np.zeros_like(tied)
        # Preserve the outgoing knot of legacy multi-guide collars. A fitted
        # centerline uses the same pinned-prefix setting as other structures.
        legacy = tied & ~structured
        result.reshape(-1, k, 3)[legacy, :2] = sampled.reshape(-1, k, 3)[legacy, :2]
    return result


def _tie_labels(labels, offsets, stations, emergence, bind_u, structured):
    if labels is None:
        return np.zeros(len(offsets) - 1, dtype=np.int32)
    groups = _lock_columns(labels, len(offsets) - 1).ravel()
    tied = groups > 0
    if np.any(groups < 0) or (np.any(tied) and (bind_u is None or
            np.any(emergence[tied] <= offsets[:-1][tied]) or
            np.any(stations[offsets[1:][tied & ~structured] - 1] != 1.0))):
        raise ValueError(f"{ATTR_TIE_GROUP} requires nonnegative labels and tied stations starting at the collar.")
    return groups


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
    tie_groups: Optional[np.ndarray] = None,
    structure_ids: Optional[np.ndarray] = None,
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
    # Coherent group IDs group woven plaits/braids for cross-strand bundle cohesion
    # while keeping per-sub-lock multi-guide resolution inside each plait.
    source_coherent = np.zeros(len(source_offsets) - 1, dtype=np.int32)
    if coherent_groups is not None:
        target_groups = _lock_columns(coherent_groups, n).reshape(n)
        if donors is None:
            group_keys = target_groups
            source_coherent = target_groups
        else:
            if donors.coherent_groups is None:
                raise ValueError("External guides must provide the groom's coherent group labels.")
            donor_groups = _lock_columns(donors.coherent_groups, len(source_offsets) - 1).ravel()
            source_coherent = donor_groups
            group_keys = np.concatenate((target_groups, donor_groups))
        keys = np.column_stack((group_keys, keys))
    # A tie is a multi-guide partition. Reuse its collar as the start of the
    # dynamic proxy, while the render prefix stays attached to the scalp.
    target_structure = (np.zeros(n, np.int32) if structure_ids is None
                        else _lock_columns(structure_ids, n).reshape(n))
    source_structure = target_structure
    if donors is not None:
        size = len(source_offsets) - 1
        source_structure = (np.zeros(size, np.int32) if donors.structure_ids is None
                            else _lock_columns(donors.structure_ids, size).reshape(size))
    if np.any(target_structure < 0) or np.any(source_structure < 0):
        raise ValueError(f"{ATTR_STRUCTURE_ID} must have nonnegative labels.")
    target_ties = _tie_labels(tie_groups, offsets, stations, roots, bind_u, target_structure > 0)
    source_ties = target_ties if donors is None else _tie_labels(
        donors.tie_groups, source_offsets, source_stations, source_roots, donors.bind_u, source_structure > 0,
    )
    tie_keys = target_ties if donors is None else np.concatenate((target_ties, source_ties))
    if np.any(tie_keys):
        keys = np.column_stack((tie_keys, keys))
    structure_keys = target_structure if donors is None else np.concatenate((target_structure, source_structure))
    # Keep legacy partitions for unlabelled fibers. Each authored structure
    # has a single solver strand and transport frame.
    keys = np.column_stack((structure_keys, np.where(structure_keys[:, None] > 0, 0, keys)))
    matrix = np.asarray(matrix_world, dtype=np.float32)
    linear = np.ascontiguousarray(matrix[:3, :3].T)
    identity = np.array_equal(linear, np.eye(3, dtype=np.float32))
    metric_points = points if identity else points @ linear
    metric_source = metric_points if donors is None else (source if identity else source @ linear)
    geom, directions, length = _strand_features(metric_points, offsets, stations, roots, cyclic)
    sg, sd, sl = (geom, directions, length) if donors is None else _strand_features(
        metric_source, source_offsets, source_stations, source_roots, source_cyclic,
    )
    source_tips = source_offsets[1:] - 1
    usable = ((source_stations[source_tips] == 1.0) | source_cyclic) & (sl > 0)
    order = np.lexsort(keys.T[::-1])
    ordered = keys[order]
    first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    unique = ordered[first]
    inverse = np.empty(len(order), dtype=np.int32)
    inverse[order] = np.cumsum(first, dtype=np.int32) - 1
    locks = inverse[:n]
    source_locks = locks if donors is None else inverse[n:]
    sizes = np.bincount(locks, minlength=len(unique))
    available = np.bincount(source_locks[usable], minlength=len(unique))
    required = np.flatnonzero(sizes)
    capacity = available[required]
    structure = unique[required, 0] > 0
    tied = np.bincount(locks, weights=target_ties > 0, minlength=len(unique))[required] > 0
    tied &= ~structure
    single_guide = structure
    capacity[single_guide] = np.minimum(capacity[single_guide], 1)
    # Bound the degree and build cost of the cross-guide graph per collar.
    capacity[tied] = np.minimum(capacity[tied], 192)
    if np.any(capacity == 0):
        missing = unique[required[capacity == 0][0]].tolist()
        raise ValueError(f"No complete, nonzero-length hair guide donor spanning [0, 1] for target lock {missing}.")
    counts = np.ones_like(capacity) + np.where(tied & (capacity >= 2), 1, 0)
    minimum = int(counts.sum())
    if minimum > MAX_PROXY_GUIDES:
        raise ValueError(f"The required {minimum} guide slots exceed the {MAX_PROXY_GUIDES} guide limit.")
    m = min(max(int(max_guides), minimum), int(capacity.sum()), MAX_PROXY_GUIDES)
    producer = None
    if guide_curve_index is not None:
        producer = _producer_rows(guide_curve_index, locks, authored)
        authored[producer[producer >= 0]] = True
    preferred = np.bincount(source_locks[authored & usable], minlength=len(unique))[required]
    extra = np.maximum(np.minimum(preferred, capacity) - counts, 0)
    _allocate_counts(counts, extra, preferred, min(m - minimum, int(extra.sum())))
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
    # The free length still matters, but tied donors must first agree about
    # where the arch and layers actually are after the collar.
    target_features[target_ties > 0, -1] *= .65
    if donors is not None:
        source_features[source_ties > 0, -1] *= .65
    members = np.argsort(locks, kind="stable")
    source_ids = np.flatnonzero(usable)
    source_members = source_ids[np.argsort(source_locks[source_ids], kind="stable")]
    bounds = np.r_[0, np.cumsum(sizes)]
    source_bounds = np.r_[0, np.cumsum(available)]
    slots = np.r_[0, np.cumsum(counts)]
    selected = np.empty(m, dtype=np.int32)
    groups = []
    supports = []
    single_slots_by_lock = np.full(len(unique), -1, dtype=np.int32)
    single_slots_by_lock[required[counts == 1]] = slots[:-1][counts == 1]
    # When one eligible source is also the only requested slot, there is no
    # selection to do. Large catalogs can contain thousands of such locks.
    direct = (counts == 1) & (available[required] == 1) & ~structure
    selected[slots[:-1][direct]] = source_members[source_bounds[required[direct]]]
    support_ids = np.flatnonzero(sl > 0)
    support_sorted = support_ids[np.argsort(source_locks[support_ids], kind="stable")]
    support_bounds = np.r_[0, np.cumsum(np.bincount(source_locks[support_ids], minlength=len(unique)))]
    for row in np.flatnonzero(~direct):
        group, start, end, fit = required[row], slots[row], slots[row + 1], structure[row]
        ids = source_members[source_bounds[group]:source_bounds[group + 1]]
        group_members = members[bounds[group]:bounds[group + 1]]
        if fit:
            rows = support_sorted[support_bounds[group]:support_bounds[group + 1]]
            marked = np.r_[source_ties[rows], target_ties[group_members]]
            ties_in_structure = np.unique(marked[marked > 0])
            if len(ties_in_structure) > 1:
                raise ValueError("A hair structure must have a single collar.")
            if len(ties_in_structure):
                # An untied layer may share the transport, but it must not
                # shift either the fitted collar or the spine's station table.
                tie = ties_in_structure[0]
                rows = rows[source_ties[rows] == tie]
                ids = ids[source_ties[ids] == tie]
                if len(ids) == 0:
                    raise ValueError("A gathered hair structure needs a complete collar donor.")
            supports.append((start, rows))
        if fit:
            # Keep a representative for scalar profiles and source lineage.
            paths = source_features[ids]
            distance = np.sum((paths - np.median(paths, axis=0))**2, axis=1)
            selected[start] = ids[np.argmin(distance)]
        else:
            selected[start:end] = ids[_farthest(source_features[ids], end - start, authored[ids])]
        if end > start + 1:
            groups.append((group_members, start, end))
    guide_ids, weights = _nearest_guides(target_features, directions, source_features[selected], sd[selected], groups,
                                         single_slots_by_lock[locks], len(required))
    if donors is None:
        selected_slots = np.full(n, -1, dtype=np.int32)
        selected_slots[selected] = np.arange(m, dtype=np.int32)
        if producer is not None:
            rows = np.flatnonzero(producer >= 0)
            mapped = selected_slots[producer[rows]]
            kept = (mapped >= 0) & (target_structure[rows] == 0)
            guide_ids[rows[kept]] = mapped[kept, None]
            weights[rows[kept]] = (1.0, 0.0, 0.0)
        guide_ids[selected] = selected_slots[selected, None]
        weights[selected] = (1.0, 0.0, 0.0)

    src0, src1, alpha = _resample_guides(source_offsets, source_stations, source_roots, source_cyclic, selected, k)
    sampled = sample_guide_local_from_curves_points(source, src0, src1, alpha)
    selected_structure = source_structure[selected]
    selected_ties = source_ties[selected]
    selected_locks = source_locks[selected].astype(np.int32)
    selected_coherent = source_coherent[selected].astype(np.int32)
    gather = _structure_gather(source, source_offsets, source_stations, source_roots, source_cyclic, supports, k)
    guide_local = _fit_spines(sampled, source, gather, selected_structure, selected_ties, k, root_pin_points, spine_smoothing)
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
                  ref_roots, g0, g1, g2, w0, w1, w2, selected_ties, selected_structure, selected_coherent):
        digest.update(array)
    if gather is not None:
        for array in (gather.knot, gather.i0, gather.i1, gather.alpha, gather.weights):
            digest.update(array)
    return HairGuideBinding(m, k, n, len(points), selected, src0, src1, alpha, guide_local, guide_world,
                            segs, ref_roots, g0, g1, g2, w0, w1, w2, offsets, f"{k}:{digest.hexdigest()}",
                            stations.copy(), bind_u is not None, spine_smoothing, root_pin_points,
                            uses_external_source=donors is not None,
                            guide_tie_groups=selected_ties, guide_lock_ids=selected_locks,
                            guide_coherent_groups=selected_coherent,
                            guide_structure_ids=selected_structure,
                            structure_gather=gather)



def hair_cohesion_links(binding: HairGuideBinding):
    """Build a bounded graph of neighboring tail/plait layers in the final world rest pose."""
    ties = binding.guide_tie_groups
    coherent = binding.guide_coherent_groups
    groups = np.zeros(binding.num_guides, dtype=np.int32)
    if ties is not None:
        groups = ties.astype(np.int32, copy=True)
    if coherent is not None and np.any(coherent > 0):
        offset = int(groups.max(initial=0)) + 1
        groups = np.where((groups == 0) & (coherent > 0), coherent + offset, groups)
    if binding.guide_structure_ids is not None:
        groups = np.where(binding.guide_structure_ids > 0, 0, groups)
    if not np.any(groups > 0):
        return None
    tie_max = int(ties.max(initial=0)) if ties is not None else 0
    k = binding.guide_points
    spines = binding.guide_rest_world.reshape(-1, k, 3)
    all_pairs, all_compliance, all_slack = [], [], []
    # Leave the collar's hard pin and the last knot completely out of the cross-guide graph.
    knots = np.arange(1, k - 1)
    knots = knots[knots <= .86 * (k - 1)]
    for group in np.unique(groups[groups > 0]):
        is_tie = int(group) <= tie_max
        slots = np.flatnonzero(groups == group)
        link_start = len(all_pairs)
        points = spines[slots]
        edges = np.linalg.norm(np.diff(points, axis=1), axis=-1)
        arc = np.column_stack((np.zeros(len(slots)), np.cumsum(edges, axis=1)))
        length = arc[:, -1]
        scale = float(np.median(length))
        if len(slots) < 2 or scale <= 1e-8:
            if is_tie:
                raise ValueError(f"Hair tie group {group} requires at least two nonzero-length guides.")
            continue
        index = (slots[:, None] * k + knots).ravel()
        x = points[:, knots].reshape(-1, 3)
        tangents = (points[:, knots + 1] - points[:, knots - 1]).reshape(-1, 3)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
        phase = (arc[:, knots] / np.maximum(length[:, None], 1e-8)).ravel()
        travel = arc[:, knots].ravel()
        owner = np.repeat(slots, len(knots))
        # Match nearby physical sections even when strands have different lengths.
        # Reject near crossings between different turns of a drill or braid.
        candidate_pairs, candidate_costs = [], []
        for start in range(0, len(index), 64):
            rows = np.arange(start, min(start + 64, len(index)))
            delta = x[rows, None] - x[None]
            d2 = np.einsum('ijk,ijk->ij', delta, delta)
            axial = np.einsum('ijk,ik->ij', delta, tangents[rows])
            arc_gap = travel[rows, None] - travel
            proximity = scale * ((.10 + .08 * phase[rows, None]) if is_tie else (.22 + .10 * phase[rows, None]))
            min_cos = .40 if is_tie else .15
            allowed = ((owner[rows, None] != owner) & (d2 < proximity**2) &
                       (np.abs(arc_gap) < .22 * scale) & (tangents[rows] @ tangents.T > min_cos))
            cost = np.where(allowed, d2 + .45 * arc_gap**2 + 2.0 * axial**2, np.inf)
            near = np.argsort(cost, axis=1, kind='stable')[:, :4]
            li = np.broadcast_to(rows[:, None], near.shape)
            cost = cost[np.arange(len(rows))[:, None], near]
            valid = np.isfinite(cost)
            candidate_pairs.extend(zip(li[valid], near[valid], strict=True))
            candidate_costs.extend(cost[valid])
        degree = np.zeros(len(index), dtype=np.uint8)
        used = set()
        for row in np.argsort(candidate_costs, kind='stable'):
            a, b = sorted(candidate_pairs[row])
            if degree[a] >= 4 or degree[b] >= 4 or (a, b) in used:
                continue
            used.add((a, b))
            degree[a] += 1
            degree[b] += 1
            s = float(max(phase[a], phase[b]))
            taper = np.clip((s - .22) / .64, 0.0, 1.0)
            all_pairs.append((index[a], index[b]))
            if is_tie:
                all_compliance.append(1.0e-4 + 4.0e-3 * taper**3)
                all_slack.append(scale * (.004 + .030 * taper**2))
            else:
                all_compliance.append(6.0e-5 + 4.0e-4 * taper**2)
                all_slack.append(scale * (.002 + .008 * taper**2))
        if len(all_pairs) == link_start and is_tie:
            raise ValueError(f"Hair tie group {group} has no neighboring guide knots for cohesion.")
    if not all_pairs:
        return None
    return np.asarray(all_pairs, dtype=np.uint32), np.asarray(all_compliance), np.asarray(all_slack)


def _rot_between_single_f64(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-8 or n1 < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = v0 / n0
    b = v1 / n1
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        kx = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (kx @ kx)
    v = np.cross(a, b)
    kx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + kx + (kx @ kx) * (1.0 / (1.0 + c))


def _rot_between_batch_f32(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    n = v0.shape[0]
    r = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
    n0 = np.linalg.norm(v0, axis=1, keepdims=True)
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    valid = (n0[:, 0] > 1e-8) & (n1[:, 0] > 1e-8)
    if not np.any(valid):
        return r
    a = np.zeros_like(v0, dtype=np.float32)
    b = np.zeros_like(v1, dtype=np.float32)
    a[valid] = v0[valid] / n0[valid]
    b[valid] = v1[valid] / n1[valid]
    v = np.cross(a, b)
    c = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    ok = valid & (c > -0.9999)
    if np.any(ok):
        vo = v[ok]
        co = c[ok]
        kx = np.zeros(( vo.shape[0], 3, 3), dtype=np.float32)
        kx[:, 0, 1] = -vo[:, 2]; kx[:, 0, 2] = vo[:, 1]
        kx[:, 1, 0] = vo[:, 2];  kx[:, 1, 2] = -vo[:, 0]
        kx[:, 2, 0] = -vo[:, 1]; kx[:, 2, 1] = vo[:, 0]
        kx2 = np.einsum("nij,njk->nik", kx, kx)
        r[ok] = np.eye(3, dtype=np.float32)[None, :, :] + kx + kx2 * (1.0 / (1.0 + co))[:, None, None]
    anti = valid & (c <= -0.9999)
    if np.any(anti):
        aa = a[anti]
        ortho = np.where(np.abs(aa[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]], dtype=np.float32), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
        ax = np.cross(aa, ortho)
        ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-8)
        kx = np.zeros((ax.shape[0], 3, 3), dtype=np.float32)
        kx[:, 0, 1] = -ax[:, 2]; kx[:, 0, 2] = ax[:, 1]
        kx[:, 1, 0] = ax[:, 2];  kx[:, 1, 2] = -ax[:, 0]
        kx[:, 2, 0] = -ax[:, 1]; kx[:, 2, 1] = ax[:, 0]
        r[anti] = np.eye(3, dtype=np.float32)[None, :, :] + 2.0 * np.einsum("nij,njk->nik", kx, kx)
    return r


def _polar_so3_3x3(m33: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m33.astype(np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u = u.copy()
        u[:, 2] *= -1.0
        r = u @ vt
    return r.astype(np.float32)


@dataclass(frozen=True, slots=True)
class _BundlePass:
    mem_idx: np.ndarray
    mem_b: np.ndarray
    inv_counts: np.ndarray
    coh_bk: np.ndarray


class HairBundleStabilizer:
    """Vectorized rest-exact parallel-transport bundle cohesion + authored-curvature cone & inextensibility projector."""

    __slots__ = (
        "num_guides",
        "guide_points",
        "hard_mask",
        "free_guide_mask",
        "rest_seg_lens",
        "rest_bend_r_local",
        "max_cos_bend",
        "max_sin_bend",
        "passes",
    )

    def __init__(
        self,
        num_guides: int,
        guide_points: int,
        hard_mask: np.ndarray,
        free_guide_mask: np.ndarray,
        rest_seg_lens: np.ndarray,
        rest_bend_r_local: np.ndarray,
        max_cos_bend: np.ndarray,
        max_sin_bend: np.ndarray,
        passes: list[_BundlePass],
    ) -> None:
        self.num_guides = num_guides
        self.guide_points = guide_points
        self.hard_mask = hard_mask
        self.free_guide_mask = free_guide_mask
        self.rest_seg_lens = rest_seg_lens
        self.rest_bend_r_local = rest_bend_r_local
        self.max_cos_bend = max_cos_bend
        self.max_sin_bend = max_sin_bend
        self.passes = passes

    @staticmethod
    def _pack_disjoint_pass(bundles: list[tuple[np.ndarray, np.ndarray, int]], k: int) -> Optional[_BundlePass]:
        if not bundles:
            return None
        b_count = len(bundles)
        mem_chunks = []
        b_chunks = []
        counts = np.empty(b_count, dtype=np.float32)
        coh_bk = np.zeros((b_count, k), dtype=np.float32)
        for bi, (idx, coh, sk) in enumerate(bundles):
            mem_chunks.append(idx)
            b_chunks.append(np.full(idx.size, bi, dtype=np.int32))
            counts[bi] = float(idx.size)
            coh_bk[bi, sk:] = coh[sk:].astype(np.float32)
        return _BundlePass(
            mem_idx=np.concatenate(mem_chunks),
            mem_b=np.concatenate(b_chunks),
            inv_counts=(1.0 / np.maximum(counts, 1.0)).astype(np.float32),
            coh_bk=coh_bk,
        )

    @classmethod
    def from_binding(
        cls,
        binding: HairGuideBinding,
        base_local_pos: np.ndarray,
        pin_weights: np.ndarray,
    ) -> Optional["HairBundleStabilizer"]:
        m = int(binding.num_guides)
        k = int(binding.guide_points)
        if m < 2 or k < 3 or base_local_pos.shape != (m * k, 3) or pin_weights.shape != (m * k,):
            return None
        local_gk3 = np.asarray(base_local_pos, dtype=np.float32).reshape(m, k, 3)
        pin_gk = np.asarray(pin_weights, dtype=np.float32).reshape(m, k)
        hard_mask = pin_gk >= 0.995
        free_guide_mask = ~np.all(hard_mask, axis=1)
        if not np.any(free_guide_mask):
            return None

        first_free_k = np.full(m, k, dtype=np.int32)
        for g in np.flatnonzero(free_guide_mask):
            unpinned = np.flatnonzero(~hard_mask[g])
            if unpinned.size:
                first_free_k[g] = max(1, int(unpinned[0]))

        segs = local_gk3[:, 1:] - local_gk3[:, :-1]
        rest_seg_lens = np.maximum(np.linalg.norm(segs, axis=2), 1e-6).astype(np.float32)
        rest_dirs = segs / rest_seg_lens[:, :, None]
        rest_bend_r_local = np.empty((m, k - 2, 3, 3), dtype=np.float32)
        for kb in range(k - 2):
            rest_bend_r_local[:, kb] = _rot_between_batch_f32(rest_dirs[:, kb], rest_dirs[:, kb + 1])

        ties = binding.guide_tie_groups if binding.guide_tie_groups is not None else np.zeros(m, dtype=np.int32)
        coherent = binding.guide_coherent_groups if binding.guide_coherent_groups is not None else np.zeros(m, dtype=np.int32)
        locks = binding.guide_lock_ids if binding.guide_lock_ids is not None else np.zeros(m, dtype=np.int32)

        deg_lim = np.where(coherent > 0, 15.5, 18.5).astype(np.float32)
        rad_lim = np.deg2rad(deg_lim)
        max_cos_bend = np.cos(rad_lim).astype(np.float32)
        max_sin_bend = np.sin(rad_lim).astype(np.float32)

        arc_len = rest_seg_lens.sum(axis=1)
        chord_len = np.linalg.norm(local_gk3[:, -1] - local_gk3[:, 0], axis=1)
        passes: list[_BundlePass] = []

        # Pass 1: Woven plaits / braids (coherent_groups > 0).
        plait_bundles: list[tuple[np.ndarray, np.ndarray, int]] = []
        plait_coh = np.linspace(0.92, 0.82, k, dtype=np.float32)
        for cg in np.unique(coherent[(coherent > 0) & free_guide_mask]):
            b_idx = np.flatnonzero((coherent == cg) & free_guide_mask).astype(np.int32)
            if b_idx.size >= 2:
                sk = max(1, int(np.min(first_free_k[b_idx])))
                plait_bundles.append((b_idx, plait_coh, sk))
        if p1 := cls._pack_disjoint_pass(plait_bundles, k):
            passes.append(p1)

        # Pass 2: Tied tails / spiral drills macro envelope.
        tail_bundles: list[tuple[np.ndarray, np.ndarray, int]] = []
        for tg in np.unique(ties[(ties > 0) & (coherent == 0) & free_guide_mask]):
            t_idx = np.flatnonzero((ties == tg) & (coherent == 0) & free_guide_mask).astype(np.int32)
            if t_idx.size >= 3:
                curliness = float(np.median(1.0 - chord_len[t_idx] / np.maximum(arc_len[t_idx], 1e-6)))
                if curliness > 0.14:
                    tail_coh = np.linspace(0.88, 0.76, k, dtype=np.float32)
                else:
                    tail_coh = np.linspace(0.66, 0.40, k, dtype=np.float32)
                sk = max(1, int(np.min(first_free_k[t_idx])))
                tail_bundles.append((t_idx, tail_coh, sk))
        if p2 := cls._pack_disjoint_pass(tail_bundles, k):
            passes.append(p2)

        # Pass 3: Cohesive macro anime ribbons (~10-14 guides per ribbon, matched in root/mid/tip & log-length)
        #         so entire sculpted hair sheets stay sleek and unbroken instead of splitting into 2-guide wisps.
        eligible = free_guide_mask & (coherent == 0)
        ribbon_bundles: list[tuple[np.ndarray, np.ndarray, int]] = []
        ribbon_coh = np.linspace(0.84, 0.68, k, dtype=np.float32)
        if np.any(eligible):
            span = max(float(np.linalg.norm(np.ptp(local_gk3.reshape(-1, 3), axis=0))), 1e-4)
            mid_k = k // 2
            log_l = np.log(np.maximum(arc_len / span, 1e-4)).astype(np.float32)
            feat = np.column_stack((
                2.0 * local_gk3[:, 0] / span,
                1.5 * local_gk3[:, mid_k] / span,
                1.0 * local_gk3[:, -1] / span,
                1.8 * log_l,
            )).astype(np.float32)

            for tg in np.unique(ties[eligible]):
                part_idx = np.flatnonzero(eligible & (ties == tg)).astype(np.int32)
                if part_idx.size < 2:
                    continue
                target_n_ribbons = max(1, min(part_idx.size // 2, round(part_idx.size / 11.0)))
                if target_n_ribbons == 1:
                    sk = max(1, int(np.min(first_free_k[part_idx])))
                    ribbon_bundles.append((part_idx, ribbon_coh, sk))
                    continue
                pf = feat[part_idx]
                seeds = _farthest(pf, target_n_ribbons, np.zeros(part_idx.size, dtype=bool))
                seed_f = pf[seeds]
                d2 = np.sum((pf[:, None, :] - seed_f[None, :, :]) ** 2, axis=2)
                assign = d2.argmin(axis=1)
                for ri in range(target_n_ribbons):
                    members = part_idx[assign == ri]
                    if members.size >= 2:
                        # Exclude isolated ahoge outliers whose feature distance from cluster median is huge.
                        med_f = np.median(feat[members], axis=0)
                        keep = np.sum((feat[members] - med_f) ** 2, axis=1) < 0.85
                        members = members[keep]
                        if members.size >= 2:
                            sk = max(1, int(np.min(first_free_k[members])))
                            ribbon_bundles.append((members, ribbon_coh, sk))
        if p3 := cls._pack_disjoint_pass(ribbon_bundles, k):
            passes.append(p3)

        return cls(
            num_guides=m,
            guide_points=k,
            hard_mask=hard_mask,
            free_guide_mask=free_guide_mask,
            rest_seg_lens=rest_seg_lens,
            rest_bend_r_local=rest_bend_r_local,
            max_cos_bend=max_cos_bend,
            max_sin_bend=max_sin_bend,
            passes=passes,
        )

    def stabilize(
        self,
        sim_world_flat: np.ndarray,
        rigid_world_flat: np.ndarray,
        groom_matrix_world: np.ndarray,
    ) -> np.ndarray:
        m, k = self.num_guides, self.guide_points
        sim_cur = np.array(sim_world_flat, dtype=np.float32, copy=True).reshape(m, k, 3)
        rigid_f = np.asarray(rigid_world_flat, dtype=np.float32).reshape(m, k, 3)

        # 1. Vectorized parallel-transport bundle cross-section cohesion (~0.8 ms/frame across all bundles).
        for bp in self.passes:
            b_cnt = bp.inv_counts.shape[0]
            sub = sim_cur[bp.mem_idx]
            rest_sub = rigid_f[bp.mem_idx]
            cur_c = np.zeros((b_cnt, k, 3), dtype=np.float32)
            rest_c = np.zeros((b_cnt, k, 3), dtype=np.float32)
            np.add.at(cur_c, bp.mem_b, sub)
            np.add.at(rest_c, bp.mem_b, rest_sub)
            cur_c *= bp.inv_counts[:, None, None]
            rest_c *= bp.inv_counts[:, None, None]
            rest_off = rest_sub - rest_c[bp.mem_b]
            r_mat = np.broadcast_to(np.eye(3, dtype=np.float32), (b_cnt, 3, 3)).copy()
            for ki in range(1, k):
                t_rest = np.einsum("bij,bj->bi", r_mat, rest_c[:, ki] - rest_c[:, ki - 1])
                t_cur = cur_c[:, ki] - cur_c[:, ki - 1]
                d_r = _rot_between_batch_f32(t_rest, t_cur)
                r_mat = np.einsum("bij,bjk->bik", d_r, r_mat)
                w = bp.coh_bk[bp.mem_b, ki]
                if np.any(w > 0.0):
                    rot_off = np.einsum("nij,nj->ni", r_mat[bp.mem_b], rest_off[:, ki])
                    target_k = cur_c[bp.mem_b, ki] + rot_off
                    sub[:, ki] = (1.0 - w[:, None]) * sub[:, ki] + w[:, None] * target_k
            sim_cur[bp.mem_idx] = sub

        sim_cur[self.hard_mask] = rigid_f[self.hard_mask]

        # 2. Authored-curvature-preserving bend cone limiter + strict inextensibility ([0.985, 1.020]).
        r_head = _polar_so3_3x3(np.asarray(groom_matrix_world, dtype=np.float32)[:3, :3])
        for k_seg in range(1, k):
            free_k = ~self.hard_mask[:, k_seg]
            if not np.any(free_k):
                continue
            fi = np.flatnonzero(free_k)
            dv = sim_cur[fi, k_seg] - sim_cur[fi, k_seg - 1]
            dn = np.maximum(np.linalg.norm(dv, axis=1), 1e-8)
            dir_cur = dv / dn[:, None]
            if k_seg >= 2:
                prev_dv = sim_cur[fi, k_seg - 1] - sim_cur[fi, k_seg - 2]
                prev_dir = prev_dv / np.maximum(np.linalg.norm(prev_dv, axis=1, keepdims=True), 1e-8)
                prev_local = prev_dir @ r_head
                exp_local = np.einsum("nij,nj->ni", self.rest_bend_r_local[fi, k_seg - 2], prev_local)
                exp_dir = exp_local @ r_head.T
                exp_dir /= np.maximum(np.linalg.norm(exp_dir, axis=1, keepdims=True), 1e-8)
                cos_d = np.sum(dir_cur * exp_dir, axis=1)
                cos_lim = self.max_cos_bend[fi]
                too_bent = cos_d < cos_lim
                if np.any(too_bent):
                    tb_cur = dir_cur[too_bent]
                    tb_exp = exp_dir[too_bent]
                    c_lim = cos_lim[too_bent, None]
                    s_lim = self.max_sin_bend[fi][too_bent, None]
                    perp = tb_cur - np.sum(tb_cur * tb_exp, axis=1, keepdims=True) * tb_exp
                    pn = np.linalg.norm(perp, axis=1, keepdims=True)
                    clamped = c_lim * tb_exp + s_lim * (perp / np.maximum(pn, 1e-8))
                    clamped = np.where(pn < 1e-6, tb_exp, clamped)
                    clamped /= np.maximum(np.linalg.norm(clamped, axis=1, keepdims=True), 1e-8)
                    dir_cur[too_bent] = clamped
            rest_l = self.rest_seg_lens[fi, k_seg - 1]
            target_len = np.clip(dn, 0.985 * rest_l, 1.020 * rest_l)
            sim_cur[fi, k_seg] = sim_cur[fi, k_seg - 1] + dir_cur * target_len[:, None]

        # 3. Soft outlier-splash guard (prevents isolated high-leverage tip spikes).
        if np.count_nonzero(self.free_guide_mask) >= 8:
            fg = np.flatnonzero(self.free_guide_mask)
            tip_disp = sim_cur[fg, -1] - rigid_f[fg, -1]
            tip_norm = np.linalg.norm(tip_disp, axis=1)
            p95 = float(np.percentile(tip_norm, 95.0))
            cap = max(0.055, 1.18 * p95)
            over = fg[tip_norm > cap]
            if over.size > 0:
                ov_disp = sim_cur[over] - rigid_f[over]
                ov_tip = np.maximum(np.linalg.norm(ov_disp[:, -1], axis=1, keepdims=True), 1e-8)
                sim_cur[over] = rigid_f[over] + ov_disp * (cap / ov_tip)[:, :, None]

        sim_cur[self.hard_mask] = rigid_f[self.hard_mask]
        return np.ascontiguousarray(sim_cur.reshape(m * k, 3), dtype=np.float32)
