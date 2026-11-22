# SPDX-License-Identifier: GPL-2.0-or-later
"""Bind a fixed Curves topology to a fixed-width Schema-9 guide mesh."""

from dataclasses import dataclass
import hashlib
from typing import Optional

import numpy as np


DEFAULT_MAX_GUIDES = 1280
DEFAULT_GUIDE_POINTS = 12
MAX_PROXY_GUIDES = 32768  # Modifier and N-panel limit.
LOCK_ATTRIBUTES = (
    "source_component", "source_fold", "groom_group_id", "groom_id", "clump_id",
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
    # External-domain bindings cannot be played by the existing Rest Groom sampler.
    uses_external_source: bool = False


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


def _guide_root_references(guide_local: np.ndarray, k: int) -> np.ndarray:
    roots = guide_local[::k]
    tangent = guide_local[1::k] - roots
    tang2 = np.einsum("ij,ij->i", tangent, tangent)
    ref = np.arange(roots.shape[0], dtype=np.int32)
    block = min(512, max(1, 500_000 // roots.shape[0]))
    for start in range(0, roots.shape[0], block):
        end = min(start + block, roots.shape[0])
        delta = roots[None, :, :] - roots[start:end, None, :]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        along = np.einsum("ijk,ik->ij", delta, tangent[start:end])
        # Reject coincident roots and baselines less than ~1 degree off the tangent.
        usable = (d2 > 1e-14) & (along * along < 0.9996 * tang2[start:end, None] * d2)
        d2[~usable] = np.inf
        ref[start:end] = np.where(usable.any(axis=1), d2.argmin(axis=1), ref[start:end])
    # Self-reference is intentional: the root swing is observable, but twist isn't.
    return np.repeat(ref * k, k)


def _curve_arrays(points, offsets):
    points = np.asarray(points, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.int32)
    if (points.ndim != 2 or points.shape[1] != 3 or offsets.ndim != 1 or offsets.size < 2
            or offsets[0] != 0 or offsets[-1] != len(points) or np.any(np.diff(offsets) < 1)):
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


def _strand_features(points, offsets, arc):
    roots, tips = offsets[:-1], offsets[1:] - 1
    length = arc[tips]
    sample = _arc_gather(arc, roots[:, None], tips[:, None], length[:, None] * (0.25, 0.5, 0.75))
    q1, mid, q3 = sample_guide_local_from_curves_points(
        points, *(a.ravel() for a in sample),
    ).reshape(-1, 3, 3).transpose(1, 0, 2)
    root, tip = points[roots], points[tips]
    directions = np.concatenate((q1 - root, tip - q3), axis=1)
    d = directions.reshape(-1, 2, 3)
    d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), np.float32(1e-12))
    return np.hstack((root, mid, tip)), directions, length


def _resample_guides(metric_points, offsets, arc, chosen, k, root_pin_points):
    """Fit fixed slots near uniform physical arc, favoring authored bend vertices."""
    roots, tips = offsets[chosen], offsets[chosen + 1] - 1
    j = np.arange(k, dtype=np.int64)
    step, rem = np.divmod((tips - roots)[:, None] * j, k - 1)
    i0 = (roots[:, None] + step).astype(np.int32)
    i1 = np.minimum(i0 + 1, tips[:, None])
    alpha = rem.astype(np.float32) / (k - 1)
    # Keep the same last hard-pinned source position, not just the same count of pins.
    fixed = min(k - 1, max(1, int(root_pin_points)) - 1)
    start = arc[i0[:, fixed]] + (arc[i1[:, fixed]] - arc[i0[:, fixed]]) * alpha[:, fixed]
    free = k - fixed - 1
    if free > 1:
        stride = (arc[tips] - start) / free
        center = start[:, None] + stride[:, None] * np.arange(1, free)
        a, b, _ = _arc_gather(arc, roots[:, None], tips[:, None], center)
        old_a, old_b = arc[i0[:, fixed + 1:-1]], arc[i1[:, fixed + 1:-1]]
        index_phase = old_a + (old_b - old_a) * alpha[:, fixed + 1:-1]
        low, high = center - 0.33 * stride[:, None], center + 0.33 * stride[:, None]
        candidate = np.stack((center, np.clip(index_phase, low, high),
                              np.clip(arc[a], low, high), np.clip(arc[b], low, high)), axis=2)
        ca, cb, cw = _arc_gather(arc, roots[:, None, None], tips[:, None, None], candidate)
        pos = sample_guide_local_from_curves_points(
            metric_points, ca.ravel(), cb.ravel(), cw.ravel(),
        ).reshape(*candidate.shape, 3)
        p0 = sample_guide_local_from_curves_points(metric_points, i0[:, fixed], i1[:, fixed], alpha[:, fixed])
        # Minimize chord loss. Since endpoints are fixed, maximizing total chord length
        # is equivalent. Penalize phase drift because Schema 9 addresses logical
        # guide slots by target point index, not by the target's arc length.
        chord = np.linalg.norm(metric_points[tips] - p0, axis=1)
        curved = chord < (arc[tips] - start) * (1.0 - 1e-5)
        phase = (0.015 * np.abs(candidate - center[:, :, None])
                 + (0.10 * curved[:, None, None]) * (candidate - index_phase[:, :, None])**2
                 / np.maximum(stride[:, None, None], 1e-12))
        cost = phase[:, 0] - np.linalg.norm(pos[:, 0] - p0[:, None], axis=2)
        parents = []
        for slot in range(1, free - 1):
            length = np.linalg.norm(pos[:, slot, None, :] - pos[:, slot - 1, :, None, :], axis=3)
            paths = cost[:, :, None] - length
            parent = np.argmin(paths, axis=1)
            parents.append(parent)
            cost = phase[:, slot] + np.take_along_axis(paths, parent[:, None, :], axis=1)[:, 0, :]
        rows = np.arange(len(chosen))
        pick = np.argmin(cost - np.linalg.norm(metric_points[tips, None] - pos[:, -1], axis=2), axis=1)
        for slot in range(free - 2, -1, -1):
            col = fixed + slot + 1
            i0[:, col], i1[:, col], alpha[:, col] = ca[rows, slot, pick], cb[rows, slot, pick], cw[rows, slot, pick]
            if slot > 0:
                pick = parents[slot - 1][rows, pick]
    i0[:, 0] = i1[:, 0] = roots
    i0[:, -1] = i1[:, -1] = tips
    alpha[:, (0, -1)] = 0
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
) -> HairGuideBinding:
    """Plan fixed-width guide slots; gather indices address the chosen donor domain.

    The requested budget grows to cover every target lock, up to the proxy limit.
    External plans are for callers providing their own posed donor table to the carrier.
    An unverified producer index must not be relabeled as an external donor reference.
    """
    points, offsets = _curve_arrays(curves_local_pts, curve_offsets)
    n = len(offsets) - 1
    target_keys = _lock_columns(lock_ids, n)
    k = int(guide_points)
    if max_guides < 1 or not 4 <= k <= 64:
        raise ValueError("Hair guide binding requires a positive budget and 4 to 64 guide points.")
    if donors is None:
        source, source_offsets = points, offsets
        keys = target_keys
        authored = _authored_rows(guide_mask, n)
    else:
        if guide_mask is not None or guide_curve_index is not None:
            raise ValueError("In-groom guide masks/maps cannot address an external donor table.")
        source, source_offsets = _curve_arrays(donors.points, donors.offsets)
        source_keys = _lock_columns(donors.lock_ids, len(source_offsets) - 1)
        if target_keys.shape[1] != source_keys.shape[1]:
            raise ValueError("Target and external donor lock columns must match.")
        keys = np.concatenate((target_keys, source_keys), axis=0)
        authored = _authored_rows(donors.guide_mask, len(source_offsets) - 1)
    if not np.any(np.diff(source_offsets) > 1):
        raise ValueError("Hair guide binding requires a donor curve with a segment.")

    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    locks = inverse[:n]
    source_locks = locks if donors is None else inverse[n:]
    sizes = np.bincount(locks, minlength=len(unique))
    available = sizes if donors is None else np.bincount(source_locks, minlength=len(unique))
    required = np.flatnonzero(sizes)
    capacity = available[required]
    if np.any(capacity == 0):
        missing = unique[required[capacity == 0][0]].tolist()
        raise ValueError(f"No external hair guide donor for target lock {missing}.")
    if len(required) > MAX_PROXY_GUIDES:
        raise ValueError(f"{len(required)} hair locks exceed the {MAX_PROXY_GUIDES} guide limit.")
    m = min(max(int(max_guides), len(required)), int(capacity.sum()), MAX_PROXY_GUIDES)
    producer = None
    if guide_curve_index is not None:
        producer = _producer_rows(guide_curve_index, locks, authored)
        authored[producer[producer >= 0]] = True
    preferred = np.bincount(source_locks[authored], minlength=len(unique))[required]
    counts = np.ones_like(capacity)
    extra = np.maximum(preferred - counts, 0)
    _allocate_counts(counts, extra, preferred, min(m - len(required), int(extra.sum())))
    _allocate_counts(counts, capacity - counts, sizes[required], m - int(counts.sum()))

    matrix = np.asarray(matrix_world, dtype=np.float32)
    linear = np.ascontiguousarray(matrix[:3, :3].T)
    identity = np.array_equal(linear, np.eye(3, dtype=np.float32))
    metric_points = points if identity else points @ linear
    metric_source = metric_points if donors is None else (source if identity else source @ linear)
    arc = _arc_table(metric_points, offsets)
    source_arc = arc if donors is None else _arc_table(metric_source, source_offsets)
    geom, directions, length = _strand_features(metric_points, offsets, arc)
    sg, sd, sl = (geom, directions, length) if donors is None else _strand_features(metric_source, source_offsets, source_arc)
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
    source_members = members if donors is None else np.argsort(source_locks, kind="stable")
    bounds = np.r_[0, np.cumsum(sizes)]
    source_bounds = bounds if donors is None else np.r_[0, np.cumsum(available)]
    slots = np.r_[0, np.cumsum(counts)]
    selected = np.empty(m, dtype=np.int32)
    groups = []
    for group, start, end in zip(required, slots[:-1], slots[1:]):
        ids = source_members[source_bounds[group]:source_bounds[group + 1]]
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

    src0, src1, alpha = _resample_guides(metric_source, source_offsets, source_arc, selected, k, root_pin_points)
    guide_local = sample_guide_local_from_curves_points(source, src0, src1, alpha)
    guide_world = guide_local @ linear + matrix[:3, 3]
    u = (np.arange(m, dtype=np.int32)[:, None] * k + np.arange(k - 1, dtype=np.int32)).ravel()
    segs = np.column_stack((u, u + 1, u + 1))
    ref_roots = _guide_root_references(guide_local, k)
    offsets = offsets.copy()
    g0, g1, g2 = np.ascontiguousarray(guide_ids.T * k)
    w0, w1, w2 = np.ascontiguousarray(weights.T)
    digest = hashlib.blake2b(digest_size=16)
    for array in (offsets, source_offsets, src0, src1, alpha, ref_roots, g0, g1, g2, w0, w1, w2):
        digest.update(array)
    return HairGuideBinding(m, k, n, len(points), selected, src0, src1, alpha, guide_local, guide_world,
                            segs, ref_roots, g0, g1, g2, w0, w1, w2, offsets, f"{k}:{digest.hexdigest()}",
                            uses_external_source=donors is not None)
