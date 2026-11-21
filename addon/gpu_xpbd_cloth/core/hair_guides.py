# SPDX-License-Identifier: GPL-2.0-or-later
"""Bind a fixed Curves topology to a smaller, uniformly sampled guide mesh."""

from dataclasses import dataclass
import hashlib
from typing import Optional

import numpy as np


DEFAULT_MAX_GUIDES = 1280
DEFAULT_GUIDE_POINTS = 12
LOCK_ATTRIBUTES = ("source_component", "source_fold", "clump_id", "lock_id")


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


def _stratified_counts(sizes: np.ndarray, budget: int) -> np.ndarray:
    if budget < sizes.size:
        counts = np.zeros_like(sizes)
        counts[np.argsort(-sizes, kind="stable")[:budget]] = 1
        return counts
    capacity = sizes - 1
    remaining = budget - sizes.size
    if not remaining:
        return np.ones_like(sizes)
    # Allocate proportionally by size, capping groups that run out of candidates.
    extra = np.zeros_like(sizes)
    active = np.flatnonzero(capacity)
    while remaining:
        shares = remaining * sizes[active] / sizes[active].sum()
        saturated = shares >= capacity[active]
        if np.any(saturated):
            full = active[saturated]
            extra[full] = capacity[full]
            remaining -= int(extra[full].sum())
            active = active[~saturated]
            continue
        whole = shares.astype(extra.dtype)
        extra[active] = whole
        remainder = remaining - int(whole.sum())
        extra[active[np.argsort(whole - shares, kind="stable")[:remainder]]] += 1
        break
    return 1 + extra


def _farthest(features: np.ndarray, count: int) -> np.ndarray:
    if count == features.shape[0]:
        return np.arange(count, dtype=np.int32)
    chosen = np.empty(count, dtype=np.int32)
    nearest = np.full(features.shape[0], np.inf, dtype=np.float32)
    diff = np.empty_like(features)
    distance = np.empty_like(nearest)
    # Start at a representative curve, then greedily cover the uncovered feature space.
    np.subtract(features, features.mean(axis=0), out=diff)
    i = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
    for j in range(count):
        chosen[j] = i
        np.subtract(features, features[i], out=diff)
        np.einsum("ij,ij->i", diff, diff, out=distance)
        np.minimum(nearest, distance, out=nearest)
        nearest[i] = -1.0
        i = int(np.argmax(nearest))
    return chosen


def _nearest_guides(features, departure, locks, selected, members, guide_groups):
    guide_count = selected.size
    guide_features = features[selected]
    guide_departure = departure[selected]
    norms = np.einsum("ij,ij->i", features, features)
    all_guides = np.arange(guide_count, dtype=np.int32)
    index = np.empty((features.shape[0], 3), dtype=np.int32)
    weights = np.zeros(index.shape, dtype=np.float32)
    k = min(guide_count, 3)
    bounds = np.r_[0, np.cumsum(np.bincount(locks))]

    for group, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        # Normalized geometrical distances are <= 1. A different lock costs 32,
        # so no search outside a lock is needed if it supplies all three slots.
        candidates = guide_groups[group]
        if candidates.size < k:
            candidates = all_guides
        other_lock = locks[selected[candidates]] != group
        candidates_f = np.ascontiguousarray(guide_features[candidates].T)
        candidates_d = np.ascontiguousarray(guide_departure[candidates].T)
        candidate_norms = norms[selected[candidates]]
        block = min(4096, max(1, 2_000_000 // candidates.size))
        for start in range(begin, end, block):
            ids = members[start:min(start + block, end)]
            d2 = features[ids] @ candidates_f
            d2 *= -2.0
            d2 += norms[ids, None]
            d2 += candidate_norms
            np.maximum(d2, 0.0, out=d2)
            # No assumed left/right object axis. Opposing departures are penalized even within a lock.
            d2 += 4.0 * ((departure[ids] @ candidates_d) < 0.0)
            d2 += 32.0 * other_lock
            rows = np.arange(ids.size)
            for j in range(k):
                closest = d2.argmin(axis=1)
                index[ids, j] = candidates[closest]
                weights[ids, j] = 1.0 / (d2[rows, closest] + 1e-10)
                d2[rows, closest] = np.inf
            index[ids, k:] = index[ids, :1]

    weights /= weights.sum(axis=1, keepdims=True)
    if k == 2:
        weights[:, 1] = 1.0 - weights[:, 0]
    elif k == 3:
        weights[:, 1] = np.minimum(weights[:, 1], 1.0 - weights[:, 0])
        weights[:, 2] = 1.0 - (weights[:, 0] + weights[:, 1])
    index[selected, 0] = all_guides
    weights[selected] = (1.0, 0.0, 0.0)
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


def build_hair_guide_binding(
    curves_local_pts: np.ndarray,
    curve_offsets: np.ndarray,
    matrix_world,
    max_guides: int = DEFAULT_MAX_GUIDES,
    guide_points: int = DEFAULT_GUIDE_POINTS,
    lock_ids: Optional[np.ndarray] = None,
) -> HairGuideBinding:
    """Build once per fixed curve/point order. All indices map to the evaluated groom."""
    points = np.asarray(curves_local_pts, dtype=np.float32)
    offsets = np.asarray(curve_offsets, dtype=np.int32)
    lengths = np.diff(offsets)
    n = lengths.size
    if points.ndim != 2 or points.shape[1] != 3 or not n or offsets[0] != 0 or offsets[-1] != len(points) or np.any(lengths < 1):
        raise ValueError("Invalid Curves point/offset table for hair guide binding.")
    k = int(guide_points)
    if max_guides < 1 or k < 4 or not np.any(lengths > 1):
        raise ValueError("Hair guide binding requires a segment, a positive guide budget, and at least four guide points.")

    lock_keys = np.zeros(n, dtype=np.int32) if lock_ids is None else np.asarray(lock_ids)
    _, locks, sizes = np.unique(lock_keys, axis=0, return_inverse=True, return_counts=True)
    m = min(int(max_guides), n)
    counts = _stratified_counts(sizes, m)
    members = np.argsort(locks, kind="stable")
    bounds = np.r_[0, np.cumsum(sizes)]

    roots = points[offsets[:-1]]
    mid = points[offsets[:-1] + (lengths - 1) // 2]
    tip = points[offsets[1:] - 1]
    features = np.hstack((roots, mid, tip))
    features -= features.mean(axis=0)
    features[:, :3] *= 2.0
    features /= max(float(np.linalg.norm(np.ptp(features, axis=0))), 1e-8)
    departure = points[offsets[:-1] + np.maximum(lengths > 1, (lengths - 1) // 4)] - roots
    departure /= np.maximum(np.linalg.norm(departure, axis=1, keepdims=True), 1e-8)

    selected = np.empty(m, dtype=np.int32)
    guide_groups = []
    g_off = 0
    for count, start, end in zip(counts, bounds[:-1], bounds[1:]):
        ids = members[start:end]
        guide_groups.append(np.arange(g_off, g_off + count, dtype=np.int32))
        if count:
            selected[g_off:g_off + count] = ids[_farthest(features[ids], count)]
            g_off += count
    guide_ids, weights = _nearest_guides(features, departure, locks, selected, members, guide_groups)

    # Integer quotient/remainder keeps every endpoint exact, including mixed-length curves.
    j = np.arange(k, dtype=np.int64)
    step, rem = np.divmod((lengths[selected, None] - 1) * j, k - 1)
    src0 = (offsets[selected, None] + step).astype(np.int32).ravel()
    src1 = np.minimum(offsets[selected, None] + step + 1, offsets[selected + 1, None] - 1).astype(np.int32).ravel()
    alpha = (rem.astype(np.float32) / (k - 1)).ravel()
    guide_local = sample_guide_local_from_curves_points(points, src0, src1, alpha)
    matrix = np.asarray(matrix_world, dtype=np.float32)
    guide_world = guide_local @ np.ascontiguousarray(matrix[:3, :3].T) + matrix[:3, 3]
    u = (np.arange(m, dtype=np.int32)[:, None] * k + np.arange(k - 1, dtype=np.int32)).ravel()
    segs = np.column_stack((u, u + 1, u + 1))
    ref_roots = _guide_root_references(guide_local, k)
    offsets = offsets.copy()
    g0, g1, g2 = np.ascontiguousarray(guide_ids.T * k)
    w0, w1, w2 = np.ascontiguousarray(weights.T)
    digest = hashlib.blake2b(digest_size=16)
    for array in (offsets, src0, src1, alpha, ref_roots, g0, g1, g2, w0, w1, w2):
        digest.update(array)
    return HairGuideBinding(m, k, n, len(points), selected, src0, src1, alpha, guide_local, guide_world,
                            segs, ref_roots, g0, g1, g2, w0, w1, w2, offsets, f"{k}:{digest.hexdigest()}")
