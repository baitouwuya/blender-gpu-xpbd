# SPDX-License-Identifier: GPL-2.0-or-later
"""
Collider Topology Diagnostics & GPU-Assisted Streaming Stability Self-Check
for GPU XPBD Garment Solver (Blender 5.3+).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from ..i18n import tr_iface
except Exception:  # pragma: no cover
    def tr_iface(msgid: str, _ctx: str = "*") -> str:
        return msgid


@dataclass(frozen=True)
class ColliderTopologyReport:
    has_collider: bool
    has_warning: bool
    open_edges: int
    nonmanifold_edges: int
    max_edge_mm: float
    cloth_avg_edge_mm: float
    welded_verts: int
    raw_verts: int
    num_tris: int
    summary: str


@dataclass(frozen=True)
class BakeStabilityReport:
    passed: bool
    max_edge_ratio: float
    max_edge_frame: int
    jitter_verts: int
    total_verts: int
    max_jitter_mm: float
    summary: str
    local_jitter_verts: int = 0
    max_local_jitter_mm: float = 0.0


def analyze_collider_topology(
    collider_verts: Optional[np.ndarray],
    collider_tris: Optional[np.ndarray],
    cloth_avg_edge: float = 0.015,
) -> ColliderTopologyReport:
    """Inspect collider triangle mesh quality (open holes, non-manifold edges, coarse triangles)."""
    if (
        collider_verts is None
        or collider_tris is None
        or collider_verts.size == 0
        or collider_tris.size == 0
    ):
        return ColliderTopologyReport(
            has_collider=False,
            has_warning=False,
            open_edges=0,
            nonmanifold_edges=0,
            max_edge_mm=0.0,
            cloth_avg_edge_mm=float(cloth_avg_edge) * 1000.0,
            welded_verts=0,
            raw_verts=0,
            num_tris=0,
            summary=tr_iface("No active body collider"),
        )

    verts = np.asarray(collider_verts, dtype=np.float32).reshape((-1, 3))
    tris = np.asarray(collider_tris, dtype=np.int64).reshape((-1, 3))
    num_verts = int(verts.shape[0])
    num_tris = int(tris.shape[0])

    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])
    valid_e = all_edges[:, 0] != all_edges[:, 1]
    all_edges = all_edges[valid_e]

    if all_edges.shape[0] == 0:
        open_e = 0
        nonman_e = 0
        max_e = 0.0
    else:
        edge_keys = all_edges[:, 0] * (num_verts + 1) + all_edges[:, 1]
        _, first_idx, counts = np.unique(edge_keys, return_index=True, return_counts=True)
        open_e = int(np.count_nonzero(counts == 1))
        nonman_e = int(np.count_nonzero(counts > 2))
        uniq_edges = all_edges[first_idx]
        elens = np.linalg.norm(verts[uniq_edges[:, 0]] - verts[uniq_edges[:, 1]], axis=1)
        max_e = float(np.max(elens)) if elens.size > 0 else 0.0

    cloth_e = max(1e-5, float(cloth_avg_edge))
    coarse_ratio = max_e / cloth_e
    is_coarse = coarse_ratio > 8.0

    notes: list[str] = []
    if open_e > 0:
        notes.append(tr_iface("{n} open rim edges (rim-safe mode)").format(n=open_e))
    if nonman_e > 0:
        notes.append(tr_iface("{n} non-manifold/flipped edges").format(n=nonman_e))
    if is_coarse:
        notes.append(
            tr_iface("coarse tris (max {max_mm:.0f}mm vs {cloth_mm:.0f}mm cloth)").format(
                max_mm=max_e * 1000.0,
                cloth_mm=cloth_e * 1000.0,
            )
        )

    has_warn = bool(notes)
    if has_warn:
        summary = tr_iface("Collider Warning: {notes}").format(notes="; ".join(notes))
    else:
        summary = tr_iface("Collider OK: Watertight manifold ({verts:,} verts, {tris:,} tris)").format(
            verts=num_verts,
            tris=num_tris,
        )

    return ColliderTopologyReport(
        has_collider=True,
        has_warning=has_warn,
        open_edges=open_e,
        nonmanifold_edges=nonman_e,
        max_edge_mm=max_e * 1000.0,
        cloth_avg_edge_mm=cloth_e * 1000.0,
        welded_verts=num_verts,
        raw_verts=num_verts,
        num_tris=num_tris,
        summary=summary,
    )


def extract_unique_cloth_edges(
    rest_positions: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return unique undirected edge index pairs (E, 2) and non-zero rest lengths (E,)."""
    tris = np.asarray(triangles, dtype=np.int64)
    if tris.size == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])

    keys = (all_edges[:, 0] << 32) | all_edges[:, 1]
    uniq_keys = np.unique(keys)
    u = (uniq_keys >> 32).astype(np.int32)
    v = (uniq_keys & 0xFFFFFFFF).astype(np.int32)

    diff = rest_positions[u] - rest_positions[v]
    lengths = np.linalg.norm(diff, axis=1).astype(np.float32)
    valid = lengths > 1e-6
    edges = np.stack([u[valid], v[valid]], axis=1)
    return edges, lengths[valid]


class _ReversalTracker:
    """Count sustained/repeated reversals in one coordinate frame."""

    def __init__(self, n: int, movable: Optional[np.ndarray] = None) -> None:
        self.movable = movable
        self.prev_pos: Optional[np.ndarray] = None
        self.prev_dx: Optional[np.ndarray] = None
        self.prev_len: Optional[np.ndarray] = None
        self.rev_streak = np.zeros(n, dtype=np.int32)
        self.sig_streak = np.zeros(n, dtype=np.int32)
        self.rev_counts = np.zeros(n, dtype=np.int32)
        self.jitter_mask = np.zeros(n, dtype=bool)
        self.max_osc_m = 0.0

    def reset_history(self) -> None:
        self.prev_pos = self.prev_dx = self.prev_len = None
        self.rev_streak.fill(0)
        self.sig_streak.fill(0)

    def update(self, pos: np.ndarray, threshold_m: float) -> None:
        if self.prev_pos is not None:
            dx = pos - self.prev_pos
            dlen = np.einsum("ij,ij->i", dx, dx)
            np.sqrt(dlen, out=dlen)
            if self.prev_dx is not None and self.prev_len is not None:
                dot = np.einsum("ij,ij->i", self.prev_dx, dx)
                denom = self.prev_len * dlen
                is_rev = (denom > 1e-10) & (dot < -0.35 * denom)
                if self.movable is not None:
                    is_rev &= self.movable
                osc_amp = np.minimum(self.prev_len, dlen)
                self.rev_streak += 1
                self.rev_streak *= is_rev
                peak = np.max(osc_amp, where=self.rev_streak >= 3, initial=0.0)
                self.max_osc_m = max(self.max_osc_m, float(peak))

                sig_rev = is_rev & (osc_amp > threshold_m)
                self.sig_streak += 1
                self.sig_streak *= sig_rev
                self.rev_counts += sig_rev
                self.jitter_mask |= (self.sig_streak >= 3) | (self.rev_counts >= 5)

            self.prev_dx, self.prev_len = dx, dlen
        if self.prev_pos is None:
            self.prev_pos = pos.copy(order="K")
        else:
            np.copyto(self.prev_pos, pos)


class _RigidPinFrame:
    """Least-squares proper rotation from current hard pins back to their rest frame."""

    def __init__(self, rest: np.ndarray, indices: np.ndarray) -> None:
        self.indices = indices
        ref = rest[indices].astype(np.float64)
        self.ref = ref - ref.mean(axis=0)

    @staticmethod
    def _has_plane(s: np.ndarray) -> bool:
        # Coplanar pins are enough; a coincident or nearly collinear set is not.
        return bool(s[1] > max(1e-14, 1e-8 * s[0]))

    @classmethod
    def from_weights(cls, rest: np.ndarray, weights: np.ndarray) -> Optional[_RigidPinFrame]:
        indices = np.flatnonzero(weights >= 0.999)  # Match the native hard-pin cutoff.
        if indices.size < 3 or indices.size == len(rest):
            return None
        frame = cls(rest, indices)
        cov = frame.ref.T @ frame.ref
        if not np.isfinite(cov).all() or not cls._has_plane(np.linalg.svd(cov, compute_uv=False)):
            return None
        return frame

    def local_positions(self, pos: np.ndarray) -> Optional[np.ndarray]:
        pins = np.ascontiguousarray(np.take(pos, self.indices, axis=0, mode="clip").T)
        # The centered reference annihilates translation in the covariance;
        # centering the pin copy first would just take another pass over it.
        cov = pins @ self.ref
        if not np.isfinite(cov).all():
            return None
        u, s, vh = np.linalg.svd(cov)
        if not self._has_plane(s):
            return None
        rotation = u @ vh
        if np.linalg.det(rotation) < 0.0:
            u[:, -1] *= -1.0
            rotation = u @ vh
        center = pins.mean(axis=1, dtype=np.float64).astype(np.float32)
        # Keep each coordinate contiguous for both the projection and the streaming dot products.
        centered = pos.T.copy()
        centered -= center[:, None]
        return np.einsum("ij,iv->jv", rotation.astype(np.float32), centered).T


class StabilityMonitor:
    """
    Streaming stability analyzer run frame-by-frame during GPU cache baking.
    Accepts GPU-reduced max edge stretch ratio in O(1) to eliminate per-frame O(E) CPU overhead,
    while tracking persistent frame-to-frame reversal chatter in O(V). If hard pins are
    supplied, also track reversals relative to their best-fit rigid frame in O(P + V).
    """

    def __init__(
        self,
        rest_world_pos: np.ndarray,
        triangles: np.ndarray,
        start_frame: int = 1,
        stretch_warn_limit: float = 1.50,
        jitter_threshold_mm: float = 2.0,
        use_gpu_stretch: bool = False,
        *,
        pin_weights: Optional[np.ndarray] = None,
        is_hair_curves: bool = False,
    ) -> None:
        self.num_verts = int(rest_world_pos.shape[0])
        if use_gpu_stretch:
            self.edges = np.zeros((0, 2), dtype=np.int32)
            self.rest_lengths = np.zeros((0,), dtype=np.float32)
        else:
            self.edges, self.rest_lengths = extract_unique_cloth_edges(rest_world_pos, triangles)
        self.start_frame = int(start_frame)
        self.stretch_warn_limit = float(stretch_warn_limit)
        self.jitter_threshold_m = float(jitter_threshold_mm) * 1e-3

        self.max_edge_ratio: float = 1.0
        self.max_edge_frame: int = int(start_frame)

        self._world = _ReversalTracker(self.num_verts)
        self._jitter_mask = self._world.jitter_mask
        self._pin_frame = _RigidPinFrame.from_weights(rest_world_pos, pin_weights) if pin_weights is not None else None
        self._local: Optional[_ReversalTracker] = None
        if self._pin_frame is not None:
            movable = np.ones(self.num_verts, dtype=bool)
            movable[self._pin_frame.indices] = False
            self._local = _ReversalTracker(self.num_verts, movable)
        self._is_hair = is_hair_curves
        self._has_local_samples = False

    def update(
        self,
        frame: int,
        world_pos: np.ndarray,
        gpu_max_edge_ratio: Optional[float] = None,
    ) -> None:
        pos = np.asarray(world_pos, dtype=np.float32)

        # 1. Edge stretch ratio check (O(1) via GPU atomicMax when available)
        if gpu_max_edge_ratio is not None:
            frame_max_ratio = float(gpu_max_edge_ratio)
            if frame_max_ratio > self.max_edge_ratio:
                self.max_edge_ratio = frame_max_ratio
                self.max_edge_frame = int(frame)
        elif self.edges.shape[0] > 0:
            diff = pos[self.edges[:, 0]] - pos[self.edges[:, 1]]
            cur_len = np.linalg.norm(diff, axis=1)
            frame_max_ratio = float(np.max(cur_len / self.rest_lengths))
            if frame_max_ratio > self.max_edge_ratio:
                self.max_edge_ratio = frame_max_ratio
                self.max_edge_frame = int(frame)

        self._world.update(pos, self.jitter_threshold_m)
        if self._local is not None and self._pin_frame is not None:
            local_pos = self._pin_frame.local_positions(pos)
            if local_pos is None:
                self._local.reset_history()
            else:
                self._has_local_samples |= self._local.prev_dx is not None
                self._local.update(local_pos, self.jitter_threshold_m)

    def finalize(self) -> BakeStabilityReport:
        jitter_verts = int(np.sum(self._jitter_mask))
        max_jitter_mm = self._world.max_osc_m * 1000.0
        local_jitter_verts = int(np.count_nonzero(self._local.jitter_mask)) if self._local else 0
        max_local_jitter_mm = self._local.max_osc_m * 1000.0 if self._local else 0.0

        vert_limit = max(5, int(0.01 * self.num_verts))
        stretch_bad = self.max_edge_ratio > self.stretch_warn_limit
        # On attached hair, the root frame measures chatter without the head's motion.
        # Cloth retains its world-space warning policy (its pins may span multiple bones).
        local_primary = self._is_hair and self._has_local_samples
        jitter_bad = not local_primary and ((jitter_verts > vert_limit) or (max_jitter_mm > 10.0))
        local_bad = False
        local_summary = ""
        if self._has_local_samples and self._pin_frame is not None:
            free_count = self.num_verts - self._pin_frame.indices.size
            local_bad = local_primary and (
                local_jitter_verts > max(5, int(0.01 * free_count))
                or max_local_jitter_mm > max(10.0, self.jitter_threshold_m * 1000.0)
            )
            local_summary = tr_iface("pin-local jitter: {jv}/{tv} verts (max {jmm:.2f} mm)").format(
                jv=local_jitter_verts, tv=free_count, jmm=max_local_jitter_mm
            )
        passed = not (stretch_bad or jitter_bad or local_bad)

        if passed:
            summary = tr_iface(
                "Stability PASS: max stretch {ratio:.2f}x (F{frame}), jitter verts {jv}/{tv} (max {jmm:.2f} mm)"
            ).format(
                ratio=self.max_edge_ratio,
                frame=self.max_edge_frame,
                jv=jitter_verts,
                tv=self.num_verts,
                jmm=max_jitter_mm,
            )
        else:
            issues = []
            if stretch_bad:
                issues.append(
                    tr_iface("max edge stretch {ratio:.2f}x > {limit:.2f}x at F{frame}").format(
                        ratio=self.max_edge_ratio,
                        limit=self.stretch_warn_limit,
                        frame=self.max_edge_frame,
                    )
                )
            if jitter_bad:
                issues.append(
                    tr_iface("jittering verts {jv}/{tv} (max {jmm:.1f} mm)").format(
                        jv=jitter_verts,
                        tv=self.num_verts,
                        jmm=max_jitter_mm,
                    )
                )
            if local_bad:
                issues.append(local_summary)
            summary = tr_iface("Stability WARNING: {issues}").format(issues="; ".join(issues))
        if local_summary and not local_bad:
            summary += " | " + local_summary

        return BakeStabilityReport(
            passed=passed,
            max_edge_ratio=self.max_edge_ratio,
            max_edge_frame=self.max_edge_frame,
            jitter_verts=jitter_verts,
            total_verts=self.num_verts,
            max_jitter_mm=max_jitter_mm,
            summary=summary,
            local_jitter_verts=local_jitter_verts,
            max_local_jitter_mm=max_local_jitter_mm,
        )
