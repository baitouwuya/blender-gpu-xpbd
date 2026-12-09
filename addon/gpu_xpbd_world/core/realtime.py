# SPDX-License-Identifier: GPL-2.0-or-later
"""
Real-Time Viewport Acceleration Utilities:
  1. `AdaptiveStepController`: Hysteresis-stabilized frame-rate budget controller that preserves
     `CUgraphExec` / `VkCommandBuffer` reuse without per-frame thrashing.
  2. `ClothGrabSession`: Vectorized 3D raycast & compliant XPBD soft-pin brush for interactive
     cloth grabbing and fold sculpting in `Live GPU Drape` mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class AdaptiveStepController:
    """
    Discrete 4-tier hysteresis controller for interactive viewport simulation.
    Prevents per-frame substep oscillation so CUDA Graphs and Vulkan CommandBuffers stay hot.
    """

    tier: int = 0
    ema_ms: float = 0.0
    cooldown: int = 0

    def reset(self) -> None:
        self.tier = 0
        self.ema_ms = 0.0
        self.cooldown = 0

    def record_frame_ms(self, frame_ms: float, enabled: bool, target_fps: int) -> None:
        if not enabled or frame_ms <= 0.0:
            if not enabled and self.tier != 0:
                self.reset()
            return

        if self.ema_ms <= 0.0:
            self.ema_ms = float(frame_ms)
        else:
            self.ema_ms = 0.65 * self.ema_ms + 0.35 * float(frame_ms)

        if self.cooldown > 0:
            self.cooldown -= 1
            return

        budget_ms = 1000.0 / max(10.0, float(target_fps))
        if self.ema_ms > budget_ms * 1.12 and self.tier < 3:
            self.tier += 1
            self.cooldown = 6
        elif self.ema_ms < budget_ms * 0.48 and self.tier > 0:
            self.tier -= 1
            self.cooldown = 14

    def resolve(
        self,
        base_substeps: int,
        base_iters: int,
        base_sc_stride: int,
        enabled: bool,
    ) -> Tuple[int, int, int]:
        s0 = max(1, int(base_substeps))
        i0 = max(1, int(base_iters))
        sc0 = max(1, int(base_sc_stride))
        if not enabled or self.tier <= 0:
            if not enabled:
                self.tier = 0
            return s0, i0, sc0

        if self.tier == 1:
            s = max(min(s0, 4), (s0 * 3) // 4)
            it = i0
            sc = sc0
        elif self.tier == 2:
            s = max(min(s0, 3), s0 // 2)
            it = max(1, i0 - 1)
            sc = max(sc0, 2)
        else:
            s = max(min(s0, 2), s0 // 4)
            it = 1
            sc = max(sc0, 2)
        return max(1, s), max(1, it), max(1, sc)


@dataclass
class ClothGrabSession:
    """Interactive 3D ray-picked soft-pin grab brush over simulated world-space cloth vertices."""

    active: bool = False
    hit_depth: float = 0.0
    hit_center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    grab_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    grab_offsets: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    grab_weights: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    def begin_pick(
        self,
        sim_world_pos: np.ndarray,
        base_pin_weights: np.ndarray,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        radius: float = 0.08,
        strength: float = 0.92,
    ) -> Optional[np.ndarray]:
        """
        Raycasts `sim_world_pos` `(V, 3)` along `(ray_origin, ray_dir)`.
        Returns a merged `(V,)` float32 pin weight array if a cloth vertex was hit, or `None`.
        """
        if sim_world_pos.ndim != 2 or sim_world_pos.shape[0] == 0:
            return None

        orig = np.asarray(ray_origin, dtype=np.float32).reshape(3)
        rdir = np.asarray(ray_dir, dtype=np.float32).reshape(3)
        rnorm = float(np.linalg.norm(rdir))
        if rnorm <= 1e-8:
            return None
        rdir = rdir / rnorm

        rel = sim_world_pos - orig
        t = rel @ rdir
        perp_sq = np.maximum(0.0, np.einsum("ij,ij->i", rel, rel, dtype=np.float32) - t * t)

        eff_rad = max(0.005, float(radius))
        pick_tol = max(eff_rad * 1.25, 0.035)
        valid = (t > 1e-3) & (perp_sq <= pick_tol * pick_tol)
        if not np.any(valid):
            return None

        cand_ids = np.nonzero(valid)[0]
        scores = t[cand_ids] + 4.0 * np.sqrt(perp_sq[cand_ids])
        hit_vi = int(cand_ids[int(np.argmin(scores))])

        center = sim_world_pos[hit_vi].astype(np.float32).copy()
        dist_sq = np.sum((sim_world_pos - center) ** 2, axis=1)
        in_brush = np.nonzero(dist_sq <= eff_rad * eff_rad)[0].astype(np.int32)
        if in_brush.size == 0:
            in_brush = np.array([hit_vi], dtype=np.int32)

        falloff = np.square(np.maximum(0.0, 1.0 - dist_sq[in_brush] / max(eff_rad * eff_rad, 1e-8)))
        # Cap below 0.999 so hard_pin_mode keeps inv_mass_eff > 0 (dragged cloth still obeys body collisions!)
        weights = np.clip(float(strength) * falloff, 0.08, 0.96).astype(np.float32)
        # Ensure central picked vertex always has responsive pull
        hit_pos_in_brush = np.nonzero(in_brush == hit_vi)[0]
        if hit_pos_in_brush.size > 0:
            weights[hit_pos_in_brush[0]] = max(float(weights[hit_pos_in_brush[0]]), min(0.96, float(strength)))

        self.active = True
        self.hit_depth = float(t[hit_vi])
        self.hit_center = center
        self.grab_indices = in_brush
        self.grab_offsets = (sim_world_pos[in_brush] - center).astype(np.float32)
        self.grab_weights = weights

        merged = np.ascontiguousarray(base_pin_weights, dtype=np.float32).copy()
        merged[in_brush] = np.maximum(merged[in_brush], weights)
        return merged

    def update_target(
        self,
        pin_buf: np.ndarray,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
    ) -> bool:
        """Writes dragged 3D target positions into `pin_buf` `(V, 3)` for active grabbed vertices."""
        if not self.active or self.grab_indices.size == 0:
            return False
        orig = np.asarray(ray_origin, dtype=np.float32).reshape(3)
        rdir = np.asarray(ray_dir, dtype=np.float32).reshape(3)
        rnorm = float(np.linalg.norm(rdir))
        if rnorm <= 1e-8:
            return False
        rdir = rdir / rnorm
        target_center = orig + self.hit_depth * rdir
        pin_buf[self.grab_indices] = target_center + self.grab_offsets
        return True

    def end_grab(self, base_pin_weights: np.ndarray) -> np.ndarray:
        """Ends interactive grab and returns a contiguous copy of original `base_pin_weights`."""
        self.active = False
        self.grab_indices = np.empty(0, dtype=np.int32)
        self.grab_offsets = np.empty((0, 3), dtype=np.float32)
        self.grab_weights = np.empty(0, dtype=np.float32)
        return np.ascontiguousarray(base_pin_weights, dtype=np.float32)
