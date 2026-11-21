# SPDX-License-Identifier: GPL-2.0-or-later
"""Run with Blender background Python on CUDA/Vulkan (or native Metal on macOS)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'addon'))
from gpu_xpbd_cloth.core.binding import GpuClothSolver, GpuXpbdParams


def shell(x):
    return (
        np.array([(x - .1, -.1, 0), (x + .1, -.1, 0),
                  (x + .1, .1, 0), (x - .1, .1, 0)], dtype=np.float32),
        np.array([(0, 1, 2), (0, 2, 3)], dtype=np.int32),
    )


def box(x):
    v, _ = shell(x)
    return (
        np.vstack((v + np.array([0, 0, -.1], np.float32), v + np.array([0, 0, .1], np.float32))),
        np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)], dtype=np.int32),
    )


def run(backend, colliders):
    strand = np.array([(-.03, -.02, .0002), (-.01, -.02, .0002), (.01, -.02, .0002),
                       (.03, -.02, .0002)], dtype=np.float32)
    tris = np.array([(0, 1, 1), (1, 2, 2), (2, 3, 3)], dtype=np.int32)
    coll_verts = np.concatenate([v for v, _ in colliders])
    offsets = np.cumsum([0] + [len(v) for v, _ in colliders])
    coll_tris = np.concatenate([t + offset for (_, t), offset in zip(colliders, offsets)]).astype(np.int32)

    p = GpuXpbdParams()
    p.enable_body_collision = 1
    p.cloth_thickness = p.collision_margin = .001
    p.frame_dt, p.substeps, p.constraint_iters = 1 / 60, 2, 6
    p.max_speed, p.shrink_factor, p.sor_omega = 30, 1, 1
    with GpuClothSolver(strand, tris, collider_verts=coll_verts, collider_tris=coll_tris,
                       weld_tolerance=0, backend=backend) as solver:
        assert solver.active_backend == backend
        solver.set_params(p)
        solver.reset(strand, coll_verts)
        result = solver.step_frame(strand, coll_verts, copy=True)
    assert np.isfinite(result).all()
    return result


def main():
    far_shells = [shell(float(i + 1)) for i in range(64)]
    # Both all-shell runs have zero interior components. The near shell is inside
    # the 64-slot clearance budget in one case and outside it in the other.
    cached = far_shells[:63] + [shell(0), far_shells[63]]
    uncached = far_shells + [shell(0)]
    for backend in ('METAL',) if sys.platform == 'darwin' else ('CUDA', 'VULKAN'):
        cached_only = run(backend, cached)
        uncached_only = run(backend, uncached)
        assert cached_only[:, 2].max() < .0003, (backend, cached_only)
        assert uncached_only[:, 2].min() > .0006, (backend, uncached_only)

        # Moving the solid before the shell IDs cannot change which shell gets
        # clearance, and lining the solid must not suppress the shell contact.
        np.testing.assert_allclose(run(backend, cached + [box(0)]), cached_only, atol=2e-6, rtol=0)
        np.testing.assert_allclose(run(backend, uncached + [box(0)]), uncached_only, atol=2e-6, rtol=0)

        # Keep the real strand host at eligible ID 64 (an overflow-mask word).
        far_solids = [box(float(i + 1)) for i in range(64)]
        np.testing.assert_allclose(run(backend, uncached + far_solids + [box(0)]), uncached_only, atol=2e-6, rtol=0)

        # A box with a missing bottom is open but not thin. It still uses
        # signed penetration recovery, and must not become a strand host.
        v, t = box(0)
        open_recovery = run(backend, [(v, t[2:])])
        assert np.max(np.abs(open_recovery)) > .075, (backend, open_recovery)
        print(f'[{backend}] zero-solid, capped clearance, overflow strand host and open recovery PASS', flush=True)


if __name__ == '__main__':
    main()
