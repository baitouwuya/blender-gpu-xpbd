# SPDX-License-Identifier: GPL-2.0-or-later
"""Integrated Phase 3 acceptance tests. Run after world/registry integration.

Platform-supported backends (Metal+Vulkan on macOS, CUDA+Vulkan on Windows/CUDA
hosts) are required, not silently skipped. Only read from mapped views:
discrete-GPU mappings do not upload user writes on unmap.
"""
import ctypes as C
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

import numpy as np

from test_world_phase0 import platform_backends

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'addon' / 'gpu_xpbd_cloth'))
from core import world_binding as abi

TET = np.array([[0, 1, 2, 3]], dtype=np.uint32)
REST = np.array([[0, 0, 0], [.4, 0, 0], [0, .4, 0], [0, 0, .4]])
GROUND = abi.XPBD_SOFT_BODY_FLAG_ENABLE_GROUND
BODY = abi.XPBD_SOFT_BODY_FLAG_ENABLE_BODY_COLLISION
PINS = abi.XPBD_SOFT_BODY_FLAG_ENABLE_PINS


def grid(nx=1, spacing=.25):
    points = list(product(range(nx + 1), range(2), range(2)))
    lookup = {p: i for i, p in enumerate(points)}
    tets = []
    for x in range(nx):
        for axes in permutations(range(3)):
            p = [x, 0, 0]
            ids = [lookup[tuple(p)]]
            for a in axes:
                p[a] += 1
                ids.append(lookup[tuple(p)])
            tets.append(ids)
    return spacing * np.array(points), np.array(tets, dtype=np.uint32)


def dets(x, tets):
    pts = np.asarray(x, dtype=float)[tets]
    return np.linalg.det(pts[:, 1:] - pts[:, :1])


def add(w, x, tets=TET, **kwargs):
    # Positive compliance overrides material stiffness; explicitly select
    # material-derived compliances when testing Young/Poisson parameters.
    cfg = dict(young_modulus=5000., poisson_ratio=.42, hydrostatic_compliance=0.,
               deviatoric_compliance=0., damping=.004, thickness=.006, friction=.2)
    cfg.update(kwargs)
    return w.add_soft_body(x, tets, **cfg)


def sample(w, e):
    x = w.read_positions(e)
    assert np.isfinite(x).all()
    with w.map_buffer(e, abi.XPBD_BUFFER_VEL) as v:
        assert np.isfinite(v).all()
    return x


class SoftBodyCases:
    def world(self, gravity=(0, 0, 0)):
        w = abi.XpbdWorldClient(self.backend, gravity=gravity, initial_particle_capacity=4)
        self.addCleanup(w.close)
        self.assertTrue(w.phase3_capabilities() & abi.XPBD_CAP_SOFT_BODY)
        return w

    def test_skew_tet_against_finite_difference_xpbd(self):
        # Columns of a non-symmetric Dm catch an accidental inverse transpose.
        w = self.world()
        x = REST + [[.03,.01,0], [0,.06,.04], [.06,.03,0], [.02,.13,.02]]
        v = np.array([[.12,-.1,.3], [0,.2,-.1], [.06,0,.13], [-.25,.12,0]])
        weights = np.array([0., 1.3, .8, .65])
        lam, mu, h = 3500., 700., 1 / 90
        e = add(w, x, TET[:, [0,1,3,2]], flags=abi.XPBD_SOFT_BODY_FLAG_USE_LAME,
                lame_lambda=lam, lame_mu=mu, inverse_masses=weights, velocities_xyz=v, damping=0.)
        dm = (x[1:] - x[0]).T
        inv = np.linalg.inv(dm)
        volume = np.linalg.det(dm) / 6.
        xt = x + (weights > 0)[:, None] * h * v
        for hydro, modulus in [(False, mu), (True, lam)]:
            def constraint(y):
                f = (y[1:] - y[0]).T @ inv
                return np.linalg.det(f) - (1 + mu / lam) if hydro else np.linalg.norm(f)
            grad = np.empty_like(xt)
            for index in np.ndindex(xt.shape):
                delta = np.zeros_like(xt)
                delta[index] = 1e-6
                grad[index] = (constraint(xt + delta) - constraint(xt - delta)) / 2e-6
            dl = -constraint(xt) / (1 / (volume * modulus * h*h) + (weights[:,None] * grad**2).sum())
            xt = xt + weights[:, None] * dl * grad
        w.step(h, 1, 1)
        np.testing.assert_allclose(sample(w, e), xt, atol=2e-6, rtol=1e-5)

    def test_inversion_and_rank_two_recovery(self):
        w = self.world()
        for z in [0., -.12]:
            with self.subTest(z=z):
                e = add(w, REST, flags=PINS, pin_weights=np.ones(4), young_modulus=16000.)
                target = np.column_stack((REST, np.ones(4)))
                target[3,2] = z
                w.update_pins(e, target)
                for _ in range(2):
                    w.step()
                self.assertAlmostEqual(sample(w, e)[3,2], z, places=6)
                target[3,3] = 0
                w.update_pins(e, target)
                for _ in range(45):
                    w.step(1/120, 3, 6)
                x = sample(w, e)
                np.testing.assert_allclose(x[:3], REST[:3], atol=1e-6)
                self.assertGreater(dets(x,TET)[0] / dets(REST,TET)[0], .6)
                w.remove_entity(e)

    def test_drop_ground_and_shared_bvh(self):
        for shape, contact in [('tet',GROUND), ('cube',GROUND), ('cube',BODY)]:
            with self.subTest(shape=shape, contact=contact):
                w = self.world((0,0,-9.81))
                x,tets = (REST.copy(),TET) if shape=='tet' else grid()
                plane = .3 if contact==BODY else 0.
                if contact==BODY:
                    w.add_collider(np.array([[-3,-3,plane],[3,-3,plane],[3,3,plane],[-3,3,plane]]),
                                   np.array([[0,1,2],[0,2,3]]), flags=abi.XPBD_COLLIDER_FLAG_STATIC, margin=.008)
                x[:,2] += plane+.17
                e = add(w, x, tets, flags=contact, young_modulus=9000., poisson_ratio=.49, damping=.001)
                center, min_z, ratios = [], [], []
                for _ in range(90):
                    w.step(1/120, 3, 6)
                    y = sample(w, e)
                    center.append(y[:,2].mean()); min_z.append(y[:,2].min())
                    ratios.append(dets(y,tets)/dets(x,tets))
                self.assertLess(min(min_z), plane+.025)  # actually contacted the requested surface
                self.assertGreaterEqual(min(min_z), plane+.0055)
                self.assertGreater(np.min(ratios), .80)  # no inverted/crushed element, not just total volume
                self.assertLess(np.max(ratios), 1.20)
                hit = np.flatnonzero(np.array(min_z)<plane+.025)[0]
                self.assertGreater(np.max(np.diff(center[hit:])), 1e-5)  # elastic recovery after compression
                w.close()

    def test_pinned_cantilever_stiffness(self):
        w = self.world((0,0,-9.81))
        x,tets = grid(3)
        fixed = x[:,0]==0
        bodies=[add(w,x,tets,flags=PINS,pin_weights=fixed,young_modulus=E,
                    damping=.012) for E in [1000.,16000.]]
        history=[]
        for _ in range(55):
            w.step(1/120, 4, 6)
            ys=[sample(w,e) for e in bodies]
            for y in ys:
                np.testing.assert_allclose(y[fixed],x[fixed],atol=1e-6)
            tip=x[:,0]==x[:,0].max()
            history.append([(x[tip,2]-y[tip,2]).mean() for y in ys])
        soft,stiff=np.mean(history[-5:],axis=0)
        self.assertGreater(stiff,.001)
        self.assertGreater(soft,1.08*stiff)

    def test_wind_mask_render_maps_and_retirement(self):
        w = self.world()
        cube,tets=grid()
        e=add(w,cube,tets)
        wind=abi.XpbdForceField(struct_size=C.sizeof(abi.XpbdForceField),type=abi.XPBD_FORCE_DIRECTIONAL,
                                direction=(C.c_float*3)(3,0,0),strength=1,flags=abi.XPBD_PHASE_CLOTH)
        w.set_force_fields([wind]); w.step()
        np.testing.assert_allclose(sample(w,e).mean(0),cube.mean(0),atol=2e-6)
        wind.flags=abi.XPBD_PHASE_SOFT_BODY
        w.set_force_fields([wind]); retired=add(w,REST+2)
        w.remove_entity(retired)
        replacement=add(w,REST+3)
        for _ in range(12): w.step()
        x=sample(w,e)
        self.assertGreater(x.mean(0)[0]-cube.mean(0)[0],.04)
        self.assertGreater(sample(w,replacement)[:,0].min(),2.9)
        with w.map_buffer(e,abi.XPBD_BUFFER_RENDER_TO_SIM) as raw:
            ids=raw.view(np.uint32).reshape(-1).copy()
        self.assertEqual(len(ids),36)
        np.testing.assert_allclose(w.read_render_positions(e),x[ids],atol=1e-6)
        faces=ids.reshape(-1,3)
        self.assertEqual(len(np.unique(np.sort(faces,axis=1),axis=0)),12)
        a,b,c=cube[faces].transpose(1,0,2)
        self.assertTrue((np.einsum('ij,ij->i',np.cross(b-a,c-a),a-cube.mean(0))>0).all())

    def test_bad_rest_and_mutation_guard(self):
        w=self.world()
        e=add(w,REST)
        for x,t in [(REST,[[0,1,1,3]]),(REST,[[0,1,2,4]]),(REST*np.array([1,1,0]),TET),
                    (REST,[[0,1,2,3],[0,2,3,1]])]:
            with self.assertRaises(RuntimeError): add(w,x,t)
        with w.map_buffer(e, abi.XPBD_BUFFER_POS):
            with self.assertRaises(RuntimeError): add(w,REST)
            with self.assertRaises(RuntimeError): w.remove_entity(e)
        w.step(); sample(w,e)


_ACTIVE_BACKENDS = platform_backends()

if abi.XPBD_BACKEND_METAL in _ACTIVE_BACKENDS:
    class TestSoftBodyMetal(SoftBodyCases, unittest.TestCase):
        backend = 'METAL'

if abi.XPBD_BACKEND_CUDA in _ACTIVE_BACKENDS:
    class TestSoftBodyCUDA(SoftBodyCases, unittest.TestCase):
        backend = 'CUDA'

if abi.XPBD_BACKEND_VULKAN in _ACTIVE_BACKENDS:
    class TestSoftBodyVulkan(SoftBodyCases, unittest.TestCase):
        backend = 'VULKAN'


if __name__ == '__main__':
    unittest.main()
