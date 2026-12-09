"""Worker C native integration tests. Run after linking the Phase 3 library."""
import ctypes as C
import sys
import unittest
from pathlib import Path

import numpy as np

from test_world_phase0 import platform_backends

# Import the real ctypes layouts without importing Blender's bpy-dependent addon.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'addon/gpu_xpbd_world'))
from core import world_binding as api
sys.path.pop(0)


def pin(world, entity, xyz, weights):
    world.update_pins(entity, np.column_stack((xyz, weights)).astype('f4'))


def step(world, count=1):
    for _ in range(count):
        world.step(substeps=3, solver_iterations=8)


def quad(world):
    # Deliberately not a rectangle: this is a single mesh hinge without a
    # synthetic dual-diagonal distance spring. Its axis is the x-axis.
    xyz = np.array([[0, 0, 0], [1, 0, 0], [.2, 1, 0], [.65, -1, 0]], dtype='f4')
    tris = np.array([[0, 1, 2], [1, 0, 3]], dtype='u4')
    entity = world.add_cloth(xyz, tris, tether_stiffness=0, constraint_damping=0,
                             bend_compliance=1e-7, flags=api.XPBD_CLOTH_FLAG_HARD_PINS)
    return entity, xyz, tris


def fold(xyz, angle):
    targets = xyz.copy()
    targets[3, 1:] = [-np.cos(angle), np.sin(angle)]
    return targets


def orientations(world, entity):
    with world.map_buffer(entity, api.XPBD_BUFFER_ROD_ORIENTATIONS) as view:
        return view.copy().view('f4').reshape(-1, 4)


def mul(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.r_[a[3]*b[:3] + b[3]*a[:3] + np.cross(a[:3], b[:3]),
                 a[3]*b[3] - np.dot(a[:3], b[:3])]


def conjugate(q):
    return q * [-1, -1, -1, 1]


_BACKEND_NAMES = {
    abi_id: name
    for abi_id, name in (
        (api.XPBD_BACKEND_METAL, 'METAL'),
        (api.XPBD_BACKEND_CUDA, 'CUDA'),
        (api.XPBD_BACKEND_VULKAN, 'VULKAN'),
    )
}


class ClothHairPhase3Tests(unittest.TestCase):
    backends = tuple(_BACKEND_NAMES[b] for b in platform_backends())

    def test_plastic_unload(self):
        for backend in self.backends:
            for mode in ('stretch', 'bend'):
                values = []
                for plastic in (False, True):
                    with self.subTest(backend=backend, mode=mode, plastic=plastic), \
                         api.XpbdWorldClient(backend, gravity=(0, 0, 0)) as w:
                        e, xyz, _ = quad(w)
                        c = api.XpbdClothPhase3Config(flags=int(plastic))
                        if mode == 'stretch':
                            c.stretch_yield_strain, c.stretch_plastic_rate, c.stretch_plastic_max = .01, 100., .4
                            loaded = xyz * 1.3
                        else:
                            c.bend_yield_angle, c.bend_plastic_rate, c.bend_plastic_max = .01, 100., 1.3
                            loaded = fold(xyz, .9)
                        w.configure_cloth_phase3(e, c)
                        pin(w, e, loaded, np.ones(4))
                        step(w, 10)
                        # Unload without allowing a second plastic flow during relaxation.
                        w.configure_cloth_phase3(e, api.XpbdClothPhase3Config())
                        pin(w, e, loaded, [1, 0, 0, 0] if mode == 'stretch' else [1, 1, 1, 0])
                        step(w, 30)
                        p = w.read_render_positions(e)
                        self.assertTrue(np.isfinite(p).all())
                        value = np.linalg.norm(p[0]-p[1]) if mode == 'stretch' else abs(np.arctan2(p[3, 2], -p[3, 1]))
                        values.append(value)
                if len(values) == 2:
                    with self.subTest(backend=backend, mode=mode):
                        self.assertGreater(values[1]-values[0], .15 if mode == 'stretch' else .45)
                        self.assertLess(abs(values[1]-(1.3 if mode == 'stretch' else .9)), .12)

    def test_tear_publication(self):
        signatures = []
        for backend in self.backends:
            with self.subTest(backend=backend), api.XpbdWorldClient(backend, gravity=(0, 0, 0)) as w:
                e, xyz, original = quad(w)
                neighbor, _, _ = quad(w)  # exercises relocation of a non-tail entity
                pin(w, neighbor, xyz+10, np.ones(4))
                w.configure_cloth_phase3(e, api.XpbdClothPhase3Config(
                    flags=api.XPBD_CLOTH_PHASE3_FLAG_ENABLE_TEARING, tear_bend_threshold=.2,
                    max_tears_per_frame=1, enable_topology_split=1))
                initial = w.get_entity_topology_info(e)
                pin(w, e, fold(xyz, .9), np.ones(4))
                step(w)
                info = w.get_entity_topology_info(e)
                self.assertGreater(info.topology_epoch, initial.topology_epoch)
                self.assertEqual(info.split_vertex_count, 2)
                tri, mapping = w.copy_entity_topology(e)
                self.assertEqual(tri.shape, original.shape)
                self.assertEqual(len(mapping), 6)
                pos = w.read_positions(e)
                self.assertTrue((tri < len(mapping)).all() and (mapping < len(pos)).all())
                self.assertTrue(set(mapping[tri[0]]).isdisjoint(mapping[tri[1]]))
                np.testing.assert_allclose(w.read_render_positions(e), pos[mapping], atol=1e-5)
                events = w.copy_entity_topology_events(e)
                self.assertEqual(sum(x.type == api.XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN for x in events), 1)
                self.assertEqual(sum(x.type == api.XPBD_TOPOLOGY_EVENT_VERTEX_SPLIT for x in events), 2)
                self.assertTrue(all(x.entity_id == e and x.topology_epoch == info.topology_epoch for x in events))
                signatures.append((tri.tolist(), mapping.tolist(), [(x.type,x.vertex_a,x.vertex_b) for x in events]))
                # Move one disconnected half and check the other and the neighbor.
                targets = pos.copy(); targets[mapping[tri[1]], 0] += 2
                pin(w, e, targets, np.ones(len(pos))); step(w, 2)
                np.testing.assert_allclose(w.read_positions(e), targets, atol=1e-4)
                np.testing.assert_allclose(w.read_render_positions(neighbor), xyz+10, atol=1e-4)
                self.assertEqual(w.get_entity_topology_info(e).topology_epoch, info.topology_epoch)
                self.assertEqual(w.copy_entity_topology_events(e), [])
        if len(signatures) == 2:
            self.assertEqual(*signatures)

    def test_helix_tip_twist(self):
        t = np.arange(7)*.57
        xyz = np.column_stack((.15*np.cos(t), .15*np.sin(t), .06*t)).astype('f4')
        for backend in self.backends:
            with self.subTest(backend=backend), api.XpbdWorldClient(backend, gravity=(0, 0, 0)) as w:
                e = w.add_hair(xyz, [0, len(xyz)], pin_weights=[1]+[0]*6,
                               shape_retention=0, tether_stiffness=0, root_stiffness=0)
                cfg = api.XpbdHairCosseratConfig(flags=1, frame_inertia_scale=1, angular_damping=20)
                w.configure_hair_cosserat(e, cfg)
                q0 = orientations(w, e)
                lens = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                omega = np.zeros((len(q0), 3), dtype='f4')
                for i in range(len(q0)-1):
                    rel = mul(conjugate(q0[i]), q0[i+1]); rel *= -1 if rel[3]<0 else 1
                    omega[i] = 4*rel[:3]/(lens[i]+lens[i+1])
                step(w, 5)
                np.testing.assert_allclose(w.read_render_positions(e), xyz, atol=.001)
                q = q0.copy(); q[-1] = mul(q[-1], [0, 0, np.sin(.45), np.cos(.45)])
                q[1::2] *= -1  # q and -q encode the same spatial orientation
                cfg.flags, cfg.segment_count = 7, len(q)
                cfg.initial_orientations_xyzw = q.ctypes.data_as(C.POINTER(C.c_float))
                cfg.rest_darboux_xyz = omega.ctypes.data_as(C.POINTER(C.c_float))
                w.configure_hair_cosserat(e, cfg)
                def tip_error(frames):
                    rel = mul(conjugate(frames[-2]), frames[-1]); rel *= -1 if rel[3]<0 else 1
                    return np.linalg.norm(4*rel[:3]/(lens[-1]+lens[-2])-omega[-2])
                initial = tip_error(orientations(w,e)); self.assertGreater(initial, 1)
                step(w, 30); result = orientations(w,e)
                np.testing.assert_allclose(np.linalg.norm(result,axis=1), 1, atol=1e-4)
                self.assertLess(tip_error(result), initial*.25)
                self.assertGreater(abs(result[0] @ q0[0]), .9999)
                self.assertLess(np.linalg.norm(w.read_render_positions(e)-xyz,axis=1).max(), .04)

    def test_distance_fracture_budget(self):
        for backend in self.backends:
            with self.subTest(backend=backend), api.XpbdWorldClient(backend, gravity=(0, 0, 0)) as w:
                e, xyz, _ = quad(w)
                cfg = api.XpbdClothPhase3Config(flags=2, tear_stretch_threshold=.3,
                                                 max_tears_per_frame=1, enable_topology_split=1)
                w.configure_cloth_phase3(e, cfg)
                # Only the common edge length increases by 44 percent.
                xyz[0, 0] -= .22; xyz[1, 0] += .22
                pin(w, e, xyz, np.ones(4)); step(w)
                tri, mapping = w.copy_entity_topology(e)
                self.assertTrue(set(mapping[tri[0]]).isdisjoint(mapping[tri[1]]))
                events = w.copy_entity_topology_events(e)
                broken = [x for x in events if x.type == api.XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN]
                self.assertEqual(len(broken), 1)
                self.assertEqual({broken[0].vertex_a, broken[0].vertex_b}, {0, 1})

    def test_legacy_unequal_chord_rod_bend(self):
        # No Phase 3 configuration. Unequal lengths distinguish t from 1/2.
        xyz = np.array([[0,0,0], [.08,.045,0], [.25,0,0]], dtype='f4')
        edges = np.linalg.norm(np.diff(xyz,axis=0),axis=1); t=edges[0]/edges.sum()
        def deflection(p): return np.linalg.norm(p[1] - ((1-t)*p[0]+t*p[2]))
        for backend in self.backends:
            with self.subTest(backend=backend), api.XpbdWorldClient(backend, gravity=(0,0,0)) as w:
                e = w.add_hair(xyz, [0,3], pin_weights=[1,0,1], shape_retention=0, tether_stiffness=0)
                # Displace the middle sample without changing the stored chord fraction/deflection.
                load=xyz.copy(); load[1,1] *= 1.4
                pin(w,e,load,[1,1,1]);step(w,2);pin(w,e,xyz,[1,0,1]);step(w,20)
                p=w.read_render_positions(e);self.assertTrue(np.isfinite(p).all())
                self.assertAlmostEqual(deflection(p),deflection(xyz),delta=.003)


if __name__ == '__main__':
    unittest.main()
