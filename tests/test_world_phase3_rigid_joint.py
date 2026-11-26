#!/usr/bin/env python3
"""Public-ABI joint integration checks; run directly or with pytest after world registration."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

from test_world_phase0 import platform_backends

# Import the real ctypes definitions without importing Blender's bpy-dependent add-on.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'addon' / 'gpu_xpbd_cloth'))
try:
    from core import world_binding as abi
finally:
    sys.path.pop(0)


def joint(kind, a, b=0, anchor_a=(0, 0, 0), anchor_b=(0, 0, 0)):
    d = abi.XpbdRigidJointDesc()
    d.type, d.body_a, d.body_b = kind, a, b
    d.local_anchor_a[:], d.local_anchor_b[:] = anchor_a, anchor_b
    d.local_frame_a_xyzw[3] = d.local_frame_b_xyzw[3] = 1
    return d


def sphere(w, position, **kw):
    # 1 kg, known spherical inertia, independent of backend.
    return w.add_rigid_body(position=position, radius=.4, density=3 / (4 * math.pi * .4**3), **kw)


def pose(w, i):
    s = w.read_rigid_state(i)
    p, q = np.array(s.com_inv_mass[:3]), np.array(s.rot_xyzw)
    np.testing.assert_allclose(np.linalg.norm(q), 1, atol=2e-5)
    return p, q


def rotate(q, v):
    t = 2 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def advance(w, frames=1, substeps=3):
    for _ in range(frames):
        w.step(substeps=substeps, solver_iterations=8)


class RigidJoints(unittest.TestCase):
    def backends(self, case, gravity=(0, 0, -9.81)):
        for backend in platform_backends():
            with self.subTest(backend=backend), abi.XpbdWorldClient(backend, gravity=gravity) as w:
                self.assertTrue(w.phase3_capabilities() & abi.XPBD_CAP_RIGID_JOINTS)
                case(w)

    def test_weld_chain(self):
        def case(w):
            # Shared middle body forces two colors; a lateral kick tests both welds.
            bodies = [sphere(w, (i, 0, 3), linear_velocity=(0, float(i == 2), 0)) for i in range(3)]
            for a, b in zip(bodies, bodies[1:]):
                w.add_rigid_joint(joint(abi.XPBD_RIGID_JOINT_FIXED, a, b, (.5, 0, 0), (-.5, 0, 0)))
            advance(w, 24)
            states = [pose(w, i) for i in bodies]
            for (pa, qa), (pb, qb) in zip(states, states[1:]):
                np.testing.assert_allclose(pb-pa, rotate(qa, np.array([1., 0, 0])), atol=.003)
                self.assertGreater(abs(qa @ qb), .9999)
            com = np.mean([p for p, _ in states], axis=0)
            np.testing.assert_allclose(com, [1, .4/3, 3-9.81*(.4**2+.4/180)/2], atol=.005)
        self.backends(case)

    def test_ball_pendulum(self):
        def case(w):
            pin = np.array([0., 0, 2.]); arm = np.array([-1., 0, 0]); a = sphere(w, pin-arm)
            w.add_rigid_joint(joint(abi.XPBD_RIGID_JOINT_BALL, a, anchor_a=arm, anchor_b=pin))
            for _ in range(24):
                advance(w); p, q = pose(w, a)
                self.assertLess(np.linalg.norm(p + rotate(q, arm) - pin), .002)
            self.assertLess(p[2], 1.6)  # not a weld
        self.backends(case)

    def test_hinge_motor_and_stops(self):
        def case(w):
            base = sphere(w, (0, 0, 1), flags=abi.XPBD_RIGID_FLAG_KINEMATIC)
            door = sphere(w, (0, 0, 1), angular_velocity=(0, 2, 1))
            d = joint(abi.XPBD_RIGID_JOINT_HINGE, base, door)
            d.flags = abi.XPBD_RIGID_JOINT_FLAG_ENABLE_MOTOR
            d.angular_limit_mode[0] = abi.XPBD_JOINT_LIMIT_LIMITED
            d.angular_lower[0], d.angular_upper[0] = -.25, .40
            d.drive_stiffness[3], d.drive_velocity[3], d.damping[3] = 120, 2.0, 4.0
            jid = w.add_rigid_joint(d)
            for _ in range(24):
                advance(w); p, q = pose(w, door)
                angle = 2 * math.atan2(q[0], q[3]); self.assertLessEqual(angle, .403)
                np.testing.assert_allclose(q[1:3], 0, atol=.001)
                np.testing.assert_allclose(p, (0, 0, 1), atol=.001)
            self.assertGreater(angle, .37)
            d.drive_velocity[3], d.drive_target[3] = 0, -.5
            w.update_rigid_joint(jid, d); advance(w, 24)
            _, q = pose(w, door); angle = 2 * math.atan2(q[0], q[3]); self.assertAlmostEqual(angle, -.25, delta=.005)
            np.testing.assert_allclose(pose(w, base)[1], (0, 0, 0, 1), atol=1e-6)
        self.backends(case)

    def test_slider_rotated_frame(self):
        def case(w):
            a = sphere(w, (0, 0, 1), linear_velocity=(1, 2, -1), angular_velocity=(.5, 1, -.5))
            d = joint(abi.XPBD_RIGID_JOINT_SLIDER, a, anchor_b=(0, 0, 1))
            qz = (0, 0, math.sqrt(.5), math.sqrt(.5))  # local X is world Y
            d.local_frame_a_xyzw[:], d.local_frame_b_xyzw[:] = qz, qz
            d.linear_limit_mode[0] = abi.XPBD_JOINT_LIMIT_LIMITED
            d.linear_lower[0], d.linear_upper[0] = -.1, .3
            w.add_rigid_joint(d)
            for _ in range(18):
                advance(w); p, q = pose(w, a)
                self.assertLessEqual(p[1], .302)
                np.testing.assert_allclose(p[[0, 2]], (0, 1), atol=.001)
                np.testing.assert_allclose(q[:3], 0, atol=.001)
            self.assertAlmostEqual(p[1], .3, delta=.003)
        self.backends(case, gravity=(0, 1, -9.81))

    def test_tether_slack_and_tension(self):
        def case(w):
            a = sphere(w, (0, 0, 2)); d = joint(abi.XPBD_RIGID_JOINT_DISTANCE, a, anchor_b=(0, 0, 2))
            d.linear_upper[0] = .4; jid = w.add_rigid_joint(d)
            advance(w, 5); self.assertTrue(1.93 < pose(w, a)[0][2] < 1.99)
            advance(w, 27); self.assertAlmostEqual(pose(w, a)[0][2], 1.6, delta=.001)
            s = w.read_rigid_joint_state(jid)
            self.assertAlmostEqual(s.stretch[0], .4, delta=.001)
            self.assertAlmostEqual(s.applied_impulse[0]*180, -9.81, delta=.08)
        self.backends(case)

    def test_break_snapshot_events_and_retirement(self):
        def case(w):
            a = sphere(w, (0, 0, 1)); d = joint(abi.XPBD_RIGID_JOINT_FIXED, a, anchor_b=(0, 0, 1))
            d.flags, d.break_force = abi.XPBD_RIGID_JOINT_FLAG_BREAKABLE, 4
            j = w.add_rigid_joint(d); advance(w, substeps=4)
            s = w.read_rigid_joint_state(j); self.assertEqual(s.broken, 1)
            self.assertAlmostEqual(s.applied_impulse[2]*240, 9.81, delta=.08)
            events = w.copy_entity_topology_events(j)
            self.assertEqual([(e.entity_id,e.type) for e in events], [(j,abi.XPBD_TOPOLOGY_EVENT_CONSTRAINT_BROKEN)])
            # Adding another joint repacks slots; the original impact must not migrate/reset.
            b = sphere(w, (2, 0, 1)); w.add_rigid_joint(joint(abi.XPBD_RIGID_JOINT_BALL, b, anchor_b=(2, 0, 1)))
            advance(w, 10, substeps=2); self.assertLess(pose(w, a)[0][2], .90)
            self.assertEqual(bytes(s), bytes(w.read_rigid_joint_state(j)))
            w.remove_entity(a)
            with self.assertRaises(RuntimeError): w.read_rigid_joint_state(j)
        self.backends(case)

    def test_generic_compliant_axis(self):
        def case(w):
            a = sphere(w, (0, 0, 1), linear_velocity=(.5, 0, 0), angular_velocity=(0, 0, 1))
            d = joint(abi.XPBD_RIGID_JOINT_GENERIC_6DOF, a, anchor_b=(0, 0, 1))
            d.linear_limit_mode[:] = (0, 2, 2); d.angular_limit_mode[:] = (2, 2, 2)
            d.compliance[2], d.damping[2] = .002, 45
            w.add_rigid_joint(d); advance(w, 40)
            p, q = pose(w, a)
            self.assertAlmostEqual(p[0], 1/3, delta=.005)
            self.assertAlmostEqual(p[2], 1-.002*9.81, delta=.003)
            self.assertAlmostEqual(p[1], 0, delta=.001)
            np.testing.assert_allclose(q[:3], 0, atol=1e-4)
        self.backends(case)

    def test_ball_swing_cone(self):
        def case(w):
            # A diagonal swing fits each individual +/-0.3 interval but exceeds the cone.
            axis = np.array([0., math.sqrt(.5), math.sqrt(.5)])
            a = sphere(w, (0, 0, 1), orientation_xyzw=(*(axis*math.sin(.20)), math.cos(.20)))
            d = joint(abi.XPBD_RIGID_JOINT_BALL, a, anchor_b=(0, 0, 1))
            d.angular_limit_mode[:] = (0, 1, 1)
            d.angular_lower[:] = (0, -.30, -.30); d.angular_upper[:] = (0, .30, .30)
            w.add_rigid_joint(d); advance(w, substeps=1)
            _, q = pose(w, a)
            angle = math.acos(np.clip(rotate(q, np.array([1., 0, 0]))[0], -1, 1))
            self.assertAlmostEqual(angle, .30, delta=.002)
        self.backends(case, gravity=(0, 0, 0))

    def test_simultaneous_torque_breaks_across_words(self):
        def case(w):
            ids = []
            for i in range(33):
                pos = (float(i), 0, 0)
                a = sphere(w, pos, angular_velocity=(0, 0, 4))
                d = joint(abi.XPBD_RIGID_JOINT_FIXED, a, anchor_b=pos)
                d.flags, d.break_torque = abi.XPBD_RIGID_JOINT_FLAG_BREAKABLE, 1
                ids.append(w.add_rigid_joint(d))
            advance(w)
            for j in ids:
                s = w.read_rigid_joint_state(j)
                self.assertEqual(s.broken, 1)
                self.assertGreater(abs(s.applied_impulse[5]), .1)
                self.assertEqual(len(w.copy_entity_topology_events(j)), 1)
        self.backends(case, gravity=(0, 0, 0))


if __name__ == '__main__':
    unittest.main()
