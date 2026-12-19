# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for impulse exchange between a predicted articulation and free bodies."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.solvers.experimental.coupled import FloatingBaseCoupling
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires


@requires(*MUJOCO_MODULES)
class TestFloatingBaseCoupling(unittest.TestCase):
    """Test the impulse exchange independently of the predictor."""

    def test_layout(self):
        """Reject invalid roots and nonphysical object properties before launching kernels."""
        model = _make_scene("cpu")
        coupling = FloatingBaseCoupling()
        with self.assertRaisesRegex(ValueError, "root joint index per world"):
            coupling.bind(model, wp.array([1], dtype=int, device="cpu"))
        with self.assertRaisesRegex(ValueError, "root joint index per world"):
            coupling.bind(model, wp.array([1.0, 4.0, 7.0], device="cpu"))
        with self.assertRaisesRegex(ValueError, "floating-base articulation"):
            coupling.bind(model, wp.array([1, 4, 8], dtype=int, device="cpu"))
        mass = model.body_mass.numpy().copy()
        mass[0] = 0.0
        model.body_mass.assign(mass)
        with self.assertRaisesRegex(ValueError, "positive mass"):
            coupling.bind(model, wp.array([1, 4, 7], dtype=int, device="cpu"))


def _make_scene(device):
    template = newton.ModelBuilder()
    obj = template.add_body(xform=wp.transform((0.6, 0.0, 1.0), wp.quat_identity()))
    template.add_shape_box(obj, hx=0.1, hy=0.1, hz=0.1, cfg=template.ShapeConfig(gap=0.08))
    base = template.add_link(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
    tip = template.add_link()
    template.add_shape_sphere(base, radius=0.15)
    template.add_shape_sphere(tip, radius=0.05, xform=wp.transform((0.0, 0.2, 0.0), wp.quat_identity()))
    root = template.add_joint_free(base)
    hinge = template.add_joint_revolute(
        base, tip, axis=newton.Axis.Z, parent_xform=wp.transform((0.0, 0.2, 0.0), wp.quat_identity())
    )
    template.add_articulation([root, hinge])
    builder = newton.ModelBuilder()
    builder.replicate(template, 3)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def test_floating_base_exchange(test, device):
    """Exchange momentum on the struck branch, leave misses unchanged and support a resting box."""
    model = _make_scene(device)
    step = FloatingBaseCoupling(nconmax=16).bind(model, [1, 4, 7])
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.08)
    contacts = pipeline.contacts()
    forces = wp.zeros(contacts.rigid_contact_max, dtype=wp.spatial_vector, device=device)
    state = model.state()
    dt = 0.02
    mass = model.body_mass.numpy().reshape(3, -1)
    inertia = model.body_inertia.numpy().reshape(3, -1, 3, 3)
    com = model.body_com.numpy().reshape(3, -1, 3)
    with test.assertRaisesRegex(RuntimeError, "prepare"):
        step.advance(state)
    # Alternate the world that gets hit. The previous solve must not affect the next episode.
    for hit in (0, 1, 0):
        miss = 1 - hit
        q = model.joint_q.numpy().copy().reshape(3, -1)
        v = model.joint_qd.numpy().copy().reshape(3, -1)
        q[hit, :3] = (0.166, 0.4, 1.0)
        q[miss, :3] = q[hit, :3]
        v[hit, 0] = -2.0
        # This witness is inside the detection range but cannot close the gap in one frame.
        v[miss, 0] = -0.25
        q[2, 2] = 0.1
        state.joint_q.assign(q.ravel())
        state.joint_qd.assign(v.ravel())
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts, dt=dt)
        step.prepare(state, contacts, dt, contact_f=forces)
        step.advance(state)
        poses = state.joint_q.numpy().reshape(3, -1)
        velocities = state.body_qd.numpy().reshape(3, -1, 6)
        count = int(contacts.rigid_contact_count.numpy()[0])
        bodies = model.shape_body.numpy()
        a = bodies[contacts.rigid_contact_shape0.numpy()[:count]]
        b = bodies[contacts.rigid_contact_shape1.numpy()[:count]]
        sign = (a == 3 * hit).astype(float) - (b == 3 * hit)
        impulse = dt * (sign @ forces.numpy()[:count, :3])
        test.assertGreater(impulse[0], 0.1)
        robot = mass[hit, 1:] @ velocities[hit, 1:, :3]
        box = mass[hit, 0] * (velocities[hit, 0, :3] - [-2.0, 0.0, -9.81 * dt])
        np.testing.assert_allclose(robot, -impulse, atol=1.0e-4)
        np.testing.assert_allclose(box, impulse, atol=1.0e-4)
        test.assertGreater(abs(poses[hit, -1]), 1.0e-4)
        np.testing.assert_array_equal(poses[miss, 7:], q[miss, 7:])
        np.testing.assert_allclose(velocities[miss, 0, :3], [-0.25, 0.0, -9.81 * dt], atol=1.0e-6)
        test.assertAlmostEqual(poses[2, 2], 0.1, places=4)
        np.testing.assert_allclose(velocities[2, 0], 0.0, atol=0.003)

        # The internal off-center impulse must cancel about the world origin as well.
        angular = np.zeros(3)
        for i, pose in enumerate(state.body_q.numpy().reshape(3, -1, 7)[hit]):
            rotation = np.array(wp.quat_to_matrix(wp.quat(*pose[3:]))).reshape(3, 3)
            center = pose[:3] + rotation @ com[hit, i]
            angular += np.cross(center, mass[hit, i] * velocities[hit, i, :3])
            angular += rotation @ inertia[hit, i] @ rotation.T @ velocities[hit, i, 3:]
        expected = np.cross(q[hit, :3], mass[hit, 0] * np.array([-2.0, 0.0, -9.81 * dt]))
        np.testing.assert_allclose(angular, expected, atol=1.0e-4)


def test_landing_friction(test, device):
    """The box that lands this frame should slow down. A nearby airborne box must slide freely."""
    model = _make_scene(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    q = model.joint_q.numpy().copy().reshape(3, -1)
    q[:, 2] = (0.101, 0.11, 0.101)
    v = model.joint_qd.numpy().copy().reshape(3, -1)
    v[:, 0] = 0.05
    v[2, 2] = 0.5  # The third box is moving away from the floor.
    roots = [1, 4, 7]
    forces = wp.zeros(contacts.rigid_contact_max, dtype=wp.spatial_vector, device=device)
    for cone in ("elliptic", "pyramidal"):
        state.joint_q.assign(q.ravel())
        state.joint_qd.assign(v.ravel())
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts, dt=0.02)
        step = FloatingBaseCoupling(nconmax=16, friction_cone=cone).bind(model, roots)
        step.prepare(state, contacts, 0.02, contact_f=forces)
        step.advance(state)
        velocity = state.body_qd.numpy()[::3, :3]
        test.assertLess(abs(velocity[0, 0]), 0.04)
        np.testing.assert_allclose(velocity[1:], v[1:, :3] - [0.0, 0.0, 9.81 * 0.02], atol=1.0e-5)

        # Compare the reported torque about the COM with MuJoCo's change in spin.
        # Static-first rows give the opposite wrench about the world origin.
        n = int(contacts.rigid_contact_count.numpy()[0])
        bodies = model.shape_body.numpy()
        a = bodies[contacts.rigid_contact_shape0.numpy()[:n]]
        b = bodies[contacts.rigid_contact_shape1.numpy()[:n]]
        wrench = forces.numpy()[:n]
        torque = wrench[a == 0, 3:].sum(axis=0) - wrench[b == 0, 3:].sum(axis=0)
        torque += np.cross(q[0, :3], wrench[b == 0, :3].sum(axis=0))
        spin = model.body_inertia.numpy()[0] @ state.body_qd.numpy()[0, 3:]
        np.testing.assert_allclose(0.02 * torque, spin, atol=1.0e-5)


def test_predicted_contact_speed(test, device):
    """Use a moving prediction and verify that repeated contact samples share the same mass."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for count in (1, 3):
        world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        base = world.add_body()
        world.add_shape_sphere(base, radius=0.1)
        for _ in range(count - 1):
            world.add_shape_sphere(base, radius=0.1, cfg=world.ShapeConfig(density=0.0))
        # Both boxes generate contacts. The receding box must not change the other's response.
        for x in (0.21, -0.21):
            box = world.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            world.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1, cfg=world.ShapeConfig(gap=0.04))
        builder.add_world(world)
    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 8)
    dt = 0.02
    step = FloatingBaseCoupling(nconmax=8).bind(model, [0, 3])
    step.prepare(state, contacts, dt)
    # Both bodies start at rest. Only the predicted pose supplies the closing speed.
    q = model.joint_q.numpy().copy().reshape(2, -1)
    q[:, 0] += 1.5 * dt
    state.joint_q.assign(q.ravel())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    step.advance(state)
    robot_mass, box_mass = model.body_mass.numpy()[:2]
    expected = (1.5 - 0.01 / dt) * robot_mass / (robot_mass + box_mass)
    # Allow for MuJoCo's small contact regularization.
    np.testing.assert_allclose(state.body_qd.numpy()[1::3, 0], expected, atol=0.005)
    np.testing.assert_allclose(state.body_qd.numpy()[2::3], 0.0, atol=1.0e-6)

    # Reverse the situation. Incoming velocity would close the gap, but the prediction
    # turns sideways before touching. Tangential motion must not drag the box along.
    v = model.joint_qd.numpy().copy().reshape(2, -1)
    v[:, 0] = 1.0
    state.joint_q.assign(model.joint_q)
    state.joint_qd.assign(v.ravel())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pipeline.collide(state, contacts)
    step.prepare(state, contacts, dt)
    q = model.joint_q.numpy().copy().reshape(2, -1)
    q[:, 1] += dt
    state.joint_q.assign(q.ravel())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    step.advance(state)
    np.testing.assert_allclose(state.body_qd.numpy().reshape(2, 3, 6)[:, 1:], 0.0, atol=1.0e-6)


def test_floating_base_overflow(test, device):
    """Dropping rows from the shared contact pool must be visible and clear on the next step."""
    model = _make_scene(device)
    step = FloatingBaseCoupling(nconmax=1).bind(model, [1, 4, 7])
    step.mjw_model.opt.warn_overflow = 0  # Test the flags without printing the expected capacity warnings.
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    overflow = wp.empty(model.world_count + 1, dtype=wp.int32, device=device)
    bit = SolverMuJoCo.OverflowBits.SOLVER_NCONMAX
    for height, expected in ((0.1, bit), (1.0, 0)):
        q = model.joint_q.numpy().copy().reshape(3, -1)
        q[:, 2] = height
        state.joint_q.assign(q.ravel())
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts, dt=0.02)
        step.prepare(state, contacts, 0.02, overflow=overflow)
        step.advance(state)
        np.testing.assert_array_equal(overflow.numpy() & bit, [expected, expected, expected, 0])


def test_free_body_forces(test, device):
    """Free bodies use each world's mass, inertia, gravity and COM wrench, including changes after binding."""
    model = _make_scene(device)
    mass = model.body_mass.numpy().copy()
    inertia = model.body_inertia.numpy().copy()
    mass[3] *= 2.0
    inertia[3] *= 2.0
    # A diagonal tensor in the first world must not remove off-axis response in another.
    inertia[3, 0, 1] = inertia[3, 1, 0] = 0.2 * inertia[3, 0, 0]
    model.body_mass.assign(mass)
    model.body_inertia.assign(inertia)
    coupling = FloatingBaseCoupling(nconmax=8)
    step = coupling.bind(model, [1, 4, 7])
    state = model.state()
    contacts = newton.CollisionPipeline(model).contacts()
    gravity = np.array(((0.0, 0.0, -2.0), (0.0, 1.0, 0.0), (0.0, 0.0, -9.81)))
    model.set_gravity(gravity)
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[::3, 0] = 4.0
    force[::3, 4] = 0.25
    dt = 0.01

    def check_response():
        state.joint_q.assign(model.joint_q)
        state.joint_qd.assign(model.joint_qd)
        state.body_f.assign(force)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        step.prepare(state, contacts, dt)
        step.advance(state)
        velocity = state.body_qd.numpy()[::3]
        expected = gravity + force[::3, :3] / mass[::3, None]
        np.testing.assert_allclose(velocity[:, :3], dt * expected, atol=1.0e-6)
        spin = inertia[::3] @ velocity[:, 3:, None]
        np.testing.assert_allclose(spin[:, :, 0], dt * force[::3, 3:], atol=1.0e-6)

    check_response()
    mass[6] *= 0.5
    inertia[6] *= 0.5
    model.body_mass.assign(mass)
    model.body_inertia.assign(inertia)
    step.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    check_response()
    force.fill(0.0)  # An earlier wrench must not leak into a later step.
    check_response()

    # A uniform set of asymmetric objects uses the principal axes from the compiled model.
    inertia[::3] = inertia[3]
    mass[::3] = mass[3]
    model.body_inertia.assign(inertia)
    model.body_mass.assign(mass)
    step = coupling.bind(model, [1, 4, 7])
    force[::3, 4] = 0.25
    check_response()


def test_slider_pushes_two_objects(test, device):
    """A predicted prismatic joint pushes a sphere into a capsule in a single solve."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = builder.add_link()
    slider = builder.add_link()
    builder.add_shape_sphere(base, radius=0.1)
    builder.add_shape_sphere(slider, radius=0.1)
    root = builder.add_joint_free(base)
    slide = builder.add_joint_prismatic(
        base, slider, axis=newton.Axis.X, parent_xform=wp.transform((0.3, 0.0, 0.0), wp.quat_identity())
    )
    builder.add_articulation([root, slide])
    sphere = builder.add_body(xform=wp.transform((0.51, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_sphere(sphere, radius=0.1, cfg=builder.ShapeConfig(gap=0.04))
    capsule = builder.add_body(xform=wp.transform((0.69, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_capsule(capsule, radius=0.08, half_height=0.1)
    model = builder.finalize(device=device)
    dt = 0.02
    state, prediction = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=dt)
    step = FloatingBaseCoupling(nconmax=8).bind(model, wp.array([root], dtype=int, device=device))
    step.prepare(state, contacts, dt)

    speed = 1.5
    q, qd = model.joint_q.numpy().copy(), model.joint_qd.numpy().copy()
    q[model.joint_q_start.numpy()[slide]] += dt * speed
    qd[model.joint_qd_start.numpy()[slide]] = speed
    prediction.joint_q.assign(q)
    prediction.joint_qd.assign(qd)
    newton.eval_fk(model, prediction.joint_q, prediction.joint_qd, prediction)
    step.advance(prediction)

    # The second object receives momentum only through contact with the first.
    v = prediction.body_qd.numpy()[:, 0]
    test.assertGreater(v[capsule], 0.1)
    test.assertAlmostEqual(v[sphere], v[capsule], delta=0.01)
    test.assertLess(v[slider], speed)
    test.assertAlmostEqual(v[base], 0.0, delta=1.0e-4)
    mass = model.body_mass.numpy()
    test.assertAlmostEqual(mass @ v, mass[slider] * speed, delta=1.0e-4)
    np.testing.assert_array_equal(state.joint_qd.numpy(), model.joint_qd.numpy())


for _test in (
    test_floating_base_exchange,
    test_landing_friction,
    test_predicted_contact_speed,
    test_floating_base_overflow,
    test_free_body_forces,
    test_slider_pushes_two_objects,
):
    add_function_test(TestFloatingBaseCoupling, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
