# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Couple a predicted floating robot to a single free body simulated in MuJoCo Warp.

Newton supplies contact geometry for the object and its surroundings. MuJoCo Warp only needs
the free body's inertial properties, a free joint and two geometry IDs for those contacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import warp as wp

from ...geometry import GeoType
from ...sim import BodyFlags, Contacts, JointType, Model, State, eval_fk
from . import floating_base_kernels as kernels


@dataclass(frozen=True, kw_only=True)
class FloatingBaseCoupling:
    """Exchange contact impulses between a predicted floating articulation and one free body per world.

    The prediction must already account for the articulation's own ground contacts.
    MuJoCo Warp advances only the free body. A contact with the articulation uses the
    predicted motion of the surface and an approximation of its inverse effective mass.
    The opposite impulse corrects the base and the joints on the path to the contact.

    Use unreduced contacts from the incoming state. Set the contact detection range to
    cover the distance the surfaces can close in one step. Worlds must have the same
    articulation topology, free-body mass and inertia, and gravity.

    Args:
        friction_cone: MuJoCo friction cone, either ``"elliptic"`` or ``"pyramidal"``.
        iterations: Maximum number of MuJoCo Newton solver iterations.
        nconmax: Contact slots per world, pooled by MuJoCo Warp. Reserve enough for contacts
            with static geometry and for speculative contacts. Each world reserves three rows
            per slot for elliptic friction and four for pyramidal friction.

    .. experimental::
    """

    friction_cone: Literal["elliptic", "pyramidal"] = "elliptic"
    iterations: int = 40
    nconmax: int = 128

    def __post_init__(self) -> None:
        if self.friction_cone not in ("elliptic", "pyramidal"):
            raise ValueError("friction_cone must be 'elliptic' or 'pyramidal'")
        for name in ("iterations", "nconmax"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def bind(self, model: Model, root_joint_ids: wp.array[int]) -> _FloatingBaseStep:
        """Allocate a workspace for a model and one predicted root joint per world, in world order.

        Call ``prepare(state_in, contacts, dt)`` before prediction. Then call
        ``advance(state_out)`` after evaluating forward kinematics on
        the prediction. The input and output states may alias.
        """
        with wp.ScopedDevice(model.device):
            return _FloatingBaseStep(model, root_joint_ids.numpy(), self)


def _uniform(values: np.ndarray, name: str):
    if not np.isfinite(values).all() or not np.allclose(values, values[0], rtol=1.0e-6, atol=0.0):
        raise ValueError(f"FloatingBaseCoupling requires uniform {name} across worlds")
    return values[0]


def _numbers(values: np.ndarray) -> str:
    return " ".join(str(float(x)) for x in values)


def _free_model(model: Model, ids: np.ndarray, config: FloatingBaseCoupling):
    """Place the free joint at the COM so MuJoCo's linear velocity matches Newton's."""
    import mujoco

    mass = float(_uniform(model.body_mass.numpy()[ids], "free body mass"))
    tensor = _uniform(model.body_inertia.numpy()[ids], "free body inertia")
    inertia = _numbers(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    gravity = _numbers(_uniform(model.gravity.numpy(), "gravity"))

    # Only the body IDs of these geoms are used. Newton supplies the actual witnesses, normals,
    # margins and materials for every shape, including compound shapes, in world coordinates.
    shapes = np.flatnonzero(model.shape_body.numpy() == ids[0])
    geom = '<geom name="object" type="sphere" size="0.01"/>'
    if len(shapes) == 1:
        kind = model.shape_type.numpy()[shapes[0]]
        scale = model.shape_scale.numpy()[shapes[0]]
        if kind == GeoType.BOX:
            geom = f'<geom name="object" type="box" size="{_numbers(scale)}"/>'
        elif kind == GeoType.SPHERE:
            geom = f'<geom name="object" type="sphere" size="{float(scale[0])}"/>'
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
        <option integrator="implicitfast" solver="Newton" gravity="{gravity}" cone="{config.friction_cone}"
                tolerance="1e-6" iterations="{config.iterations}" ls_iterations="50"/>
        <worldbody>
            <geom name="surface" type="plane" size="0 0 0.01"/>
            <body name="object">
                <freejoint/>
                <inertial pos="0 0 0" mass="{mass}" fullinertia="{inertia}"/>
                {geom}
            </body>
        </worldbody>
    </mujoco>""")


def _layout(model: Model, roots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify the two articulations of every world without relying on body names or ordering."""
    n = model.world_count
    if roots.shape != (n,) or np.any((roots < 0) | (roots >= model.joint_count)):
        raise ValueError("Expected one root joint index per world")
    start = model.articulation_start.numpy()[:-1]
    end = model.articulation_end.numpy()
    art = model.joint_articulation.numpy()[roots]
    kind = model.joint_type.numpy()
    parent = model.joint_parent.numpy()
    world = model.joint_world.numpy()
    if n == 1:
        world = np.maximum(world, 0)
    if (
        np.any(art < 0)
        or np.any(start[art] != roots)
        or np.any(parent[roots] != -1)
        or np.any(kind[roots] != JointType.FREE)
        or not np.array_equal(world[roots], np.arange(n))
    ):
        raise ValueError("Expected a floating-base articulation in each world")
    count = end[art[0]] - roots[0]
    joints = roots[:, None] + np.arange(count)
    if (
        np.any(end[art] - roots != count)
        or model.joint_count != model.body_count
        or model.body_count != n * (count + 1)
    ):
        raise ValueError("Expected one replicated articulation and one extra free body per world")
    ancestors = model.joint_ancestor.numpy()[joints[:, 1:]] - roots[:, None]
    types = kind[joints[:, 1:]]
    if (
        not np.all(np.isin(types, [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC]))
        or np.any(types != types[0])
        or np.any(ancestors != ancestors[0])
        or np.any(ancestors < 0)
        or np.any(ancestors >= np.arange(1, count))
    ):
        raise ValueError("Expected identical trees of fixed, revolute and prismatic joints")
    remaining = np.setdiff1d(np.arange(model.joint_count), joints)
    free = remaining[np.argsort(world[remaining])]
    if (
        not np.array_equal(world[free], np.arange(n))
        or np.any(kind[free] != JointType.FREE)
        or np.any(parent[free] != -1)
        or model.articulation_count != 2 * n
    ):
        raise ValueError("Expected one extra free body per world")
    child = model.joint_child.numpy()
    robot, free_bodies = child[joints], child[free]
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    flags = model.body_flags.numpy()
    # Massless links (for example, foot frames) are valid. The composite robot must be dynamic.
    if (
        not np.all(np.isfinite(mass[robot]) & (mass[robot] >= 0.0))
        or np.any(mass[robot].sum(axis=1) <= 0.0)
        or not np.isfinite(inertia[robot]).all()
        or np.any(flags[robot[:, 0]] != int(BodyFlags.DYNAMIC))
    ):
        raise ValueError("Two-way coupling requires a dynamic robot with positive total mass and finite inertia")
    mass, inertia = mass[free_bodies], inertia[free_bodies]
    if (
        not np.all(np.isfinite(mass) & (mass > 0))
        or not np.isfinite(inertia).all()
        or np.any(np.linalg.eigvalsh(inertia) <= 0)
        or np.any(flags[free_bodies] != int(BodyFlags.DYNAMIC))
    ):
        raise ValueError("Two-way coupling requires dynamic bodies with positive mass and inertia")
    return robot, free, ancestors[0]


def _joint_paths(scene: kernels.Scene, model: Model, robot: np.ndarray, roots: np.ndarray, parents: np.ndarray):
    """Index moving ancestors for contact impulses and their subtrees for projected inertia."""
    nearest = np.full(model.body_count, -1, dtype=np.int32)
    paths = [[]]
    subtrees = [[] for _ in range(robot.shape[1])]
    kinds = model.joint_type.numpy()
    for i, parent in enumerate(parents, start=1):
        path = paths[parent]
        if kinds[roots[0] + i] != JointType.FIXED:
            path = [*path, i]
        paths.append(path)
        if path:
            nearest[robot[:, i]] = roots + path[-1]
        for ancestor in path:
            subtrees[ancestor].append(i)
    scene.ancestor = wp.array(nearest, dtype=int)
    scene.offset = wp.array(np.cumsum([0, *map(len, subtrees)]), dtype=int)
    scene.subtree = wp.array([link for subtree in subtrees for link in subtree], dtype=int)


class _FloatingBaseStep:
    """Own the immutable model mapping and scratch arrays of a single solver."""

    def __init__(self, model: Model, roots: np.ndarray, config: FloatingBaseCoupling):
        import mujoco_warp as mjw

        self.model = model
        n = model.world_count
        robot, joints, parents = _layout(model, roots)
        objects = model.joint_child.numpy()[joints]
        mapping = np.full(model.body_count, -1, dtype=np.int32)
        mapping[objects] = np.arange(n)
        self.scene = scene = kernels.Scene()
        scene.pyramidal = config.friction_cone == "pyramidal"
        # Only model arrays carry these prefixes. The rest are the compact mappings below.
        for name in kernels.Scene.__annotations__:
            if name.startswith(("joint_", "body_", "shape_")):
                setattr(scene, name, getattr(model, name))
        _joint_paths(scene, model, robot, roots, parents)
        scene.robot_bodies = wp.array(robot, dtype=int)
        scene.robot_joint = wp.array(roots, dtype=int)
        scene.free_joint = wp.array(joints, dtype=int)
        scene.free_world = wp.array(mapping, dtype=int)
        # Refresh the free bodies on every step. The solve marks only robots that also moved.
        changed = np.zeros(model.articulation_count, dtype=bool)
        changed[model.joint_articulation.numpy()[joints]] = True
        self.exchange = exchange = kernels.Exchange()
        exchange.modes = wp.zeros(model.joint_count, dtype=kernels.JointMode)
        exchange.changed = wp.array(changed, dtype=bool)
        exchange.hit = wp.empty(n, dtype=int)
        exchange.link_contacts = wp.empty(model.body_count, dtype=int)
        exchange.robots = wp.empty(n, dtype=kernels.Composite)
        self.width = 32 if model.device.is_cuda else 1
        exchange.heads = wp.empty((n, self.width), dtype=int)
        self._prepared = None

        mj = _free_model(model, objects, config)
        self.mjw_model = mjw.put_model(mj)
        self.mjw_model.opt.run_collision_detection = False
        rows = 4 if scene.pyramidal else 3
        self.mjw_data = d = mjw.make_data(mj, nworld=n, nconmax=config.nconmax, njmax=rows * config.nconmax)
        self.contacts = kernels.Rows()
        self.contacts.count = d.nacon
        for name in kernels.Rows.__annotations__:
            if name != "count":
                setattr(self.contacts, name, getattr(d.contact, name))
        exchange.sources = wp.empty(d.naconmax, dtype=kernels.Source)
        self.contact_ids = wp.array(np.arange(d.naconmax, dtype=np.int32), dtype=int)
        self.wrenches = wp.empty(d.naconmax, dtype=wp.spatial_vector)
        exchange.rates = wp.empty(self.model.joint_count, dtype=float)
        exchange.impulse = wp.empty((n, 2), dtype=wp.vec3)
        self._witnesses: dict[int, wp.array] = {}

    def prepare(
        self,
        state: State,
        contacts: Contacts,
        dt: float,
        *,
        contact_f: wp.array[wp.spatial_vector] | None = None,
    ) -> None:
        """Build the object's constraint Jacobian using only the incoming poses and contacts.

        This stage can run concurrently with a prediction that reads the same state.
        The optional contact force output must remain valid until ``advance`` returns.
        """
        import mujoco_warp as mjw

        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive and finite")
        if contacts is None or contacts.rigid_contact_body_pair_reduced:
            raise ValueError("Two-way coupling requires unreduced contacts for the incoming state")
        device = self.model.device
        size = contacts.rigid_contact_shape0.shape[0]
        if contact_f is not None and (
            contact_f.shape != (size,) or contact_f.dtype != wp.spatial_vector or contact_f.device != device
        ):
            raise ValueError("contact_f must have one spatial vector per contact slot on the model device")
        m, d = self.mjw_model, self.mjw_data
        with wp.ScopedDevice(self.model.device):
            if size not in self._witnesses:
                self._witnesses[size] = wp.empty(size, dtype=kernels.Witness)
            exchange = self.exchange
            exchange.witnesses = self._witnesses[size]
            m.opt.timestep.fill_(dt)
            exchange.hit.zero_()
            exchange.link_contacts.zero_()
            exchange.heads.fill_(-1)
            exchange.rates.zero_()
            exchange.impulse.zero_()
            d.overflow.zero_()
            d.qacc_warmstart.zero_()
            d.time.zero_()
            d.nacon.zero_()
            wp.launch(
                kernels.load_free,
                dim=self.model.world_count,
                inputs=[self.scene, state.body_q, state.body_qd, d.qpos, d.qvel],
            )
            wp.launch(
                kernels.pack,
                dim=size,
                inputs=[
                    self.scene,
                    exchange,
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    state.body_q,
                    state.body_qd,
                    self.model.gravity,
                    dt,
                    self.contacts,
                    contact_f,
                ],
            )
            mjw.step1(m, d)
            self._prepared = (dt, contact_f)

    def advance(self, state: State) -> None:
        """Solve the object contacts and apply their reaction to the robot prediction in place."""
        import mujoco_warp as mjw

        if self._prepared is None:
            raise RuntimeError("Call prepare with the incoming state before advancing the prediction")
        dt, contact_f = self._prepared
        self._prepared = None
        m, d = self.mjw_model, self.mjw_data
        scene, exchange = self.scene, self.exchange
        q, qd = state.body_q, state.body_qd
        joints = [state.joint_q, state.joint_qd]
        with wp.ScopedDevice(self.model.device):
            wp.launch_tiled(
                kernels.response,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, q, qd, dt],
            )
            # Supply the predicted surface motion, clearance and effective mass before
            # MuJoCo Warp solves the constraints and integrates the free joint.
            wp.launch(
                kernels.targets,
                dim=d.naconmax,
                inputs=[self.contacts, q, dt, d.efc.vel, d.efc.pos, d.efc.aref, scene, exchange, d.efc.D],
            )
            mjw.step2(m, d)
            mjw.contact_force(m, d, self.contact_ids, True, self.wrenches)
            wp.launch(
                kernels.reaction,
                dim=d.naconmax,
                inputs=[self.contacts, self.wrenches, scene, exchange, dt, contact_f],
            )
            wp.launch_tiled(
                kernels.transfer,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, q, qd, d.qpos, d.qvel, dt, *joints],
            )
            eval_fk(self.model, *joints, state, mask=exchange.changed)
            wp.launch_tiled(
                kernels.finish,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, dt, q, qd, *joints],
            )
