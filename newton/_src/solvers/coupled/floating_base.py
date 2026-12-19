# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exchange impulses between a predicted floating articulation and MuJoCo Warp free bodies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import warp as wp

from ... import solvers
from ...sim import BodyFlags, Contacts, JointType, Model, ModelFlags, State, eval_fk
from ..mujoco.kernels import collect_overflow_kernel, update_body_inertia_kernel
from . import floating_base_kernels as kernels

if TYPE_CHECKING:
    import mujoco
    import mujoco_warp as mjw


@dataclass(frozen=True, kw_only=True)
class FloatingBaseCoupling:
    """Couple a predicted floating articulation to one or more free bodies per world.

    The predictor advances the articulation, including its ground contacts. MuJoCo Warp
    advances the free bodies together, using Newton contacts and the predicted motion
    of each contacted link. The opposite impulses correct the base and joints along
    each contact path. The response approximates the inverse effective mass of the
    articulation by treating its joint motions independently.

    Bind once per model. Worlds must share the articulation topology and the number
    of free bodies. Their masses, inertias and shapes can differ. Set the contact
    detection range to cover the distance the surfaces can close in one step.

    .. experimental::
    """

    friction_cone: Literal["elliptic", "pyramidal"] = "elliptic"
    """MuJoCo friction cone used for free-body contacts."""

    iterations: int = 40
    """Maximum number of MuJoCo Newton solver iterations."""

    nconmax: int = 128
    """Contact capacity per world, pooled by MuJoCo Warp across all free bodies.

    Include speculative contacts and contacts with static geometry. Each slot reserves
    three constraint rows for elliptic friction and four for pyramidal friction.
    """

    def __post_init__(self) -> None:
        if self.friction_cone not in ("elliptic", "pyramidal"):
            raise ValueError("friction_cone must be 'elliptic' or 'pyramidal'")
        for name in ("iterations", "nconmax"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def bind(self, model: Model, root_joint_ids: wp.array[int] | Sequence[int]) -> _FloatingBaseStep:
        """Allocate a reusable workspace for a state predictor.

        Call ``prepare(state_in, contacts, dt)`` with unreduced contacts on the incoming
        state. Then call ``advance(state_out)`` after evaluating forward kinematics on the
        prediction. The input and output states may alias.

        Args:
            model: Newton model with a predicted articulation and independent free bodies.
            root_joint_ids: One predicted free joint index per world, in world order.

        Returns:
            A workspace for this model. Call its ``notify_model_changed`` method after
            changing free-body mass or inertia.
        """
        roots = root_joint_ids.numpy() if isinstance(root_joint_ids, wp.array) else np.asarray(root_joint_ids)
        with wp.ScopedDevice(model.device):
            return _FloatingBaseStep(model, roots, self)


def _free_model(masses: np.ndarray, inertias: np.ndarray, config: FloatingBaseCoupling) -> mujoco.MjModel:
    """Compile one free joint per object, centered at its COM to match Newton's linear velocities."""
    import mujoco

    spec = mujoco.MjSpec()
    # Align the free joints with their principal axes so each mass matrix stays
    # diagonal even when different worlds have different inertia tensors.
    spec.compiler.alignfree = True
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC if config.friction_cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    spec.option.iterations = config.iterations
    spec.option.tolerance = 1.0e-6
    spec.option.ls_iterations = 50

    # MuJoCo looks up the two bodies of a constraint by geom ID. Give each body one
    # non-colliding, massless geom so geom ID == body ID, including the world (0).
    # Newton supplies all contact geometry and materials, even for compound bodies.
    spec.default.geom.contype = spec.default.geom.conaffinity = 0
    spec.default.geom.mass = 0.0
    spec.default.geom.size[0] = 1.0
    spec.worldbody.add_geom()
    for mass, tensor in zip(masses, inertias, strict=True):
        body = spec.worldbody.add_body(
            mass=mass,
            ipos=(0.0, 0.0, 0.0),
            fullinertia=tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        )
        body.add_freejoint()
        body.add_geom()
    return spec.compile()


@dataclass
class _Layout:
    """Host indices for the predicted tree and the free bodies, in world order."""

    robot_bodies: np.ndarray
    parents: np.ndarray
    joint_types: np.ndarray
    free_joints: np.ndarray
    free_bodies: np.ndarray
    worlds: slice


def _layout(model: Model, roots: np.ndarray) -> _Layout:
    """Identify the predicted articulation and all independent free joints by topology."""
    n = model.world_count
    if roots.shape != (n,) or roots.dtype.kind not in "iu" or np.any((roots < 0) | (roots >= model.joint_count)):
        raise ValueError("Expected one root joint index per world")
    roots = roots.astype(np.int32, copy=False)
    start = model.articulation_start.numpy()[:-1]
    end = model.articulation_end.numpy()
    articulation = model.joint_articulation.numpy()
    art = articulation[roots]
    kind = model.joint_type.numpy()
    parent = model.joint_parent.numpy()
    world = model.joint_world.numpy()
    # Models built without explicit worlds store their joints and gravity in the global world.
    global_world = n == 1 and world[roots[0]] == -1
    expected_worlds = np.array([-1]) if global_world else np.arange(n)
    if (
        np.any(art < 0)
        or np.any(start[art] != roots)
        or np.any(parent[roots] != -1)
        or np.any(kind[roots] != JointType.FREE)
        or not np.array_equal(world[roots], expected_worlds)
    ):
        raise ValueError("Expected a floating-base articulation in each world")
    count = end[art[0]] - roots[0]
    if np.any(end[art] - roots != count):
        raise ValueError("Expected one replicated articulation per world")
    joints = roots[:, None] + np.arange(count)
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

    independent = kind == JointType.FREE
    independent[roots] = False
    free = np.flatnonzero(independent)
    if (
        len(free) == 0
        or len(free) % n
        or model.body_count != model.joint_count
        or model.joint_count != joints.size + len(free)
        or model.articulation_count != n + len(free)
        or np.any(parent[free] != -1)
        or np.any(articulation[free] < 0)
        or np.any(world[free].reshape(n, -1) != expected_worlds[:, None])
    ):
        raise ValueError("Expected the same number of independent free bodies in every world")
    free = free.reshape(n, -1)
    child = model.joint_child.numpy()
    return _Layout(
        child[joints],
        ancestors[0],
        types[0],
        free,
        child[free],
        slice(-1, None) if global_world else slice(n),
    )


def _object_properties(model: Model, layout: _Layout) -> tuple[np.ndarray, np.ndarray]:
    """Check dynamic bodies and return the free-body inertial properties in world order."""
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    flags = model.body_flags.numpy()
    robot = layout.robot_bodies
    # Massless links (for example, foot frames) are valid. The composite must be dynamic.
    if (
        not np.all(np.isfinite(mass[robot]) & (mass[robot] >= 0.0))
        or np.any(mass[robot].sum(axis=1) <= 0.0)
        or not np.isfinite(inertia[robot]).all()
        or np.any(flags[robot[:, 0]] != int(BodyFlags.DYNAMIC))
    ):
        raise ValueError("Two-way coupling requires a dynamic robot with positive total mass and finite inertia")
    mass, inertia = mass[layout.free_bodies], inertia[layout.free_bodies]
    if (
        not np.all(np.isfinite(mass) & (mass > 0))
        or not np.isfinite(inertia).all()
        or np.any(np.linalg.eigvalsh(inertia) <= 0)
        or np.any(flags[layout.free_bodies] != int(BodyFlags.DYNAMIC))
    ):
        raise ValueError("Two-way coupling requires dynamic bodies with positive mass and inertia")
    return mass, inertia


def _build_scene(
    model: Model, roots: np.ndarray, layout: _Layout, mj: mujoco.MjModel, pyramidal: bool
) -> kernels.Scene:
    """Bind Newton arrays and index the moving ancestors and subtrees of the predicted tree."""
    scene = kernels.Scene()
    scene.pyramidal = pyramidal
    scene.joint_type = model.joint_type
    scene.joint_parent = model.joint_parent
    scene.joint_child = model.joint_child
    scene.joint_axis = model.joint_axis
    scene.joint_armature = model.joint_armature
    scene.joint_target_ke = model.joint_target_ke
    scene.joint_target_kd = model.joint_target_kd
    scene.joint_X_p = model.joint_X_p
    scene.joint_X_c = model.joint_X_c
    scene.joint_q_start = model.joint_q_start
    scene.joint_qd_start = model.joint_qd_start
    scene.joint_articulation = model.joint_articulation
    scene.body_com = model.body_com
    scene.body_world = model.body_world
    scene.body_mass = model.body_mass
    scene.body_inertia = model.body_inertia
    scene.shape_body = model.shape_body
    scene.shape_margin = model.shape_margin
    scene.shape_material_mu = model.shape_material_mu
    scene.shape_source_ptr = model.shape_source_ptr
    scene.shape_scale = model.shape_scale
    scene.shape_transform = model.shape_transform
    scene.shape_type = model.shape_type

    robot = layout.robot_bodies
    scene.robot_bodies = wp.array(robot, dtype=int)
    scene.robot_joint = wp.array(roots, dtype=int)
    scene.free_joint = wp.array(layout.free_joints, dtype=int)
    scene.free_body = wp.array(layout.free_bodies, dtype=int)
    # With alignfree, the default joint poses encode the principal axes in each
    # object's local frame. Keep MuJoCo's wxyz order for update_body_inertia_kernel.
    axes = mj.qpos0.reshape(-1, 7)[:, 3:]
    scene.object_iquat = wp.array(np.tile(axes, (model.world_count, 1, 1)), dtype=wp.quat)
    # MuJoCo ID 0 is the world, shared by static geometry and the moving robot surfaces.
    mapping = np.zeros(model.body_count, dtype=np.int32)
    mapping[layout.free_bodies] = 1 + np.arange(layout.free_joints.shape[1])
    scene.object_id = wp.array(mapping, dtype=int)

    nearest = np.full(model.body_count, -1, dtype=np.int32)
    paths = [[]]
    subtrees = [[] for _ in range(robot.shape[1])]
    for i, parent in enumerate(layout.parents, start=1):
        path = paths[parent]
        if layout.joint_types[i - 1] != JointType.FIXED:
            path = [*path, i]
        paths.append(path)
        if path:
            nearest[robot[:, i]] = roots + path[-1]
        for ancestor in path:
            subtrees[ancestor].append(i)
    scene.ancestor = wp.array(nearest, dtype=int)
    scene.offset = wp.array(np.cumsum([0, *map(len, subtrees)]), dtype=int)
    scene.subtree = wp.array([link for subtree in subtrees for link in subtree], dtype=int)
    return scene


def _contact_rows(data: mjw.Data, constraint_type: int) -> kernels.Rows:
    """View MuJoCo Warp's contact buffers without copying them."""
    rows = kernels.Rows()
    rows.constraint_type = constraint_type
    rows.count = data.nacon
    contact = data.contact
    rows.dist = contact.dist
    rows.pos = contact.pos
    rows.frame = contact.frame
    rows.includemargin = contact.includemargin
    rows.friction = contact.friction
    rows.adhesion = contact.adhesion
    rows.solref = contact.solref
    rows.solreffriction = contact.solreffriction
    rows.solimp = contact.solimp
    rows.dim = contact.dim
    rows.geom = contact.geom
    rows.efc_address = contact.efc_address
    rows.worldid = contact.worldid
    rows.type = contact.type
    return rows


class _FloatingBaseStep:
    """Own the immutable model mapping and scratch arrays of a single solver."""

    def __init__(self, model: Model, roots: np.ndarray, config: FloatingBaseCoupling) -> None:
        self.model = model
        n = model.world_count
        layout = _layout(model, roots)
        masses, inertias = _object_properties(model, layout)
        # Use the same optional dependency and version checks as Newton's MuJoCo solver.
        _, self._mjw = solvers.SolverMuJoCo.import_mujoco()
        mj = _free_model(masses[0], inertias[0], config)
        self.scene = _build_scene(model, roots, layout, mj, config.friction_cone == "pyramidal")
        # Keep the inertial fields and their derived constants writable per world,
        # including when all objects have the same properties at construction.
        fields = ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0")
        self.mjw_model = self._mjw.put_model(mj, batch_sizes=dict.fromkeys(fields, n))
        self._worlds = layout.worlds
        self.mjw_model.opt.gravity = model.gravity[self._worlds]
        self.mjw_model.opt.run_collision_detection = False
        rows = 4 if self.scene.pyramidal else 3
        self.mjw_data = self._mjw.make_data(mj, nworld=n, nconmax=config.nconmax, njmax=rows * config.nconmax)
        self.contacts = _contact_rows(self.mjw_data, solvers.SolverMuJoCo._constraint_contact_type)
        capacity = self.mjw_data.naconmax
        self._accumulate_impulses = kernels.create_accumulate_impulses_kernel()
        self.width = 32 if model.device.is_cuda else 1

        exchange = kernels.Exchange()
        exchange.modes = wp.zeros(model.joint_count, dtype=kernels.JointMode)
        # Free joints always need forward kinematics. The solve updates the mask for each predicted root.
        exchange.changed = wp.ones(model.articulation_count, dtype=bool)
        exchange.hit = wp.empty(n, dtype=int)
        exchange.pair_counts = wp.empty((model.body_count, layout.free_joints.shape[1]), dtype=int)
        exchange.robots = wp.empty(n, dtype=kernels.Composite)
        exchange.heads = wp.empty((n, self.width), dtype=int)
        exchange.sources = wp.empty(capacity, dtype=kernels.Source)
        exchange.joint_delta_qd = wp.empty(model.joint_count, dtype=float)
        exchange.impulse = wp.empty((n, 2), dtype=wp.vec3)
        self.exchange = exchange
        # Captured graphs may refer to different contact capacities. Keep their allocations alive.
        self._witnesses: dict[int, wp.array] = {}
        self._prepared = None
        if np.any(masses != masses[0]) or np.any(inertias != inertias[0]):
            self.notify_model_changed(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Refresh the free bodies' mass and inertia between steps without invalidating captured graphs."""
        if not flags & ModelFlags.BODY_INERTIAL_PROPERTIES:
            return
        if self._prepared is not None:
            raise RuntimeError("Change object properties between steps, outside prepare and advance")
        with wp.ScopedDevice(self.model.device):
            m = self.mjw_model
            bodies = self.scene.free_body
            # MuJoCo body zero is the world. Each free joint is already centered at its COM.
            mass = self.model.body_mass[bodies.flatten()].contiguous()
            wp.copy(m.body_mass[:, 1:], mass.reshape(bodies.shape))
            wp.launch(
                update_body_inertia_kernel,
                dim=bodies.shape,
                inputs=[bodies, self.model.body_inertia],
                outputs=[m.body_inertia[:, 1:], self.scene.object_iquat],
            )
            self._mjw.set_const(m, self.mjw_data, restore=False)

    def prepare(
        self,
        state: State,
        contacts: Contacts,
        dt: float,
        *,
        contact_f: wp.array[wp.spatial_vector] | None = None,
        overflow: wp.array[wp.int32] | None = None,
    ) -> None:
        """Build the free bodies' constraints from the incoming poses and contacts.

        This stage can run concurrently with a prediction that reads the same state.
        Only rows involving a free body are written to ``contact_f``. Optional ``overflow``
        receives the same per-world capacity flags as ``SolverMuJoCo.Observables.overflow``.
        Keep both buffers valid until ``advance`` returns.
        """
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
        if overflow is not None and (
            overflow.shape != (self.model.world_count + 1,) or overflow.dtype != wp.int32 or overflow.device != device
        ):
            raise ValueError("overflow must have one int32 per world, including the global world, on the model device")
        m, d = self.mjw_model, self.mjw_data
        with wp.ScopedDevice(device):
            if size not in self._witnesses:
                self._witnesses[size] = wp.empty(size, dtype=kernels.Witness)
            exchange = self.exchange
            exchange.witnesses = self._witnesses[size]
            m.opt.timestep.fill_(dt)
            exchange.hit.zero_()
            exchange.pair_counts.zero_()
            exchange.heads.fill_(-1)
            d.overflow.zero_()
            d.qacc_warmstart.zero_()
            d.time.zero_()
            d.nacon.zero_()
            wp.launch(
                kernels.load_free_bodies,
                dim=self.scene.free_joint.shape,
                inputs=[self.scene, state.body_q, state.body_qd, state.body_f, d.qpos, d.qvel, d.xfrc_applied],
            )
            wp.launch(
                kernels.pack_contacts,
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
                    m.opt.gravity,
                    dt,
                    self.contacts,
                    contact_f,
                ],
            )
            self._mjw.step1(m, d)
            self._prepared = (dt, contacts, contact_f, overflow)

    def advance(self, state: State) -> None:
        """Solve the object contacts and apply their reaction to the robot prediction in place."""
        if self._prepared is None:
            raise RuntimeError("Call prepare with the incoming state before advancing the prediction")
        dt, contacts, contact_f, overflow = self._prepared
        self._prepared = None
        m, d = self.mjw_model, self.mjw_data
        scene, exchange = self.scene, self.exchange
        q, qd = state.body_q, state.body_qd
        joints = [state.joint_q, state.joint_qd]
        with wp.ScopedDevice(self.model.device):
            wp.launch_tiled(
                kernels.compute_response,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, q, qd, dt],
            )
            # Supply the predicted surface motion, clearance and effective mass before
            # MuJoCo Warp solves the constraints and integrates the free joints.
            wp.launch(
                kernels.set_contact_targets,
                dim=d.naconmax,
                inputs=[self.contacts, q, dt, d.efc.vel, d.efc.pos, d.efc.aref, scene, exchange, d.efc.D],
            )
            self._mjw.step2(m, d)
            if overflow is not None:
                overflow.zero_()
                wp.launch(
                    collect_overflow_kernel,
                    dim=self.model.world_count,
                    inputs=[
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_max,
                        d.nacon,
                        d.naconmax,
                        1,
                        d.overflow,
                    ],
                    outputs=[overflow[self._worlds]],
                )
            wp.launch(
                self._accumulate_impulses,
                dim=d.naconmax,
                inputs=[self.contacts, m.opt.cone, d.efc.force, scene, exchange, dt, contact_f],
            )
            wp.launch_tiled(
                kernels.apply_impulses,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, q, qd, d.qpos, d.qvel, dt, *joints],
            )
            eval_fk(self.model, *joints, state, mask=exchange.changed)
            wp.launch_tiled(
                kernels.correct_momentum,
                dim=self.model.world_count,
                block_dim=self.width,
                inputs=[scene, exchange, dt, q, qd, *joints],
            )
