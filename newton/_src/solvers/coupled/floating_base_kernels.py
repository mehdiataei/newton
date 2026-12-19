# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Feed Newton's contact witnesses to MuJoCo Warp and apply its reaction to the predicted robot.

Each MuJoCo free joint uses its object's principal frame at the COM. A robot link appears as a moving
contact surface. The secant between incoming and predicted witnesses gives its point velocity.
The reaction is applied to the predicted robot with a centroidal momentum correction and
one independent velocity response per moving joint on the path from a contact to the base.
"""

from __future__ import annotations

from functools import cache

import warp as wp

from ...core.types import vec5
from ...geometry import GeoType
from ...geometry.support_function import GenericShapeData, SupportMapDataProvider, pack_mesh_ptr, support_map
from ...sim import JointType
from ...sim.articulation import com_twist_to_point_velocity
from ..mujoco.kernels import _import_contact_force_fn, make_frame, quat_wxyz_to_xyzw, write_contact

# With solref = (2*dt, 1), a constant impedance gives damping 1 / (dt * impedance).
_IMPEDANCE = wp.constant(0.99)
_CANDIDATE = wp.constant(1)
_IMPACT = wp.constant(2)


@wp.struct
class Composite:
    center: wp.vec3
    velocity: wp.vec3
    inverse_mass: float
    inverse_inertia: wp.mat33
    angular_momentum: wp.vec3


@wp.struct
class JointMode:
    # Unit joint motion with the whole robot's rigid translation and rotation removed.
    # The Jacobian includes scale = 1 / sqrt(projected joint inertia).
    linear: wp.vec3
    angular: wp.vec3
    translation: wp.vec3
    rotation: wp.vec3
    scale: float
    parent: int


@wp.struct
class Scene:
    pyramidal: bool
    joint_type: wp.array[int]
    joint_parent: wp.array[int]
    joint_axis: wp.array[wp.vec3]
    joint_armature: wp.array[float]
    joint_target_ke: wp.array[float]
    joint_target_kd: wp.array[float]
    ancestor: wp.array[int]
    subtree: wp.array[int]
    offset: wp.array[int]
    body_com: wp.array[wp.vec3]
    body_world: wp.array[int]
    body_mass: wp.array[float]
    body_inertia: wp.array[wp.mat33]
    joint_child: wp.array[int]
    joint_X_p: wp.array[wp.transform]
    joint_X_c: wp.array[wp.transform]
    joint_q_start: wp.array[int]
    joint_qd_start: wp.array[int]
    shape_body: wp.array[int]
    shape_margin: wp.array[float]
    shape_material_mu: wp.array[float]
    shape_source_ptr: wp.array[wp.handle]
    shape_scale: wp.array[wp.vec3]
    shape_transform: wp.array[wp.transform]
    shape_type: wp.array[int]
    robot_bodies: wp.array2d[int]
    robot_joint: wp.array[int]
    joint_articulation: wp.array[int]
    free_joint: wp.array2d[int]
    free_body: wp.array2d[int]
    object_iquat: wp.array2d[wp.quat]  # Principal axes in body coordinates (MuJoCo wxyz).
    object_id: wp.array[int]


@wp.struct
class Rows:
    constraint_type: int
    count: wp.array[int]
    dist: wp.array[float]
    pos: wp.array[wp.vec3]
    frame: wp.array[wp.mat33]
    includemargin: wp.array[float]
    friction: wp.array[vec5]
    adhesion: wp.array[float]
    solref: wp.array[wp.vec2]
    solreffriction: wp.array[wp.vec2]
    solimp: wp.array[vec5]
    dim: wp.array[int]
    geom: wp.array[wp.vec2i]
    efc_address: wp.array2d[int]
    worldid: wp.array[int]
    type: wp.array[int]


@wp.struct
class ContactSide:
    body: int
    shape: int
    geom: int  # MuJoCo geom ID. Zero for static shapes and predicted links.
    point: wp.vec3
    margin: float


@wp.struct
class Source:
    slot: int
    link: int
    sign: float
    gap: float
    start: wp.vec3
    free_velocity: wp.vec3
    arm: wp.vec3


@wp.struct
class Witness:
    link: int
    shape: int
    point: wp.vec3
    normal: wp.vec3
    other_point: wp.vec3
    margin: float
    other_margin: float
    other: int
    previous: int
    distance: float


@wp.struct
class Exchange:
    # Per-world robot response and accumulated impulses, reused across all contacts.
    hit: wp.array[int]
    pair_counts: wp.array2d[int]
    robots: wp.array[Composite]
    modes: wp.array[JointMode]
    joint_delta_qd: wp.array[float]
    impulse: wp.array2d[wp.vec3]
    changed: wp.array[bool]
    # Witnesses use Newton's slot IDs. Only the free-body contacts also get MuJoCo slots.
    heads: wp.array2d[int]
    witnesses: wp.array[Witness]
    sources: wp.array[Source]


@wp.func
def _inertia(scene: Scene, body: int, X: wp.transform):
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(X))
    return rotation * scene.body_inertia[body] * wp.transpose(rotation)


@wp.func
def _composite(scene: Scene, world: int, lane: int, q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector]):
    """Sum the spatial inertias about a nearby origin, then shift to the instantaneous center of mass."""
    origin = wp.transform_get_translation(q[scene.robot_bodies[world, 0]])
    mass = float(0.0)
    moment = wp.vec3()
    inertia = wp.mat33()
    momentum = wp.vec3()
    angular = wp.vec3()
    for j in range(lane, scene.robot_bodies.shape[1], wp.block_dim()):
        body = scene.robot_bodies[world, j]
        m = scene.body_mass[body]
        offset = wp.transform_point(q[body], scene.body_com[body]) - origin
        skew = wp.skew(offset)
        body_inertia = _inertia(scene, body, q[body])
        inertia += body_inertia - m * (skew * skew)
        linear = m * wp.spatial_top(qd[body])
        angular += wp.cross(offset, linear) + body_inertia * wp.spatial_bottom(qd[body])
        mass += m
        moment += m * offset
        momentum += linear
    mass = wp.tile_sum(wp.tile(mass))[0]
    moment = wp.tile_sum(wp.tile(moment, preserve_type=True))[0]
    inertia = wp.tile_sum(wp.tile(inertia, preserve_type=True))[0]
    momentum = wp.tile_sum(wp.tile(momentum, preserve_type=True))[0]
    angular = wp.tile_sum(wp.tile(angular, preserve_type=True))[0]
    center = moment / mass
    shift = wp.skew(center)
    angular -= wp.cross(center, momentum)
    return Composite(
        origin + center, momentum / mass, 1.0 / mass, wp.inverse(inertia + mass * (shift * shift)), angular
    )


@wp.func
def _write_root(
    scene: Scene,
    joint: int,
    pose: wp.transform,
    linear: wp.vec3,
    angular: wp.vec3,
    q: wp.array[float],
    qd: wp.array[float],
):
    """Convert a world body pose and COM twist to Newton free-joint coordinates in the parent frame."""
    parent = wp.transform_inverse(scene.joint_X_p[joint])
    relative = parent * pose * scene.joint_X_c[joint]
    position = wp.transform_get_translation(relative)
    orientation = wp.transform_get_rotation(relative)
    v = wp.transform_vector(parent, linear)
    w = wp.transform_vector(parent, angular)
    a = scene.joint_q_start[joint]
    b = scene.joint_qd_start[joint]
    for k in range(3):
        q[a + k] = position[k]
        q[a + 3 + k] = orientation[k]
        qd[b + k] = v[k]
        qd[b + 3 + k] = w[k]
    q[a + 6] = orientation[3]


@wp.func
def _support_error(scene: Scene, shape: int, contact: wp.vec3, point: wp.transform, n: wp.vec3, offset: float):
    """Distance from the transported contact point to the shape's support plane along n."""
    local = scene.shape_transform[shape]
    axis = wp.transform_vector(wp.transform_inverse(point * local), n)
    kind = scene.shape_type[shape]
    if kind == GeoType.MESH or kind == GeoType.HFIELD or kind == GeoType.GAUSSIAN:
        # A local contact on a non-convex shape cannot use the support of the entire shape.
        return 0.0
    geom = GenericShapeData()
    geom.shape_type = kind
    geom.scale = scene.shape_scale[shape]
    if kind == GeoType.CONVEX_MESH:
        geom.auxiliary = pack_mesh_ptr(scene.shape_source_ptr[shape])
    support = support_map(geom, axis, SupportMapDataProvider())
    point_local = wp.transform_point(wp.transform_inverse(local), contact)
    # Newton may give the medial point of a rounded shape. Its contact offset already
    # includes the effective radius, in addition to the authored material margin.
    radius = offset - scene.shape_margin[shape]
    return wp.max(0.0, wp.dot(axis, support - point_local) - radius)


@wp.func
def _mode(
    scene: Scene,
    world: int,
    j: int,
    q: wp.array[wp.transform],
    center: wp.vec3,
    inv_mass: float,
    inv_inertia: wp.mat33,
    dt: float,
):
    """A unit joint motion, projected to have zero net momentum, with diagonal joint-space inertia."""
    dof = scene.joint_qd_start[j]
    frame = q[scene.joint_child[j]] * scene.joint_X_c[j]
    axis = wp.transform_vector(frame, scene.joint_axis[dof])
    linear = axis
    angular = wp.vec3()
    if scene.joint_type[j] == JointType.REVOLUTE:
        linear = wp.cross(axis, center - wp.transform_get_translation(frame))
        angular = axis
    mass = scene.joint_armature[dof] + dt * (scene.joint_target_kd[dof] + dt * scene.joint_target_ke[dof])
    p, h = wp.vec3(), wp.vec3()
    local = j - scene.robot_joint[world]
    for k in range(scene.offset[local], scene.offset[local + 1]):
        body = scene.robot_bodies[world, scene.subtree[k]]
        r = wp.transform_point(q[body], scene.body_com[body]) - center
        v = linear + wp.cross(angular, r)
        mv = scene.body_mass[body] * v
        spin = _inertia(scene, body, q[body]) * angular
        p += mv
        h += wp.cross(r, mv) + spin
        mass += wp.dot(v, mv) + wp.dot(angular, spin)
    mode = JointMode()
    mode.translation = inv_mass * p
    mode.rotation = inv_inertia * h
    projected = mass - wp.dot(p, mode.translation) - wp.dot(h, mode.rotation)
    mode.scale = 1.0 / wp.sqrt(wp.max(1.0e-8, projected))
    mode.linear = mode.scale * (linear - mode.translation)
    mode.angular = mode.scale * (angular - mode.rotation)
    mode.parent = scene.ancestor[scene.joint_parent[j]]
    return mode


@wp.func
def _contact_side(scene: Scene, shape: int, point: wp.vec3, margin: float):
    body = scene.shape_body[shape]
    geom = int(0)
    if body >= 0:
        geom = scene.object_id[body]
    return ContactSide(body, shape, geom, point, margin)


@wp.func
def _add_witness(exchange: Exchange, w: int, i: int, link: ContactSide, other: ContactSide, normal: wp.vec3):
    # One linked list per lane handles arbitrary contact counts without a per-world cap.
    lane = i % exchange.heads.shape[1]
    previous = wp.atomic_exch(exchange.heads, w, lane, i)
    exchange.witnesses[i] = Witness(
        link.body, link.shape, link.point, normal, other.point, link.margin, other.margin, other.body, previous, 0.0
    )


@wp.func
def _gap(scene: Scene, row: Witness, q: wp.array[wp.transform]):
    n = row.normal
    p = row.other_point
    if row.other >= 0:
        free = q[row.other]
        n = wp.transform_vector(free, n)
        p = wp.transform_point(free, p)
    pose = q[row.link]
    r = wp.transform_point(pose, row.point)
    err = _support_error(scene, row.shape, row.point, pose, n, row.margin)
    return n, wp.dot(n, p - r) - row.margin - row.other_margin - err


@wp.kernel(enable_backward=False)
def load_free_bodies(
    scene: Scene,
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    xfrc_applied: wp.array2d[wp.spatial_vector],
):
    """Map Newton poses and twists to COM positions and rotations and spins in the principal frame."""
    w, slot = wp.tid()
    body = scene.free_body[w, slot]
    com = wp.transform_point(poses[body], scene.body_com[body])
    rot = wp.normalize(wp.transform_get_rotation(poses[body]) * quat_wxyz_to_xyzw(scene.object_iquat[w, slot]))
    v = wp.spatial_top(velocities[body])
    omega = wp.quat_rotate_inv(rot, wp.spatial_bottom(velocities[body]))
    a, b = 7 * slot, 6 * slot
    for k in range(3):
        qpos[w, a + k] = com[k]
        qpos[w, a + k + 4] = rot[k]
        qvel[w, b + k] = v[k]
        qvel[w, b + k + 3] = omega[k]
    qpos[w, a + 3] = rot[3]
    if body_f:
        xfrc_applied[w, slot + 1] = body_f[body]
    else:
        xfrc_applied[w, slot + 1] = wp.spatial_vector()


@wp.kernel(enable_backward=False)
def pack_contacts(
    scene: Scene,
    exchange: Exchange,
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    old: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    gravity: wp.array[wp.vec3],
    dt: float,
    c: Rows,
    contact_f: wp.array[wp.spatial_vector],
):
    """Route real body pairs to MuJoCo and represent predicted links as moving surfaces."""
    i = wp.tid()
    if i >= count[0]:
        return
    s, t = shape0[i], shape1[i]
    if s < 0 or t < 0:
        return
    a = _contact_side(scene, s, point0[i], margin0[i])
    b = _contact_side(scene, t, point1[i], margin1[i])
    if a.geom == 0 and b.geom == 0 and (a.body < 0) == (b.body < 0):
        return  # Robot self-contact or a pair of static shapes.

    # B is a free body, or static geometry supporting the predicted link A.
    flip = a.geom != 0 or (b.geom == 0 and a.body < 0)
    if flip:
        a, b = b, a
    sign = wp.where(flip, 1.0, -1.0)
    n = -sign * normal[i]
    if b.body < 0:
        _add_witness(exchange, wp.max(0, scene.body_world[a.body]), i, a, b, n)
        return
    w = wp.max(0, scene.body_world[b.body])
    link = int(-1)
    if a.geom == 0 and a.body >= 0:
        link = a.body
        wp.atomic_max(exchange.hit, w, _CANDIDATE)
        local_normal = wp.transform_vector(wp.transform_inverse(old[b.body]), n)
        _add_witness(exchange, w, i, a, b, local_normal)

    x = a.point
    if a.body >= 0:
        x = wp.transform_point(old[a.body], x)
    x += a.margin * n
    p = wp.transform_point(old[b.body], b.point) - b.margin * n
    gap = wp.dot(n, p - x)
    point = 0.5 * (p + x)
    arm = wp.vec3()
    if contact_f:
        contact_f[i] = wp.spatial_vector()
        arm = point
        first = scene.shape_body[s]
        if first >= 0:
            arm -= wp.transform_point(old[first], scene.body_com[first])
    mu = wp.max(scene.shape_material_mu[s], scene.shape_material_mu[t])
    frame = make_frame(n)
    # Choose the row count before prediction finishes. Relative gravity cancels for
    # two free bodies, while a moving link's velocity is supplied after prediction.
    free_velocity = wp.vec3()
    touching = gap <= 0.0
    if not touching:
        v = com_twist_to_point_velocity(twist[b.body], old[b.body], scene.body_com[b.body], point)
        acceleration = gravity[w]
        if a.geom != 0:
            v -= com_twist_to_point_velocity(twist[a.body], old[a.body], scene.body_com[a.body], point)
            acceleration = wp.vec3()
        # This target gives the unconstrained acceleration under MuJoCo's damping law.
        free_velocity = frame * (v + (_IMPEDANCE * dt) * acceleration)
        if link >= 0:
            v -= com_twist_to_point_velocity(twist[link], old[link], scene.body_com[link], x)
        touching = gap + dt * wp.dot(n, v + dt * acceleration) <= 0.0
    dim = wp.where(touching and mu > 0.0, 3, 1)
    k = wp.atomic_add(c.count, 0, 1)
    if k >= exchange.sources.shape[0]:
        return
    if link >= 0:
        wp.atomic_add(exchange.pair_counts, link, b.geom - 1, 1)
    write_contact(
        wp.min(gap, -1.0e-8),
        point,
        frame,
        0.0,
        dim,
        vec5(mu, mu, 0.005, 0.0001, 0.0001),
        wp.vec2(2.0 * dt, 1.0),
        wp.vec2(),
        vec5(_IMPEDANCE, _IMPEDANCE, 0.001, 0.5, 2.0),
        wp.vec2i(a.geom, b.geom),
        w,
        k,
        c.dist,
        c.pos,
        c.frame,
        c.includemargin,
        c.friction,
        c.solref,
        c.solreffriction,
        c.solimp,
        c.dim,
        c.geom,
        c.efc_address,
        c.worldid,
    )
    c.type[k] = c.constraint_type
    exchange.sources[k] = Source(i, link, sign, gap, x, free_velocity, arm)


@wp.kernel(enable_backward=False)
def compute_response(
    scene: Scene,
    exchange: Exchange,
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    dt: float,
):
    w, lane = wp.tid()
    if exchange.hit[w] == 0:
        return
    robot = _composite(scene, w, lane, q, qd)
    root = scene.robot_joint[w]
    for local in range(lane, scene.robot_bodies.shape[1], wp.block_dim()):
        if local > 0 and scene.offset[local + 1] > scene.offset[local]:
            j = root + local
            exchange.joint_delta_qd[j] = 0.0
            exchange.modes[j] = _mode(scene, w, j, q, robot.center, robot.inverse_mass, robot.inverse_inertia, dt)
    if lane == 0:
        exchange.robots[w] = robot
        exchange.impulse[w, 0] = wp.vec3()
        exchange.impulse[w, 1] = wp.vec3()


@wp.func
def _jacobian(mode: JointMode, arm: wp.vec3):
    return mode.linear + wp.cross(mode.angular, arm)


@wp.func
def _mobility(scene: Scene, modes: wp.array[JointMode], robot: Composite, link: int, r: wp.vec3, axis: wp.vec3):
    twist = wp.cross(r, axis)
    value = robot.inverse_mass + wp.dot(twist, robot.inverse_inertia * twist)
    j = scene.ancestor[link]
    while j >= 0:
        mode = modes[j]
        projection = wp.dot(axis, _jacobian(mode, r))
        value += projection * projection
        j = mode.parent
    return value


@wp.kernel(enable_backward=False)
def set_contact_targets(
    c: Rows,
    q: wp.array[wp.transform],
    dt: float,
    vel: wp.array2d[float],
    pos: wp.array2d[float],
    aref: wp.array2d[float],
    scene: Scene,
    exchange: Exchange,
    D: wp.array2d[float],
):
    k = wp.tid()
    if k >= c.count[0]:
        return
    j = c.efc_address[k, 0]
    if j < 0:
        return
    w = c.worldid[k]
    row = exchange.sources[k]
    velocity = wp.vec3()
    if row.link >= 0:
        info = exchange.witnesses[row.slot]
        pose = q[row.link]
        n = c.frame[k][0]
        correction = _support_error(scene, info.shape, info.point, pose, n, info.margin)
        end = wp.transform_point(pose, info.point) + (info.margin + correction) * n
        velocity = c.frame[k] * ((end - row.start) / dt)
    # A speculative constraint must allow the free body to travel through the gap.
    c.dist[k] = row.gap
    if c.dim[k] == 1:
        pos[w, j] = row.gap
        aref[w, j] = -(vel[w, j] - velocity[0] + row.gap / dt) / dt
    elif row.gap > 0.0:
        velocity[0] -= row.gap / dt
        # If the predicted link turns away, remove tangential slip from the friction
        # target. Otherwise the cone can drag the object across an open gap.
        if row.free_velocity[0] > velocity[0]:
            velocity[1] = row.free_velocity[1]
            velocity[2] = row.free_velocity[2]
    if row.link < 0 and (c.dim[k] == 1 or row.gap <= 0.0):
        return

    # Add the link's inverse effective mass to the regularizer in contact space. A prescribed
    # link would otherwise behave as an infinite mass and launch the object on a swing-foot hit.
    diagonal = float(0.0)
    if row.link >= 0:
        robot = exchange.robots[w]
        arm = c.pos[k] - robot.center
        diagonal = _mobility(scene, exchange.modes, robot, row.link, arm, c.frame[k][0])
        # Split effective mass across samples of the same link-object pair. Speculative
        # contacts with a nearby object must not weaken this object's response.
        diagonal *= float(exchange.pair_counts[row.link, c.geom[k][1] - 1])
    nrows = c.dim[k]
    if nrows == 3 and scene.pyramidal:
        nrows = 4
        # Four pyramid edges share the normal load.
        diagonal *= 4.0
    for l in range(nrows):
        index = c.efc_address[k, l]
        if index >= 0:
            D[w, index] = D[w, index] / (1.0 + D[w, index] * diagonal)
            if nrows > 1:
                # MuJoCo's static geom has zero velocity. Add the prescribed witness motion
                # in the same contact basis, including motion along the normal.
                speed = float(0.0)
                if nrows == 4:
                    axis = l // 2
                    edge = wp.where(l % 2 == 0, 1.0, -1.0)
                    speed = velocity[0] + edge * c.friction[k][axis] * velocity[axis + 1]
                else:
                    speed = velocity[l]
                aref[w, index] += speed / (dt * _IMPEDANCE)


@cache
def create_accumulate_impulses_kernel():
    """Defer the optional MuJoCo Warp import until the first workspace is bound."""
    contact_force = _import_contact_force_fn()

    @wp.kernel(enable_backward=False)
    def accumulate_impulses(
        c: Rows,
        cone: int,
        force: wp.array2d[float],
        scene: Scene,
        exchange: Exchange,
        dt: float,
        contact_f: wp.array[wp.spatial_vector],
    ):
        k = wp.tid()
        if k >= c.count[0]:
            return
        w = c.worldid[k]
        row = exchange.sources[k]
        if row.link < 0 and not contact_f:
            return
        # Decode only rows needed for a reaction or a requested force observable.
        wrench = contact_force(cone, c.frame, c.friction, c.dim, c.efc_address, c.adhesion, force, c.count, w, k, True)
        f = wp.spatial_top(wrench)
        if contact_f:
            f0 = row.sign * f
            contact_f[row.slot] = wp.spatial_vector(f0, wp.cross(row.arm, f0))
        if row.link < 0 or wp.length_sq(f) == 0.0:
            return
        # Opposing forces on different links can cancel at the base but still move the joints.
        wp.atomic_max(exchange.hit, w, _IMPACT)
        j = -dt * f
        arm = c.pos[k] - exchange.robots[w].center
        idx = scene.ancestor[row.link]
        while idx >= 0:
            mode = exchange.modes[idx]
            v = mode.scale * wp.dot(_jacobian(mode, arm), j)
            wp.atomic_add(exchange.joint_delta_qd, idx, v)
            idx = mode.parent
        wp.atomic_add(exchange.impulse, w, 0, j)
        wp.atomic_add(exchange.impulse, w, 1, wp.cross(arm, j))

    return accumulate_impulses


@wp.kernel(enable_backward=False)
def apply_impulses(
    scene: Scene,
    exchange: Exchange,
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    dt: float,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
):
    """Copy the integrated free joints and correct the struck joints and base."""
    w, lane = wp.tid()
    root = scene.robot_joint[w]
    for slot in range(lane, scene.free_joint.shape[1], wp.block_dim()):
        joint = scene.free_joint[w, slot]
        body = scene.free_body[w, slot]
        a, b = 7 * slot, 6 * slot
        com = wp.vec3(qpos[w, a], qpos[w, a + 1], qpos[w, a + 2])
        inertial_rot = wp.quat(qpos[w, a + 4], qpos[w, a + 5], qpos[w, a + 6], qpos[w, a + 3])
        rot = wp.normalize(inertial_rot * wp.quat_inverse(quat_wxyz_to_xyzw(scene.object_iquat[w, slot])))
        pose = wp.transform(com - wp.quat_rotate(rot, scene.body_com[body]), rot)
        linear = wp.vec3(qvel[w, b], qvel[w, b + 1], qvel[w, b + 2])
        angular = wp.quat_rotate(inertial_rot, wp.vec3(qvel[w, b + 3], qvel[w, b + 4], qvel[w, b + 5]))
        _write_root(scene, joint, pose, linear, angular, joint_q, joint_qd)
    impacted = exchange.hit[w] == _IMPACT
    if lane == 0:
        exchange.changed[scene.joint_articulation[root]] = impacted
    if not impacted:
        return
    robot = exchange.robots[w]
    recoil = wp.spatial_vector()
    for local in range(lane, scene.robot_bodies.shape[1], wp.block_dim()):
        j = root + local
        mode = exchange.modes[j]
        if mode.scale > 0.0:
            dv = exchange.joint_delta_qd[j]
            joint_q[scene.joint_q_start[j]] += dt * dv
            joint_qd[scene.joint_qd_start[j]] += dv
            recoil += wp.spatial_vector(mode.translation * dv, mode.rotation * dv)
    total = wp.tile_sum(wp.tile(recoil, preserve_type=True))[0]
    if lane == 0:
        base = scene.joint_child[root]
        offset = wp.transform_get_translation(q[base]) - robot.center
        dv_base = robot.inverse_mass * exchange.impulse[w, 0] - wp.spatial_top(total)
        spin = robot.inverse_inertia * exchange.impulse[w, 1] - wp.spatial_bottom(total)
        delta = wp.quat_from_axis_angle(wp.normalize(spin), dt * wp.length(spin))
        pos = robot.center + dt * dv_base + wp.quat_rotate(delta, offset)
        rot = wp.normalize(delta * wp.transform_get_rotation(q[base]))
        arm = wp.quat_rotate(delta, wp.transform_point(q[base], scene.body_com[base]) - robot.center)
        linear = robot.velocity + dv_base + wp.quat_rotate(delta, wp.spatial_top(qd[base]) - robot.velocity)
        angular = spin + wp.quat_rotate(delta, wp.spatial_bottom(qd[base]))
        _write_root(scene, root, wp.transform(pos, rot), linear + wp.cross(spin, arm), angular, joint_q, joint_qd)


@wp.kernel(enable_backward=False)
def correct_momentum(
    scene: Scene,
    exchange: Exchange,
    dt: float,
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
):
    """Enforce robot momentum after finite joint rotations. Only the robot can move in this pass."""
    w, lane = wp.tid()
    root = scene.robot_joint[w]
    if exchange.hit[w] != _IMPACT:
        return
    robot = exchange.robots[w]
    actual = _composite(scene, w, lane, q, qd)
    shift = robot.center + robot.inverse_mass * (dt * exchange.impulse[w, 0]) - actual.center
    # Project remaining gaps against static geometry and free bodies together. Normalize parallel
    # constraints and limit the displacement when opposing normals nearly cancel.
    fix = wp.vec3()
    for iteration in range(3):
        i = exchange.heads[w, lane]
        total = wp.vec3()
        work = float(0.0)
        while i >= 0:
            row = exchange.witnesses[i]
            if iteration == 0:
                # Only the base translation changes during projection. Reuse each world-space
                # support plane instead of scanning the same convex hull three times.
                n, distance = _gap(scene, row, q)
                row.normal = n
                row.distance = distance
                exchange.witnesses[i] = row
            depth = wp.max(0.0, wp.dot(row.normal, shift + fix) - row.distance)
            total += depth * row.normal
            work += depth * depth
            i = row.previous
        total = wp.tile_sum(wp.tile(total, preserve_type=True))[0]
        work = wp.tile_sum(wp.tile(work))[0]
        fix -= total * (work / wp.max(work, wp.max(1.0e-18, wp.length_sq(total))))
    shift += fix
    target_v = robot.velocity + robot.inverse_mass * exchange.impulse[w, 0]
    # The applied moment uses the predicted robot COM. Translating the corrected COM changes
    # its orbital angular momentum. MuJoCo already integrated the free body at its own COM.
    displacement = robot.inverse_mass * (dt * exchange.impulse[w, 0]) + fix
    target_h = robot.angular_momentum + exchange.impulse[w, 1] - wp.cross(displacement, target_v / robot.inverse_mass)
    spin = actual.inverse_inertia * (target_h - actual.angular_momentum)
    for k in range(lane, scene.robot_bodies.shape[1], wp.block_dim()):
        i = scene.robot_bodies[w, k]
        point = wp.transform_point(q[i], scene.body_com[i])
        v = wp.spatial_top(qd[i]) + target_v - actual.velocity + wp.cross(spin, point - actual.center)
        omega = wp.spatial_bottom(qd[i]) + spin
        shifted = wp.transform(wp.transform_get_translation(q[i]) + shift, wp.transform_get_rotation(q[i]))
        q[i] = shifted
        qd[i] = wp.spatial_vector(v, omega)
        if k == 0:
            _write_root(scene, root, shifted, v, omega, joint_q, joint_qd)
