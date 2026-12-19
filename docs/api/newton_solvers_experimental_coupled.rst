.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton.solvers.experimental.coupled
===================================

Experimental coupled-solver framework.

.. experimental::

.. py:module:: newton.solvers.experimental.coupled
.. currentmodule:: newton.solvers.experimental.coupled

.. rubric:: Classes

.. autoclass:: CouplingInterface

.. autoclass:: FloatingBaseCoupling

.. autoclass:: ModelView

.. autoclass:: SolverCoupled

.. autoclass:: SolverCoupledADMM

.. autoclass:: SolverCoupledProxy

Coupling a prediction to free bodies
------------------------------------

Use :class:`FloatingBaseCoupling` when a predictor already advances a floating
articulation, including its ground support. For example, a sliding tool on a
floating platform can push a ball into a second object. MuJoCo Warp advances the
objects together, including contacts between them. The predictor can be any
function that writes the articulation's next joint positions and velocities.

Each world needs one predicted free root and at least one other dynamic body
on an independent free joint. The predicted tree may contain fixed, revolute
and prismatic joints. Static shapes and compound bodies are supported. Replicated
worlds must share the tree topology and the number of free bodies. Object
shapes, masses, inertias and gravity can vary by world.

For a mechanism in free flight, :class:`newton.solvers.SolverFeatherstone` can
predict the unconstrained motion. In this example the predictor receives no
contacts. The coupling keeps only its prediction for the selected tree and
replaces the free bodies' motion with the MuJoCo Warp result.

.. code-block:: python

    import newton
    from newton.solvers import SolverFeatherstone
    from newton.solvers.experimental.coupled import FloatingBaseCoupling

    predictor = SolverFeatherstone(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    # One predicted root joint ID per world. The remaining free joints are objects.
    coupling = FloatingBaseCoupling().bind(model, root_joint_ids)

    # Repeat once per frame, starting with current body transforms in state_in.
    pipeline.collide(state_in, contacts, dt=dt)
    coupling.prepare(state_in, contacts, dt)
    predictor.step(state_in, state_out, control, None, dt)
    newton.eval_fk(model, state_out.joint_q, state_out.joint_qd, state_out)
    coupling.advance(state_out)

Use unreduced Newton contacts. Give shapes enough detection range to cover one
frame of closing motion. ``prepare`` reads the incoming state, including
``state_in.body_f`` on the free bodies. It can overlap a prediction that reads
the same state. Complete both operations before overwriting the incoming state.
``advance`` applies the contact reaction in place. The predictor owns drives,
external loads on the articulation, joint limits and self-contact.

To randomize object masses and inertia tensors between episodes, update the
Newton model and call
``coupling.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)``
between steps. This refreshes the MuJoCo Warp data in place. Bind again if the
topology changes.

The optional ``contact_f`` argument to ``prepare`` accepts one spatial vector per
rigid contact slot. On return from ``advance``, rows involving an object contain
the force on shape 0 and torque about its body's center of mass. Other rows are
unchanged. To detect dropped contacts, pass ``overflow``, an int32 array of
length ``model.world_count + 1``. The flags and global-world entry follow
:class:`newton.solvers.SolverMuJoCo.OverflowBits`. Size ``nconmax`` for all
objects in a world, including speculative and static contacts.

Accuracy and limitations
^^^^^^^^^^^^^^^^^^^^^^^^

Newton supplies the contact geometry and friction. The solver estimates link
velocity from the displacement of a contact point between the incoming and
predicted poses. It supplies that velocity and the link's inverse effective mass
to MuJoCo Warp. For separated pairs the normal constraint allows the gap to
close. Friction is enabled when the incoming velocities and gravity predict
contact within the step. A sudden change of direction can invalidate that estimate.

The opposite impulses change the articulation's momentum and the joints on each
contact path. The response treats joint motions independently after removing
the rigid motion of the whole articulation. It shares the link's effective mass
among contact samples for each link-object pair. A final translation reduces
residual overlap at sampled contacts. These approximations can miss new contacts
or accumulate errors during sustained pushing. The correction does not enforce
joint limits. The exchange is forward-only. GPU contact ordering and parallel
impulse accumulation can vary between runs.

For iterative exchange between solvers, implement :class:`CouplingInterface` and
use :class:`SolverCoupledADMM`. A stateful predictor can cache its prediction
for each frame and reapply the latest body forces on each iteration.
