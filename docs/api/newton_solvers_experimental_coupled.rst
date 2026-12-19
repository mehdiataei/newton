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

Coupling a predicted robot to a free body
-----------------------------------------

Use :class:`FloatingBaseCoupling` when a predictor already advances a floating robot,
including its contacts with the ground. The workspace binds to one free root joint per
world. Each world also contains one dynamic object on its own free joint. Static
shapes are allowed. The predictor can be independent of Newton's solver interface.

.. code-block:: python

    from newton.solvers.experimental.coupled import FloatingBaseCoupling

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    exchange = FloatingBaseCoupling().bind(model, robot_root_joint_ids)

    # Repeat once per prediction frame. Both states must have current body transforms.
    pipeline.collide(state_in, contacts, dt=dt)
    exchange.prepare(state_in, contacts, dt)
    predict_robot(state_in, state_out, dt)
    newton.eval_fk(model, state_out.joint_q, state_out.joint_qd, state_out)
    exchange.advance(state_out)

Newton finds contacts on the incoming poses. Set the shape gaps large enough to cover
one frame of closing motion. The solver estimates a link's contact velocity by moving
the contact point with the predicted link. MuJoCo Warp builds and solves constraints
for the free body alone. Between its two step stages the workspace sets the velocity
targets and the inverse effective mass contribution of the moving surface. For separated
pairs the normal constraint allows the gap to close. Friction is included when the
incoming point velocities and gravity predict contact within the step. This estimate
can miss a sudden change of direction in the prediction.

The opposite impulses change the robot's total momentum and the moving joints on each
contact path. The response treats those joints independently after removing the
rigid motion of the whole robot. It divides the link's effective mass equally among
its contact samples. A final robot translation reduces residual overlap at the sampled
contacts. This approximation omits the full coupling between joint modes and contact
rows on the robot. It can miss new contacts within a frame and can
accumulate errors during sustained pushing. It does not solve joint limits or
robot self-contact. Only the predictor handles the robot's drives and ground forces.

The robot tree may contain fixed, revolute and prismatic joints. Replicated worlds
share topology, object mass and inertia, and gravity. Rebind after changing those
properties. The free body is driven by gravity and contact impulses. Applied body
wrenches and joint controls on it are unsupported. Include speculative contacts when
sizing the contact buffers. MuJoCo Warp reports overflow when a buffer fills.

For iterative interaction between solvers, implement :class:`CouplingInterface` and
use :class:`SolverCoupledADMM`. An entry with a stateful predictor can cache the
prediction for the frame and reapply the current body forces on each iteration restart.

